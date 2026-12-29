"""CPU-only paired loss experiments using the original mid01 Python modules."""

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import tarfile

import numpy as np
import scipy
from scipy.stats import rankdata
import torch
from torch.utils.data import DataLoader
import transformers

from chtc.worker import unpack_shards
from reimplementation.compact import file_hash, read_json, write_json
from reimplementation.diagnostics import approved_dataset, rank_correlation
from reimplementation.probe import Probe, spike_huber_loss, train_step
from reimplementation.task063.weight_replay import replay
from reimplementation.train_probe import load_checkpoint, save_checkpoint, split_candidates
from .plan import CONDITIONS, check_replay


def validation_metrics(predicted, measured, k):
    """Average correlations over complete steps, with average ranks for ties."""
    if predicted.shape != measured.shape or predicted.ndim != 1 or not len(measured):
        raise ValueError("Expected paired nonempty validation vectors")
    if not torch.isfinite(predicted).all() or not torch.isfinite(measured).all():
        raise ValueError("Nonfinite validation data")
    loss = spike_huber_loss(predicted, measured, beta=0).item()
    scores = predicted.double().numpy()
    targets = measured.double().numpy()
    x = rankdata(scores.reshape(-1, k), axis=1)
    y = rankdata(targets.reshape(-1, k), axis=1)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = denominator > 0
    rho = (x * y).sum(axis=1)[valid] / denominator[valid]
    negatives = int((targets < 3).sum())
    false_positives = int(((scores >= 3) & (targets < 3)).sum())
    return {
        "validation_loss": loss,
        "spearman": rank_correlation(scores, targets),
        "within_step_spearman": float(rho.mean()) if rho.size else None,
        "defined_steps": int(valid.sum()),
        "undefined_steps": int((~valid).sum()),
        "mae": float(np.abs(scores - targets).mean()),
        "bias": float((scores - targets).mean()),
        "prediction_mean": float(scores.mean()),
        "target_mean": float(targets.mean()),
        "risk_false_positives": false_positives,
        "risk_negatives": negatives,
        "risk_fpr": false_positives / negatives if negatives else None,
        "predicted_risk_count": int((scores >= 3).sum()),
    }


@torch.no_grad()
def evaluate(probe, loader, k):
    probe.eval()
    predictions = []
    targets = []
    for features, labels in loader:
        predictions.append(probe(features))
        targets.append(labels)
    return validation_metrics(torch.cat(predictions), torch.cat(targets), k)


def fingerprint(tensors):
    checksum = hashlib.sha256()
    for tensor in tensors:
        checksum.update(tensor.detach().contiguous().numpy().tobytes())
    return checksum.hexdigest()


class IndexedRows:
    """Add global row IDs for checking the actual shuffle without a second iterator."""

    def __init__(self, subset):
        self.subset = subset

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, position):
        features, label = self.subset[position]
        return features, label, self.subset.indices[position]


def fit_epoch(probe, optimizer, loader, beta):
    total = 0.0
    shares = []
    sizes = []
    order = []
    for features, labels, indices in loader:
        order.append(indices)
        p = torch.softmax(beta * labels.clamp(min=0), dim=0)
        shares.append(p.max().item())
        sizes.append(1 / p.square().sum().item())
        loss = train_step(probe, optimizer, features, labels, delta=1.0, beta=beta)
        if not math.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        total += loss * len(labels)
    return {
        "train_loss": total / len(loader.dataset),
        "order_sha256": fingerprint(order),
        "mean_effective_size": sum(sizes) / len(sizes),
        "mean_max_share": sum(shares) / len(shares),
        "largest_share": max(shares),
    }


def improved(row, best):
    if best is None:
        return True
    if best["spearman"] is None:
        return row["spearman"] is not None or row["validation_loss"] < best["validation_loss"]
    return row["spearman"] is not None and row["spearman"] > best["spearman"]


def fit(dataset, training, validation, config, output, reference):
    output.mkdir()
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    generator = torch.Generator().manual_seed(config["seed"])
    size = config["batch_size"]
    loader = DataLoader(IndexedRows(training), batch_size=size, shuffle=True, generator=generator)
    held_out = DataLoader(validation, batch_size=size)
    probe = Probe(dataset.hidden_size, dropout=config["dropout"])
    optimizer = torch.optim.AdamW(probe.parameters(), lr=config["lr"])
    initial = fingerprint(probe.parameters())
    history = []
    best = None
    groups = config["validation_groups"]
    write_json(output / "config.json", config)
    with (output / "epochs.jsonl").open("x") as stream:
        for epoch in range(1, config["epochs"] + 1):
            row = fit_epoch(probe, optimizer, loader, config["beta"])
            row["epoch"] = epoch
            row["rng_sha256"] = fingerprint([torch.get_rng_state()])
            if epoch == 1:
                for key in ("mean_effective_size", "mean_max_share"):
                    if not math.isclose(row[key], reference[key], rel_tol=1e-6):
                        raise ValueError("Training weights differ from replay")
            row.update(evaluate(probe, held_out, dataset.k))
            history.append(row)
            line = json.dumps(row, allow_nan=False)
            print(line, file=stream, flush=True)
            print(line, flush=True)
            if improved(row, best):
                best = row
                save_checkpoint(output / "best.pt", probe, dataset, config, row, groups)
    save_checkpoint(output / "last.pt", probe, dataset, config, row, groups)
    restored, _ = load_checkpoint(output / "best.pt")
    reloaded = evaluate(restored, held_out, dataset.k)
    if any(value != best[key] for key, value in reloaded.items()):
        raise ValueError("Selected checkpoint metrics changed")
    return {"initial_sha256": initial, "best": best, "history": history}


def execute(condition):
    manifest = read_json("experiment.json")
    report = read_json("validation.json")
    if file_hash("validation.json") != manifest["receipt_sha256"]:
        raise ValueError("Changed validation receipt")
    unpack_shards()
    dataset = approved_dataset(".", report)
    settings = dataset.metadata["settings"]
    training, validation, groups = split_candidates(
        dataset, settings["val_ratio"], settings["seed"]
    )
    config = manifest["controls"]
    if groups != config["validation_groups"] or dataset.identity != manifest["identity"]:
        raise ValueError("Different collection or validation groups")
    if len(training) != config["training_pairs"] or len(validation) != config["validation_pairs"]:
        raise ValueError("Different split size")
    for key in ("seed", "batch_size", "epochs", "dropout", "lr", "delta", "val_ratio"):
        if settings[key] != config[key]:
            raise ValueError("Changed control " + key)
    runtime = dict(
        torch=str(torch.__version__),
        scipy=scipy.__version__,
        python=platform.python_version(),
        transformers=transformers.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
    )
    for key in ("torch", "scipy", "python", "transformers"):
        if runtime[key] != settings[key]:
            raise ValueError("Changed runtime " + key)
    summary = {
        "experiment_sha256": file_hash("experiment.json"),
        "runtime": runtime,
        "identity": dataset.identity,
        "split_sha256": fingerprint([training.indices, validation.indices]),
        "job": os.environ.get("JOB_ID"),
    }
    if condition == "replay":
        with tarfile.open("trained.tar") as archive:
            original = torch.load(
                archive.extractfile("training/best.pt"), weights_only=True, map_location="cpu"
            )
        if original["collection"] != settings or original["validation_groups"] != groups:
            raise ValueError("Original checkpoint does not match the validated split")
        for key, value in config.items():
            if original["config"][key] != value:
                raise ValueError("Original checkpoint differs on " + key)
        labels = torch.cat([shard["targets.bin"] for shard in dataset.shards]).flatten()
        summary["results"] = replay(labels[training.indices], config["seed"], config["batch_size"])
        for row, arm in zip(summary["results"], CONDITIONS.values()):
            row["condition"] = arm["condition"]
        summary["original_best"] = original["metrics"]
        check_replay(summary, manifest)
        with Path("replay.json").open("x") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
        return

    previous = read_json("replay.json")
    check_replay(previous, manifest)
    for key in ("experiment_sha256", "runtime", "split_sha256"):
        if summary[key] != previous[key]:
            raise ValueError("Replay mismatch on " + key)
    arm = manifest["conditions"][condition]
    reference = next(row for row in previous["results"] if row["beta"] == arm["beta"])
    summary["config"] = dict(config, **arm)
    output = Path("training")
    summary.update(fit(dataset, training, validation, summary["config"], output, reference))
    write_json(output / "summary.json", summary)
    with tarfile.open("result.tar", "x") as archive:
        archive.add(output)


if __name__ == "__main__":
    torch.set_num_threads(2)
    execute(sys.argv[1])
