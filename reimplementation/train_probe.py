"""Train the independent Probe from a completed on-disk candidate dataset."""

import argparse
import json
import math
from pathlib import Path
import random

from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader, Subset

from .probe import Probe, spike_huber_loss, train_step
from .probe_dataset import CandidateDataset


def split_candidates(dataset, validation_ratio=0.2, seed=42):
    """Assign whole source groups, then expand their prompt ranges to candidate indices."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    groups = []
    seen = set()
    for prompt in dataset.prompts:
        if prompt["group"] not in seen:
            groups.append(prompt["group"])
            seen.add(prompt["group"])
    if len(groups) < 2:
        raise ValueError("Need two independent source groups to split the data")

    generator = random.Random(seed)
    generator.shuffle(groups)
    validation_count = max(1, int(len(groups) * validation_ratio))
    validation_groups = set(groups[:validation_count])
    training_ranges = []
    validation_ranges = []
    start = 0
    for prompt in dataset.prompts:
        end = start + prompt["rows"]
        indices = torch.arange(start, end)
        if prompt["group"] in validation_groups:
            validation_ranges.append(indices)
        else:
            training_ranges.append(indices)
        start = end
    if start != len(dataset):
        raise ValueError("Prompt row counts disagree with the candidate count")

    training = Subset(dataset, torch.cat(training_ranges))
    validation = Subset(dataset, torch.cat(validation_ranges))
    return training, validation, sorted(validation_groups)


@torch.no_grad()
def validate(probe, loader, device, delta=1.0):
    """Compute ordinary Huber loss and a single rank correlation over all candidates."""
    probe.eval()
    predictions = []
    targets = []
    for features, measured in loader:
        predicted = probe(features.to(device))
        predictions.append(predicted.cpu())
        targets.append(measured.cpu())

    predicted = torch.cat(predictions)  # [N_val]
    measured = torch.cat(targets)
    loss = spike_huber_loss(predicted, measured, delta=delta, beta=0).item()
    if not math.isfinite(loss):
        raise ValueError("Non-finite validation loss")

    # Spearman is undefined if either vector has no rank variation.
    rho = None
    if predicted.min() != predicted.max() and measured.min() != measured.max():
        rho = float(spearmanr(predicted.numpy(), measured.numpy()).statistic)
    return loss, rho


def load_checkpoint(path, device="cpu"):
    """Restore the independent head in evaluation mode and return its metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    probe = restore_probe(checkpoint, device)
    return probe, checkpoint


def restore_probe(checkpoint, device):
    """Build the Task 03 head from an already loaded Task 04 dictionary."""
    probe = Probe(checkpoint["hidden_size"], dropout=checkpoint["config"]["dropout"])
    probe.load_state_dict(checkpoint["probe_state"])
    probe.to(device)
    probe.eval()
    return probe


def save_checkpoint(path, probe, dataset, config, metrics, validation_groups):
    """Replace a checkpoint only after the entire new file has been written."""
    checkpoint = {
        "probe_state": probe.state_dict(),
        "hidden_size": dataset.hidden_size,
        "collection": dataset.metadata["settings"],
        "span": dataset.metadata["span"],
        "config": config,
        "metrics": metrics,
        "validation_groups": validation_groups,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(args, dataset=None):
    """Run Appendix G training on candidate mini-batches; validation stays ordered."""
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("Require positive epochs, batch size and learning rate")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    shuffle_generator = torch.Generator().manual_seed(args.seed)

    if dataset is None:
        dataset = CandidateDataset(args.dataset_path)
    training, validation, validation_groups = split_candidates(dataset, args.val_ratio, args.seed)
    train_loader = DataLoader(training, batch_size=args.batch_size, shuffle=True,
                              generator=shuffle_generator)
    validation_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False)
    probe = Probe(dataset.hidden_size, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=args.lr)

    folder = Path(args.checkpoint_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use a fresh checkpoint directory for each training run")
    config = vars(args).copy()
    config["dataset_path"] = str(args.dataset_path)
    config["checkpoint_dir"] = str(folder)
    config["training_pairs"] = len(training)
    config["validation_pairs"] = len(validation)
    config["validation_groups"] = validation_groups
    with (folder / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)

    best_metrics = None
    with (folder / "epochs.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            total_loss = 0.0
            for features, targets in train_loader:
                features = features.to(device)  # [batch_size,2D]
                targets = targets.to(device)  # [batch_size]
                loss = train_step(probe, optimizer, features, targets, args.delta, args.beta)
                if not math.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                total_loss += loss * len(targets)

            validation_loss, rho = validate(probe, validation_loader, device, args.delta)
            metrics = {
                "epoch": epoch,
                "train_loss": total_loss / len(training),
                "validation_loss": validation_loss,
                "spearman": rho,
            }
            line = json.dumps(metrics, allow_nan=False)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

            # A defined correlation takes priority over a loss-only fallback.
            improved = best_metrics is None
            if best_metrics is not None:
                best_rho = best_metrics["spearman"]
                if best_rho is None:
                    improved = rho is not None or validation_loss < best_metrics["validation_loss"]
                elif rho is not None:
                    improved = rho > best_rho
            if improved:
                best_metrics = metrics
                save_checkpoint(folder / "best.pt", probe, dataset, config, metrics, validation_groups)
            save_checkpoint(folder / "last.pt", probe, dataset, config, metrics, validation_groups)
    return best_metrics


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a Probe from cached candidate features")
    parser.add_argument("--dataset-path", required=True, help="Completed collection directory")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=2.0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
