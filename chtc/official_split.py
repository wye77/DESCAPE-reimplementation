"""Run the unmodified release training loop on verified full01 candidate rows."""

import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import scipy
import torch
import transformers

import train_probe as official
from reimplementation.compact import CompactDataset, digest, file_hash, verify_alignment

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "f0e93efafeaf8822c3e37305fc32f1fdd810b600"
HASHES = {
    "train_probe.py": "be8991eff64c720b825188720268d5cccfe60e0a3cedcc1d7d399d0fa8f9f909",
    "descape/probe.py": "f007b953e78caa747afdc352cc017a36368f3b08c29a3908f99838e896d42dec",
    "collect_labels.py": "bdc353a22d442610a92e174c0b60162489c24565ec91537ee60e566efcc3bdc3",
}
RECEIPT = "d2e5853054f20c9fe9c3e14b94963969aebac3346a3c97e027e64304c8d63245"
INIT = dict(mlp_dim=256, dropout=0.1, lr=0.0003, huber_delta=1.0, spike_weight=2.0)
FIT = dict(num_epochs=30, batch_size=512, val_ratio=0.2)
FILES = {"hidden.bin", "token_ids.bin", "indices.bin", "targets.bin", "manifest.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_check(receipt):
    for name, expected in HASHES.items():
        require(file_hash(ROOT / name) == expected, "Source changed: " + name)
    require(
        Path(official.__file__).resolve() == ROOT / "train_probe.py",
        "Unexpected trainer",
    )
    require(
        Path(inspect.getfile(official.DeltaProbeHead)).resolve()
        == ROOT / "descape/probe.py",
        "Unexpected head",
    )
    for fn, options in [
        (official.ProbeTrainer, INIT),
        (official.ProbeTrainer.train, FIT),
    ]:
        params = inspect.signature(fn).parameters
        for name, value in options.items():
            require(params[name].default == value, "Official default mismatch: " + name)
    require(
        file_hash(receipt) == RECEIPT, "Expected original full01 validation receipt"
    )
    val = json.loads(receipt.read_text())
    require(
        val["all_features_and_targets_aligned"] and val["nonfinite_count"] == 0,
        "Invalid collection receipt",
    )
    print("Verified release", COMMIT, INIT, FIT, "candidate split seed 42", flush=True)
    return val


def stage(folder, table, dest, val):
    settings = val["collection"]["settings"]
    plan = folder / "plan.json"
    archives = [folder / f"shard-{i:04d}.tar" for i in range(60)]
    missing = [
        p for p in archives if not p.is_file() and not p.with_suffix("").is_dir()
    ]
    require(
        plan.is_file() and table.is_file() and not missing,
        f"Missing inputs: plan absent={not plan.is_file()}, table absent={not table.is_file()}, missing shards={len(missing)}/60",
    )
    require(
        digest(json.loads(plan.read_text())) == settings["plan_id"], "Wrong full01 plan"
    )
    require(
        file_hash(table) == settings["embedding_sha256"], "Unexpected embedding table"
    )
    (dest / "plan.json").symlink_to(plan.resolve())
    (dest / "embeddings.bin").symlink_to(table.resolve())
    for path in archives:
        where = dest / path.stem
        if not path.is_file():
            where.symlink_to(path.with_suffix("").resolve(), target_is_directory=True)
            continue
        where.mkdir()
        with tarfile.open(path, "r:") as source:
            for member in source:
                require(
                    member.isfile()
                    and member.name in FILES
                    and member.size <= 100_000_000,
                    "Unexpected shard entry",
                )
                with (where / member.name).open("xb") as output:
                    shutil.copyfileobj(source.extractfile(member), output)
        require({f.name for f in where.iterdir()} == FILES, "Incomplete shard")


class LazyPairs(torch.utils.data.Dataset):
    """Avoid transferring large mapped tensors when DataLoader uses spawn."""

    def __init__(self, folder, dataset):
        self.folder = folder
        self.dataset = dataset

    def __getstate__(self):
        return {"folder": self.folder, "dataset": None}

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if self.dataset is None:
            self.dataset = CompactDataset(self.folder)
        return self.dataset[index]


def check_rows(dataset, val):
    require(
        dataset.identity == val["identity"] and dataset.metadata == val["collection"],
        "Changed collection",
    )
    verify_alignment(dataset)
    # Confirm ten candidate rows agree with the release dataset at shard boundaries.
    start = 0
    for arrays in dataset.shards:
        for i in (0, len(arrays["hidden.bin"]) - 1):
            rec = dict(
                h=arrays["hidden.bin"][i],
                top_ids=arrays["token_ids.bin"][i].tolist(),
                delta=arrays["targets.bin"][i],
            )
            ref = official.DeltaStepDataset([rec], dataset.embeddings)
            for rank in range(dataset.k):
                pair = dataset[start + i * dataset.k + rank]
                require(
                    all(torch.equal(x, y) for x, y in zip(pair, ref[rank])),
                    "Pair order mismatch",
                )
        start += len(arrays["hidden.bin"]) * dataset.k
    require(start == len(dataset) == 2073480, "Incomplete full01 rows")


def init_head(table):
    # Replace only the frozen model lookup. No Hub access or pretrained head.
    llm = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=table))
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: llm)
    with patch.object(official, "AutoModelForCausalLM", loader):
        trainer = official.ProbeTrainer(
            "full01 frozen input embeddings",
            3584,
            18,
            list(range(12, 19)),
            device="cpu",
            **INIT,
        )
    require(
        isinstance(trainer.optim, torch.optim.AdamW)
        and trainer.optim.defaults["weight_decay"] == 0.01,
        "Unexpected AdamW defaults",
    )
    require(
        sum(p.numel() for p in trainer.head.parameters()) == 1868289, "Head mismatch"
    )
    return trainer


def train(folder, dataset, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.save(torch.get_rng_state(), output / "initial_cpu_rng.pt")
    trainer = init_head(dataset.embeddings)
    pairs = LazyPairs(folder, dataset)
    config = dict(
        commit=COMMIT,
        source_hashes=HASHES,
        collection=dataset.identity,
        seed_scope="candidate split only",
        split_seed=42,
        train_pairs=1658784,
        validation_pairs=414696,
        torch=str(torch.__version__),
        scipy=scipy.__version__,
        transformers=transformers.__version__,
        python=sys.version,
        **INIT,
        **FIT,
    )
    (output / "config.json").write_text(json.dumps(config, indent=2))
    # The official trainer owns random_split, both loaders, optimization and selection.
    with patch.object(official, "DeltaStepDataset", lambda records, weight: pairs):
        best = trainer.train(records=pairs, save_dir=str(output), **FIT)
    trainer.save(str(output), tag="final")
    ckpt = torch.load(output / "probe_best.pt", weights_only=True, map_location="cpu")
    epoch = trainer.val_rhos.index(best) + 1
    require(
        len(trainer.val_rhos) == 30 and ckpt["val_rhos"] == trainer.val_rhos[:epoch],
        "Selection mismatch",
    )
    summary = dict(
        best_epoch=epoch,
        best_val_rho=best,
        val_rhos=trainer.val_rhos,
        train_losses=trainer.train_losses,
        val_losses=trainer.val_losses,
        best_sha256=file_hash(output / "probe_best.pt"),
        final_sha256=file_hash(output / "probe_final.pt"),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["source", "check", "train"])
    parser.add_argument(
        "--folder", type=Path, default=Path.home() / "DESCAPE-results/full01"
    )
    parser.add_argument("--table", type=Path)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/official_split01"
    )
    args = parser.parse_args()
    val = source_check(args.receipt or args.folder / "validation.json")
    if args.action == "source":
        return
    table = args.table or args.folder / "embeddings.bin"
    if args.action == "train":
        require(not args.output.exists(), "Preserve existing output directory")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        stage(args.folder, table, folder, val)
        dataset = CompactDataset(folder)
        check_rows(dataset, val)
        print("All full01 features and targets verified", flush=True)
        if args.action == "train":
            train(folder, dataset, args.output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None
