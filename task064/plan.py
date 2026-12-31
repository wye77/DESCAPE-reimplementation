"""Standard-library planning and review only. Never calls HTCondor."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tarfile

CONDITIONS = {
    "b0": {"beta": 0.0, "condition": "diagnostic ablation"},
    "b025": {"beta": 0.25, "condition": "diagnostic ablation"},
    "b05": {"beta": 0.5, "condition": "diagnostic ablation"},
    "b1": {"beta": 1.0, "condition": "diagnostic ablation"},
    "b2": {"beta": 2.0, "condition": "original reproduction"},
}
STAGING = Path("/staging/INITIAL/USERNAME")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_replay(summary, manifest):
    if summary["identity"] != manifest["identity"] or manifest["conditions"] != CONDITIONS:
        raise ValueError("Wrong dataset or conditions")
    rows = summary["results"]
    if [row["beta"] for row in rows] != [arm["beta"] for arm in CONDITIONS.values()]:
        raise ValueError("Unexpected replay conditions")
    for metric, expected in manifest["original_weights"].items():
        if not math.isclose(rows[-1][metric], expected, rel_tol=1e-6):
            raise ValueError("Original beta=2 replay differs on " + metric)
    if summary["original_best"] != manifest["original_best"]:
        raise ValueError("Different source checkpoint")


def verify_mid01(settings, report, summary):
    expected = dict(
        run="mid01",
        num_samples=100,
        shard_size=25,
        max_steps=64,
        top_k=10,
        seed=42,
        epochs=30,
        batch_size=512,
        lr=0.0003,
        val_ratio=0.2,
        dropout=0.1,
        delta=1,
        beta=2,
        span=[12, 18],
        optimizer="AdamW",
        weight_decay=0.01,
        clip_norm=1.0,
    )
    for key, value in expected.items():
        if settings[key] != value:
            raise ValueError("Unexpected mid01 setting " + key)
    if report["training_pairs"] != 40480 or report["validation_pairs"] != 9380:
        raise ValueError("Unexpected mid01 pair counts")
    if summary["best"]["epoch"] != 11:
        raise ValueError("Unexpected original best epoch")


def initialize(folder, source, staging):
    if folder.exists():
        raise FileExistsError(folder)
    settings = read(source / "plan.json")["settings"]
    report = read(source / "validation.json")
    table = (source / "table.ref").read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.bin", table) or table != settings["table_name"]:
        raise ValueError("Invalid shared table reference")
    if not (staging / table).is_file():
        raise FileNotFoundError(table)
    if sha(source / "code.tar") != settings["expected_code"]:
        raise ValueError("Original code bundle changed")
    with tarfile.open(source / "trained.tar") as archive:
        summary = json.load(archive.extractfile("training/summary.json"))
    verify_mid01(settings, report, summary)
    if summary["identity"] != report["identity"]:
        raise ValueError("Unexpected original training summary")
    controls = {"device": "cpu"}
    for key in ("seed", "epochs", "batch_size", "lr", "val_ratio", "dropout", "delta"):
        controls[key] = settings[key]
    for key in ("training_pairs", "validation_pairs", "validation_groups"):
        controls[key] = report[key]
    files = ["code.tar", "plan.json", "validation.json", "table.ref", "trained.tar"]
    files.extend(f"shard-{index:04d}.tar" for index in range(4))
    for name in files:
        if not (source / name).is_file():
            raise FileNotFoundError(name)
    folder.mkdir(parents=True)
    (folder / "logs").mkdir()
    for name in ("run.sh", "cpu.sub"):
        shutil.copyfile(Path("task064") / name, folder / name)
    (folder / "run.sh").chmod(0o755)
    with tarfile.open(folder / "diagnostics.tar", "x") as package:
        for name in (
            "task064/__init__.py",
            "task064/plan.py",
            "task064/experiment.py",
            "reimplementation/task063/weight_replay.py",
        ):
            package.add(name)
    weights = report["training_weight_diagnostics"]
    manifest = {
        "run": folder.name,
        "source": str(source.resolve()),
        "table": str(staging / table),
        "identity": report["identity"],
        "receipt_sha256": sha(source / "validation.json"),
        "controls": controls,
        "conditions": CONDITIONS,
        "original_best": summary["best"],
        "rank_baseline": report["rank_only_validation_rho"],
        "original_weights": {
            "mean_max_share": weights["max_weight_share"]["mean"],
            "mean_effective_size": weights["effective_batch_size"]["mean"],
        },
        "hashes": {name: sha(folder / name) for name in ("run.sh", "cpu.sub", "diagnostics.tar")},
        "code_sha256": settings["expected_code"],
        "files": files,
    }
    with (folder / "experiment.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    render(folder, "replay")


def single(folder, pattern):
    found = list(folder.glob(pattern))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one {pattern}, found {len(found)}")
    return found[0]


def reviewed_replay(folder, manifest):
    path = single(folder, "replay-*.json")
    summary = read(path)
    if summary["experiment_sha256"] != sha(folder / "experiment.json"):
        raise ValueError("Replay belongs to another experiment")
    check_replay(summary, manifest)
    return path, summary


def render(folder, stage):
    manifest = read(folder / "experiment.json")
    for name, expected in manifest["hashes"].items():
        if sha(folder / name) != expected:
            raise ValueError("Changed frozen file " + name)
    source = Path(manifest["source"])
    inputs = ["experiment.json", "diagnostics.tar", "osdf:///chtc" + manifest["table"]]
    for name in manifest["files"]:
        if stage == "train" and name == "trained.tar":
            continue
        inputs.append(str(source / name))
    if stage == "train":
        replay_file, _ = reviewed_replay(folder, manifest)
        if list(folder.glob("b*-*.tar")):
            raise FileExistsError("Prior results exist")
        # Use the same scratch filename on all workers.
        with (folder / "replay.json").open("xb") as stream:
            stream.write(replay_file.read_bytes())
        inputs.append("replay.json")
        arms = list(CONDITIONS)
        output = "result.tar"
        suffix = "tar"
    else:
        arms = ["replay"]
        output = "replay.json"
        suffix = "json"
    lines = [
        "inputs = " + ", ".join(inputs),
        "output_file = " + output,
        "suffix = " + suffix,
        "bundle = " + manifest["code_sha256"],
        "overlay = " + manifest["hashes"]["diagnostics.tar"],
        "experiment = " + sha(folder / "experiment.json"),
        (folder / "cpu.sub").read_text(),
        "queue arm from (",
        *arms,
        ")",
    ]
    with (folder / (stage + ".sub")).open("x") as stream:
        stream.write("\n".join(lines) + "\n")


def review(folder):
    manifest = read(folder / "experiment.json")
    _, replay = reviewed_replay(folder, manifest)
    controls = manifest["controls"]
    paired = None
    comparisons = []
    print("Exploratory fixed-split diagnostics. Rank baseline", manifest["rank_baseline"])
    print("Original mid01 best", manifest["original_best"])
    for arm, condition in CONDITIONS.items():
        path = single(folder, arm + "-*.tar")
        with tarfile.open(path) as archive:
            data = json.load(archive.extractfile("training/summary.json"))
        if data["config"] != dict(controls, **condition):
            raise ValueError("Wrong condition " + arm)
        for key in ("identity", "experiment_sha256", "split_sha256", "runtime"):
            if data[key] != replay[key]:
                raise ValueError("Mismatched " + key)
        rows = data["history"]
        if [r["epoch"] for r in rows] != list(range(1, controls["epochs"] + 1)):
            raise ValueError("Incomplete epochs")
        checks = [(r["order_sha256"], r["rng_sha256"]) for r in rows]
        current = (data["initial_sha256"], checks)
        if paired is not None and current != paired:
            raise ValueError("Initialization, order or RNG mismatch")
        paired = current
        if data["best"] not in rows:
            raise ValueError("Selected epoch missing from history")
        if arm == "b2" and data["best"]["spearman"] is not None:
            difference = data["best"]["spearman"] - manifest["original_best"]["spearman"]
            print("Beta=2 selected rho minus mid01", difference)
        for label, row in (("epoch 11", rows[10]), ("last", rows[-1]), ("selected", data["best"])):
            entry = dict(condition, comparison=label)
            for key in (
                "epoch",
                "spearman",
                "within_step_spearman",
                "defined_steps",
                "undefined_steps",
                "mae",
                "bias",
                "risk_fpr",
                "risk_false_positives",
                "risk_negatives",
                "mean_effective_size",
                "mean_max_share",
                "largest_share",
            ):
                entry[key] = row[key]
            comparisons.append(entry)
    for entry in comparisons:
        print(json.dumps(entry, allow_nan=False))
    destination = folder / "comparison.csv"
    if not destination.exists():
        with destination.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    else:
        print("Retained existing comparison.csv. The printed rows reflect current inputs.")
    print("Verified paired initialization, batch order and RNG state across all conditions.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("action", choices=["init", "show-replay", "train", "review"])
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("chtc/runs/mid01"),
        help="Read-only mid01 run directory for init",
    )
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.run):
        parser.error("Invalid run name")
    folder = Path("outputs/task064") / args.run
    if args.action == "init":
        initialize(folder, args.source, STAGING)
    elif args.action == "show-replay":
        _, summary = reviewed_replay(folder, read(folder / "experiment.json"))
        print(json.dumps(summary, indent=2))
    elif args.action == "train":
        render(folder, "train")
    else:
        review(folder)


if __name__ == "__main__":
    main()
