#!/usr/bin/env python3
"""Read an existing local run, without extracting files or invoking HTCondor."""

import argparse
import json
from pathlib import Path
import tarfile

from .plan import checked_name, read


def summarize(folder):
    data = read(folder / "validation.json")
    with tarfile.open(folder / "trained.tar") as archive:
        summary = json.load(archive.extractfile("training/summary.json"))
        log = archive.extractfile("training/epochs.jsonl")
        epochs = []
        for line in log:
            epochs.append(json.loads(line))
    if summary["identity"] != data["identity"]:
        raise ValueError("Training and validation refer to different data")
    if len(epochs) != data["collection"]["settings"]["epochs"]:
        raise ValueError("Incomplete epoch history")
    print("Epoch   train loss   validation loss    Spearman")
    for row in epochs:
        print(row["epoch"], row["train_loss"], row["validation_loss"], row["spearman"])
    print("Training and validation counts, labels and diagnostics:")
    print(json.dumps(data, indent=2))
    print("Reloaded winner:", json.dumps(summary, indent=2))
    print("Job timing, GPUs and disk usage:")
    for path in sorted(folder.glob("*-*-*.json")):
        record = read(path)
        print(path.name, record["gpu"], record["seconds"], record["scratch_file_bytes"])
    if (folder / "responses.json").is_file():
        print("Generation:", (folder / "responses.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    summarize(Path("chtc/runs") / checked_name(args.run))
