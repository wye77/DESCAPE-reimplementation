"""Cross-check 12946312.0 receipts and curves, then audit the CPU replay."""

import csv
import io
import json
from pathlib import Path
import re
import tarfile
import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
from chtc.compare_split import file_hash, head

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/official_split01"
SOURCE = RUN / "retrieved"
FULL = Path.home() / "DESCAPE-results/full01"
OUT = Path(__file__).resolve().parent / "official_split01"
NAMES = ("grouped", "official", "released")


def save(path, content):
    if path.exists():
        assert path.read_bytes() == content, path
    else:
        with path.open("xb") as out:
            out.write(content)


def audit():
    OUT.mkdir(exist_ok=True)
    receipt = (SOURCE / "receipt.txt").read_text()
    history = json.JSONDecoder().raw_decode(receipt[receipt.index("[") :])[0][0]
    assert history["ClusterId"] == 12946312 and history["ProcId"] == 0
    assert (
        history["JobStatus"] == 4
        and history["ExitCode"] == 0
        and not history.get("ExitBySignal")
    )
    log = (SOURCE / "train-12946312.log").read_text()
    assert "Normal termination (return value 0)" in log
    stdout = (SOURCE / "train-12946312.out").read_text()
    assert "All full01 features and targets verified" in stdout
    assert "train=1658784, val=414696" in stdout
    stderr = (SOURCE / "train-12946312.err").read_text()
    assert stderr.count("Traceback") == 1 and "No module named 'transformers'" in stderr
    assert "Successfully installed" in stdout and "transformers-5.20.2" in stdout
    archive = SOURCE / "official-split-12946312.tar"
    assert file_hash(archive) in receipt
    assert (
        file_hash(SOURCE / "official-code.tar")
        == "c2fbdecd2a7fb0bdb9979f948778a4bfbea4bd4b1fd6a29973eed4c465b31436"
    )
    with tarfile.open(archive) as a:
        for name in [
            "probe_best.pt",
            "probe_final.pt",
            "initial_cpu_rng.pt",
            "config.json",
            "summary.json",
        ]:
            member = a.getmember("official_split01/" + name)
            assert member.isfile()
            save(RUN / name, a.extractfile(member).read())
    summary = json.loads((RUN / "summary.json").read_text())
    cfg = json.loads((RUN / "config.json").read_text())
    val = json.loads((FULL / "validation.json").read_text())
    assert cfg["collection"] == val["identity"] and cfg["split_seed"] == 42
    assert (
        cfg["spike_weight"] == 2
        and cfg["huber_delta"] == 1
        and cfg["batch_size"] == 512
        and cfg["lr"] == 0.0003
    )
    assert all(file_hash(ROOT / k) == v for k, v in cfg["source_hashes"].items())
    fields = ("train_losses", "val_losses", "val_rhos")
    assert all(len(summary[k]) == 30 and np.isfinite(summary[k]).all() for k in fields)
    rows = re.findall(
        r"Epoch\s+(\d+)/30\s+train_loss=([\d.]+)\s+val_loss=([\d.]+)\s+Spearman_rho=([\d.-]+)",
        stdout,
    )
    assert len(rows) == 30, len(rows)
    for i, row in enumerate(rows):
        assert int(row[0]) == i + 1 and list(row[1:]) == [
            format(summary[k][i], fmt) for k, fmt in zip(fields, [".4f", ".4f", ".4f"])
        ]
    epoch = int(np.argmax(summary["val_rhos"])) + 1
    assert epoch == summary["best_epoch"] and summary["best_val_rho"] == max(
        summary["val_rhos"]
    )
    for tag, end in (("best", epoch), ("final", 30)):
        path = RUN / f"probe_{tag}.pt"
        assert file_hash(path) == summary[tag + "_sha256"]
        p = torch.load(path, weights_only=True, map_location="cpu")
        assert p["val_rhos"] == summary["val_rhos"][:end]
        assert p["config"]["factual_layers"] == list(range(12, 19))
        assert sum(x.numel() for x in head(path).parameters()) == 1868289
    with tarfile.open(FULL / "trained.tar") as a:
        grouped = [json.loads(line) for line in a.extractfile("training/epochs.jsonl")]
        previous = json.load(a.extractfile("training/summary.json"))
    paths = [
        ROOT / "outputs/extrafull02/primary.pt",
        RUN / "probe_best.pt",
        ROOT / "checkpoints/probe_qwen.pt",
    ]
    hashes = {name: file_hash(path) for name, path in zip(NAMES, paths)}
    assert previous["best_sha256"] == hashes["grouped"]
    assert hashes["released"] == file_hash(ROOT / "outputs/extrafull02/released.pt")
    for path in paths:
        head(path)
    release = torch.load(paths[-1], map_location="cpu", weights_only=True)["val_rhos"]
    assert len(grouped) == 30 and len(release) == 25
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "epoch",
            "grouped_train",
            "grouped_val",
            "grouped_rho",
            "official_train",
            "official_val",
            "official_rho",
            "released_history_rho",
        ]
    )
    for i, g in enumerate(grouped):
        assert g["epoch"] == i + 1
        writer.writerow(
            [
                i + 1,
                g["train_loss"],
                g["validation_loss"],
                g["spearman"],
                *[summary[k][i] for k in fields],
                release[i] if i < len(release) else "",
            ]
        )
    save(OUT / "epochs.csv", buf.getvalue().encode())
    save(RUN / "checks.json", json.dumps(hashes, sort_keys=True).encode())
    save(
        OUT / "integrity.json",
        json.dumps(
            dict(
                history={k: v for k, v in history.items() if k != "LastRemoteHost"},
                hashes=hashes,
                archive=file_hash(archive),
                final=summary["final_sha256"],
                best_epoch=epoch,
                verified_log_epochs=len(rows),
            ),
            indent=2,
        ).encode(),
    )
    print("Verified", history, hashes, epoch, summary["best_val_rho"])
    return val, hashes, previous, summary


if __name__ == "__main__":
    audit()
