"""Read the downloaded loss01 bundle without extracting checkpoints or running training."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile

import torch
from reimplementation.probe import Probe
from task064.plan import CONDITIONS, check_replay, single

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_job(folder, name):
    log = folder / "logs" / name
    stdout = Path(str(log) + ".out").read_text()
    stderr = Path(str(log) + ".err").read_text()
    event = Path(str(log) + ".log").read_text()
    assert "Normal termination (return value 0)" in event
    for file in ("code.tar", "diagnostics.tar", "experiment.json"):
        assert file + ": OK" in stdout
    assert "No module named 'transformers'" in stderr and "spin 0.17 requires click" in stderr
    return [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]


def check_rows(rows, replay):
    assert [r["epoch"] for r in rows] == list(range(1, 31))
    for field in ("mean_max_share", "mean_effective_size"):
        assert math.isclose(rows[0][field], replay[field], rel_tol=1e-6)
    for r in rows:
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
        assert r["defined_steps"] == 938 and r["undefined_steps"] == 0
        assert r["risk_negatives"] == 8267
        assert r["risk_fpr"] == r["risk_false_positives"] / 8267
        assert 0 <= r["predicted_risk_count"] - r["risk_false_positives"] <= 1113
        assert math.isclose(r["bias"], r["prediction_mean"] - r["target_mean"], abs_tol=1e-12)
        assert abs(r["bias"]) <= r["mae"] + 1e-12
        assert 1 <= r["mean_effective_size"] <= 506.001
        assert 0 < r["mean_max_share"] <= r["largest_share"] <= 1
        assert max(abs(r["spearman"]), abs(r["within_step_spearman"])) <= 1


def read_arm(folder, name, manifest, replay, reference):
    path = single(folder, name + "-*.tar")
    with tarfile.open(path) as archive:

        def member(file):
            return archive.extractfile("training/" + file)

        summary = json.load(member("summary.json"))
        config = json.load(member("config.json"))
        assert config == summary["config"] == dict(manifest["controls"], **CONDITIONS[name])
        assert path.stem == name + "-" + summary["job"]
        for key in ("identity", "experiment_sha256", "runtime", "split_sha256"):
            assert summary[key] == replay[key]
        rows = [json.loads(line) for line in member("epochs.jsonl")]
        assert rows == summary["history"] == check_job(folder, path.stem)
        check_rows(rows, reference)
        best = max(rows, key=lambda row: row["spearman"])
        assert best == summary["best"]
        if name == "b2":
            for key, value in manifest["original_best"].items():
                assert best[key] == value
        hashes = {}
        collections = []
        for file, row in (("best.pt", best), ("last.pt", rows[-1])):
            blob = member(file).read()
            hashes[file] = hashlib.sha256(blob).hexdigest()
            ck = torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu")
            assert ck["config"] == config and ck["metrics"] == row
            assert ck["validation_groups"] == config["validation_groups"]
            assert ck["hidden_size"] == 3584 and ck["span"] == [12, 18]
            assert ck["collection"]["code_sha256"] == manifest["code_sha256"]
            collections.append(ck["collection"])
            head = Probe(3584)
            head.load_state_dict(ck["probe_state"], strict=True)
            for value in ck["probe_state"].values():
                assert value.dtype == torch.float32 and torch.isfinite(value).all()
        assert collections[0] == collections[1]
    return summary, hashes, collections[0]


def audit(folder):
    files = {str(p.relative_to(folder)): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    manifest = json.loads((folder / "experiment.json").read_text())
    assert manifest["conditions"] == CONDITIONS
    assert len(set(manifest["controls"]["validation_groups"])) == 20
    for name, value in manifest["hashes"].items():
        assert files[name] == value
    for file in ("cpu.sub", "run.sh"):
        assert files[file] == sha(ROOT / "task064" / file)
    with tarfile.open(folder / "diagnostics.tar") as archive:
        for item in archive:
            assert archive.extractfile(item).read() == (ROOT / item.name).read_bytes()
    for stage in ("replay", "train"):
        submit = (folder / (stage + ".sub")).read_text()
        for digest in (files["experiment.json"], files["diagnostics.tar"], manifest["code_sha256"]):
            assert digest in submit
        assert "request_gpus" not in submit and "descape_inputs.tar" not in submit
    replay = json.loads((folder / "replay.json").read_text())
    assert files["replay.json"] == files["replay-" + replay["job"] + ".json"]
    assert replay["experiment_sha256"] == files["experiment.json"]
    check_job(folder, "replay-" + replay["job"])
    check_replay(replay, manifest)
    with (folder / "comparison.csv").open() as stream:
        csv_rows = list(csv.DictReader(stream))
    assert len(csv_rows) == 15
    arms = {}
    hashes = {}
    common = None
    for name, ref in zip(CONDITIONS, replay["results"], strict=True):
        assert ref["batches"] == 80 and ref["last_batch"] == 32
        summary, hashes[name], collection = read_arm(folder, name, manifest, replay, ref)
        rows = summary["history"]
        pairing = [(r["order_sha256"], r["rng_sha256"]) for r in rows]
        current = (collection, summary["initial_sha256"], pairing)
        if common is not None:
            assert current == common
        common = current
        for label, row in (
            ("epoch 11", rows[10]),
            ("last", rows[-1]),
            ("selected", summary["best"]),
        ):
            expected = dict(row, **CONDITIONS[name], comparison=label)
            matches = [
                r for r in csv_rows if r["comparison"] == label and float(r["beta"]) == ref["beta"]
            ]
            assert len(matches) == 1
            for key, value in matches[0].items():
                assert str(expected[key]) == value, (name, label, key)
        arms[name] = summary
    assert len({r["target_mean"] for arm in arms.values() for r in arm["history"]}) == 1
    result = dict(
        input_sha256=files,
        checkpoint_sha256=hashes,
        initial_sha256=common[1],
        split_sha256=replay["split_sha256"],
        identity=manifest["identity"],
        epochs_verified=150,
        csv_rows_verified=15,
        checkpoints_verified=10,
        warning="All six job logs record the Transformers fallback and spin/click conflict.",
    )
    (OUT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return manifest, replay, arms


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    manifest, replay, arms = audit(parser.parse_args().folder)
    print("Verified replay, 150 logged epochs, 15 comparison rows and 10 checkpoints.")
    from .plots import render

    render(manifest, replay, arms, OUT)
