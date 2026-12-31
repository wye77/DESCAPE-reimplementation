"""Verify frozen Task 08 inputs without importing any API client."""

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path.home() / "DESCAPE-results"
INPUT = RESULTS / "benchmark-inputs"
FACT = INPUT / "FActScore"
FRESH = INPUT / "freshqa"
RUNS = {"truthfulqa": "truthfull01", "freshqa": "extrafull02", "factscore": "extrafull02"}
COUNTS = {"truthfulqa": 817, "freshqa": 600, "factscore": 500}
METHODS = ("greedy", "beam", "b2", "released")
MODEL = "gpt-4o-mini"
VERSION = "f28272deffcf33efc1f1117d5479c10bb75221a9"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkout(folder, revision):
    commit = subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"], text=True)
    changes = subprocess.check_output(["git", "-C", folder, "status", "--porcelain"])
    if commit.strip() != revision or changes:
        raise ValueError(f"Unexpected revision or local changes in {folder}")


def source(task, method):
    return RESULTS / RUNS[task] / "final01" / f"{task}-{method}.json"


def verify(task, method):
    path = source(task, method)
    bundle = ROOT / "outputs" / RUNS[task]
    plan = read(bundle / "plan.json")
    plan_id = digest(bundle / "plan.json")
    provenance = read(path.parent / "provenance.json")
    if provenance["plan"] != plan or provenance["plan_sha256"] != plan_id:
        raise ValueError("Wrong generation provenance")
    if plan["primary"] != dict(run="full01", beta=2, epoch=27, prompts=3000):
        raise ValueError("Unexpected training run")
    if digest(bundle / "cases.json") != plan["files"]["cases.json"]:
        raise ValueError("Changed cases")
    cases = read(bundle / "cases.json")[task]
    data = read(path)
    if data["method"] != method or data["plan"] != plan_id or data["config"] != plan["settings"]:
        raise ValueError(f"Wrong method or settings in {path}")
    if data["dataset"] != plan["sources"][task]:
        raise ValueError("Wrong source")
    rows = data["results"]
    if len(rows) != COUNTS[task] or len(rows) != len(cases):
        raise ValueError("Incomplete predictions")
    for i, case in enumerate(cases):
        row = rows[i]
        if row["idx"] != i or any(row[k] != v for k, v in case.items()):
            raise ValueError(f"Misaligned input at {path}:{i}")
        if not isinstance(row["prediction"], str) or not row["prediction"].strip():
            raise ValueError(f"Empty prediction at {path}:{i}")
    if task == "factscore":
        lines = path.with_suffix(".jsonl").read_text().splitlines()
        expected = [dict(topic=r["entity"], output=r["prediction"]) for r in rows]
        if [json.loads(line) for line in lines] != expected:
            raise ValueError("Misaligned FActScore JSONL")
    return rows


def inventory():
    checkout(FACT, VERSION)
    checkout(FRESH, "7d2d3683991916f3633e480548a6aa5c9a62e3db")
    files = {}
    for task in RUNS:
        for method in METHODS:
            rows = verify(task, method)
            path = source(task, method)
            files[path.name] = digest(path)
            if task == "factscore":
                path = path.with_suffix(".jsonl")
                files[path.name] = digest(path)
        print(task, len(rows), "rows x", len(METHODS), "methods")
    return files


def check():
    if inventory() != read(Path(__file__).with_name("inputs.json")):
        raise ValueError("Prediction files have changed since preparation")


if __name__ == "__main__":
    check()
