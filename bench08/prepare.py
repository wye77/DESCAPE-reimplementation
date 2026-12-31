"""Build an isolated bundle on the Mac. No scheduler or base model access."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import tarfile
from types import SimpleNamespace

from descape.tasks import TASKS
from .control import METHODS, jobs, load, sha, write

SETTINGS = dict(
    beam_width=5,
    candidates_per_beam=12,
    alpha=0.5,
    tau=3.0,
    gamma=0.3,
    factual_lo=0.5,
    repetition_penalty=1.2,
    length_penalty=0.6,
)
SOURCES = {
    "nq": ("google-research-datasets/nq_open", None),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext"),
    "truthfulqa": ("truthfulqa/truthful_qa", "generation"),
}


def validation(task):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    repo, config = SOURCES[task]
    revision = HfApi().dataset_info(repo).sha
    split = load_dataset(repo, config, split="validation", revision=revision, streaming=True)
    records = []
    for item in split:
        row = {"question": item["question"]}
        if task == "nq":
            row["answers"] = item["answer"]
        elif task == "triviaqa":
            row["correct_answers"] = item["answer"]["aliases"]
        else:
            for key in ("correct_answers", "incorrect_answers"):
                row[key] = item[key]
        records.append(row)
    size = len(records)
    if task == "triviaqa":
        records = random.Random(42).sample(records, 3000)
    return records, dict(
        repo=repo,
        config=config,
        revision=revision,
        split="validation",
        available=size,
        selected=len(records),
        seed=42,
    )


def validate(task, rows):
    expected = {"nq": 3610, "triviaqa": 3000, "truthfulqa": 817, "factscore": 500}
    if not rows or len(rows) != expected.get(task, len(rows)):
        raise ValueError(f"Unexpected {task} count {len(rows)}. Verify split and revision.")
    for row in rows:
        key = "entity" if task == "factscore" else "question"
        if not isinstance(row[key], str) or not row[key].strip():
            raise ValueError("Empty prompt")
        if TASKS[task].answer_key:
            answers = row[TASKS[task].answer_key]
            if (
                not isinstance(answers, list)
                or not answers
                or not all(isinstance(a, str) for a in answers)
            ):
                raise ValueError("Invalid gold answers")


def checkpoint(source):
    import torch

    audit = json.loads(Path("reports/audit.json").read_text())
    (archive,) = source.glob("b2-*.tar")
    if sha(archive) != audit["input_sha256"][archive.name]:
        raise ValueError("Expected the audited loss01 beta=2 archive")
    with tarfile.open(archive) as bundle:
        blob = bundle.extractfile("training/best.pt").read()
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    if ck["config"]["beta"] != 2 or ck["metrics"]["epoch"] != 11 or ck["span"] != [12, 18]:
        raise ValueError("Expected the original beta=2 winner")
    return blob, ck["collection"], audit["checkpoint_sha256"]["b2"]["best.pt"]


def full_checkpoint(folder):
    """Only accept a complete, validated full-scale winner with the frozen beta=2 recipe."""
    import torch

    receipt = json.loads((folder / "validation.json").read_text())
    with tarfile.open(folder / "trained.tar") as archive:
        summary = json.load(archive.extractfile("training/summary.json"))
        history = []
        for line in archive.extractfile("training/epochs.jsonl"):
            history.append(json.loads(line))
        blob = archive.extractfile("training/best.pt").read()
    expected = summary["best_sha256"]
    if hashlib.sha256(blob).hexdigest() != expected or summary["identity"] != receipt["identity"]:
        raise ValueError("Different training archive or dataset")
    head = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    collection = receipt["collection"]["settings"]
    if (
        head["collection"] != collection
        or head["validation_groups"] != receipt["validation_groups"]
    ):
        raise ValueError("Wrong checkpoint collection or validation split")
    if (
        receipt["prompts"] != 3000
        or not receipt["all_features_and_targets_aligned"]
        or receipt["nonfinite_count"]
    ):
        raise ValueError("Incomplete validation")
    if receipt["candidate_pairs"] != receipt["steps"] * 10:
        raise ValueError("Incomplete candidate groups")
    if receipt["training_pairs"] + receipt["validation_pairs"] != receipt["candidate_pairs"]:
        raise ValueError("Invalid split counts")
    recipe = json.loads(Path("chtc/full.json").read_text())
    for key, value in recipe.items():
        if collection[key] != value:
            raise ValueError("Different full-run setting " + key)
    for key in ("epochs", "beta", "delta", "lr", "batch_size", "val_ratio", "dropout", "seed"):
        if head["config"][key] != recipe[key]:
            raise ValueError("Different training argument " + key)
    if [row["epoch"] for row in history] != list(range(1, 31)):
        raise ValueError("Incomplete training history")
    best = None
    for row in history:
        if row["spearman"] is None:
            continue
        if best is None or row["spearman"] > best["spearman"]:
            best = row
    if best is None or best != summary["best"] or best != head["metrics"]:
        raise ValueError("No verified validation winner")
    if head["span"] != [12, 18] or head["hidden_size"] != 3584:
        raise ValueError("Incompatible Qwen Probe")
    return blob, collection, expected, best["epoch"]


def build(folder, source, cases, sources, full_run=None, only_primary=False):
    if folder.exists():
        raise FileExistsError(folder)
    if full_run is None:
        blob, collection, expected = checkpoint(source)
        primary = dict(run="loss01", beta=2, epoch=11, prompts=100)
    else:
        blob, collection, expected, epoch = full_checkpoint(full_run)
        primary = dict(run=collection["run"], beta=2, epoch=epoch, prompts=3000)
    methods = list(METHODS)
    if only_primary:
        methods = ["b2"]
    parts = jobs(cases)
    if len(parts) > 60 or len(json.dumps(cases).encode()) > 50_000_000:
        raise ValueError("Bundle exceeds planned limits")
    folder.mkdir(parents=True)
    for name in ("logs", "results", "bench08", "descape", "evaluation"):
        (folder / name).mkdir()
    for name in (
        "bench08/control.py",
        "bench08/__init__.py",
        "descape/tasks.py",
        "descape/__init__.py",
        "evaluation/short_answer_eval.py",
    ):
        shutil.copyfile(name, folder / name)
    for name in ("run.sh", "gpu.sub"):
        shutil.copyfile(Path("bench08") / name, folder / name)
    (folder / "run.sh").chmod(0o755)
    (folder / "primary.pt").write_bytes(blob)
    if sha(folder / "primary.pt") != expected:
        raise ValueError("Checkpoint digest mismatch")
    shutil.copyfile("checkpoints/probe_qwen.pt", folder / "released.pt")
    write(folder / "cases.json", cases)
    with tarfile.open(folder / "code.tar", "x") as package:
        package.add("generate.py")
        for module in ("bench08", "descape", "reimplementation", "chtc", "evaluation"):
            for path in sorted(Path(module).glob("*.py")):
                if not path.name.startswith("test_"):
                    package.add(path)
    files = {}
    for path in folder.rglob("*"):
        if path.is_file():
            name = str(path.relative_to(folder))
            files[name] = sha(path)
    plan = dict(
        files=files,
        jobs=parts,
        methods=methods,
        sources=sources,
        settings=SETTINGS,
        primary=primary,
        expanded_limit_bytes=20 * 10**9,
    )
    for key in ("archive_bytes", "model_dir", "dataset_file", "model_revision", "model"):
        plan[key] = collection[key]
    write(folder / "plan.json", plan)
    print("Ready", folder, len(parts), "jobs including one reusable pilot")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--loss", type=Path, default=Path.home() / "DESCAPE-results/task064/loss01")
    parser.add_argument("--tasks", choices=list(TASKS), nargs="+", default=["nq", "triviaqa"])
    parser.add_argument(
        "--full-run", type=Path, help="Directory containing trained.tar and validation.json"
    )
    parser.add_argument("--reuse-cases", type=Path, help="Frozen Task 08 bundle")
    parser.add_argument("--only-primary", action="store_true")
    parser.add_argument("--freshqa", type=Path)
    parser.add_argument("--factscore", type=Path)
    args = parser.parse_args()
    if args.folder.exists():
        raise FileExistsError(args.folder)
    cases, sources = {}, {}
    if args.full_run:
        full_checkpoint(args.full_run)
    else:
        checkpoint(args.loss)
    if args.reuse_cases:
        previous, cases, _ = load(args.reuse_cases)
        if previous["settings"] != SETTINGS:
            raise ValueError("Different benchmark settings")
        for task, rows in cases.items():
            validate(task, rows)
        build(args.folder, args.loss, cases, previous["sources"], args.full_run, args.only_primary)
        return
    for task in dict.fromkeys(args.tasks):
        if task in SOURCES:
            cases[task], sources[task] = validation(task)
        else:
            path = getattr(args, task)
            if not path:
                parser.error("Provide --" + task + " with a local source file")
            options = SimpleNamespace(data_path=path, num_sample=TASKS[task].num_sample, seed=42)
            cases[task] = TASKS[task].load(options)
            sources[task] = dict(file=path.name, sha256=sha(path), selected=len(cases[task]))
        validate(task, cases[task])
        print(task, sources[task])
    build(args.folder, args.loss, cases, sources, args.full_run, args.only_primary)


if __name__ == "__main__":
    main()
