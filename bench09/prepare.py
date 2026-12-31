"""Freeze paired cases from Task 08 without network access or model loading."""

import argparse
import json
from pathlib import Path
import shutil
import tarfile

from bench08.control import completed, load, sha, write
from bench08.prepare import SETTINGS, full_checkpoint, validate
from .control import (
    CONDITIONS,
    HEADS,
    TASK_NAMES,
    methods,
    partition,
    report,
    sample,
    validate_answer,
)


def verify_bundle(folder, training):
    plan, cases, digest = load(folder)
    if plan["settings"] != SETTINGS or plan["model"] != "Qwen/Qwen2.5-7B-Instruct":
        raise ValueError("Expected original Qwen decoding settings")
    blob, collection, expected, epoch = full_checkpoint(training)
    if sha(folder / "primary.pt") != expected or sha(folder / "released.pt") != sha(
        Path("checkpoints/probe_qwen.pt")
    ):
        raise ValueError("Mismatched Probe identity")
    if collection["model_revision"] != plan["model_revision"] or plan["primary"] != dict(
        run=collection["run"], beta=2, epoch=epoch, prompts=3000
    ):
        raise ValueError("Mismatched model or training run")
    if not set(HEADS).issubset(plan["methods"]):
        raise ValueError("Missing Task 08 head")
    with tarfile.open(folder / "code.tar") as archive:
        for name in (
            "bench08/worker.py",
            "generate.py",
            "descape/tasks.py",
            "descape/decoder.py",
            "reimplementation/generation.py",
            "reimplementation/probe.py",
            "evaluation/short_answer_eval.py",
        ):
            if archive.extractfile(name).read() != Path(name).read_bytes():
                raise ValueError("Changed decoding or evaluation code " + name)
    for task in TASK_NAMES:
        validate(task, cases[task])
    return plan, cases, digest


def verify_exports(folder, plan, cases, digest, selected):
    provenance = json.loads((folder / "provenance.json").read_text())
    if provenance["plan"] != plan or provenance["plan_sha256"] != digest:
        raise ValueError("Different Task 08 provenance")
    answers = {}
    files = {}
    for task in TASK_NAMES:
        answers[task] = {}
        for head in HEADS:
            path = folder / f"{task}-{head}.json"
            data = json.loads(path.read_text())
            if (
                data["method"] != head
                or data["plan"] != digest
                or data["config"] != plan["settings"]
            ):
                raise ValueError("Changed method or decoding configuration")
            rows = data["results"]
            if data["dataset"] != plan["sources"][task] or len(rows) != len(cases[task]):
                raise ValueError("Wrong dataset revision or size")
            for index, record in enumerate(cases[task]):
                if rows[index]["idx"] != index:
                    raise ValueError("Wrong index")
                for key, value in record.items():
                    if rows[index][key] != value:
                        raise ValueError("Question or gold mismatch")
            aligned = []
            for item in selected[task]:
                row = rows[item["source_index"]]
                aligned.append(dict(text=row["prediction"], tokens=row["tokens"]))
            answers[task][head + "_full"] = aligned
            files[path.name] = sha(path)
    return answers, files, provenance["results"]


def verified_times(raw, hashes, plan, digest, selected, answers):
    # Require the original files including latency, never infer it from token counts.
    files = {p.name: sha(p) for p in raw.glob("*.json")}
    if files != hashes:
        raise ValueError("Raw Task 08 shard hashes differ from provenance")
    blocks = completed(raw.parent, plan, digest)
    if raw.name != "results" or set(blocks) != set(plan["jobs"]):
        raise ValueError("Expected the complete Task 08 results/ directory")
    lookup = {}
    for rows in blocks.values():
        for row in rows:
            lookup[tuple(row["id"])] = row["answers"]
    for task in TASK_NAMES:
        for index, case in enumerate(selected[task]):
            original = lookup[task, case["source_index"]]
            for head in HEADS:
                answer = original[head]
                validate_answer(answer, task)
                saved = answers[task][head + "_full"][index]
                if answer["text"] != saved["text"] or answer["tokens"] != saved["tokens"]:
                    raise ValueError("Raw answer differs from export")
                saved["seconds"] = answer["seconds"]


def build(folder, source, plan, cases, metadata, previous=None):
    folder.mkdir(parents=True)
    for subdir in ("logs", "results", "bench09", "bench08", "descape", "evaluation"):
        (folder / subdir).mkdir()
    for file in ("primary.pt", "released.pt", "gpu.sub", "code.tar"):
        shutil.copyfile(source / file, folder / file)
    for file in (
        "bench08/control.py",
        "bench08/__init__.py",
        "descape/tasks.py",
        "descape/__init__.py",
        "evaluation/short_answer_eval.py",
        "bench09/__init__.py",
        "bench09/control.py",
    ):
        shutil.copyfile(file, folder / file)
    wrapper = (source / "run.sh").read_text()
    if wrapper.count("-m bench08.worker") != 1:
        raise ValueError("Unexpected Task 08 entry point")
    (folder / "run.sh").write_text(wrapper.replace("-m bench08.worker", "-m bench09.worker"))
    (folder / "run.sh").chmod(0o755)
    with tarfile.open(folder / "code.tar", "a") as package:
        for name in ("__init__.py", "control.py", "worker.py"):
            package.add(Path("bench09") / name)
    write(folder / "cases.json", cases)
    if previous is not None:
        write(folder / "reuse.json", previous)
    files = {}
    for path in folder.rglob("*"):
        if path.is_file():
            files[str(path.relative_to(folder))] = sha(path)
    run = dict(plan)
    run.update(
        files=files,
        jobs=partition(),
        methods=methods(previous is None),
        seed=42,
        conditions=CONDITIONS,
        reuse=previous is not None,
        origin=metadata,
    )
    write(folder / "plan.json", run)
    print("Prepared", folder, "with", len(run["methods"]) * 200, "new generations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--source", type=Path, default=Path("outputs/qwenfull01"))
    results = Path.home() / "DESCAPE-results"
    parser.add_argument("--exports", type=Path, default=results / "qwenfull01/final01")
    parser.add_argument("--training", type=Path, default=results / "full01")
    parser.add_argument(
        "--raw", type=Path, help="Verified original results/ directory for timing reuse"
    )
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    plan, cases, digest = verify_bundle(args.source, args.training)
    selected = sample(cases)
    answers, files, hashes = verify_exports(args.exports, plan, cases, digest, selected)
    indices = {}
    for task in TASK_NAMES:
        indices[task] = [case["source_index"] for case in selected[task]]
    metadata = dict(
        task08_plan=digest,
        export_hashes=files,
        source_indices=indices,
        primary=plan["primary"],
        settings=plan["settings"],
        seed=42,
    )
    if args.preview:
        sources = {"b2_full": "Task 08 export", "released_full": "Task 08 export"}
        report(args.preview, selected, answers, sources, metadata, preview=True)
    previous = None
    if args.raw:
        verified_times(args.raw, hashes, plan, digest, selected, answers)
        metadata["raw_sha256"] = hashes
        previous = answers
    build(args.destination, args.source, plan, selected, metadata, previous)


if __name__ == "__main__":
    main()
