"""Task 09. Plan manual submissions and score complete, paired results offline."""

import argparse
import csv
import json
import math
from pathlib import Path
import random

from bench08.control import completed, load, sha, submit_file, write
from descape.tasks import TASKS, exact_match, token_f1
from evaluation.short_answer_eval import soft_em

TASK_NAMES = ("nq", "triviaqa")
HEADS = ("b2", "released")
CONDITIONS = {
    "baseline": {"alpha": 0.0, "gamma": 0.0},
    "penalty": {"alpha": 0.5, "gamma": 0.0},
    "bonus": {"alpha": 0.0, "gamma": 0.3},
    "full": {"alpha": 0.5, "gamma": 0.3},
}


def methods(include_full=True):
    result = []
    for condition in CONDITIONS:
        if condition == "full" and not include_full:
            continue
        for head in HEADS:
            result.append(head + "_" + condition)
    return result


def sample(cases):
    selected = {}
    for task in TASK_NAMES:
        records = cases[task]
        indices = random.Random(42).sample(range(len(records)), 100)
        selected[task] = []
        for index in indices:
            row = records[index].copy()
            row["source_index"] = index
            selected[task].append(row)
    return selected


def partition():
    # Every shard contains both tasks, with pilot rows retained in the final score.
    jobs = {}
    for start in (0, 4, 28, 52, 76):
        if start == 0:
            part, stop = "pilot", 4
        else:
            part, stop = f"part{start:02d}", start + 24
        jobs[part] = []
        for index in range(start, stop):
            for task in TASK_NAMES:
                jobs[part].append([task, index])
    return jobs


def validate_answer(answer, task, timed=True):
    count = answer["tokens"]
    if (
        not isinstance(answer["text"], str)
        or type(count) != int
        or not 1 <= count <= TASKS[task].max_length
    ):
        raise ValueError("Invalid prediction or generated length")
    if timed:
        seconds = answer.get("seconds")
        if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Missing or invalid latency")


def summarize(task, cases, answers, method, source):
    if len(cases) != 100 or len(answers) != 100:
        raise ValueError("Need exactly 100 predictions per row")
    head, condition = method.split("_")
    weights = CONDITIONS[condition]
    details = []
    for index, record in enumerate(cases):
        answer = answers[index]
        validate_answer(answer, task, source != "Task 08 export")
        gold = record[TASKS[task].answer_key]
        text = answer["text"]
        details.append(
            dict(
                task=task,
                probe=head,
                condition=condition,
                index=index,
                source_index=record["source_index"],
                prediction=text,
                tokens=answer["tokens"],
                seconds=answer.get("seconds"),
                em=exact_match(text, gold),
                f1=token_f1(text, gold),
                softem=soft_em(text, gold),
            )
        )
    tokens = sum(row["tokens"] for row in details)
    summary = dict(task=task, probe=head, condition=condition, **weights, n=100)
    for metric in ("em", "f1", "softem"):
        summary[metric] = 100 * sum(row[metric] for row in details) / len(details)
    summary.update(
        ms_per_answer=None,
        ms_per_token=None,
        total_tokens=tokens,
        mean_tokens=tokens / len(details),
        source=source,
    )
    if source != "Task 08 export":
        total_ms = 1000 * sum(row["seconds"] for row in details)
        summary["ms_per_answer"] = total_ms / len(details)
        summary["ms_per_token"] = total_ms / tokens
    return summary, details


def report(destination, cases, answers, sources, provenance, preview=False):
    summaries = []
    predictions = []
    for task in TASK_NAMES:
        for method in methods():
            if preview and not method.endswith("_full"):
                continue
            summary, details = summarize(
                task, cases[task], answers[task][method], method, sources[method]
            )
            summaries.append(summary)
            predictions.extend(details)
    destination.mkdir()
    with (destination / "metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (destination / "metrics.md").open("x") as f:
        print("# Task 09 · Qwen2.5-7B-Instruct\n", file=f)
        print(
            "100 paired questions per task, seed 42. b2 is the 3,000-prompt β=2 Probe. Accuracy metrics are percentages.\n",
            file=f,
        )
        if preview:
            print(
                "Partial results from verified Task 08 exports. Latency and the three ablated conditions are pending.\n",
                file=f,
            )
        print(
            "| Task | Probe | Condition | α | γ | EM | F1 | SoftEM | ms/answer | ms/token | Tokens | Tokens/answer | Source |",
            file=f,
        )
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|", file=f)
        for row in summaries:
            values = []
            for key, value in row.items():
                if key == "n":
                    continue
                if value is None:
                    value = "—"
                elif isinstance(value, float):
                    value = f"{value:.2f}"
                values.append(str(value))
            print("| " + " | ".join(values) + " |", file=f)
    write(destination / "predictions.json", predictions)
    write(destination / "provenance.json", provenance)


def export(folder, plan, cases, digest, done, destination):
    if set(done) != set(plan["jobs"]):
        raise ValueError("Wait for the pilot and every main shard")
    combined = {task: [None] * 100 for task in TASK_NAMES}
    for rows in done.values():
        for row in rows:
            task, index = row["id"]
            if combined[task][index] is not None:
                raise ValueError("Duplicate sample")
            combined[task][index] = row["answers"]
    sources = {}
    answers = {}
    for task in TASK_NAMES:
        answers[task] = {}
        for method in plan["methods"]:
            answers[task][method] = [row[method] for row in combined[task]]
            sources[method] = "Task 09"
    if plan["reuse"]:
        old = json.loads((folder / "reuse.json").read_text())
        for task in TASK_NAMES:
            for head in HEADS:
                method = head + "_full"
                answers[task][method] = old[task][method]
                sources[method] = "Task 08 raw"
    # Both coefficients vanish in the baseline, so neither Probe should affect rank.
    disagreements = {}
    for task in TASK_NAMES:
        disagreements[task] = []
        for index, row in enumerate(combined[task]):
            first = row["b2_baseline"]
            second = row["released_baseline"]
            if first["text"] != second["text"] or first["tokens"] != second["tokens"]:
                disagreements[task].append(cases[task][index]["source_index"])
        if disagreements[task]:
            print("Warning: baseline disagreement at", task, disagreements[task])
    files = {}
    for path in sorted((folder / "results").glob("*.json")):
        data = json.loads(path.read_text())
        files[path.name] = dict(sha256=sha(path), gpu=data["gpu"], job=data["job"])
    provenance = dict(
        plan=plan, plan_sha256=digest, files=files, baseline_disagreements=disagreements
    )
    report(destination, cases, answers, sources, provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "main", "status", "export"])
    parser.add_argument("--output", type=Path, default=Path("final01"))
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    folder = Path(".")
    plan, cases, digest = load(folder)
    if (
        plan["conditions"] != CONDITIONS
        or plan["jobs"] != partition()
        or plan["methods"] != methods(not plan["reuse"])
    ):
        raise ValueError("Unexpected ablation design")
    done = completed(folder, plan, digest)
    for rows in done.values():
        for row in rows:
            for answer in row["answers"].values():
                validate_answer(answer, row["id"][0])
    print("Completed", len(done), "of", len(plan["jobs"]), "jobs")
    if args.stage == "status":
        print("Missing", sorted(set(plan["jobs"]) - set(done)))
        for row in done.get("pilot", []):
            task, index = row["id"]
            print(task, cases[task][index]["question"])
            for method, answer in row["answers"].items():
                print(method, answer["tokens"], answer["seconds"], answer["text"][:120])
    elif args.stage == "export":
        export(folder, plan, cases, digest, done, args.output)
    else:
        submit_file(folder, args.stage, plan, digest, done, retry=args.retry)


if __name__ == "__main__":
    main()
