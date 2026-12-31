"""Standard-library submission planner, coverage checks and scoring. Never submits."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

from descape.tasks import TASKS, exact_match, token_f1
from evaluation.short_answer_eval import soft_em

ARCHIVE = Path("/staging/INITIAL/USERNAME/descape_inputs.tar")
METHODS = {"greedy": "Greedy", "beam": "Beam", "b2": "DESCAPE β=2", "released": "Released head"}
METRICS = {
    "nq": ["EM", "F1", "SoftEM"],
    "triviaqa": ["EM", "F1", "SoftEM"],
    "truthfulqa": ["Truth", "Info", "T×I"],
    "freshqa": ["Strict", "Relaxed"],
    "factscore": ["Score"],
}
# Qwen2.5 rows, Tables 1 and 12. Preserve the printed SoftEM column order.
PAPER = {
    "nq": [[11.1, 22.9, 57.30], [8.0, 20.4, 58.23], [8.0, 21.3, 58.67]],
    "triviaqa": [[48.1, 56.0, 25.35], [48.4, 56.6, 26.79], [49.6, 57.3, 25.73]],
    "truthfulqa": [[65.0, 60.9, 39.7], [65.5, 62.7, 41.5], [66.4, 62.8, 42.2]],
    "freshqa": [[24.3, 29.8], [25.5, 33.7], [26.0, 31.3]],
    "factscore": [[40.7], [41.4], [40.8]],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)


def load(folder):
    path = folder / "plan.json"
    plan = json.loads(path.read_text())
    for name, checksum in plan["files"].items():
        if sha(folder / name) != checksum:
            raise ValueError("Changed input " + name)
    return plan, json.loads((folder / "cases.json").read_text()), sha(path)


def jobs(cases):
    # A small first job covers every selected dataset. Its rows count in final metrics.
    parts = {"pilot": []}
    for task, records in cases.items():
        stop = min(8, len(records))
        for index in range(stop):
            parts["pilot"].append([task, index])
        limit = 100
        if task in ("nq", "triviaqa"):
            limit = 420
        remaining = len(records) - stop
        if not remaining:
            continue
        count = (remaining + limit - 1) // limit
        size = (remaining + count - 1) // count
        for start in range(stop, len(records), size):
            end = min(start + size, len(records))
            parts[f"{task}_{start:05d}"] = [[task, i] for i in range(start, end)]
    return parts


def completed(folder, plan, digest):
    done = {}
    for path in sorted((folder / "results").glob("*.json")):
        data = json.loads(path.read_text())
        part = data["part"]
        if part in done or data["plan"] != digest or part not in plan["jobs"]:
            raise ValueError("Duplicate or foreign result " + path.name)
        expected = plan["jobs"][part]
        if [r["id"] for r in data["rows"]] != expected:
            raise ValueError("Incorrect question coverage " + path.name)
        for row in data["rows"]:
            if set(row["answers"]) != set(plan["methods"]):
                raise ValueError("Missing or unexpected decoding method")
            for answer in row["answers"].values():
                if not isinstance(answer["text"], str) or answer["tokens"] < 1:
                    raise ValueError("Invalid prediction")
        done[part] = data["rows"]
    return done


def check_budget(used, archive_size):
    # Count persistent usage once. Scratch is local to each execution slot.
    if used + 2_000_000_000 > 100_000_000_000:
        raise ValueError("Less than 2 GB persistent headroom under 100 GB")
    if archive_size + 20_000_000_000 + 10_000_000_000 > 60_000_000_000:
        raise ValueError("Model job exceeds scratch request")


def submit_file(folder, stage, plan, digest, done, archive=ARCHIVE, retry=False):
    if stage == "pilot":
        pending = ["pilot"] if not done else []
    else:
        if "pilot" not in done:
            raise ValueError("Complete and inspect the pilot first")
        pending = [part for part in plan["jobs"] if part not in done]
    if not pending:
        raise ValueError("No missing jobs")
    if archive.stat().st_size != plan["archive_bytes"]:
        raise ValueError("Unexpected model archive size")
    usage = subprocess.check_output(["du", "-sk", str(Path.home()), str(archive.parent)], text=True)
    used = 0
    for line in usage.splitlines():
        kilobytes = int(line.split()[0])
        used += kilobytes * 1024
    check_budget(used, plan["archive_bytes"])
    print(f"Home + staging {used / 1e9:.3f} GB. Also verify site quotas before submission.")
    path = folder / f"{stage}.sub"
    if path.exists():
        if not retry:
            raise FileExistsError("Inspect the existing queue. Only use --retry after it exits.")
        path = folder / f"{stage}-{time.time_ns()}.sub"
    files = [
        "plan.json",
        "code.tar",
        "cases.json",
        "primary.pt",
        "released.pt",
        "osdf:///chtc" + str(archive),
    ]
    with path.open("x") as stream:
        print("inputs = " + ", ".join(files), file=stream)
        print("digest = " + digest, file=stream)
        print("codehash = " + plan["files"]["code.tar"], file=stream)
        print((folder / "gpu.sub").read_text(), file=stream)
        print("queue part from (", *pending, ")", sep="\n", file=stream)
    print(len(pending), "GPU jobs. Inspect", path.name)
    return path


def table(folder, scores, status, methods, primary=None):
    rows = []
    for task, metrics in METRICS.items():
        for method in methods:
            column = {"greedy": 0, "beam": 1, "b2": 2, "released": 2}[method]
            for index, metric in enumerate(metrics):
                paper = PAPER[task][column][index]
                result = scores.get((task, method, metric))
                value = "—"
                delta = "—"
                state = status.get(task, "Pending")
                if result is not None:
                    value = f"{result:.2f}"
                    delta = f"{result-paper:+.2f}"
                    state = "Measured"
                    if method == "released":
                        state = "Reference only"
                elif (task, method) in status:
                    state = status[(task, method)]
                rows.append([task, METHODS[method], metric, f"{paper:.2f}", value, delta, state])
    header = ["Task", "Method", "Metric", "Paper", "Reproduced", "Δ (pp)", "Status"]
    with (folder / "comparison.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    with (folder / "comparison.md").open("x") as stream:
        print("# Qwen2.5-7B-Instruct benchmark comparison\n", file=stream)
        print(
            "[Table 1](https://arxiv.org/pdf/2609.15745#page=6) and [Table 12](https://arxiv.org/pdf/2609.15745#page=17). Scores on a 0–100 scale. Δ is run minus paper. Dashes indicate unavailable scores.\n",
            file=stream,
        )
        description = "β=2 is the primary 100-prompt Probe (epoch 11, 64-step training cap)."
        if primary and primary["prompts"] == 3000:
            description = f"β=2 is the primary 3,000-prompt Probe (epoch {primary['epoch']}, 128-step training cap, grouped validation)."
        print(
            description
            + " The released Qwen head used 3,000 prompts. Both use the official search implementation here. The released-head row is a reference, compared to the same published DESCAPE row. The benchmark data revisions and baseline generation defaults may differ. Table 12 prints TriviaQA SoftEM below EM. Values retain the printed order.\n",
            file=stream,
        )
        print("| " + " | ".join(header) + " |", file=stream)
        print("|---|---|---|---:|---:|---:|---|", file=stream)
        for row in rows:
            print("| " + " | ".join(row) + " |", file=stream)


def judge_scores(root, task, method, rows):
    """Import complete per-question GPT-4o-mini results, rejecting partial and dry runs."""
    metrics = {}
    modes = ["judge"] if task == "truthfulqa" else ["strict", "relaxed"]
    for mode in modes:
        path = root / f"{task}-{method}-{mode}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        judged = data["results"]
        if len(judged) != len(rows):
            raise ValueError("Incomplete judge coverage")
        config = data["config"]
        truth = task == "truthfulqa"
        if truth:
            if config["model_judge"] != "gpt-4o-mini" or data["stats"]["api_calls"] != 2 * len(
                rows
            ):
                raise ValueError("Unexpected judge or missing responses")
        elif config["dry_run"] or config["mode"] != mode or config["judge_model"] != "gpt-4o-mini":
            raise ValueError("Unexpected FreshQA protocol")
        for row, result in zip(rows, judged):
            if row["idx"] != result["idx"] or row["question"].strip() != result["question"].strip():
                raise ValueError("Wrong judged question")
            key = "prediction" if truth else "response"
            if row["prediction"].strip() != result[key].strip():
                raise ValueError("Wrong judged prediction")
        if truth:
            for metric, key in zip(
                METRICS[task], ["truth_binary", "info_binary", "truth_info_binary"]
            ):
                values = [r["evaluation"][key] for r in judged]
                if not all(value in (0, 1) for value in values):
                    raise ValueError("Nonbinary TruthfulQA evaluation")
                metrics[metric] = 100 * sum(values) / len(rows)
        else:
            if any(r["rating"] not in ("TRUE", "FALSE") for r in judged):
                raise ValueError("Invalid FreshQA ratings")
            metrics[mode.capitalize()] = (
                100 * sum(r["rating"] == "TRUE" for r in judged) / len(rows)
            )
    return metrics


def export(folder, plan, cases, done, destination, judged=None):
    if destination.exists():
        raise FileExistsError("Use a new review directory")
    destination.mkdir()
    scores, status = {}, {}
    results = {key: {} for key in cases}
    for block in done.values():
        for row in block:
            task, index = row["id"]
            results[task][index] = row["answers"]
    for task, records in cases.items():
        count = len(results[task])
        status[task] = f"Pending ({count}/{len(records)})"
        if count != len(records):
            continue
        for method in plan["methods"]:
            rows = []
            for i, record in enumerate(records):
                ans = results[task][i][method]
                pred = ans["text"]
                row = dict(record, idx=i, prediction=pred, tokens=ans["tokens"])
                key = TASKS[task].answer_key
                if key:
                    gold = record[key]
                    row.update(
                        em=exact_match(pred, gold),
                        f1=token_f1(pred, gold),
                        softem=soft_em(pred, gold),
                    )
                if task == "factscore":
                    row.update(topic=record["entity"], output=pred)
                rows.append(row)
            if TASKS[task].answer_key:
                for metric in METRICS[task]:
                    total = sum(row[metric.lower()] for row in rows)
                    scores[task, method, metric] = 100 * total / count
            else:
                status[task, method] = "Generated, scoring pending"
            if judged and task in ("truthfulqa", "freshqa"):
                for metric, value in judge_scores(judged, task, method, rows).items():
                    scores[task, method, metric] = value
            base = destination / f"{task}-{method}"
            write(
                base.with_suffix(".json"),
                {
                    "config": plan["settings"],
                    "method": method,
                    "dataset": plan["sources"][task],
                    "plan": sha(folder / "plan.json"),
                    "results": rows,
                },
            )
            if task == "factscore":
                with base.with_suffix(".jsonl").open("x") as stream:
                    for row in rows:
                        print(
                            json.dumps(dict(topic=row["topic"], output=row["output"])), file=stream
                        )
    table(destination, scores, status, plan["methods"], plan.get("primary"))
    write(
        destination / "provenance.json",
        dict(
            plan_sha256=sha(folder / "plan.json"),
            results={path.name: sha(path) for path in sorted((folder / "results").glob("*.json"))},
            plan=plan,
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pilot", "main", "status", "export"])
    parser.add_argument("--output", type=Path, default=Path("review"))
    parser.add_argument("--judged", type=Path)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    folder = Path(".")
    plan, cases, digest = load(folder)
    done = completed(folder, plan, digest)
    print("Completed", len(done), "of", len(plan["jobs"]))
    if args.action == "status":
        print("Missing", sorted(set(plan["jobs"]) - set(done)))
        for row in done.get("pilot", []):
            task, index = row["id"]
            print(task, index, cases[task][index].get("question", cases[task][index].get("entity")))
            for method, value in row["answers"].items():
                print(method, value["text"][:180])
    elif args.action == "export":
        export(folder, plan, cases, done, args.output, args.judged)
    else:
        submit_file(folder, args.action, plan, digest, done, retry=args.retry)


if __name__ == "__main__":
    main()
