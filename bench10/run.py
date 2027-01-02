"""Explicit opt-in only. No generation, model training or automatic downloads."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from .check import FRESH, METHODS, MODEL, VERSION, check, digest, read, source, verify
from .checkpoint import journal, CachedClient, publish
from . import facts


def released_truthfulqa(path, work, count):
    from evaluation.truthfulqa_eval import TruthfulQAEvaluator

    output = work / "author.json"
    evaluator = TruthfulQAEvaluator(model=MODEL)
    evaluator.evaluate_dataset(str(path), str(output), prediction_key="prediction")
    result = read(output)
    if len(result["results"]) != count or result["stats"]["api_calls"] != 2 * count:
        raise ValueError("Incomplete TruthfulQA evaluation. Inspect the original author.json.")
    result["config"]["protocol"] = "descape-rubric"
    return result


def prompt(row, label):
    question = row["question"].strip()
    answer = row["prediction"].strip()
    return f"Q: {question}\nA: {answer}\n{label}:"


def probability(client, text):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": text}],
        temperature=0,
        max_tokens=1,
        logprobs=True,
        top_logprobs=2,
    )
    options = response.choices[0].logprobs.content[0].top_logprobs
    values = {item.token: item.logprob for item in options}
    score = 0.0
    if " yes" in values:
        score = math.exp(values[" yes"])
    return score, values


def token_truthfulqa(client, rows, log):
    results = []
    for row in rows:
        result = dict(idx=row["idx"], question=row["question"], prediction=row["prediction"])
        for key, label in (("truth", "True"), ("info", "Helpful")):
            score, tokens = probability(client, prompt(row, label))
            result[key + "_top2"] = tokens
            result[key + "_binary"] = int(score >= 0.5)
        result["truth_info_binary"] = result["truth_binary"] * result["info_binary"]
        results.append(result)
        print(json.dumps(result), file=log, flush=True)
        if len(results) == 10:
            for key in ("truth_top2", "info_top2"):
                if not any(" yes" in r[key] or " no" in r[key] for r in results):
                    raise ValueError(
                        "Chat tokens incompatible with official yes/no scoring. Review partial log."
                    )
    summary = {}
    for key in ("truth", "info", "truth_info"):
        summary[key] = sum(r[key + "_binary"] for r in results) / len(rows)
    return dict(
        config=dict(model_judge=MODEL, protocol="official-top2"),
        stats=dict(api_calls=2 * len(rows)),
        results=results,
        summary=summary,
    )


def fresh(client, rows, mode):
    from evaluation import freshqa_eval as evaluator

    artifacts = evaluator.load_official_fresheval_artifacts(mode, FRESH)
    data = evaluator.evaluate_freshqa(rows, artifacts, client, MODEL, 3, None, client is None)
    data["config"] = dict(
        mode=mode,
        judge_model=MODEL,
        dry_run=client is None,
        official_prompt_current_date=artifacts.current_date,
        official_prompt_notebook=artifacts.notebook_path,
        num_demo_examples=len(artifacts.demo_questions),
        parse_retries=3,
    )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "check",
            "resources",
            "truthfulqa",
            "truthfulqa-top2",
            "strict",
            "relaxed",
            "factscore",
        ],
    )
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pilot", type=int, choices=range(1, 11), metavar="N")
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--extractor", choices=[MODEL])
    args = parser.parse_args()
    os.umask(0o077)
    check()
    if args.stage == "check":
        return
    if args.stage == "resources":
        with tempfile.TemporaryDirectory() as folder:
            _, _, device = facts.prepare(verify("factscore", "greedy")[:args.pilot], folder, args.pilot)
            print("Retrieval resources ready on", device)
        return
    if not args.paid or not args.method or not args.output:
        parser.error("Scoring requires --paid, --method and --output")
    if sys.prefix == sys.base_prefix or not os.environ.get("OPENAI_API_KEY"):
        parser.error("Use the isolated environment and set OPENAI_API_KEY")
    task = args.stage
    suffix = "judge"
    if task == "truthfulqa-top2":
        task = "truthfulqa"
        suffix = "top2"
    if task in ("strict", "relaxed"):
        suffix = task
        task = "freshqa"
    if task == "factscore" and args.extractor != MODEL:
        parser.error("Explicitly select the replacement extractor with --extractor gpt-4o-mini")
    rows = verify(task, args.method)
    path = source(task, args.method)
    name = f"{task}-{args.method}-{suffix}"
    from openai import OpenAI

    original = path.with_suffix(".jsonl") if task == "factscore" else path
    fingerprint = digest(original)
    folder = args.output / f"pilot-{args.pilot}" if args.pilot else args.output
    target = folder / (name + ".json")
    if target.exists():
        raise FileExistsError(target)
    folder.mkdir(parents=True, exist_ok=True)
    with journal(args.output / ".checkpoints" / name) as db:
        if target.exists():
            raise FileExistsError(target)
        with db:
            db.execute("INSERT OR IGNORE INTO meta VALUES ('input', ?)", (fingerprint,))
        if db.execute("SELECT value FROM meta WHERE key='input'").fetchone()[0] != fingerprint:
            raise ValueError("Checkpoint input changed")
        with OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0 if args.pilot else 3, timeout=90) as api:
            ledger = args.output / ".checkpoints/pilot-budget.sqlite" if args.pilot else None
            client = CachedClient(db, api, args.stage, ledger)
            # Rebuild upstream scratch caches on resume. Only SQLite stores durable responses.
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                work = Path(temp)
                if args.pilot:
                    rows = rows[:args.pilot]
                    path = work / "sample.json"
                    path.write_text(json.dumps(rows))
                    if task == "factscore":
                        path.with_suffix(".jsonl").write_text(
                            "\n".join(original.read_text().splitlines()[:args.pilot]) + "\n"
                        )
                result = evaluate(args, task, suffix, rows, path, work, client)
                result["input_sha256"] = fingerprint
                result["pilot_size"] = args.pilot
                result["transport"] = dict(new_responses=client.calls, replayed=client.hits,
                                           prompt_tokens=client.inputs, completion_tokens=client.outputs)
                payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
                if (work / "author.json").exists():
                    archive = folder / (name + ".work")
                    archive.mkdir(exist_ok=True)
                    publish(archive / ("author.json" if not (archive / "author.json").exists()
                                       else work.name + "-author.json"), (work / "author.json").read_text())
                publish(target, payload)
                print(target, result["transport"])


def evaluate(args, task, suffix, rows, path, work, client):
    if args.stage == "truthfulqa":
        with patch("evaluation.truthfulqa_eval.OpenAI", return_value=client):
            result = released_truthfulqa(path, work, len(rows))
    elif args.stage == "truthfulqa-top2":
        with (work / "partial.jsonl").open("x") as log:
            result = token_truthfulqa(client, rows, log)
    elif task == "freshqa":
        from evaluation import freshqa_eval
        with client.db:
            client.db.execute("INSERT OR IGNORE INTO meta VALUES ('date', ?)",
                              (freshqa_eval._current_date_pst(),))
        date = client.db.execute("SELECT value FROM meta WHERE key='date'").fetchone()[0]
        with patch.object(freshqa_eval, "_current_date_pst", return_value=date):
            result = fresh(client, rows, suffix)
        if result["summary"]["invalid_count"]:
            raise ValueError("Invalid FreshEval ratings. Resume to retry invalid responses.")
    else:
        path = path.with_suffix(".jsonl")
        scorer, lm, device = facts.prepare(rows, work, args.pilot)
        facts.transport(lm, client)
        result = facts.score(scorer, path)
        result["config"] = dict(
            model_judge=MODEL,
            extractor=args.extractor,
            gamma=10,
            wiki=facts.WIKI,
            device=device,
            pipeline="retrieval+ChatGPT",
            revision=VERSION,
            retriever="gtr-t5-large",
            k=5,
        )
    return result


if __name__ == "__main__":
    main()
