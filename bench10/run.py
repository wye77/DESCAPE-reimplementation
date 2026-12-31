"""Explicit opt-in only. No generation, model training or automatic downloads."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from .check import FRESH, METHODS, MODEL, VERSION, check, digest, read, source, verify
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
    parser.add_argument("--paid", action="store_true")
    parser.add_argument("--extractor", choices=[MODEL])
    args = parser.parse_args()
    os.umask(0o077)
    check()
    if args.stage == "check":
        return
    if args.stage == "resources":
        with tempfile.TemporaryDirectory() as folder:
            _, _, device = facts.prepare(verify("factscore", "greedy"), folder)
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
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / (name + ".json")
    if target.exists():
        raise FileExistsError(target)
    work = args.output / (name + ".work")
    work.mkdir()
    if args.stage != "truthfulqa":
        from openai import OpenAI

        client = OpenAI()
    if args.stage == "truthfulqa":
        result = released_truthfulqa(path, work, len(rows))
    elif args.stage == "truthfulqa-top2":
        with (work / "partial.jsonl").open("x") as log:
            result = token_truthfulqa(client, rows, log)
    elif task == "freshqa":
        result = fresh(client, rows, suffix)
        if result["summary"]["invalid_count"]:
            (work / "invalid.json").write_text(json.dumps(result))
            raise ValueError("Invalid FreshEval ratings. Inspect the work directory.")
    else:
        path = path.with_suffix(".jsonl")
        scorer, lm, device = facts.prepare(rows, work)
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
    result["input_sha256"] = digest(path)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    with target.open("x") as stream:
        stream.write(payload)
    print(target)


if __name__ == "__main__":
    main()
