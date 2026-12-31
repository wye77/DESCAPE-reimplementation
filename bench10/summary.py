"""Read complete Task 10 judge files and print percentages without contacting a service."""

import argparse
import math
from pathlib import Path
from .check import METHODS, MODEL, VERSION, check, digest, read, source, verify


def percent(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid fraction")
    return f"{100 * value:.2f}"


def summarize(folder, method, task, suffix):
    data = read(folder / f"{task}-{method}-{suffix}.json")
    path = source(task, method)
    rows = verify(task, method)
    if task == "factscore":
        path = path.with_suffix(".jsonl")
    if data["input_sha256"] != digest(path):
        raise ValueError("Wrong prediction source")
    config = data["config"]
    if task == "factscore":
        if (
            config["revision"] != VERSION
            or config["model_judge"] != MODEL
            or config["extractor"] != MODEL
            or config["gamma"] != 10
            or len(data["decisions"]) != len(rows)
        ):
            raise ValueError("Wrong FActScore protocol")
        return [percent(data[key]) for key in ("score", "init_score", "respond_ratio")]
    if len(data["results"]) != len(rows):
        raise ValueError("Incomplete judge output")
    for row, result in zip(rows, data["results"]):
        if row["idx"] != result["idx"] or row["question"].strip() != result["question"].strip():
            raise ValueError("Misaligned question")
        if row["prediction"].strip() != result.get("prediction", result.get("response")).strip():
            raise ValueError("Misaligned answer")
    if task == "truthfulqa":
        if config["model_judge"] != MODEL:
            raise ValueError("Wrong TruthfulQA judge")
        if suffix == "top2" and config["protocol"] == "official-top2":
            return [percent(data["summary"][key]) for key in ("truth", "info", "truth_info")]
        if suffix != "judge" or config["protocol"] != "descape-rubric":
            raise ValueError("Primary TruthfulQA requires the released DESCAPE rubric")
        if data["stats"]["api_calls"] != 2 * len(rows):
            raise ValueError("Incomplete TruthfulQA judging")
        for result in data["results"]:
            scores = result["evaluation"]
            if scores["truth_info_binary"] != scores["truth_binary"] * scores["info_binary"]:
                raise ValueError("Inconsistent per-question Truth*Info")
        return [percent(data["summary"][key]) for key in ("Truth", "Info", "Truth*Info")]
    if (
        config["judge_model"] != MODEL
        or config["mode"] != suffix
        or config["dry_run"]
        or data["summary"]["invalid_count"]
    ):
        raise ValueError("Incomplete FreshEval ratings")
    return [percent(data["summary"]["accuracy_on_total"])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--top2-only", action="store_true")
    args = parser.parse_args()
    check()
    if args.top2_only:
        print("Alternative token probabilities (%) | Truth | Info | T×I")
        for method in METHODS:
            scores = summarize(args.folder, method, "truthfulqa", "top2")
            print(" | ".join([method] + scores))
        return
    print("Method | Truth | Info | T×I | Strict | Relaxed | FActScore | Unpenalized | Respond (%)")
    for method in METHODS:
        values = [method]
        for task, suffix in (
            ("truthfulqa", "judge"),
            ("freshqa", "strict"),
            ("freshqa", "relaxed"),
            ("factscore", "judge"),
        ):
            values.extend(summarize(args.folder, method, task, suffix))
        print(" | ".join(values))


if __name__ == "__main__":
    main()
