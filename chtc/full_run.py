"""Access-point planner for the full run. Standard library only, no submissions."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tarfile

from .plan import checked_name, initialize, read, render
from .storage import estimate

MID01 = Path("/home/USERNAME/DESCAPE_task05/task062_run01/chtc/runs/mid01")
STAGING = Path("/staging/INITIAL/USERNAME")
LIMIT = 100_000_000_000


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inspect_shards(folder, plan):
    """Read small tar manifests in place. Full tensor validation runs on a worker."""
    expected_plan = digest(plan)
    size = plan["settings"]["shard_size"]
    count = math.ceil(len(plan["prompts"]) / size)
    shards = {}
    for path in sorted(folder.glob("shard-*.tar")):
        index = int(path.stem.split("-")[1])
        if path.name != f"shard-{index:04d}.tar" or not 0 <= index < count:
            raise ValueError("Unexpected archive " + path.name)
        with tarfile.open(path) as archive:
            info = json.load(archive.extractfile("manifest.json"))
        if info["index"] != index or info["plan"] != expected_plan:
            raise ValueError("Foreign archive " + path.name)
        first = index * size
        expected = plan["prompts"][first : first + size]
        if len(info["prompts"]) != len(expected):
            raise ValueError("Incomplete shard " + path.name)
        for item, original in zip(info["prompts"], expected):
            if item["id"] != original["id"] or item["group"] != original["group"]:
                raise ValueError("Changed prompt order")
        shards[index] = dict(steps=info["steps"], bytes=path.stat().st_size)
    return shards


def timing(folder, shards, total_shards):
    seconds = []
    for index in shards:
        for path in sorted(folder.glob(f"collect-{index}-*.json"), reverse=True):
            job = read(path)
            if job.get("status") == "complete":
                seconds.append(job["seconds"])
                break
    if not seconds:
        return {}
    average = statistics.mean(seconds)
    return dict(
        measured_jobs=len(seconds),
        mean_worker_seconds=average,
        remaining_gpu_hours=(total_shards - len(shards)) * average / 3600,
    )


def project(source, settings):
    plan = read(source / "plan.json")
    report = read(source / "validation.json")
    previous = inspect_shards(source, plan)
    steps = sum(s["steps"] for s in previous.values())
    size = sum(s["bytes"] for s in previous.values())
    if len(previous) != 4 or report["prompts"] != 100 or steps != 4986 or report["steps"] != steps:
        raise ValueError("Expected all four original mid01 shards and the 4,986-step receipt")
    if report["collection"]["settings"]["plan_id"] != digest(plan):
        raise ValueError("Different source receipt")
    expected = estimate(settings)
    average = steps / report["prompts"]
    measured_projection = math.ceil(size * settings["num_samples"] / report["prompts"])
    worst_projection = math.ceil(size * expected["max_steps"] / steps)
    return dict(
        mid01_archive_bytes=size,
        mid01_steps=steps,
        mid01_mean_steps=average,
        mid01_timing=timing(source, previous, 4),
        same_length_archive_bytes=measured_projection,
        cap_archive_bytes=worst_projection,
        reserve_bytes=max(worst_projection, expected["shard_payload_bytes"]) + 2_000_000_000,
    )


def check_space(staging, reserve):
    result = subprocess.check_output(["du", "-sk", str(Path.home()), str(staging)], text=True)
    used = 0
    for line in result.splitlines():
        used += int(line.split()[0]) * 1024
    if used + reserve >= LIMIT:
        raise ValueError(f"Allocation guard: {used} bytes used plus {reserve} bytes reserved")
    return dict(used_bytes=used, upper_bound_bytes=used + reserve, limit_bytes=LIMIT)


def verify_training_input(folder, plan, shards):
    report = read(folder / "validation.json")
    if report["collection"]["settings"]["plan_id"] != digest(plan):
        raise ValueError("Different validation plan")
    if not report["all_features_and_targets_aligned"] or report["nonfinite_count"]:
        raise ValueError("Invalid cache")
    steps = sum(item["steps"] for item in shards.values())
    pairs = steps * plan["settings"]["top_k"]
    if report["prompts"] != 3000 or report["steps"] != steps or report["candidate_pairs"] != pairs:
        raise ValueError("Incomplete dataset")
    if report["training_pairs"] + report["validation_pairs"] != pairs:
        raise ValueError("Incomplete split")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument(
        "stage", choices=["init", "prepare", "pilot", "collect", "status", "validate", "train"]
    )
    parser.add_argument("--source", type=Path, default=MID01)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    folder = Path("chtc/runs") / checked_name(args.run)
    stage = args.stage
    if stage == "init":
        settings = read(Path("chtc/full.json"))
        budget = project(args.source, settings)
        budget.update(check_space(STAGING, budget["reserve_bytes"]))
        initialize(folder, "full", "mid01", STAGING, 20, source_folder=args.source)
        with (folder / "projection.json").open("x") as stream:
            json.dump(budget, stream, indent=2)
        print(json.dumps(budget, indent=2))
        return

    settings = read(folder / "experiment.json")
    if settings["profile"] != "full" or settings["beta"] != 2 or settings["num_samples"] != 3000:
        raise ValueError("Expected a full beta=2 run")
    reserve = read(folder / "projection.json")["reserve_bytes"]
    only = None
    if stage != "prepare":
        plan = read(folder / "plan.json")
        shards = inspect_shards(folder, plan)
        count = math.ceil(settings["num_samples"] / settings["shard_size"])
        collected = sum(item["bytes"] for item in shards.values())
        reserve = max(2_000_000_000, reserve - collected)
        if stage == "status":
            missing = []
            for index in range(count):
                if index not in shards:
                    missing.append(index)
            print("Completed", len(shards), "of", count, "archives,", collected, "bytes")
            print("Missing", missing)
            print("Collection timing", timing(folder, shards, count))
            if (folder / "validation.json").exists():
                verify_training_input(folder, plan, shards)
                print("Validation receipt matches collection")
            return
        if stage in ("validate", "train") and len(shards) != count:
            raise ValueError("Wait for all collection jobs")
        if stage == "train":
            verify_training_input(folder, plan, shards)
        if stage == "pilot":
            only = 0
        if stage == "collect" and 0 not in shards:
            raise ValueError("Inspect completed shard zero first")

    check_space(STAGING, reserve)
    # One named description per stage. Retries get fresh file names.
    destination = folder / (stage + "-ready.sub")
    if destination.exists() and not args.retry:
        raise FileExistsError("Check the previous queue before requesting --retry")
    if stage == "pilot":
        stage = "collect"
    path = render(folder, stage, STAGING, only)
    if not args.retry:
        with destination.open("x") as stream:
            stream.write(path.read_text())
        path = destination
    print(f"(cd {folder} && condor_submit {path.name})")


if __name__ == "__main__":
    main()
