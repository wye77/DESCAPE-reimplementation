#!/usr/bin/env python3
"""Standard-library AP helper. Write submit descriptions only, never submit them."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import time

from .storage import estimate


def checked_name(value):
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,49}", value):
        raise ValueError("Use a short alphanumeric run ID with optional - or _")
    return value


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialize(folder, profile, reviewed, staging, expanded_gb, reuse=None, source_folder=None):
    """Freeze the experiment, scripts and independent Python code in a new run."""
    previous = None
    if expanded_gb < 1:
        raise ValueError("Provide a positive unpacked archive bound")
    if profile == "full":
        if not reviewed:
            raise ValueError("Require --reviewed RUN after human review of the 100-prompt results")
        previous = folder.parent / checked_name(reviewed)
        if source_folder is not None:
            previous = Path(source_folder)
            if previous.name != reviewed:
                raise ValueError("Incorrect reviewed run folder")
        if read(previous / "experiment.json")["num_samples"] != 100:
            raise ValueError("Expected the intermediate run ID")
        for name in ("trained.tar", "validation.json", "responses.json", "plan.json"):
            if not (previous / name).is_file():
                raise ValueError("Finish and review the intermediate run first")

    if reuse:
        if profile == "full":
            raise ValueError("The full profile already uses the reviewed run's table")
        previous = folder.parent / checked_name(reuse)
        if not (previous / "plan.json").is_file():
            raise ValueError("Finish preparation of the shared table first")

    archive = staging / "descape_inputs.tar"
    settings = read(Path("chtc") / (profile + ".json"))
    settings["profile"] = profile
    settings["run"] = folder.name
    settings["archive_bytes"] = archive.stat().st_size
    settings["expanded_limit_bytes"] = expanded_gb * 10**9
    budget = estimate(settings, settings["archive_bytes"], settings["expanded_limit_bytes"])
    print(json.dumps(budget, indent=2))
    if budget["staging_bytes"] >= 80 * 10**9 or budget["home_per_run_bytes"] >= 40 * 10**9:
        raise ValueError("Run exceeds the planning budget")
    for stage, count in budget["scratch_bytes"].items():
        if count > 60 * 10**9 or stage in ("validate", "train") and count > 28 * 10**9:
            raise ValueError("Raise the disk request or reduce the configured limits")

    folder.mkdir(parents=True, exist_ok=False)
    (folder / "logs").mkdir()
    with tarfile.open(folder / "code.tar", "x") as package:
        for module in ("chtc", "reimplementation"):
            for path in sorted(Path(module).glob("*.py")):
                if not path.name.startswith("test_"):
                    package.add(path)
    shutil.copy2("chtc/run.sh", folder / "run.sh")
    (folder / "run.sh").chmod(0o755)
    for template in Path("chtc").glob("*.sub"):
        shutil.copy2(template, folder / template.name)
    table = staging / f"descape062-{folder.name}.bin"
    if previous is not None:
        shutil.copyfile(previous / "plan.json", folder / "reuse.json")
        table = staging / (previous / "table.ref").read_text().strip()
        if not table.is_file():
            raise ValueError("The shared table from the intermediate run is missing")
    elif table.exists():
        raise FileExistsError("Choose a new run ID. This staging table already exists")
    (folder / "table.ref").write_text(table.name + "\n")
    settings["wrapper_sha256"] = sha256(folder / "run.sh")
    settings["expected_code"] = sha256(folder / "code.tar")
    settings["table_name"] = table.name
    (folder / "experiment.json").write_text(json.dumps(settings, indent=2))
    (folder / "estimate.json").write_text(json.dumps(budget, indent=2))


def render(folder, stage, staging, only=None):
    """Produce a new submit file after checking prerequisites and previous outputs."""
    config = read(folder / "experiment.json")
    if (
        sha256(folder / "code.tar") != config["expected_code"]
        or sha256(folder / "run.sh") != config["wrapper_sha256"]
    ):
        raise ValueError("The frozen code or executable changed")
    if (folder / "table.ref").read_text().strip() != config["table_name"]:
        raise ValueError("Unexpected embedding table name")
    table = staging / config["table_name"]
    remote = "osdf:///chtc" + str(staging)
    inputs = []
    outputs = []
    remaps = []
    indices = [0]
    if stage == "prepare" and (folder / "plan.json").exists():
        raise FileExistsError("This run already has a plan")
    if stage in ("prepare", "collect", "generate"):
        archive = staging / "descape_inputs.tar"
        if archive.stat().st_size != config["archive_bytes"]:
            raise ValueError("Archive size changed")
        inputs.append(remote + "/" + archive.name)
    if stage != "prepare":
        plan = read(folder / "plan.json")
        if len(plan["prompts"]) != config["num_samples"]:
            raise ValueError("Plan sample count is inconsistent")
        for key, value in config.items():
            if plan["settings"][key] != value:
                raise ValueError("Configuration differs from the completed plan")
        inputs.append("plan.json")
        width = plan["settings"]["shard_size"]
        count = (len(plan["prompts"]) + width - 1) // width
        if not table.is_file():
            raise FileNotFoundError(table)
    if stage == "prepare":
        outputs.append("plan.json")
        if (folder / "reuse.json").exists():
            inputs.append("reuse.json")
        else:
            if table.exists():
                raise FileExistsError("Refusing to overwrite a published table")
            outputs.append("embeddings.bin")
            remaps.append("embeddings.bin=" + remote + "/" + table.name)
    elif stage == "collect":
        indices = []
        for index in range(count):
            if only is not None and index != only:
                continue
            if not (folder / f"shard-{index:04d}.tar").exists():
                indices.append(index)
        if not indices:
            raise ValueError("No missing shards in this selection")
        outputs.append("shard.tar")
        remaps.append("shard.tar=shard-$(padded).tar")
    elif stage in ("validate", "train"):
        inputs.extend(["table.ref", remote + "/" + table.name])
        for index in range(count):
            inputs.append(f"shard-{index:04d}.tar")
        if stage == "validate":
            outputs.append("validation.json")
        else:
            inputs.append("validation.json")
            outputs.append("trained.tar")
    elif stage == "generate":
        inputs.append("trained.tar")
        outputs.append("responses.json")
    else:
        raise ValueError("Unknown stage")

    for name in inputs:
        if not name.startswith("osdf:") and not (folder / name).is_file():
            raise FileNotFoundError(folder / name)
    for name in outputs:
        if (folder / name).exists():
            raise FileExistsError(f"Refusing to overwrite {folder / name}")

    remaps.insert(0, "timing.json=$(stage)-$(idx)-$(Cluster).json")
    resources = (folder / (stage + ".sub")).read_text()
    if stage == "train" and config.get("checkpoint_interval"):
        resources += "\ncheckpoint_exit_code = 85\ntransfer_checkpoint_files = resume.pt\n"
    lines = [
        resources,
        "inputs = " + ", ".join(inputs),
        "outputs = " + ", ".join(outputs),
        "remaps = " + ";".join(remaps),
        (folder / "common.sub").read_text(),
        "queue idx,padded from (",
    ]
    for index in indices:
        lines.append(f"{index} {index:04d}")
    lines.append(")")
    path = folder / f"{stage}-{time.time_ns()}.sub"
    with path.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument(
        "stage", choices=["init", "prepare", "collect", "validate", "train", "generate"]
    )
    parser.add_argument("--profile", choices=["intermediate", "full"], default="intermediate")
    parser.add_argument("--reviewed", help="Completed 100-prompt run ID, after manual review only")
    parser.add_argument("--reuse", help="Reuse a prepared table from an earlier compatible run")
    parser.add_argument("--only", type=int, help="Collect one missing zero-based shard")
    parser.add_argument("--expanded-gb", type=int, default=20)
    args = parser.parse_args()
    staging = Path("/staging/INITIAL/USERNAME")
    folder = Path("chtc/runs") / checked_name(args.run)
    if args.stage == "init":
        initialize(folder, args.profile, args.reviewed, staging, args.expanded_gb, args.reuse)
        return
    path = render(folder, args.stage, staging, args.only)
    print(f"(cd {folder} && condor_submit {path.name})")


if __name__ == "__main__":
    main()
