"""Execute exactly one offline stage inside a fresh HTCondor working directory."""

import argparse
from dataclasses import asdict
import json
import numpy as np
import os
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import time

import torch
import transformers
import scipy

from reimplementation.ablation import LayerSpan
from reimplementation.compact import (
    build_plan,
    digest,
    embedding_identity,
    file_hash,
    read_json,
    write_json,
    write_shard,
)
from reimplementation.diagnostics import approved_dataset, selected_diagnostics, validate_dataset
from reimplementation.generation import Decoder
from reimplementation.inference import load_model
from reimplementation.probe_dataset import load_questions
from reimplementation.train_probe import parse_args, train


def find_inputs(settings):
    """Resolve one extracted local HF directory and one Dolly export. Never use the Hub."""
    root = Path("inputs")
    model = root / settings["model_dir"]
    if settings["model_dir"] == "auto":
        choices = []
        for path in root.rglob("config.json"):
            if read_json(path).get("model_type") == "qwen2":
                choices.append(path.parent)
        if len(choices) != 1:
            raise ValueError("Set model_dir to one relative path from the input archive")
        model = choices[0]
    data = root / settings["dataset_file"]
    if settings["dataset_file"] == "auto":
        choices = []
        for path in root.rglob("*"):
            if "dolly" in path.name.lower() and path.suffix in (".json", ".jsonl"):
                choices.append(path)
        if len(choices) != 1:
            raise ValueError("Set dataset_file to the relative Dolly JSON or JSONL file")
        data = choices[0]
    for path in (model, data):
        path.resolve().relative_to(root.resolve())
    if not (model / "config.json").is_file() or not data.is_file():
        raise FileNotFoundError("Check model_dir and dataset_file against the tar listing")
    return model, data


def revision(model_dir):
    """Hash the exact local model, tokenizer and chat files, independent of scratch paths."""
    hashes = {}
    for path in sorted(model_dir.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(model_dir))] = file_hash(path)
    return digest(hashes)


def prepare(settings, model, questions, model_hash, data_hash):
    if Path("reuse.json").exists():
        table_hash = embedding_identity(model)
        previous = read_json("reuse.json")
        if settings.get("dual_cache") and previous["dataset_revision"] != data_hash:
            raise ValueError("Full training requires the original Dolly revision")
        if previous["model_revision"] != model_hash or previous["embedding_sha256"] != table_hash:
            raise ValueError("The requested shared table belongs to another revision")
    else:
        with Path("embeddings.bin").open("xb") as table:
            table_hash = embedding_identity(model, table)
    shape = model.get_input_embeddings().weight.shape
    if "model" in settings and model.config.hidden_size == 3584 and tuple(shape) != (152064, 3584):
        raise ValueError("Recompute storage estimates for a different embedding shape")
    plan = build_plan(settings, questions, model_hash, data_hash, table_hash, shape)
    # All collection jobs consume the exact same ordered selection.
    plan["sampled_questions"] = questions
    write_json("plan.json", plan)


def unpack_shards():
    # Only extract flat numeric arrays and their manifest into the expected subdirectory.
    for archive in sorted(Path(".").glob("shard-*.tar")):
        folder = Path(archive.stem)
        if folder.is_dir() and Path("resume.pt").is_file():
            # The same execution sandbox can survive a scheduler checkpoint.
            # approved_dataset verifies all extracted file hashes again.
            continue
        folder.mkdir()
        with tarfile.open(archive) as source:
            for member in source:
                if not member.isfile() or member.name not in (
                    "manifest.json",
                    "targets.bin",
                    "indices.bin",
                    "token_ids.bin",
                    "hidden.bin",
                ):
                    raise ValueError("Unexpected file inside a compact shard")
                with (folder / member.name).open("xb") as output:
                    shutil.copyfileobj(source.extractfile(member), output)


def train_cached(settings):
    report = read_json("validation.json")
    dataset = approved_dataset(".", report)
    args = parse_args(["--dataset-path", ".", "--checkpoint-dir", "training", "--device", "cpu"])
    for key in ("seed", "epochs", "batch_size", "lr", "val_ratio", "dropout", "delta", "beta"):
        setattr(args, key, settings[key])
    interval = settings.get("checkpoint_interval", 0)
    if interval and Path("resume.pt").exists():
        args.checkpoint_dir = tempfile.mkdtemp(prefix="resumed-", dir=".")
    folder = Path(args.checkpoint_dir)
    best = train(args, dataset=dataset, restart_file="resume.pt", checkpoint_interval=interval)
    if best is None:
        print("Saved resume.pt for HTCondor checkpoint transfer", flush=True)
        raise SystemExit(85)
    review = selected_diagnostics(dataset, folder / "best.pt", report)
    review["best_sha256"] = file_hash(folder / "best.pt")
    review["identity"] = dataset.identity
    review["best"] = best
    write_json(folder / "summary.json", review)
    print(json.dumps(review, allow_nan=False), flush=True)
    with tarfile.open("trained.tar", "w") as archive:
        archive.add(folder, arcname="training")


def generate(model, tokenizer, plan):
    with tarfile.open("trained.tar") as archive:
        member = archive.getmember("training/best.pt")
        with Path("best.pt").open("xb") as output:
            shutil.copyfileobj(archive.extractfile(member), output)
        summary = json.load(archive.extractfile("training/summary.json"))
    if file_hash("best.pt") != summary["best_sha256"]:
        raise ValueError("Best checkpoint identity mismatch")
    metadata = torch.load("best.pt", map_location="cpu", weights_only=True)
    if metadata["collection"]["plan_id"] != digest(plan):
        raise ValueError("Probe came from a different experiment")
    decoder = Decoder(model, tokenizer, "best.pt")
    settings = plan["settings"]
    results = []
    for method in ("greedy", "beam", "descape"):
        started = time.monotonic()
        response = decoder.generate(
            settings["prompt"], method, chat=True, max_length=settings["max_new_tokens"]
        )
        output = asdict(response)
        output["seconds"] = time.monotonic() - started
        results.append(output)
    write_json(
        "responses.json",
        {
            "plan": digest(plan),
            "prompt": settings["prompt"],
            "checkpoint": summary,
            "results": results,
        },
    )


def execute(stage, settings, index):
    if stage in ("validate", "train"):
        plan = read_json("plan.json")
        if plan["settings"] != settings:
            raise ValueError("Configuration changed since planning")
        unpack_shards()
        if stage == "validate":
            report = validate_dataset(".")
            write_json("validation.json", report)
        else:
            train_cached(settings)
        return

    model_dir, dataset_file = find_inputs(settings)
    model_hash = revision(model_dir)
    print("Local snapshot:", model_dir, "Dolly:", dataset_file, flush=True)
    data_hash = file_hash(dataset_file)
    if stage != "prepare":
        plan = read_json("plan.json")
        if plan["model_revision"] != model_hash or plan["dataset_revision"] != data_hash:
            raise ValueError("Model or dataset bytes differ from the plan")
        if plan["settings"] != settings:
            raise ValueError("Experiment settings differ from the plan")

    if stage == "prepare":
        questions = load_questions(dataset_file, settings["num_samples"], settings["seed"])
    elif stage == "collect":
        questions = plan["sampled_questions"]
    device = "cpu"
    if stage in ("collect", "generate"):
        if not torch.cuda.is_available():
            raise RuntimeError("This stage requires an allocated GPU")
        device = "cuda"
    model, tokenizer = load_model(str(model_dir), device=device, dtype=torch.float16)
    if model.config.hidden_size != 3584 or model.config.num_hidden_layers != 28:
        raise ValueError("Expected the configured Qwen2.5-7B-Instruct architecture")
    LayerSpan(*settings["span"]).indices(len(model.model.layers))
    if stage == "prepare":
        prepare(settings, model, questions, model_hash, data_hash)
    elif stage == "collect":
        name = f"shard-{index:04d}"
        write_shard(name, plan, index, model, tokenizer, questions)
        with tarfile.open("shard.tar", "w") as archive:
            for path in sorted(Path(name).iterdir()):
                archive.add(path, arcname=path.name)
    elif stage == "generate":
        if embedding_identity(model) != plan["embedding_sha256"]:
            raise ValueError("Generation model has different input embeddings")
        generate(model, tokenizer, plan)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "collect", "validate", "train", "generate"])
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    settings = read_json("experiment.json")
    settings["code_sha256"] = file_hash("code.tar")
    if settings["code_sha256"] != settings["expected_code"]:
        raise ValueError("Transferred code bundle does not match frozen experiment")
    settings["torch"] = str(torch.__version__)
    settings["optimizer"] = "AdamW"
    settings["clip_norm"] = 1.0
    settings["weight_decay"] = 0.01
    settings["transformers"] = transformers.__version__
    settings["scipy"] = scipy.__version__
    settings["python"] = platform.python_version()
    if settings["transformers"] != "5.20.2" or settings["scipy"] != "1.15.3":
        raise RuntimeError("Expected the pilot Transformers and SciPy versions")
    if torch.__version__.split("+")[0] != "2.11.0":
        raise RuntimeError("Check the PyTorch container version")
    torch.manual_seed(settings["seed"])
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    started = time.monotonic()
    before = shutil.disk_usage(".").free
    result = {
        "stage": args.stage,
        "index": args.index,
        "settings": settings,
        "gpu": None,
        "job": os.environ.get("JOB_ID"),
        "started_unix": time.time(),
    }
    if args.stage in ("collect", "generate"):
        result["gpu"] = torch.cuda.get_device_name()
        result["gpu_capability"] = list(torch.cuda.get_device_capability())
    try:
        execute(args.stage, settings, args.index)
        result["status"] = "complete"
    finally:
        result["seconds"] = time.monotonic() - started
        result["scratch_file_bytes"] = 0
        for entry in Path(".").rglob("*"):
            if not entry.is_symlink() and entry.is_file():
                result["scratch_file_bytes"] += entry.stat().st_size
        result["host"] = platform.node()
        result["numpy"] = np.__version__
        result["free_before_bytes"] = before
        result["free_after_bytes"] = shutil.disk_usage(".").free
        result["files_bytes"] = {}
        for path in Path(".").iterdir():
            if path.is_file():
                result["files_bytes"][path.name] = path.stat().st_size
        if result["gpu"]:
            result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        print(json.dumps(result), flush=True)
        write_json("timing.json", result)


if __name__ == "__main__":
    main()
