"""Lossless Task 06.2 cache: a frozen table, a global plan and independent shards."""

from bisect import bisect_right
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.utils.data import Dataset

from .ablation import LayerSpan
from .cached_collection import collect_cached_prompt
from .probe_dataset import collect_prompt, format_prompt, map_array, source_groups


def digest(value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(8 * 1024 * 1024)
            if not chunk:
                break
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def embedding_identity(model, destination=None):
    """Hash the actual post-load input embeddings in Task 03 float32, in bounded chunks."""
    weights = model.get_input_embeddings().weight.detach()
    checksum = hashlib.sha256()
    for start in range(0, len(weights), 2048):
        chunk = weights[start : start + 2048].float().cpu().contiguous()
        if not torch.isfinite(chunk).all():
            raise ValueError("Nonfinite input embedding")
        data = chunk.numpy().tobytes()
        checksum.update(data)
        if destination is not None:
            destination.write(data)
    return checksum.hexdigest()


def build_plan(settings, questions, model_revision, dataset_revision, table_hash, shape):
    """Plan once, before distributing any work. IDs are global sample positions."""
    if settings["num_samples"] < 1 or len(questions) != settings["num_samples"]:
        raise ValueError("Insufficient eligible prompts for the requested sample count")
    if not 1 <= settings["min_steps"] <= settings["max_steps"]:
        raise ValueError("Invalid generation limits")
    if not 1 <= settings["top_k"] <= shape[0] or settings["shard_size"] < 1:
        raise ValueError("Invalid K or shard size")
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Invalid input embedding dimensions")
    groups = source_groups(questions)
    if len(set(groups)) < 2:
        raise ValueError("Need independent prompt groups")
    prompts = []
    for index, question in enumerate(questions):
        prompts.append({"id": index, "group": groups[index], "question_hash": digest(question)})
    return {
        "format": "descape-compact-v1",
        "byte_order": sys.byteorder,
        "model_revision": model_revision,
        "dataset_revision": dataset_revision,
        "embedding_sha256": table_hash,
        "embedding_shape": list(shape),
        "settings": settings,
        "prompts": prompts,
    }


def shard_count(plan):
    size = plan["settings"]["shard_size"]
    return (len(plan["prompts"]) + size - 1) // size


def shard_prompts(plan, index):
    if not 0 <= index < shard_count(plan):
        raise ValueError("Unknown shard number")
    size = plan["settings"]["shard_size"]
    return plan["prompts"][index * size : (index + 1) * size]


def file_layout(step_count, width, k):
    # One row per decoding step. Candidate rank is the column within the step.
    return {
        "hidden.bin": (step_count, width, torch.float32),
        "token_ids.bin": (step_count, k, torch.int64),
        "targets.bin": (step_count, k, torch.float32),
        "indices.bin": (step_count, 3, torch.int64),
    }


def alignment_hash(features, ids, labels):
    """Fingerprint the original ordered [steps*K,2D] input and aligned IDs/labels."""
    checksum = hashlib.sha256()
    for tensor in (features, ids, labels):
        data = tensor.contiguous().numpy()
        checksum.update(memoryview(data).cast("B"))
    return checksum.hexdigest()


def write_shard(folder, plan, index, model, tokenizer, questions):
    """Stream one prompt at a time. Publish the manifest after all arrays close."""
    settings = plan["settings"]
    expected = shard_prompts(plan, index)
    collect = collect_prompt
    if settings.get("dual_cache"):
        collect = collect_cached_prompt
    if model.config.hidden_size != plan["embedding_shape"][1]:
        raise ValueError("Model width and plan differ")
    if list(model.get_input_embeddings().weight.shape) != plan["embedding_shape"]:
        raise ValueError("Input table dimensions differ from plan")
    if model.training or embedding_identity(model) != plan["embedding_sha256"]:
        raise ValueError("Expected the planned embedding weights and evaluation mode")
    if str(model.get_input_embeddings().weight.dtype) != settings["dtype"]:
        raise ValueError("Model dtype does not match the collection configuration")
    span = LayerSpan(*settings["span"])
    span.indices(len(model.model.layers))
    width = model.config.hidden_size
    k = settings["top_k"]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    records = []
    total_steps = 0
    layout = file_layout(0, width, k)
    with ExitStack() as cleanup:
        files = {}
        for name in layout:
            files[name] = cleanup.enter_context((folder / name).open("wb"))
        for item in expected:
            question = questions[item["id"]]
            if digest(question) != item["question_hash"]:
                raise ValueError("Sample order differs from the global plan")
            prompt = format_prompt(tokenizer, *question)
            features, ids, labels = collect(model, tokenizer, prompt, span, settings)
            steps = len(labels) // k
            if not 1 <= steps <= settings["max_steps"] or len(labels) != steps * k:
                raise ValueError("Incomplete candidate group")
            # Task 04 already casts h and e to float32, including for float16 LMs.
            grouped = features.view(steps, k, 2 * width)
            hidden = grouped[:, 0, :width].contiguous()  # [S,D]
            shared_hidden = hidden.unsqueeze(1).expand(-1, k, -1)
            if not torch.equal(grouped[:, :, :width], shared_hidden):
                raise ValueError("Candidates at one step must share their prefix state")
            if not torch.isfinite(features).all() or not torch.isfinite(labels).all():
                raise ValueError("Nonfinite features or labels")
            indices = torch.empty((steps, 3), dtype=torch.long)
            indices[:, 0] = item["id"]
            indices[:, 1] = item["group"]
            indices[:, 2] = torch.arange(steps)
            hidden.numpy().tofile(files["hidden.bin"])
            ids.numpy().tofile(files["token_ids.bin"])
            labels.numpy().tofile(files["targets.bin"])
            indices.numpy().tofile(files["indices.bin"])
            record = item.copy()
            record["rows"] = len(labels)
            record["alignment"] = alignment_hash(features, ids, labels)
            record["last_top1"] = ids[-k].item()
            record["eos"] = record["last_top1"] == tokenizer.eos_token_id
            if steps < settings["max_steps"] and (
                steps < settings["min_steps"] or not record["eos"]
            ):
                raise ValueError("Early termination without an eligible EOS")
            records.append(record)
            total_steps += steps
            print(f"Shard {index}, prompt {item['id']}, steps {steps}", flush=True)

    files_hash = {}
    for name in layout:
        files_hash[name] = file_hash(folder / name)
    manifest = {
        "plan": digest(plan),
        "index": index,
        "prompts": records,
        "steps": total_steps,
        "hashes": files_hash,
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def open_shard(folder, plan, index):
    manifest = read_json(folder / "manifest.json")
    if manifest["plan"] != digest(plan) or manifest["index"] != index:
        raise ValueError("Incompatible shard identity or revision")
    expected = shard_prompts(plan, index)
    if len(expected) != len(manifest["prompts"]):
        raise ValueError("Missing or extra prompts")
    settings = plan["settings"]
    k = settings["top_k"]
    steps = 0
    for record, item in zip(manifest["prompts"], expected):
        for key in item:
            if item[key] != record[key]:
                raise ValueError("Mismatched prompt, source group or ordering")
        length, remainder = divmod(record["rows"], k)
        if remainder or not settings["min_steps"] <= length <= settings["max_steps"]:
            raise ValueError("Invalid generation length or partial top-K step")
        if length < settings["max_steps"] and not record["eos"]:
            raise ValueError("Truncated generation")
        steps += length
    if steps != manifest["steps"]:
        raise ValueError("Shard step totals disagree")
    arrays = {}
    width = plan["embedding_shape"][1]
    for name, (rows, columns, dtype) in file_layout(steps, width, k).items():
        path = folder / name
        if file_hash(path) != manifest["hashes"][name]:
            raise ValueError(f"Checksum mismatch: {path}")
        arrays[name] = map_array(path, rows * columns, dtype).view(rows, columns)
    return manifest, arrays


class CompactDataset(Dataset):
    """Memory-map one shared input table and all validated step-aligned arrays."""

    def __init__(self, folder):
        folder = Path(folder)
        plan = read_json(folder / "plan.json")
        if plan["format"] != "descape-compact-v1" or plan["byte_order"] != sys.byteorder:
            raise ValueError("Unsupported dataset format or byte order")
        settings = plan["settings"]
        self.k = settings["top_k"]
        vocabulary, self.hidden_size = plan["embedding_shape"]
        table = folder / "embeddings.bin"
        if file_hash(table) != plan["embedding_sha256"]:
            raise ValueError("Incorrect shared embedding table")
        entries = vocabulary * self.hidden_size
        self.embeddings = map_array(table, entries, torch.float32).view(
            vocabulary, self.hidden_size
        )

        self.prompts = []
        self.shards = []
        self.ends = []
        self.fingerprints = []
        expected_names = set()
        rows = 0
        for index in range(shard_count(plan)):
            name = f"shard-{index:04d}"
            expected_names.add(name)
            manifest, arrays = open_shard(folder / name, plan, index)
            self.shards.append(arrays)
            self.fingerprints.append(digest(manifest))
            self.prompts.extend(manifest["prompts"])
            rows += manifest["steps"] * self.k
            self.ends.append(rows)
        present = set()
        for path in folder.glob("shard-*"):
            if path.is_dir():
                present.add(path.name)
        if present != expected_names:
            raise ValueError("Unexpected shard in collection")
        if rows < 1 or len(self.prompts) != settings["num_samples"]:
            raise ValueError("Incomplete experiment")
        for index, prompt in enumerate(self.prompts):
            if prompt["id"] != index:
                raise ValueError("Repeated or missing global prompt ID")
        self.metadata = {
            "hidden_size": self.hidden_size,
            "rows": rows,
            "span": settings["span"],
            "settings": dict(
                settings,
                plan_id=digest(plan),
                model_revision=plan["model_revision"],
                dataset_revision=plan["dataset_revision"],
                embedding_sha256=plan["embedding_sha256"],
            ),
        }
        self.identity = digest([digest(plan), self.fingerprints])

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        index = int(index)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard = bisect_right(self.ends, index)
        if shard:
            index -= self.ends[shard - 1]
        step, rank = divmod(index, self.k)
        arrays = self.shards[shard]
        hidden = arrays["hidden.bin"][step]  # [D]
        token = arrays["token_ids.bin"][step, rank].item()
        embedding = self.embeddings[token]  # [D]
        target = arrays["targets.bin"][step, rank]
        return torch.cat((hidden, embedding)), target  # [2D], scalar


def verify_alignment(dataset):
    """Compare every reconstructed prompt against the original Task 03 feature bytes."""
    if not torch.isfinite(dataset.embeddings).all():
        raise ValueError("Nonfinite shared embedding")
    k = dataset.k
    prompt_index = 0
    for arrays in dataset.shards:
        start = 0
        for hidden_file in arrays.values():
            if not torch.isfinite(hidden_file).all():
                raise ValueError("Nonfinite collection tensor")
        while start < len(arrays["hidden.bin"]):
            prompt = dataset.prompts[prompt_index]
            end = start + prompt["rows"] // k
            hidden = arrays["hidden.bin"][start:end]
            ids = arrays["token_ids.bin"][start:end]
            labels = arrays["targets.bin"][start:end]
            if ids.min() < 0 or ids.max() >= len(dataset.embeddings):
                raise ValueError("Candidate outside input embedding table")
            if k > 1 and (ids.sort(dim=1).values.diff(dim=1) == 0).any():
                raise ValueError("Repeated candidate ID within a decoding step")
            indices = arrays["indices.bin"][start:end]
            correct_prompt = (indices[:, 0] == prompt["id"]).all()
            correct_group = (indices[:, 1] == prompt["group"]).all()
            if not correct_prompt or not correct_group:
                raise ValueError("Incorrect step provenance")
            if not torch.equal(indices[:, 2], torch.arange(end - start)):
                raise ValueError("Invalid generation step ordering")
            if ids[-1, 0].item() != prompt["last_top1"]:
                raise ValueError("Top-1 candidate mismatch")
            repeated = hidden.unsqueeze(1).expand(-1, k, -1)
            features = torch.cat((repeated, dataset.embeddings[ids]), dim=2)
            if alignment_hash(features, ids, labels) != prompt["alignment"]:
                raise ValueError("Feature or label alignment mismatch")
            prompt_index += 1
            start = end
