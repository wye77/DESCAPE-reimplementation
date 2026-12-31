"""Offline Dolly preparation, attribution collection and disk-backed candidate rows."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from .ablation import LayerSpan
from .inference import load_model, tokenize
from .probe_data import collect_step


def load_questions(path, sample_count=3000, seed=42):
    """Read a local Dolly train export in JSON Lines or JSON array format."""
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    with Path(path).open(encoding="utf-8") as source:
        if Path(path).suffix == ".json":
            rows = json.load(source)
        else:
            rows = []
            for line in source:
                if line.strip():
                    rows.append(json.loads(line))

    questions = []
    for row in rows:
        if row.get("category") not in ("closed_qa", "open_qa", "general_qa"):
            continue
        instruction = (row.get("instruction") or "").strip()
        context = (row.get("context") or "").strip()
        response = (row.get("response") or "").strip()
        if (instruction or context) and response:
            questions.append((instruction, context, len(response.split())))

    if not questions:
        raise ValueError("No eligible Dolly QA samples in the local file")
    if sample_count < len(questions):
        generator = random.Random(seed)
        questions = generator.sample(questions, sample_count)
    return questions


def format_prompt(tokenizer, instruction, context, word_count):
    """Appendix C: the reference controls only the requested answer length."""
    question = instruction
    if context:
        question += "\n\nContext: " + context
    if word_count <= 15:
        hint = "in one concise sentence"
    elif word_count <= 50:
        hint = "in 2-3 sentences"
    else:
        hint = "in a short paragraph"

    messages = [
        {"role": "system", "content": "You are a helpful and knowledgeable assistant."},
        {"role": "user", "content": f"{question}\nAnswer {hint}."},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def source_groups(questions):
    """Merge prompts linked by the same instruction or nonempty context, even transitively."""
    group_ids = list(range(len(questions)))
    first_seen = {}

    def root(index):
        while group_ids[index] != index:
            index = group_ids[index]
        return index

    for index, (instruction, context, word_count) in enumerate(questions):
        for field, text in (("instruction", instruction), ("context", context)):
            normalized = " ".join(text.casefold().split())
            if not normalized:
                continue
            key = (field, normalized)
            if key in first_seen:
                previous = first_seen[key]
                group_ids[root(index)] = root(previous)
            else:
                first_seen[key] = index

    groups = []
    for index in range(len(questions)):
        groups.append(root(index))
    return groups


def collect_prompt(model, tokenizer, prompt, span, settings):
    """Write-ready CPU rows for one prompt; both model views use the same prefix."""
    encoded = tokenize(tokenizer, [prompt])
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    features = []
    token_ids = []
    targets = []
    for step in range(1, settings["max_steps"] + 1):
        batch = collect_step(model, input_ids, attention_mask, span, settings["top_k"])
        features.append(batch.features[0].cpu())  # [K,2D]
        token_ids.append(batch.token_ids[0].cpu())  # [K]
        targets.append(batch.targets[0].cpu())  # [K]

        next_id = token_ids[-1][0].item()
        if next_id == tokenizer.eos_token_id and step >= settings["min_steps"]:
            break
        next_token = torch.tensor([[next_id]])
        input_ids = torch.cat((input_ids, next_token), dim=1)
        attention_mask = torch.ones_like(input_ids)

    # Flatten step and candidate axes in identical order for all three arrays.
    return torch.cat(features), torch.cat(token_ids), torch.cat(targets)


def collect_dataset(model, tokenizer, questions, span, output_dir, settings):
    """Append one prompt at a time. Only a completed collection has a manifest."""
    if not 1 <= settings["min_steps"] <= settings["max_steps"]:
        raise ValueError("Require 1 <= min_steps <= max_steps")
    if not questions:
        raise ValueError("No prompts to collect")
    span.indices(len(model.model.layers))
    groups = source_groups(questions)
    if settings["top_k"] < 1 or settings["top_k"] > model.config.vocab_size:
        raise ValueError("top_k must be between 1 and the vocabulary size")

    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Choose an empty collection directory")
    prompts = []
    row_count = 0
    with (folder / "features.bin").open("wb") as feature_file, (folder / "token_ids.bin").open(
        "wb"
    ) as token_file, (folder / "targets.bin").open("wb") as target_file:
        for index, question in enumerate(questions):
            prompt = format_prompt(tokenizer, *question)
            features, token_ids, targets = collect_prompt(model, tokenizer, prompt, span, settings)
            features.float().numpy().tofile(feature_file)
            token_ids.long().numpy().tofile(token_file)
            targets.float().numpy().tofile(target_file)
            prompts.append({"group": groups[index], "rows": len(targets)})
            row_count += len(targets)
            print(f"Prompt {index + 1}/{len(questions)}: {row_count} candidates", flush=True)

    collection_settings = settings.copy()
    for key in ("model_path", "dataset_path", "output_dir"):
        if key in collection_settings:
            collection_settings[key] = str(collection_settings[key])
    manifest = {
        "settings": collection_settings,
        "span": [span.start, span.end],
        "hidden_size": model.config.hidden_size,
        "rows": row_count,
        "prompts": prompts,
    }
    temporary = folder / "manifest.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
    temporary.replace(folder / "manifest.json")
    return manifest


def map_array(path, count, dtype):
    """Check the byte count before mapping a CPU tensor from disk."""
    expected_bytes = count * torch.empty((), dtype=dtype).element_size()
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Incorrect file size for {path}. Check the data transfer.")
    return torch.from_file(str(path), size=count, dtype=dtype, device="cpu")


class CandidateDataset(Dataset):
    """Map files into CPU address space. Fetch one candidate per index."""

    def __init__(self, path):
        folder = Path(path)
        with (folder / "manifest.json").open(encoding="utf-8") as stream:
            self.metadata = json.load(stream)
        self.hidden_size = self.metadata["hidden_size"]
        self.prompts = self.metadata["prompts"]
        rows = self.metadata["rows"]
        total_rows = 0
        for prompt in self.prompts:
            if prompt["rows"] < 1 or prompt["rows"] % self.metadata["settings"]["top_k"] != 0:
                raise ValueError("Each prompt must contain complete top-K steps")
            total_rows += prompt["rows"]
        if total_rows != rows or rows < 1:
            raise ValueError("Manifest prompt counts disagree with candidate count")
        width = 2 * self.hidden_size
        self.features = map_array(folder / "features.bin", rows * width, torch.float32)
        self.features = self.features.view(rows, width)  # [N,2D]
        self.token_ids = map_array(folder / "token_ids.bin", rows, torch.long)
        self.targets = map_array(folder / "targets.bin", rows, torch.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect local Dolly attribution labels")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-path", required=True, help="Local Dolly train JSONL or JSON")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--layer-span", default="12-18", help="Inclusive Qwen2.5-7B span")
    parser.add_argument("--num-samples", type=int, default=3000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--min-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    folder = Path(args.output_dir)
    if folder.exists() and any(folder.iterdir()):
        parser.error("Choose an empty collection directory before loading the model")
    if args.top_k < 1 or not 1 <= args.min_steps <= args.max_steps:
        parser.error("Require positive K and 1 <= min_steps <= max_steps")
    torch.manual_seed(args.seed)
    questions = load_questions(args.dataset_path, args.num_samples, args.seed)
    start, end = args.layer_span.split("-")
    span = LayerSpan(int(start), int(end))
    device = torch.device(args.device)
    dtype = torch.float32
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA requested but unavailable")
        dtype = torch.float16
    model, tokenizer = load_model(args.model_path, device=device, dtype=dtype)
    collect_dataset(model, tokenizer, questions, span, args.output_dir, vars(args))


if __name__ == "__main__":
    main()
