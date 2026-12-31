"""Offline Task 04 checks using synthetic Dolly rows and a random CPU model."""

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from .ablation import LayerSpan
from .inference import tokenize
from .probe import Probe
from .probe_data import collect_step
from .probe_dataset import (
    CandidateDataset,
    collect_dataset,
    format_prompt,
    load_questions,
    source_groups,
)
from .probe_dataset import main as collect_main
from .test_ablation import tiny_model
from .train_probe import load_checkpoint, parse_args, split_candidates, train, validate


def local_tokenizer():
    vocabulary = {"<unk>": 0, "<eos>": 1, "a": 2, "b": 3, "c": 4, "d": 5}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token="<eos>",
        pad_token="<eos>",
    )
    tokenizer.padding_side = "left"
    tokenizer.chat_template = "{{ messages[0]['content'] }} {{ messages[1]['content'] }}"
    return tokenizer


def write_questions(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


class DollyTests(unittest.TestCase):
    def test_filtering_context_and_seeded_sampling(self):
        rows = []
        for category in ("open_qa", "closed_qa", "general_qa", "summarization"):
            rows.append(
                {
                    "category": category,
                    "instruction": " " + category,
                    "context": " passage ",
                    "response": " gold answer ",
                }
            )
        rows.append({"category": "open_qa", "instruction": "missing answer"})
        rows.append({"category": "general_qa", "response": "missing question"})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "train.jsonl"
            write_questions(path, rows)
            questions = load_questions(path)
            self.assertEqual(len(questions), 3)
            self.assertEqual(questions[1], ("closed_qa", "passage", 2))
            sample = load_questions(path, 2, seed=18)
            self.assertEqual(sample, load_questions(path, 2, seed=18))
            self.assertEqual(len(set(sample)), 2)
            array = Path(folder) / "train.json"
            array.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(questions, load_questions(array))

    def test_prompt_boundaries(self):
        tokenizer = local_tokenizer()
        for words, expected in [
            (15, "one concise sentence"),
            (16, "2-3 sentences"),
            (50, "2-3 sentences"),
            (51, "a short paragraph"),
        ]:
            prompt = format_prompt(tokenizer, "What?", "source", words)
            self.assertIn("What?\n\nContext: source\nAnswer in " + expected + ".", prompt)
        self.assertNotIn("Context:", format_prompt(tokenizer, "a", "", 1))

    def test_transitive_groups_ignore_case_and_whitespace(self):
        questions = [("A B", "", 2), ("a  b", "source", 7), ("C", "SOURCE ", 3), ("D", "", 4)]
        groups = source_groups(questions)
        self.assertEqual(len(set(groups[:3])), 1)
        self.assertNotEqual(groups[0], groups[3])


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "cache"
        self.model = tiny_model()
        self.tokenizer = local_tokenizer()
        self.span = LayerSpan(0, 1)
        self.settings = {"top_k": 3, "min_steps": 2, "max_steps": 2}
        self.questions = [("a", "", 1), ("b", "", 1), ("c", "", 1), ("d", "", 1), ("A", "", 20)]

    def collect(self):
        collect_dataset(
            self.model, self.tokenizer, self.questions, self.span, self.cache, self.settings
        )
        return CandidateDataset(self.cache)

    def training_args(self, name):
        return parse_args(
            [
                "--dataset-path",
                str(self.cache),
                "--checkpoint-dir",
                str(self.root / name),
                "--batch-size",
                "5",
                "--epochs",
                "3",
                "--seed",
                "7",
                "--device",
                "cpu",
            ]
        )

    def test_disk_round_trip_and_alignment_after_greedy_extension(self):
        dataset = self.collect()
        self.assertEqual(len(dataset), 30)
        self.assertEqual(dataset.features.shape, (30, 32))
        self.assertEqual(dataset.features.device.type, "cpu")
        prompt = format_prompt(self.tokenizer, *self.questions[0])
        batch = tokenize(self.tokenizer, [prompt])
        prefix = batch["input_ids"]
        for step in range(2):
            expected = collect_step(self.model, prefix, torch.ones_like(prefix), self.span, k=3)
            start = step * 3
            rows = slice(start, start + 3)
            torch.testing.assert_close(dataset.features[rows], expected.features[0])
            torch.testing.assert_close(dataset.token_ids[rows], expected.token_ids[0])
            torch.testing.assert_close(dataset.targets[rows], expected.targets[0])
            prefix = torch.cat((prefix, expected.token_ids[:, :1]), dim=1)

    def test_split_keeps_every_candidate_from_related_prompts_together(self):
        dataset = self.collect()
        for seed in range(8):
            training, validation, groups = split_candidates(dataset, 0.25, seed)
            train_ids = set(training.indices.tolist())
            val_ids = set(validation.indices.tolist())
            self.assertFalse(train_ids.intersection(val_ids))
            self.assertEqual(train_ids.union(val_ids), set(range(30)))
            for index, prompt in enumerate(dataset.prompts):
                rows = set(range(index * 6, index * 6 + 6))
                if prompt["group"] in groups:
                    self.assertTrue(rows.issubset(val_ids))
                else:
                    self.assertTrue(rows.issubset(train_ids))
            self.assertEqual(0 in train_ids, 24 in train_ids)
        loader = DataLoader(training, batch_size=5)
        features, targets = next(iter(loader))
        self.assertEqual(features.shape, (5, 32))
        self.assertEqual(targets.shape, (5,))

    def test_one_group_can_be_inspected_but_cannot_be_split(self):
        self.questions = self.questions[:1]
        dataset = self.collect()
        self.assertEqual(len(dataset), 6)
        with self.assertRaises(ValueError):
            split_candidates(dataset)

    def test_eos_stops_after_the_configured_minimum(self):
        self.settings["max_steps"] = 4
        self.questions = self.questions[:1]
        # Force the first greedy choice at every step to be EOS.
        with torch.no_grad():
            self.model.get_output_embeddings().weight.zero_()
        logits = torch.zeros(32)
        first_id = logits.log_softmax(dim=0).topk(3).indices[0].item()
        self.tokenizer.eos_token_id = first_id
        dataset = self.collect()
        self.assertEqual(len(dataset), 6)

    def test_incomplete_cache_and_overwrite_protection(self):
        self.collect()
        with self.assertRaises(FileExistsError):
            self.collect()
        with (self.cache / "targets.bin").open("ab") as stream:
            stream.write(b"partial")
        with self.assertRaises(ValueError):
            CandidateDataset(self.cache)

    def test_interrupted_collection_has_no_manifest(self):
        with patch("reimplementation.probe_dataset.collect_prompt", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.collect()
        self.assertFalse((self.cache / "manifest.json").exists())
        with self.assertRaises(FileNotFoundError):
            CandidateDataset(self.cache)

    def test_inconsistent_prompt_boundaries_are_rejected(self):
        self.collect()
        path = self.cache / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["prompts"][0]["rows"] -= 1
        manifest["prompts"][1]["rows"] += 1
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            CandidateDataset(self.cache)

    def test_offline_collection_cli(self):
        folder = self.root / "local_model"
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)
        source = self.root / "train.jsonl"
        rows = []
        for word in ("a", "b", "c"):
            rows.append({"category": "open_qa", "instruction": word, "response": "example"})
        write_questions(source, rows)
        collect_main(
            [
                "--model-path",
                str(folder),
                "--dataset-path",
                str(source),
                "--output-dir",
                str(self.cache),
                "--device",
                "cpu",
                "--layer-span",
                "0-1",
                "--top-k",
                "2",
                "--num-samples",
                "2",
                "--min-steps",
                "1",
                "--max-steps",
                "1",
            ]
        )
        dataset = CandidateDataset(self.cache)
        self.assertEqual(len(dataset), 4)
        self.assertEqual(dataset.metadata["span"], [0, 1])
        metrics = train(self.training_args("cli"))
        self.assertTrue(math.isfinite(metrics["validation_loss"]))

    def test_best_checkpoint_logs_and_reproducible_training(self):
        dataset = self.collect()
        for name in ("first", "second"):
            args = self.training_args(name)
            best = train(args)
            folder = Path(args.checkpoint_dir)
            history = []
            for line in (folder / "epochs.jsonl").read_text().splitlines():
                history.append(json.loads(line))
            self.assertEqual(len(history), 3)
            self.assertEqual(best, max(history, key=lambda entry: entry["spearman"]))
            probe, checkpoint = load_checkpoint(folder / "best.pt")
            self.assertFalse(probe.training)
            self.assertEqual(checkpoint["metrics"], best)
            self.assertEqual(checkpoint["hidden_size"], dataset.hidden_size)
            self.assertEqual(checkpoint["span"], [0, 1])
            last, metadata = load_checkpoint(folder / "last.pt")
            self.assertEqual(metadata["metrics"], history[-1])
            self.assertEqual(metadata["config"]["seed"], 7)
            training, validation, groups = split_candidates(dataset, seed=7)
            self.assertEqual(groups, checkpoint["validation_groups"])
            loss, rho = validate(probe, DataLoader(validation, batch_size=5), "cpu")
            self.assertAlmostEqual(loss, best["validation_loss"])
            self.assertAlmostEqual(rho, best["spearman"])
        first = self.root / "first" / "epochs.jsonl"
        second = self.root / "second" / "epochs.jsonl"
        self.assertEqual(first.read_text(), second.read_text())

    def test_checkpoint_prefers_correlation_over_lower_loss(self):
        self.collect()
        scores = [(0.3, 0.2), (0.4, 0.9), (0.1, 0.4)]
        with patch("reimplementation.train_probe.validate", side_effect=scores):
            train(self.training_args("selection"))
        probe, saved = load_checkpoint(self.root / "selection" / "best.pt")
        self.assertEqual(saved["metrics"]["epoch"], 2)
        self.assertEqual(saved["metrics"]["spearman"], 0.9)

    def test_constant_ranks_use_loss_fallback(self):
        dataset = self.collect()
        dataset.targets.zero_()
        probe = Probe(16)
        loader = DataLoader(dataset, batch_size=4)
        loss, rho = validate(probe, loader, "cpu")
        self.assertIsNone(rho)
        self.assertTrue(math.isfinite(loss))
        with patch(
            "reimplementation.train_probe.validate",
            side_effect=[(0.3, None), (0.1, None), (0.2, None)],
        ):
            best = train(self.training_args("fallback"))
        self.assertEqual(best["epoch"], 2)


class TrainingTests(unittest.TestCase):
    def test_paper_defaults(self):
        args = parse_args(["--dataset-path", "cache", "--checkpoint-dir", "run"])
        self.assertEqual((args.batch_size, args.epochs, args.lr), (512, 30, 3e-4))
        self.assertEqual((args.val_ratio, args.delta, args.beta), (0.2, 1.0, 2.0))

    def test_validation_handles_tied_ranks_across_batches(self):
        features = torch.tensor([1.0, 2.0, 2.0, 3.0])
        targets = torch.tensor([1.0, 3.0, 2.0, 4.0])
        loader = DataLoader(TensorDataset(features, targets), batch_size=3)
        loss, rho = validate(torch.nn.Identity(), loader, "cpu")
        self.assertAlmostEqual(loss, 0.25)
        # Centered ranks: [-1.5, 0, 0, 1.5] and [-1.5, 0.5, -0.5, 1.5].
        self.assertAlmostEqual(rho, 4.5 / math.sqrt(4.5 * 5))
