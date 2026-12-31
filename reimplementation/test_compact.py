"""Offline lossless dataset, cross-shard validation, and training regression tests."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from .ablation import LayerSpan
from .compact import (
    CompactDataset,
    build_plan,
    embedding_identity,
    file_hash,
    read_json,
    shard_count,
    shard_prompts,
    verify_alignment,
    write_json,
    write_shard,
)
from .diagnostics import approved_dataset, selected_diagnostics, validate_dataset
from .generation import Decoder
from .probe_dataset import CandidateDataset, collect_dataset
from .test_ablation import tiny_model
from .test_pipeline import local_tokenizer
from .train_probe import load_checkpoint, parse_args, split_candidates, train


class CompactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = tiny_model()
        self.tokenizer = local_tokenizer()
        self.questions = [
            ("a", "", 3),
            ("b", "same", 2),
            ("c", "", 10),
            (" A ", "link", 4),
            ("d", "SAME", 2),
        ]
        self.settings = {
            "top_k": 3,
            "min_steps": 2,
            "max_steps": 2,
            "seed": 42,
            "shard_size": 2,
            "num_samples": 5,
            "span": [0, 1],
            "dtype": "torch.float32",
            "batch_size": 4,
            "val_ratio": 0.2,
        }
        self.table = self.root / "embeddings.bin"
        self.plan = self.make_plan()
        write_json(self.root / "plan.json", self.plan)

    def make_plan(self):
        with self.table.open("wb") as stream:
            table_hash = embedding_identity(self.model, stream)
        embeddings = self.model.get_input_embeddings().weight
        return build_plan(
            self.settings, self.questions, "model-rev", "data-rev", table_hash, embeddings.shape
        )

    def collect(self, indices=(2, 0, 1)):
        for index in indices:
            folder = self.root / f"shard-{index:04d}"
            write_shard(folder, self.plan, index, self.model, self.tokenizer, self.questions)

    def test_features_and_labels_equal_legacy_at_every_row(self):
        self.collect()
        dataset = CompactDataset(self.root)
        verify_alignment(dataset)
        old = self.root / "legacy"
        collect_dataset(
            self.model, self.tokenizer, self.questions, LayerSpan(0, 1), old, self.settings
        )
        legacy = CandidateDataset(old)
        self.assertEqual(len(dataset), 30)
        for index in range(len(dataset)):
            x, y = dataset[index]
            expected, target = legacy[index]
            self.assertTrue(torch.equal(x, expected))
            self.assertTrue(torch.equal(y, target))
            shard = index // 12
            local = index % 12
            token = dataset.shards[shard]["token_ids.bin"][local // 3, local % 3]
            self.assertEqual(token.item(), legacy.token_ids[index].item())
        self.assertEqual(len(list(self.root.rglob("embeddings.bin"))), 1)
        self.assertEqual(dataset.embeddings.device.type, "cpu")

    def test_half_to_float_conversions_match_the_old_path(self):
        self.model.half()
        self.settings["dtype"] = "torch.float16"
        self.plan = self.make_plan()
        write_json(self.root / "plan.json", self.plan)
        self.collect()
        dataset = CompactDataset(self.root)
        verify_alignment(dataset)
        old = self.root / "half-reference"
        collect_dataset(
            self.model, self.tokenizer, self.questions, LayerSpan(0, 1), old, self.settings
        )
        legacy = CandidateDataset(old)
        for index in range(len(dataset)):
            features, target = dataset[index]
            self.assertEqual(features.dtype, torch.float32)
            torch.testing.assert_close(features, legacy.features[index], rtol=0, atol=0)
            torch.testing.assert_close(target, legacy.targets[index], rtol=0, atol=0)

    def test_plan_is_global_unique_and_stable(self):
        self.assertEqual(self.plan, self.make_plan())
        self.assertEqual(shard_count(self.plan), 3)
        ids = []
        for index in range(3):
            for record in shard_prompts(self.plan, index):
                ids.append(record["id"])
        self.assertEqual(ids, list(range(5)))
        with self.assertRaises(ValueError):
            shard_prompts(self.plan, 3)
        with self.assertRaises(ValueError):
            build_plan(self.settings, self.questions[:2], "a", "b", "c", [32, 16])

    def test_missing_shard_can_be_completed_without_repeating_others(self):
        self.collect((1, 0))
        original = file_hash(self.root / "shard-0000" / "hidden.bin")
        with self.assertRaises(FileNotFoundError):
            CompactDataset(self.root)
        self.collect((2,))
        self.assertEqual(len(CompactDataset(self.root)), 30)
        self.assertEqual(original, file_hash(self.root / "shard-0000" / "hidden.bin"))
        with self.assertRaises(FileExistsError):
            self.collect((2,))

    def test_changed_model_and_prompt_rejected(self):
        with torch.no_grad():
            self.model.get_input_embeddings().weight[0, 0] += 1
        with self.assertRaises(ValueError):
            self.collect((0,))
        self.model = tiny_model()
        self.questions.reverse()
        with self.assertRaises(ValueError):
            self.collect((0,))
        self.assertFalse((self.root / "shard-0000" / "manifest.json").exists())

    def test_revisions_and_embedding_mismatch(self):
        self.collect()
        for key in ("dataset_revision", "model_revision", "embedding_sha256"):
            write_json(self.root / "plan.json", dict(self.plan, **{key: "changed"}))
            with self.assertRaises(ValueError):
                CompactDataset(self.root)
        write_json(self.root / "plan.json", self.plan)
        with self.table.open("ab") as stream:
            stream.write(b"truncated transfer")
        with self.assertRaises(ValueError):
            CompactDataset(self.root)

    def test_bad_prompt_order_or_shard_id(self):
        self.collect()
        path = self.root / "shard-0001" / "manifest.json"
        manifest = read_json(path)
        manifest["prompts"][0]["id"] = 0
        write_json(path, manifest)
        with self.assertRaises(ValueError):
            CompactDataset(self.root)
        manifest["index"] = 0
        write_json(path, manifest)
        with self.assertRaises(ValueError):
            CompactDataset(self.root)

    def test_target_permutation_fails_even_with_a_new_file_hash(self):
        self.collect()
        folder = self.root / "shard-0000"
        target = folder / "targets.bin"
        raw = target.read_bytes()
        target.write_bytes(raw[4:] + raw[:4])
        with self.assertRaises(ValueError):
            CompactDataset(self.root)
        manifest = read_json(folder / "manifest.json")
        manifest["hashes"]["targets.bin"] = file_hash(target)
        write_json(folder / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "alignment"):
            validate_dataset(self.root)

    def test_bad_indices_ids_and_nonfinite_values(self):
        self.collect()
        dataset = CompactDataset(self.root)
        arrays = dataset.shards[0]
        for name, bad in (
            ("token_ids.bin", -1),
            ("indices.bin", 9),
            ("hidden.bin", float("inf")),
            ("targets.bin", float("nan")),
        ):
            with self.subTest(name=name):
                previous = arrays[name][0, 0].item()
                arrays[name][0, 0] = bad
                with self.assertRaises(ValueError):
                    verify_alignment(dataset)
                arrays[name][0, 0] = previous

    def test_global_split_and_approval(self):
        self.collect()
        report = validate_dataset(self.root)
        dataset = approved_dataset(self.root, report)
        self.assertEqual(report["candidate_pairs"], 30)
        self.assertEqual(report["steps"], 10)
        self.assertEqual(report["groups"], 3)
        self.assertEqual(report["generation_lengths"], [2] * 5)
        self.assertEqual(report["training_pairs"] + report["validation_pairs"], 30)
        for seed in range(6):
            training, validation, groups = split_candidates(dataset, 0.2, seed)
            selected = set(validation.indices.tolist())
            self.assertEqual(0 in selected, 18 in selected)
            self.assertEqual(6 in selected, 24 in selected)
            self.assertFalse(set(training.indices.tolist()).intersection(selected))
        with self.assertRaises(ValueError):
            approved_dataset(self.root, dict(report, identity="stale"))
        with self.assertRaises(ValueError):
            approved_dataset(self.root, dict(report, validation_groups=[]))

    def test_training_from_disk_and_task05_reload(self):
        self.collect()
        report = validate_dataset(self.root)
        dataset = approved_dataset(self.root, report)
        run = self.root / "run"
        args = parse_args(
            [
                "--dataset-path",
                str(self.root),
                "--checkpoint-dir",
                str(run),
                "--epochs",
                "2",
                "--batch-size",
                "4",
                "--device",
                "cpu",
            ]
        )
        best = train(args, dataset=dataset)
        head, metadata = load_checkpoint(run / "best.pt")
        self.assertEqual(metadata["metrics"], best)
        review = selected_diagnostics(dataset, run / "best.pt", report)
        self.assertAlmostEqual(review["reloaded_spearman"], best["spearman"])
        result = Decoder(self.model, self.tokenizer, run / "best.pt").generate("a", max_length=2)
        self.assertTrue(1 <= len(result.token_ids) <= 2)
        self.assertEqual(len((run / "epochs.jsonl").read_text().splitlines()), 2)
