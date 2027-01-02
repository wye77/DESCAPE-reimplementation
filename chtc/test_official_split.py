"""Offline tests of release defaults and data adapters. No optimization steps."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from chtc import official_split as run
from reimplementation.artifacts import needs


class CheckTraining(unittest.TestCase):
    @needs("~/DESCAPE-results/full01/validation.json")
    def test_pinned_source(self):
        receipt = Path.home() / "DESCAPE-results/full01/validation.json"
        val = run.source_check(receipt)
        self.assertEqual(val["candidate_pairs"], 2073480)
        self.assertEqual(int(val["candidate_pairs"] * run.FIT["val_ratio"]), 414696)

    def test_data_only_adapter(self):
        with torch.random.fork_rng(devices=[]):
            table = torch.arange(12 * 3584, dtype=torch.float32).reshape(12, 3584)
            with patch.object(
                run.official.AutoModelForCausalLM,
                "from_pretrained",
                side_effect=AssertionError,
            ):
                trainer = run.init_head(table)
            self.assertTrue(torch.equal(trainer.embed_weight, table))
            self.assertEqual(trainer.spike_weight, 2.0)
            self.assertEqual(trainer.optim.defaults["lr"], 0.0003)
            self.assertEqual(trainer.huber_delta, 1.0)
            self.assertEqual(trainer.head.net[2].p, 0.1)

    def test_candidate_order(self):
        ds = object.__new__(run.CompactDataset)
        ds.k = 10
        ds.embeddings = torch.arange(40).float().view(10, 4)
        ds.ends = [20]
        ds.shards = [
            {
                "hidden.bin": torch.arange(8).float().view(2, 4),
                "token_ids.bin": torch.stack(
                    [torch.arange(10), torch.arange(9, -1, -1)]
                ),
                "targets.bin": torch.arange(-10, 10).float().view(2, 10),
            }
        ]
        a = ds.shards[0]
        records = [
            dict(
                h=a["hidden.bin"][i],
                top_ids=a["token_ids.bin"][i].tolist(),
                delta=a["targets.bin"][i],
            )
            for i in range(2)
        ]
        expected = run.official.DeltaStepDataset(records, ds.embeddings)
        for i in range(20):
            for left, right in zip(ds[i], expected[i]):
                self.assertTrue(torch.equal(left, right))

    def test_missing_data_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing shards=60"):
                run.stage(
                    base, base / "missing", base, {"collection": {"settings": {}}}
                )
            self.assertFalse(list(base.iterdir()))
