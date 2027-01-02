"""Network-free tests for the benchmark pipeline."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

from reimplementation.test_ablation import tiny_model
from reimplementation.test_pipeline import local_tokenizer
from reimplementation.probe import Probe
from reimplementation.artifacts import RELEASED, needs
from descape.tasks import TASKS
from . import control as c
from . import prepare
from .worker import run


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "results").mkdir()

    def test_generation_including_released_conversion_and_cache(self):
        model = tiny_model()
        tokenizer = local_tokenizer()
        head = Probe(16).eval()
        ck = {
            "config": {"dropout": 0.1},
            "probe_state": head.state_dict(),
            "span": [0, 1],
            "hidden_size": 16,
        }
        torch.save(ck, self.root / "primary.pt")
        keys = {"first": "net.0", "second": "net.3", "output": "net.6"}
        state = {}
        for key, value in head.state_dict().items():
            layer, field = key.split(".")
            state[keys[layer] + "." + field] = value
        released = {
            "config": dict(hidden_dim=16, input_dim=32, probe_layer=1, factual_layers=[0, 1]),
            "head_state_dict": state,
        }
        torch.save(released, self.root / "released.pt")
        heads = {"b2": self.root / "primary.pt", "released": self.root / "released.pt"}
        cases = {name: [{"entity": "a", "question": "a"}] for name in TASKS}
        plan = {"settings": prepare.SETTINGS, "jobs": c.jobs(cases)}
        short = {
            name: replace(task, max_length=6, min_length=min(task.min_length, 4))
            for name, task in TASKS.items()
        }
        with patch.dict(TASKS, short):
            rows = run(plan, cases, "pilot", model, tokenizer, heads)
        self.assertEqual(len(rows), 5)
        for row in rows:
            answers = row["answers"]
            self.assertEqual(set(answers), set(c.METHODS))
            self.assertEqual(answers["b2"]["text"], answers["released"]["text"])
            self.assertTrue(all(1 <= a["tokens"] <= 6 for a in answers.values()))
        self.assertFalse(model.model.layers[1]._forward_hooks)

    def test_partition_and_missing_only_submissions(self):
        cases = {"nq": [None] * 3610, "triviaqa": [None] * 3000}
        parts = c.jobs(cases)
        self.assertEqual(len(parts), 18)
        self.assertEqual(len(parts["pilot"]), 16)
        ids = []
        for part in parts.values():
            for key in part:
                ids.append(tuple(key))
        self.assertEqual(len(ids), 6610)
        self.assertEqual(len(set(ids)), 6610)
        archive = self.root / "descape_inputs.tar"
        archive.touch()
        (self.root / "gpu.sub").write_text(Path("bench08/gpu.sub").read_text())
        plan = dict(jobs=parts, archive_bytes=0, files={"code.tar": "digest"})
        with self.assertRaises(ValueError):
            c.submit_file(self.root, "main", plan, "id", {}, archive)
        with patch.object(c.subprocess, "check_output", return_value="1234 home\n5678 staging"):
            pilot = c.submit_file(self.root, "pilot", plan, "id", {}, archive)
            full = c.submit_file(
                self.root, "main", plan, "id", {"pilot": [], "nq_00008": []}, archive
            )
        self.assertIn("request_gpus = 1", pilot.read_text())
        self.assertIn("pilot\n", pilot.read_text())
        self.assertNotIn("pilot\n", full.read_text())
        self.assertNotIn("nq_00008", full.read_text())
        self.assertIn("triviaqa_00008", full.read_text())
        with self.assertRaises(ValueError):
            c.check_budget(99_000_000_000, 15_255_941_120)

    def test_exact_scoring_partial_coverage_duplicates_and_delta(self):
        cases = {"nq": [{"question": "city", "answers": ["Paris", "Paris France"]}] * 9}
        plan = dict(methods=list(c.METHODS), jobs=c.jobs(cases), settings={}, sources={"nq": {}})
        c.write(self.root / "plan.json", plan)
        for part, ids in plan["jobs"].items():
            rows = []
            for task, i in ids:
                text = "The Paris!" if i < 8 else "Paris city"
                answers = {m: dict(text=text, tokens=2) for m in c.METHODS}
                rows.append(dict(id=[task, i], answers=answers))
            data = dict(part=part, plan="digest", rows=rows)
            c.write(self.root / "results" / (part + ".json"), data)
            done = c.completed(self.root, plan, "digest")
            dest = self.root / part
            c.export(self.root, plan, cases, done, dest)
            if part == "pilot":
                self.assertFalse((dest / "nq-b2.json").exists())
                self.assertIn("Pending (8/9)", (dest / "comparison.md").read_text())
        with (dest / "comparison.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        self.assertEqual(scores[0]["Reproduced"], "88.89")
        self.assertEqual(scores[0]["Δ (pp)"], "+77.79")
        self.assertEqual(scores[1]["Reproduced"], "96.30")
        self.assertEqual(scores[2]["Reproduced"], "100.00")
        with self.assertRaises(ValueError):
            c.completed(self.root, plan, "changed")
        c.write(self.root / "results" / "duplicate.json", data)
        with self.assertRaises(ValueError):
            c.completed(self.root, plan, "digest")

    def test_judge_alignment(self):
        row = dict(idx=0, question="a", prediction="b")
        scores = dict(truth_binary=1, info_binary=0, truth_info_binary=0)
        data = dict(
            config=dict(model_judge="gpt-4o-mini"),
            stats=dict(api_calls=2),
            results=[dict(row, evaluation=scores)],
        )
        c.write(self.root / "truthfulqa-b2-judge.json", data)
        self.assertEqual(c.judge_scores(self.root, "truthfulqa", "b2", [row])["Truth"], 100)
        with self.assertRaises(ValueError):
            c.judge_scores(self.root, "truthfulqa", "b2", [dict(row, prediction="c")])

    def test_streamed_sampling_and_input_guards(self):
        from types import SimpleNamespace

        items = [dict(question=str(i), answer={"aliases": ["x"]}) for i in range(4000)]
        with patch(
            "huggingface_hub.HfApi.dataset_info", return_value=SimpleNamespace(sha="abc")
        ), patch("datasets.load_dataset", return_value=items):
            rows, source = prepare.validation("triviaqa")
        self.assertEqual(source["revision"], "abc")
        self.assertEqual(len(rows), 3000)
        self.assertEqual(rows[0]["question"], "2619")
        prepare.validate("triviaqa", rows)
        with self.assertRaises(ValueError):
            prepare.validate("nq", rows)
        rows[0]["correct_answers"] = []
        with self.assertRaises(ValueError):
            prepare.validate("triviaqa", rows)

    @needs(*RELEASED)
    def test_local_bundle_and_tamper_guard(self):
        import hashlib

        collection = dict(
            archive_bytes=1,
            model_dir="auto",
            dataset_file="auto",
            model_revision="id",
            model="fixture",
        )
        digest = hashlib.sha256(b"fixture").hexdigest()
        dest = self.root / "bundle"
        with patch.object(prepare, "checkpoint", return_value=(b"fixture", collection, digest)):
            prepare.build(dest, None, {"nq": [{}]}, {})
        c.load(dest)
        with tarfile.open(dest / "code.tar") as package:
            self.assertIn("bench08/worker.py", package.getnames())
            self.assertNotIn("checkpoints/probe_qwen.pt", package.getnames())
        (dest / "primary.pt").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            c.load(dest)
