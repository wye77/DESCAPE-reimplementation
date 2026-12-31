"""Local, offline tests for Task 09. No real weights or network required."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench08.control import completed, sha, submit_file, write
from bench08.prepare import SETTINGS
from descape.tasks import TASKS
from reimplementation.ablation import LayerSpan
from reimplementation.probe import Probe
from reimplementation.test_ablation import tiny_model
from reimplementation.test_pipeline import local_tokenizer
from . import control as c
from .prepare import verify_exports, verified_times
from .worker import run


class AblationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "results"
        self.raw.mkdir()
        self.cases = {}
        for task in c.TASK_NAMES:
            key = TASKS[task].answer_key
            self.cases[task] = [{"question": str(i), key: ["Paris"]} for i in range(200)]
        self.selected = c.sample(self.cases)
        self.plan = dict(
            settings=SETTINGS,
            conditions=c.CONDITIONS,
            methods=c.methods(),
            jobs=c.partition(),
            reuse=False,
            files={"code.tar": "fixture"},
            archive_bytes=0,
        )

    def test_sampling_and_partition(self):
        self.assertEqual(self.selected, c.sample(self.cases))
        for task in c.TASK_NAMES:
            indices = [r["source_index"] for r in self.selected[task]]
            self.assertEqual(len(set(indices)), 100)
            self.assertEqual(indices[:3], [163, 28, 6])
        ids = []
        for part in c.partition().values():
            ids.extend(part)
        self.assertEqual(len(ids), 200)
        self.assertEqual(len({tuple(pair) for pair in ids}), 200)
        self.assertEqual(len(c.partition()["pilot"]), 8)

    def test_real_cached_search_for_both_heads(self):
        model = tiny_model()
        tok = local_tokenizer()
        heads = {
            "b2": (Probe(16).eval(), LayerSpan(0, 1)),
            "released": (Probe(16).eval(), LayerSpan(0, 1)),
        }
        self.plan["jobs"] = {"pilot": [["nq", 0], ["triviaqa", 1]]}
        short = {}
        for task in c.TASK_NAMES:
            short[task] = replace(TASKS[task], max_length=5)
        with patch.dict(TASKS, short), patch.object(
            model, "generate", side_effect=AssertionError("HF baseline used")
        ):
            rows = run(self.plan, self.selected, "pilot", model, tok, heads)
        self.assertEqual(SETTINGS["alpha"], 0.5)
        self.assertEqual(SETTINGS["gamma"], 0.3)
        for row in rows:
            results = row["answers"]
            self.assertEqual(set(results), set(c.methods()))
            for value in results.values():
                c.validate_answer(value, row["id"][0])
            for key in ("text", "tokens"):
                self.assertEqual(results["b2_baseline"][key], results["released_baseline"][key])
        self.assertFalse(model.model.layers[1]._forward_hooks)

    def test_four_settings_with_no_other_changes(self):
        observed = {}

        def predict(search, record, task, heads, methods):
            head = methods[0]
            observed[head, search.alpha, search.gamma] = True
            for key, value in SETTINGS.items():
                if key not in ("alpha", "gamma"):
                    self.assertEqual(getattr(search, key), value)
            return {head: dict(text="Paris", seconds=0.2, tokens=2)}

        self.plan["jobs"] = {"pilot": [["nq", 0]]}
        with patch("bench09.worker.Search.predict", predict):
            run(
                self.plan,
                self.selected,
                "pilot",
                tiny_model(),
                local_tokenizer(),
                dict(b2=None, released=None),
            )
        self.assertEqual(len(observed), 8)
        for head in c.HEADS:
            for alpha, gamma in ((0, 0), (0.5, 0), (0, 0.3), (0.5, 0.3)):
                self.assertIn((head, alpha, gamma), observed)

    def test_reject_misaligned_exports_and_raw_hashes(self):
        self.plan.update(sources={"nq": {}, "triviaqa": {}}, methods=list(c.HEADS))
        write(self.root / "provenance.json", dict(plan=self.plan, plan_sha256="abc", results={}))
        for task, records in self.cases.items():
            rows = []
            for i, record in enumerate(records):
                rows.append(dict(record, idx=i, tokens=2, prediction="Paris"))
            for head in c.HEADS:
                write(
                    self.root / f"{task}-{head}.json",
                    dict(method=head, plan="abc", config=SETTINGS, dataset={}, results=rows),
                )
        old, _, _ = verify_exports(self.root, self.plan, self.cases, "abc", self.selected)
        path = self.root / "nq-b2.json"
        data = json.loads(path.read_text())
        data["results"][0]["question"] = "other"
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            verify_exports(self.root, self.plan, self.cases, "abc", self.selected)
        with self.assertRaises(ValueError):
            verified_times(self.raw, {"wrong": "digest"}, self.plan, "abc", self.selected, old)
        self.plan["jobs"] = {"pilot": []}
        rows = []
        for task in c.TASK_NAMES:
            for case in self.selected[task]:
                pair = [task, case["source_index"]]
                self.plan["jobs"]["pilot"].append(pair)
                rows.append(
                    dict(
                        id=pair,
                        answers={h: dict(text="Paris", tokens=2, seconds=0.25) for h in c.HEADS},
                    )
                )
        write(self.raw / "pilot.json", dict(part="pilot", plan="abc", rows=rows))
        verified_times(
            self.raw,
            {"pilot.json": sha(self.raw / "pilot.json")},
            self.plan,
            "abc",
            self.selected,
            old,
        )
        self.assertEqual(old["nq"]["b2_full"][0]["seconds"], 0.25)

    def test_submission_and_complete_export(self):
        archive = self.root / "descape_inputs.tar"
        archive.touch()
        (self.root / "gpu.sub").write_text(Path("bench08/gpu.sub").read_text())
        with self.assertRaises(ValueError):
            submit_file(self.root, "main", self.plan, "hash", {}, archive)
        for part, ids in self.plan["jobs"].items():
            rows = []
            for pair in ids:
                answers = {m: dict(text="The Paris!", tokens=2, seconds=0.25) for m in c.methods()}
                rows.append(dict(id=pair, answers=answers))
            write(
                self.raw / (part + ".json"),
                dict(rows=rows, part=part, plan="hash", gpu="cpu", job="fixture"),
            )
            done = completed(self.root, self.plan, "hash")
            if part == "pilot":
                with self.assertRaises(ValueError):
                    c.export(
                        self.root, self.plan, self.selected, "hash", done, self.root / "partial"
                    )
                with patch("bench08.control.subprocess.check_output", return_value="1200 home"):
                    sub = submit_file(self.root, "main", self.plan, "hash", done, archive)
                self.assertIn("part76", sub.read_text())
                self.assertNotIn("pilot", sub.read_text())
        out = self.root / "out"
        c.export(self.root, self.plan, self.selected, "hash", done, out)
        with (out / "metrics.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        self.assertEqual(len(scores), 16)
        for metric in ("em", "f1", "softem"):
            self.assertEqual(float(scores[0][metric]), 100.0)
        self.assertEqual(float(scores[0]["ms_per_token"]), 125.0)
        self.assertEqual(float(scores[0]["ms_per_answer"]), 250.0)
        self.assertEqual(int(scores[0]["total_tokens"]), 200)
        with self.assertRaises(FileExistsError):
            c.export(self.root, self.plan, self.selected, "hash", done, out)
        done["pilot"][0]["answers"]["b2_baseline"].pop("seconds")
        with self.assertRaises(ValueError):
            c.export(self.root, self.plan, self.selected, "hash", done, self.root / "bad")

    def test_raw_reuse_export_and_baseline_audit(self):
        self.plan.update(reuse=True, methods=c.methods(False))
        old = {}
        done = {}
        for task in c.TASK_NAMES:
            old[task] = {}
            for head in c.HEADS:
                old[task][head + "_full"] = [dict(text="Paris", tokens=1, seconds=0.1)] * 100
        write(self.root / "reuse.json", old)
        for part, pairs in self.plan["jobs"].items():
            done[part] = []
            for pair in pairs:
                answers = {}
                for method in self.plan["methods"]:
                    answers[method] = dict(text="Paris", tokens=2, seconds=0.2)
                done[part].append(dict(id=pair, answers=answers))
        done["pilot"][0]["answers"]["b2_baseline"]["text"] = "Rome"
        out = self.root / "raw_report"
        c.export(self.root, self.plan, self.selected, "hash", done, out)
        check = json.loads((out / "provenance.json").read_text())["baseline_disagreements"]
        self.assertEqual(check, {"nq": [163], "triviaqa": []})
        with (out / "metrics.csv").open() as stream:
            scores = list(csv.DictReader(stream))
        self.assertEqual(len(scores), 16)
        for row in scores:
            if row["condition"] == "full":
                self.assertEqual(row["source"], "Task 08 raw")
                self.assertAlmostEqual(float(row["ms_per_answer"]), 100)
            else:
                self.assertEqual(row["source"], "Task 09")
