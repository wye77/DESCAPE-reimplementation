"""Local CPU fixtures for the two-stage controlled diagnostic workflow."""

from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import platform
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import scipy
import torch
import transformers

from chtc.worker import prepare, unpack_shards, train_cached
from reimplementation.compact import read_json, write_json, write_shard
from reimplementation.diagnostics import validate_dataset
from reimplementation.test_ablation import tiny_model
from reimplementation.test_pipeline import local_tokenizer
from .experiment import execute, validation_metrics
from . import plan


class DiagnosticTests(unittest.TestCase):
    def test_metrics_and_threshold_ties(self):
        scores = torch.tensor([3.0, 4.0, 5.0, 1.0, 1.0, 1.0])
        labels = torch.tensor([2.0, 3.0, 4.0, 1.0, 0.0, 2.0])
        values = validation_metrics(scores, labels, 3)
        self.assertAlmostEqual(values["within_step_spearman"], 1)
        self.assertEqual(values["undefined_steps"], 1)
        self.assertEqual(values["risk_fpr"], 0.25)
        self.assertEqual(values["bias"], 0.5)
        self.assertAlmostEqual(values["mae"], 5 / 6)
        values = validation_metrics(labels, torch.full_like(labels, 3), 3)
        for key in ("risk_fpr", "within_step_spearman", "spearman"):
            self.assertIsNone(values[key])

    def test_equal_step_weight_with_ties(self):
        labels = torch.tensor([1.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        scores = torch.tensor([1.0, 1.0, 2.0, 3.0, 2.0, 1.0])
        self.assertAlmostEqual(validation_metrics(scores, labels, 3)["within_step_spearman"], 0)
        with self.assertRaises(ValueError):
            validation_metrics(scores[:-1], labels[:-1], 3)
        scores[0] = float("inf")
        with self.assertRaises(ValueError):
            validation_metrics(scores, labels, 3)

    def test_original_profile_guards(self):
        settings = read_json("chtc/intermediate.json")
        settings.update(run="mid01", optimizer="AdamW", weight_decay=0.01, clip_norm=1.0)
        report = dict(training_pairs=40480, validation_pairs=9380)
        summary = {"best": {"epoch": 11}}
        plan.verify_mid01(settings, report, summary)
        for key in ("seed", "beta", "num_samples", "batch_size"):
            with self.assertRaises(ValueError):
                plan.verify_mid01(dict(settings, **{key: 999}), report, summary)

    def create_source(self):
        settings = read_json("chtc/intermediate.json")
        settings.update(
            num_samples=8,
            shard_size=2,
            top_k=3,
            min_steps=2,
            max_steps=2,
            batch_size=7,
            epochs=11,
            span=[0, 1],
            dtype="torch.float32",
            table_name="fixture.bin",
            torch=str(torch.__version__),
            python=platform.python_version(),
            transformers=transformers.__version__,
            scipy=scipy.__version__,
        )
        os.chdir(self.source)
        Path("code.tar").write_bytes(b"fixture")
        settings["expected_code"] = plan.sha(Path("code.tar"))
        Path("table.ref").write_text("fixture.bin\n")
        model = tiny_model()
        tokenizer = local_tokenizer()
        tokenizer.chat_template = "{{ messages[0]['content'] }} a"
        questions = [(str(index), "", 1) for index in range(8)]
        prepare(settings, model, questions, "fixture", "data")
        selected = read_json("plan.json")
        for i in range(4):
            name = f"shard-{i:04d}"
            outgoing = self.source / "out" / name
            write_shard(outgoing, selected, i, model, tokenizer, questions)
            with tarfile.open(name + ".tar", "x") as archive:
                for path in outgoing.iterdir():
                    archive.add(path, arcname=path.name)
        unpack_shards()
        write_json("validation.json", validate_dataset("."))
        train_cached(settings)
        shutil.copyfile("embeddings.bin", self.root / "fixture.bin")
        os.chdir(self.repo)

    def run_scratch(self, arm):
        scratch = self.root / arm
        scratch.mkdir()
        for name in read_json(self.folder / "experiment.json")["files"]:
            if arm == "replay" or name != "trained.tar":
                shutil.copyfile(self.source / name, scratch / name)
        shutil.copyfile(self.root / "fixture.bin", scratch / "embeddings.bin")
        shutil.copyfile(self.folder / "experiment.json", scratch / "experiment.json")
        if arm != "replay":
            shutil.copyfile(self.folder / "replay.json", scratch / "replay.json")
        os.chdir(scratch)
        execute(arm)
        os.chdir(self.repo)
        if arm == "replay":
            shutil.copyfile(scratch / "replay.json", self.folder / "replay-1.0.json")
        else:
            shutil.copyfile(scratch / "result.tar", self.folder / (arm + "-2.0.tar"))

    def test_end_to_end(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path.cwd()
        self.addCleanup(os.chdir, self.repo)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "mid01"
        self.source.mkdir()
        self.folder = self.root / "new"
        with redirect_stdout(io.StringIO()):
            self.create_source()
        original = plan.sha(self.source / "trained.tar")
        with patch.object(plan, "verify_mid01"):
            plan.initialize(self.folder, self.source, self.root)
        with self.assertRaises(FileExistsError):
            plan.initialize(self.folder, self.source, self.root)
        with self.assertRaises(ValueError):
            plan.render(self.folder, "train")
        self.run_scratch("replay")
        manifest = read_json(self.folder / "experiment.json")
        _, result = plan.reviewed_replay(self.folder, manifest)
        self.assertAlmostEqual(result["results"][0]["mean_effective_size"], 7, places=5)
        result["results"][-1]["mean_max_share"] += 0.1
        with self.assertRaises(ValueError):
            plan.check_replay(result, manifest)
        plan.render(self.folder, "train")
        for stage in ("replay", "train"):
            submit = (self.folder / (stage + ".sub")).read_text()
            self.assertNotIn("request_gpus", submit)
            self.assertNotIn("descape_inputs.tar", submit)
            self.assertIn("osdf:///chtc", submit)
            self.assertIn("shard-0003.tar", submit)
            self.assertEqual("trained.tar" in submit, stage == "replay")
        with tarfile.open(self.folder / "diagnostics.tar") as bundle:
            self.assertIn("reimplementation/task063/weight_replay.py", bundle.getnames())
        with redirect_stdout(io.StringIO()):
            for arm in plan.CONDITIONS:
                self.run_scratch(arm)
            plan.review(self.folder)
        self.assertEqual(len((self.folder / "comparison.csv").read_text().splitlines()), 16)
        for name in ("best.pt", "last.pt"):
            source = torch.load(self.source / "training" / name, weights_only=True)
            ablation = torch.load(self.root / "b2" / "training" / name, weights_only=True)
            self.assertEqual(source["metrics"]["epoch"], ablation["metrics"]["epoch"])
            for key, value in source["probe_state"].items():
                torch.testing.assert_close(value, ablation["probe_state"][key], rtol=0, atol=0)
        self.assertEqual(original, plan.sha(self.source / "trained.tar"))
        with self.assertRaises(FileExistsError):
            plan.render(self.folder, "train")
        (self.folder / "b0-3.0.tar").touch()
        with self.assertRaises(ValueError), redirect_stdout(io.StringIO()):
            plan.review(self.folder)
