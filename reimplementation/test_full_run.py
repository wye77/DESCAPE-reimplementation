"""Offline full-scale workflow tests with small random Qwen weights and temporary files."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import torch

from bench08 import prepare as benchmark
from bench08 import control
from bench08.worker import run
from chtc import full_run, plan, worker
from .ablation import LayerSpan
from .cached_collection import collect_cached_prompt
from .compact import read_json, write_json, write_shard, CompactDataset
from .probe import Probe
from .artifacts import RELEASED, needs
from .probe_dataset import collect_prompt
from .test_ablation import tiny_model
from .test_pipeline import local_tokenizer
from .train_probe import train, parse_args


class FullRunTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(os.chdir, Path.cwd())
        self.settings = read_json("chtc/full.json")

    def test_two_caches_match_recomputed_labels(self):
        model = tiny_model(depth=20)
        tokenizer = local_tokenizer()
        span = LayerSpan(12, 18)
        settings = dict(min_steps=8, max_steps=8, top_k=10)
        inputs = (model, tokenizer, "a b c", span, settings)
        expected = collect_prompt(*inputs)
        actual = collect_cached_prompt(*inputs)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        for block in model.model.layers:
            self.assertFalse(block._forward_hooks)
            self.assertFalse(block.mlp._forward_hooks)

    def test_resume_reproduces_uninterrupted_training(self):
        model = tiny_model()
        tokenizer = local_tokenizer()
        tokenizer.chat_template = "{{ messages[0]['content'] }} a"
        settings = dict(
            self.settings,
            num_samples=6,
            shard_size=3,
            min_steps=2,
            max_steps=3,
            span=[0, 1],
            dtype="torch.float32",
            batch_size=7,
            epochs=30,
            checkpoint_interval=10,
        )
        os.chdir(self.root)
        questions = [(str(i), "", 1) for i in range(6)]
        worker.prepare(settings, model, questions, "model", "data")
        frozen = read_json("plan.json")
        for index in range(2):
            folder = Path("out") / f"shard-{index:04d}"
            write_shard(folder, frozen, index, model, tokenizer, questions)
            with tarfile.open(folder.name + ".tar", "x") as archive:
                for file in folder.iterdir():
                    archive.add(file, arcname=file.name)
        with redirect_stdout(io.StringIO()):
            worker.execute("validate", settings, 0)
            dataset = CompactDataset(".")
            args = parse_args(
                [
                    "--dataset-path",
                    ".",
                    "--checkpoint-dir",
                    "original",
                    "--epochs",
                    "30",
                    "--batch-size",
                    "7",
                ]
            )
            train(args, dataset)
            # The first training slot receives archives only, without validation scratch.
            for index in range(2):
                path = Path(f"shard-{index:04d}")
                path.rename("validated-" + path.name)
            for epoch in (10, 20):
                with self.assertRaises(SystemExit) as exit_status:
                    worker.execute("train", settings, 0)
                self.assertEqual(exit_status.exception.code, 85)
                state = torch.load("resume.pt", weights_only=True)
                self.assertEqual(state["epoch"], epoch)
                self.assertFalse(Path("trained.tar").exists())
            worker.execute("train", settings, 0)
        with tarfile.open("trained.tar") as archive:
            logged = archive.extractfile("training/epochs.jsonl").read()
            self.assertEqual(logged, Path("original/epochs.jsonl").read_bytes())
            for name in ("best.pt", "last.pt"):
                original = torch.load(Path("original") / name, weights_only=True)
                resumed = torch.load(archive.extractfile("training/" + name), weights_only=True)
                for key, tensor in original["probe_state"].items():
                    self.assertTrue(torch.equal(tensor, resumed["probe_state"][key]))

    def test_projection_guard_and_archive_coverage(self):
        folder = self.root
        prompts = [dict(id=i, group=i) for i in range(100)]
        source = dict(settings=dict(shard_size=25, top_k=10), prompts=prompts)
        identifier = full_run.digest(source)
        receipt = dict(
            prompts=100,
            steps=4986,
            all_features_and_targets_aligned=True,
            nonfinite_count=0,
            collection={"settings": {"plan_id": identifier}},
        )
        write_json(folder / "plan.json", source)
        write_json(folder / "validation.json", receipt)
        for index, steps in enumerate([1200, 1200, 1200, 1386]):
            rows = prompts[index * 25 : (index + 1) * 25]
            manifest = dict(index=index, plan=identifier, prompts=rows, steps=steps)
            write_json(folder / "manifest.json", manifest)
            with tarfile.open(folder / f"shard-{index:04d}.tar", "x") as archive:
                archive.add(folder / "manifest.json", arcname="manifest.json")
        measured = full_run.project(folder, self.settings)
        self.assertEqual(
            measured["same_length_archive_bytes"], 30 * measured["mid01_archive_bytes"]
        )
        with patch.object(
            full_run.subprocess, "check_output", return_value="98000000 home\n2000000 staging"
        ):
            with self.assertRaises(ValueError):
                full_run.check_space(folder, measured["reserve_bytes"])
        with self.assertRaises(ValueError):
            full_run.verify_training_input(folder, source, {})

    def test_full_descriptions_resume_only_missing_shards(self):
        staging = self.root / "staging"
        staging.mkdir()
        (staging / "descape_inputs.tar").touch()
        (staging / "original.bin").touch()
        old = self.root / "prior" / "mid01"
        old.mkdir(parents=True)
        write_json(old / "experiment.json", {"num_samples": 100})
        for name in ("plan.json", "trained.tar", "responses.json", "validation.json"):
            (old / name).touch()
        (old / "table.ref").write_text("original.bin\n")
        folder = self.root / "new" / "full01"
        with redirect_stdout(io.StringIO()):
            plan.initialize(folder, "full", "mid01", staging, 20, source_folder=old)
        settings = read_json(folder / "experiment.json")
        self.assertEqual(settings["beta"], 2)
        self.assertTrue(settings["dual_cache"])
        self.assertEqual((folder / "table.ref").read_text(), "original.bin\n")
        write_json(folder / "plan.json", dict(settings=settings, prompts=list(range(3000))))
        (folder / "shard-0000.tar").touch()
        remaining = plan.render(folder, "collect", staging).read_text()
        self.assertNotIn("0 0000\n", remaining)
        self.assertIn("59 0059", remaining)
        with self.assertRaises(FileNotFoundError):
            plan.render(folder, "validate", staging)
        for index in range(1, 60):
            (folder / f"shard-{index:04d}.tar").touch()
        (folder / "validation.json").touch()
        submit = plan.render(folder, "train", staging).read_text()
        self.assertIn("checkpoint_exit_code = 85", submit)
        self.assertIn("transfer_checkpoint_files = resume.pt", submit)
        self.assertNotIn("descape_inputs.tar", submit)

    @needs(*RELEASED)
    def test_full_benchmark_handoff_and_primary_only(self):
        self.settings.update(run="test", model_revision="fixture", archive_bytes=1)
        settings = self.settings
        folder = self.root / "training"
        folder.mkdir()
        rows = []
        for epoch in range(1, 31):
            rows.append({"epoch": epoch, "spearman": 1 / (1 + abs(epoch - 17))})
        head = dict(
            collection=settings,
            validation_groups=[1],
            config=settings,
            metrics=rows[16],
            span=[12, 18],
            hidden_size=3584,
            probe_state=Probe(3584).state_dict(),
        )
        torch.save(head, folder / "best.pt")
        write_json(
            folder / "summary.json",
            dict(identity="abc", best=rows[16], best_sha256=control.sha(folder / "best.pt")),
        )
        with (folder / "epochs.jsonl").open("x") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        with tarfile.open(self.root / "trained.tar", "x") as archive:
            archive.add(folder, arcname="training")
        receipt = dict(
            collection=dict(settings=settings),
            identity="abc",
            validation_groups=[1],
            prompts=3000,
            steps=15000,
            candidate_pairs=150000,
            training_pairs=120000,
            validation_pairs=30000,
            all_features_and_targets_aligned=True,
            nonfinite_count=0,
        )
        write_json(self.root / "validation.json", receipt)
        bundle = self.root / "new"
        cases = {"nq": [dict(question="a", answers=["b"])]}
        benchmark.build(bundle, None, cases, {}, full_run=self.root, only_primary=True)
        new, _, _ = control.load(bundle)
        self.assertEqual(new["primary"]["epoch"], 17)
        self.assertEqual(new["methods"], ["b2"])
        self.assertEqual(control.sha(bundle / "primary.pt"), control.sha(folder / "best.pt"))
        receipt["identity"] = "wrong"
        write_json(self.root / "validation.json", receipt)
        with self.assertRaises(ValueError):
            benchmark.full_checkpoint(self.root)
        tiny = dict(
            config=dict(dropout=0.1),
            probe_state=Probe(16).state_dict(),
            hidden_size=16,
            span=[0, 1],
        )
        torch.save(tiny, self.root / "fixture.pt")
        with patch.object(control.TASKS["nq"], "max_length", 5):
            result = run(
                new,
                cases,
                "pilot",
                tiny_model(),
                local_tokenizer(),
                {"b2": self.root / "fixture.pt"},
            )
        self.assertEqual(list(result[0]["answers"]), ["b2"])
