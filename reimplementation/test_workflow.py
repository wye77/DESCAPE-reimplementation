"""Exercise the actual stage boundaries locally, with no scheduler or network."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest

import torch

from chtc import plan as planner
from chtc.storage import estimate, main as storage_main
from chtc.review import summarize
from unittest.mock import patch
from chtc.worker import generate, prepare, train_cached, unpack_shards
from .compact import read_json, write_json, write_shard
from .diagnostics import validate_dataset
from .test_ablation import tiny_model
from .test_pipeline import local_tokenizer


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.staging = self.root / "staging"
        self.staging.mkdir()
        self.archive = self.staging / "descape_inputs.tar"
        self.archive.write_bytes(b"synthetic archive placeholder")
        self.folder = self.root / "debug"

    def initialize(self):
        with redirect_stdout(io.StringIO()):
            planner.initialize(self.folder, "intermediate", None, self.staging, 20)
        config = read_json(self.folder / "experiment.json")
        table = self.staging / config["table_name"]
        return config, table

    def test_expansion_bound_and_archive_size_guard(self):
        config = self.root / "experiment.json"
        example = self.root / "small.bin"
        example.write_bytes(b"123456")
        with tarfile.open(self.archive, "w") as archive:
            archive.add(example, arcname=example.name)
        original = Path.cwd()
        self.addCleanup(os.chdir, original)
        os.chdir(self.staging)
        with patch("sys.argv", ["storage", str(config), "--check-tar"]):
            write_json(
                config, {"archive_bytes": self.archive.stat().st_size, "expanded_limit_bytes": 5}
            )
            with self.assertRaises(ValueError):
                storage_main()
            write_json(config, {"archive_bytes": 3, "expanded_limit_bytes": 20})
            with self.assertRaises(ValueError):
                storage_main()
            write_json(
                config, {"archive_bytes": self.archive.stat().st_size, "expanded_limit_bytes": 6}
            )
            with redirect_stdout(io.StringIO()):
                storage_main()

    def test_budget_and_resources(self):
        small = estimate(read_json("chtc/intermediate.json"))
        large = estimate(read_json("chtc/full.json"))
        self.assertEqual(small["max_pairs"], 64000)
        self.assertEqual(large["max_pairs"], 3840000)
        self.assertEqual(large["optimized_bytes"], 7740309504)
        self.assertEqual(large["legacy_bytes"], 110146560000)
        self.assertLess(large["staging_bytes"], 80 * 10**9)
        for settings in (small, large):
            for stage, bound in settings["scratch_bytes"].items():
                submit = Path("chtc", stage + ".sub").read_text()
                if stage in ("collect", "generate"):
                    self.assertIn("request_gpus = 1", submit)
                else:
                    self.assertNotIn("request_gpus", submit)
                for line in submit.splitlines():
                    if line.startswith("request_disk"):
                        self.assertGreaterEqual(int(line.split("=")[1].strip()[:-2]) * 10**9, bound)

    def test_no_full_run_without_review(self):
        with self.assertRaises(ValueError):
            planner.initialize(self.folder, "full", None, self.staging, 20)
        self.assertFalse(self.folder.exists())

    def test_descriptions_resume_only_missing_and_cpu_jobs_skip_model(self):
        config, table = self.initialize()
        prepare_job = planner.render(self.folder, "prepare", self.staging).read_text()
        self.assertIn("descape_inputs.tar", prepare_job)
        self.assertIn("embeddings.bin=", prepare_job)
        self.assertEqual(prepare_job.count("timing.json="), 1)
        table.write_bytes(b"local fixture")
        write_json(self.folder / "plan.json", {"settings": config, "prompts": list(range(100))})
        with self.assertRaises(FileExistsError):
            planner.render(self.folder, "prepare", self.staging)
        with self.assertRaises(FileNotFoundError):
            planner.render(self.folder, "validate", self.staging)
        for number in (0, 1, 3):
            (self.folder / f"shard-{number:04d}.tar").touch()
        job = planner.render(self.folder, "collect", self.staging).read_text()
        self.assertIn("2 0002", job)
        self.assertNotIn("1 0001", job)
        self.assertNotIn(table.name, job)
        (self.folder / "shard-0002.tar").touch()
        with self.assertRaises(ValueError):
            planner.render(self.folder, "collect", self.staging)
        for stage in ("validate", "train"):
            job = planner.render(self.folder, stage, self.staging).read_text()
            self.assertNotIn("descape_inputs.tar", job)
            self.assertIn(table.name, job)
            self.assertIn("shard-0003.tar", job)
            if stage == "validate":
                (self.folder / "validation.json").touch()
        (self.folder / "trained.tar").touch()
        generation = planner.render(self.folder, "generate", self.staging).read_text()
        self.assertIn("trained.tar", generation)
        self.assertNotIn("shard-0000.tar", generation)
        (self.folder / "responses.json").touch()
        with self.assertRaises(FileExistsError):
            planner.render(self.folder, "generate", self.staging)

    def test_full_reuses_existing_table_after_review_in_local_fixture(self):
        config, table = self.initialize()
        table.write_bytes(b"synthetic")
        for name in ("trained.tar", "validation.json", "responses.json"):
            (self.folder / name).touch()
        write_json(self.folder / "plan.json", {"settings": config, "prompts": []})
        folder = self.root / "later"
        with redirect_stdout(io.StringIO()):
            planner.initialize(folder, "full", self.folder.name, self.staging, 20)
        job = planner.render(folder, "prepare", self.staging).read_text()
        self.assertIn("reuse.json", job)
        self.assertNotIn("embeddings.bin=", job)
        self.assertEqual((folder / "table.ref").read_text().strip(), table.name)
        self.assertEqual(read_json(folder / "experiment.json")["num_samples"], 3000)

    def test_real_stage_archives_to_validation_training_and_decoding(self):
        model = tiny_model()
        tokenizer = local_tokenizer()
        tokenizer.chat_template = "{{ messages[0]['content'] }} a"
        questions = [("a", "", 1), ("b", "", 1), ("c", "", 1), ("d", "", 1)]
        config = read_json("chtc/intermediate.json")
        config.update(
            num_samples=4,
            shard_size=2,
            min_steps=2,
            max_steps=2,
            top_k=3,
            span=[0, 1],
            dtype="torch.float32",
            epochs=2,
            batch_size=4,
            prompt="a",
            max_new_tokens=2,
        )
        previous = Path.cwd()
        self.addCleanup(os.chdir, previous)
        os.chdir(self.root)
        prepare(config, model, questions, "model", "dataset")
        plan = read_json("plan.json")
        for index in range(2):
            name = f"shard-{index:04d}"
            source = self.root / "outgoing" / name
            write_shard(source, plan, index, model, tokenizer, plan["sampled_questions"])
            with tarfile.open(name + ".tar", "w") as archive:
                for path in sorted(source.iterdir()):
                    archive.add(path, arcname=path.name)
        unpack_shards()
        report = validate_dataset(".")
        write_json("validation.json", report)
        with redirect_stdout(io.StringIO()):
            train_cached(config)
        generate(model, tokenizer, plan)
        saved = read_json("responses.json")
        self.assertEqual(len(saved["results"]), 3)
        summary_stream = io.StringIO()
        with redirect_stdout(summary_stream):
            summarize(self.root)
        self.assertIn("Spearman", summary_stream.getvalue())
        self.assertEqual(saved["checkpoint"]["identity"], report["identity"])
        with tarfile.open("trained.tar") as archive:
            self.assertIn("training/epochs.jsonl", archive.getnames())
            self.assertIn("training/best.pt", archive.getnames())
        # Simulate a second generation sandbox without overwriting the first output.
        fresh = self.root / "mismatched"
        fresh.mkdir()
        os.link("trained.tar", fresh / "trained.tar")
        os.chdir(fresh)
        with self.assertRaisesRegex(ValueError, "different experiment"):
            generate(model, tokenizer, dict(plan, model_revision="other"))
