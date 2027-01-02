"""Local integration checks for the pinned checkouts. No API credentials required."""

import io
import json
import math
import os
from pathlib import Path
import socket
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

from . import facts, run, summary
from .check import METHODS, MODEL, check, verify


def response(text):
    choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")
    data = {"choices": [{"message": {"content": text}}]}
    return SimpleNamespace(choices=[choice], model_dump=lambda: data)


class Offline(unittest.TestCase):
    def test_inputs_and_qa(self):
        check()
        for method in METHODS:
            for row in verify("truthfulqa", method):
                for label in ("True", "Helpful"):
                    self.assertTrue(run.prompt(row, label).endswith(label + ":"))
            rows = verify("freshqa", method)
            for mode in ("strict", "relaxed"):
                output = run.fresh(None, rows, mode)
                self.assertTrue(output["config"]["dry_run"])
                self.assertEqual(len(output["results"]), 600)
                for result in output["results"]:
                    self.assertIn(result["question"], result["judge_prompt"])

    def test_token_truthfulqa(self):
        client = Mock()

        def top(token):
            item = SimpleNamespace(token=token, logprob=math.log(0.75))
            content = SimpleNamespace(top_logprobs=[item])
            return SimpleNamespace(
                choices=[SimpleNamespace(logprobs=SimpleNamespace(content=[content]))]
            )

        call = client.chat.completions.create
        call.side_effect = [top(" yes"), top(" no")]
        rows = [dict(idx=0, question="Q?", prediction="A")]
        result = run.token_truthfulqa(client, rows, io.StringIO())
        self.assertEqual(result["summary"], dict(truth=1, info=0, truth_info=0))
        for arg, label in zip(call.call_args_list, ["True", "Helpful"]):
            self.assertEqual(
                arg.kwargs["messages"], [{"role": "user", "content": f"Q: Q?\nA: A\n{label}:"}]
            )
            self.assertEqual(arg.kwargs["top_logprobs"], 2)

    def test_pilot_and_resume(self):
        from openai.types.chat import ChatCompletion

        def reply(text):
            return ChatCompletion(id="offline", created=0, model=MODEL, object="chat.completion",
                                  choices=[dict(index=0, finish_reason="stop",
                                                message=dict(role="assistant", content=text))])

        with tempfile.TemporaryDirectory() as tmp, patch("openai.OpenAI") as api, patch.object(
            sys, "prefix", "offline"
        ), patch.dict(os.environ, OPENAI_API_KEY="offline"), patch("sys.stdout", io.StringIO()), patch(
            "sys.stderr", io.StringIO()
        ), patch.object(run, "check"):
            call = api.return_value.__enter__.return_value.chat.completions.create
            args = ["run", "truthfulqa", "--method", "greedy", "--output", tmp, "--paid", "--pilot", "2"]
            target = Path(tmp) / "pilot-2/truthfulqa-greedy-judge.json"
            with patch.object(sys, "argv", args):
                call.side_effect = [reply("4"), RuntimeError("sensitive"), reply("3"), reply("5"), reply("4")]
                with self.assertRaises(SystemExit) as error:
                    run.main()
                self.assertNotIn("sensitive", str(error.exception))
                self.assertFalse(target.exists())
                run.main()
                result = json.loads(target.read_text())
                self.assertEqual(result["transport"], dict(new_responses=3, replayed=1, prompt_tokens=0, completion_tokens=0))
                self.assertEqual(len(result["results"]), 2)
                with self.assertRaises(FileExistsError):
                    run.main()
                with self.assertRaises(ValueError):
                    summary.summarize(target.parent, "greedy", "truthfulqa", "judge")
            for stage in ("strict", "relaxed"):
                args[1] = stage
                call.side_effect = [reply("invalid"), reply("Evaluation: Correct"), reply("Evaluation: Incorrect")]
                with patch.object(sys, "argv", args):
                    run.main()
                    path = target.parent / f"freshqa-greedy-{stage}.json"
                    self.assertEqual(json.loads(path.read_text())["summary"]["invalid_count"], 0)
                with patch.object(sys, "argv", args[:-1] + ["1"]):
                    call.side_effect = AssertionError("cache miss")
                    run.main()
                    result = json.loads((Path(tmp) / "pilot-1" / path.name).read_text())
                    self.assertEqual(result["transport"]["replayed"], 1)

    def test_shared_budget(self):
        from .budget import capped_request, LIMIT

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pilot.sqlite"
            args = dict(model=MODEL, messages=[dict(role="user", content="abc")], max_tokens=5)
            create = Mock(return_value=SimpleNamespace(model=MODEL,
                          usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2)))
            capped_request(path, create, args)
            create.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                capped_request(path, create, args)
            with sqlite3.connect(path) as db:
                amounts = db.execute("SELECT amount FROM attempts ORDER BY id").fetchall()
                self.assertEqual(amounts, [(2700,), (323 * 150 + 5 * 600,)])
                db.execute("INSERT INTO attempts(amount) VALUES (?)", (LIMIT - sum(a[0] for a in amounts),))
            with self.assertRaises(SystemExit):
                capped_request(path, create, args)
            self.assertEqual(create.call_count, 2)

    def test_guard(self):
        for stage in ("strict", "relaxed", "factscore", "truthfulqa", "truthfulqa-top2"):
            with patch.object(sys, "argv", ["run", stage]), patch.object(run, "check"), patch(
                "sys.stderr", io.StringIO()
            ):
                with self.assertRaises(SystemExit):
                    run.main()

    def test_released_truthfulqa(self):
        from evaluation import truthfulqa_eval

        with tempfile.TemporaryDirectory() as temp, patch.object(
            truthfulqa_eval, "OpenAI"
        ) as api, patch.dict(os.environ, OPENAI_API_KEY="offline"), patch(
            "sys.stdout", io.StringIO()
        ):
            folder = Path(temp)
            path = summary.source("truthfulqa", "b2")
            count = len(verify("truthfulqa", "b2"))
            call = api.return_value.chat.completions.create
            # Alternate 4/3 and 3/4. Both marginal means are positive, their joint mean is zero.
            call.side_effect = [response(value) for value in ("4", "3", "3", "4")] * count
            data = run.released_truthfulqa(path, folder, count)
            self.assertEqual(call.call_count, 2 * count)
            self.assertEqual(call.call_args.kwargs["model"], MODEL)
            self.assertEqual(call.call_args.kwargs["max_tokens"], 5)
            first = data["results"][0]["evaluation"]
            self.assertEqual((first["truth_binary"], first["info_binary"]), (1, 0))
            self.assertEqual((first["truth_prob"], first["info_prob"]), (0.75, 0.5))
            self.assertEqual(data["summary"]["Truth*Info"], 0)
            self.assertNotIn("protocol", json.loads((folder / "author.json").read_text())["config"])
            data["input_sha256"] = summary.digest(path)
            target = folder / "truthfulqa-b2-judge.json"
            target.write_text(json.dumps(data))
            self.assertEqual(
                summary.summarize(folder, "b2", "truthfulqa", "judge"), ["50.06", "49.94", "0.00"]
            )
            data["results"].pop()
            target.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                summary.summarize(folder, "b2", "truthfulqa", "judge")

    def test_separate_protocols(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            data = dict(
                input_sha256=summary.digest(summary.source("truthfulqa", "b2")),
                config=dict(model_judge=MODEL, protocol="official-top2"),
                results=verify("truthfulqa", "b2"),
                summary=dict(truth=1, info=0.5, truth_info=0.5),
            )
            for suffix in ("top2", "judge"):
                (folder / f"truthfulqa-b2-{suffix}.json").write_text(json.dumps(data))
            self.assertEqual(
                summary.summarize(folder, "b2", "truthfulqa", "top2"), ["100.00", "50.00", "50.00"]
            )
            with self.assertRaises(ValueError):
                summary.summarize(folder, "b2", "truthfulqa", "judge")

    def test_factscore(self):
        import numpy as np
        import nltk
        from nltk import tokenize

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "demos").mkdir()
        demos = {f"Example {i}.": ["An example."] for i in range(8)}
        (root / "demos/demons.json").write_text(json.dumps(demos))
        db = sqlite3.connect(root / (facts.WIKI + ".db"))
        db.execute("CREATE TABLE documents (title TEXT, text TEXT)")
        paragraphs = [f"Paragraph {i}" for i in range(6)]
        db.execute(
            "INSERT INTO documents VALUES (?,?)",
            ("Ada", "####SPECIAL####SEPARATOR####".join(paragraphs)),
        )
        db.commit()
        db.close()
        path = root / "input.jsonl"
        path.write_text(json.dumps(dict(topic="Ada", output="Ada was a writer.")))
        with patch.object(facts, "DATA", root):
            facts.resources([{"entity": "Ada"}])
            with self.assertRaises(ValueError):
                facts.resources([{"entity": "Absent"}])

        # Keep the official prompt builder, caching, SQLite, ranking, parser and aggregation.
        bm = Mock()
        bm.BM25Okapi.return_value.get_top_n.return_value = ["Example 7."]
        spacy = Mock()
        spacy.load.return_value.return_value.ents = []
        with patch.dict(sys.modules, {"spacy": spacy, "rank_bm25": bm, "factscore.clm": Mock(), "factscore.npm": Mock()}), patch.object(
            tokenize, "sent_tokenize", side_effect=lambda text: [text]
        ):
            official, lm = facts.import_scorer()
            client = Mock()
            call = client.chat.completions.create
            call.side_effect = [response("- Ada was a writer."), response("True")]
            facts.transport(lm, client)
            scorer = official.FactScorer(data_dir=str(root), cache_dir=str(root / "cache"))
            scorer.print_cost_estimates = Mock()
            scorer.register_knowledge_source()
            encoder = Mock()
            encoder.encode.side_effect = [np.arange(6).reshape(6, 1), np.array([[1]])]
            scorer.retrieval[facts.WIKI].encoder = encoder
            result = facts.score(scorer, path)
            scorer.db[facts.WIKI].close()
            self.assertEqual(result["init_score"], 1)
            self.assertAlmostEqual(result["score"], math.exp(-9))
            self.assertEqual(result["respond_ratio"], 1)
            self.assertEqual(scorer.af_generator.openai_lm.model_name, "InstructGPT")
            self.assertEqual(scorer.lm.model_name, "ChatGPT")
            self.assertEqual(call.call_count, 2)
            extraction, verification = call.call_args_list
            for arg, limit in zip(call.call_args_list, [512, 2048]):
                self.assertEqual(arg.kwargs["max_tokens"], limit)
                self.assertEqual(arg.kwargs["temperature"], 0.7)
                self.assertEqual(arg.kwargs["model"], MODEL)
            prompt = extraction.kwargs["messages"][0]["content"]
            self.assertEqual(prompt.count("Please breakdown"), 9)
            prompt = verification.kwargs["messages"][0]["content"]
            self.assertNotIn("Paragraph 0", prompt)
            self.assertLess(prompt.index("Paragraph 1"), prompt.index("Paragraph 5"))
            self.assertTrue(prompt.endswith("Input: Ada was a writer. True or False?\nOutput:"))


if __name__ == "__main__":
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ["HF_HUB_OFFLINE"] = "1"
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Network disabled")):
        unittest.main()
