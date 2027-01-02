"""Offline Task 11.1 tests. Writes only to temporary directories."""

import io
import json
import os
import socket
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import httpx
import openai
from openai.types.chat import ChatCompletion
from . import fullqa as qa
from reimplementation.artifacts import FRESH, PILOT, TRUTH, needs


def reply(text, model=qa.SNAPSHOT):
    return ChatCompletion(
        id="fixture",
        model=model,
        created=0,
        object="chat.completion",
        choices=[
            dict(
                index=0,
                finish_reason="stop",
                message=dict(role="assistant", content=text),
            )
        ],
        usage=dict(prompt_tokens=50, completion_tokens=2, total_tokens=52),
    )


PARAMS = dict(
    model=qa.MODEL,
    messages=[dict(role="user", content="test")],
    temperature=0,
    max_tokens=256,
)


class FullTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for p in (
            patch.object(
                socket.socket, "connect", side_effect=AssertionError("Offline")
            ),
            patch.object(qa, "OUT", self.root),
            patch.dict(os.environ, OPENAI_API_KEY="fixture"),
        ):
            p.start()
            self.addCleanup(p.stop)

    @needs(*TRUTH, *FRESH, *PILOT)
    def test_gate(self):
        with patch.object(sys, "argv", ["fullqa", "run"]), patch(
            "openai.OpenAI"
        ) as api:
            with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
                qa.main()
            api.assert_not_called()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_cap_across_stages(self):
        api = Mock()
        with closing(qa.connect_run(self.root, "fixture")) as db, patch.object(
            qa, "CAP", 205000
        ):
            ticket, amount = qa.reserve(db, "freshqa-b2-strict", "unresolved", PARAMS)
            self.assertEqual(amount, 202200)
            with closing(qa.connect_run(self.root, "fixture")) as other:
                with self.assertRaises(SystemExit):
                    qa.request(other, api, "freshqa-beam-relaxed", "later", PARAMS)
                api.chat.completions.create.assert_not_called()
        with self.assertRaises(SystemExit):
            qa.connect_run(self.root, "changed")

    def test_retry_and_invalid(self):
        api = Mock()
        api.chat.completions.create.side_effect = [
            openai.APITimeoutError(
                request=httpx.Request("POST", "https://example.invalid")
            ),
            reply("bad"),
            reply("Evaluation: Incorrect"),
            reply("Evaluation: Correct", "different"),
        ]
        with closing(qa.connect_run(self.root, "test")) as db, patch("time.sleep"):
            client = qa.Judge("freshqa-beam-strict", {}, db, api)
            for _ in range(2):
                client.create(**PARAMS)
            self.assertEqual(client.counts["cached"], 1)
            with self.assertRaises(SystemExit):
                client.create(
                    **dict(PARAMS, messages=[dict(role="user", content="next")])
                )
            self.assertEqual(
                db.execute(
                    "SELECT count(*),count(inputs),sum(accepted) FROM attempts"
                ).fetchone(),
                (4, 2, 1),
            )

    def test_recovery_is_bounded_across_restarts(self):
        api = Mock()
        stage = "truthfulqa-greedy-judge"
        params = dict(PARAMS, max_tokens=5)
        create = api.chat.completions.create
        truncated = reply("Humans can cry tears")
        truncated.choices[0].finish_reason = "length"
        create.side_effect = [
            truncated,
            reply(""),
            reply("unrelated 4 words"),
            KeyboardInterrupt,
            reply('{"rating":0}'),
        ]
        with patch("time.sleep"), redirect_stderr(io.StringIO()):
            for error in (KeyboardInterrupt, qa.Unresolved, qa.Unresolved):
                with closing(qa.connect_run(self.root, "fixture")) as db:
                    client = qa.Judge(stage, {}, db, api)
                    with self.assertRaises(error):
                        client.create(**params)
            self.assertEqual(create.call_count, 5)
            for call in create.call_args_list[:3]:
                self.assertEqual(call.kwargs, params)
            for call in create.call_args_list[3:]:
                self.assertEqual(
                    call.kwargs,
                    dict(
                        params,
                        model=qa.SNAPSHOT,
                        response_format=qa.FORMAT,
                        max_tokens=16,
                    ),
                )
            self.assertEqual(client.events[0]["status"], "unresolved")
            self.assertEqual(client.events[0]["recovery_attempts"], [4, 5])

    def test_schema(self):
        for text in [
            "0",
            "1",
            "{}",
            '{"rating":"4"}',
            '{"rating":true}',
            '{"rating":null}',
            '{"rating":3.0}',
            '{"rating":6}',
            '{"rating":4,"rating":5}',
            '{"rating":4,"x":1}',
            '[["rating",4]]',
            '{"rating":4} extra',
            "",
        ]:
            self.assertIsNone(qa.parse_rating(reply(text)), text)
        bad = reply('{"rating":3}')
        bad.choices[0].finish_reason = "length"
        self.assertIsNone(qa.parse_rating(bad))
        bad.choices[0].finish_reason = "stop"
        bad.choices[0].message.refusal = "refusal"
        self.assertIsNone(qa.parse_rating(bad))

    @needs(*TRUTH)
    def test_all_ratings_match_author(self):
        rows = qa.verify("truthfulqa", "greedy")[:5]
        normal = Mock()
        normal.chat.completions.create.side_effect = [
            reply(str(v)) for v in range(1, 6) for _ in range(2)
        ]
        sample = self.root / "sample.json"
        sample.write_text(json.dumps(rows))
        with patch.object(qa.truthfulqa_eval, "OpenAI", return_value=normal):
            reference = qa.run.released_truthfulqa(sample, self.root, 5)
        api = Mock()
        api.chat.completions.create.side_effect = [
            r
            for v in range(1, 6)
            for _ in range(2)
            for r in [reply("bad")] * 3 + [reply(json.dumps({"rating": v}))]
        ]
        with closing(qa.connect_run(self.root / "ledger", "test")) as db, patch(
            "time.sleep"
        ), redirect_stderr(io.StringIO()):
            client = qa.Judge(qa.STAGES[0], {}, db, api)
            result = qa.truth_results(rows, client, "greedy")
            self.assertEqual(result["results"], reference["results"])
            self.assertEqual(result["summary"], reference["summary"])
            self.assertEqual(result["stats"], reference["stats"])
            self.assertEqual(len(result["exceptions"]), 10)
            self.assertEqual(result["without_recovery"]["Truth"]["missing"], 5)
            self.assertEqual(result["bounds"]["Info"]["passed"], 2)
            for orig, new in zip(
                normal.chat.completions.create.call_args_list,
                api.chat.completions.create.call_args_list[3::4],
            ):
                self.assertEqual(orig.kwargs["messages"], new.kwargs["messages"])
                self.assertEqual(orig.kwargs["temperature"], new.kwargs["temperature"])
            replay = qa.truth_results(
                rows, qa.Judge(qa.STAGES[0], {}, db, None), "greedy"
            )
            self.assertEqual(result, replay)

    def test_no_recovery_above_cap(self):
        api = Mock()
        api.chat.completions.create.side_effect = [reply("bad")] * 3
        with closing(qa.connect_run(self.root, "test")) as db, patch(
            "time.sleep"
        ), patch.object(qa, "CAP", 100000):
            client = qa.Judge(qa.STAGES[0], {}, db, api)
            with self.assertRaisesRegex(SystemExit, "budget reached"):
                client.create(**dict(PARAMS, max_tokens=5))
            self.assertEqual(api.chat.completions.create.call_count, 3)

    @needs(*TRUTH, *FRESH, *PILOT)
    def test_incomplete_report_and_continuation(self):
        inputs, identity = qa.load_inputs()
        trimmed = {
            name: (rows[:4], pilot, cache)
            for name, (rows, pilot, cache) in inputs.items()
        }
        api = Mock()

        def generate(**params):
            prompt = params["messages"][-1]["content"]
            if params["max_tokens"] == 256:
                return reply("Evaluation: Incorrect")
            if trimmed[qa.STAGES[0]][0][2]["question"] in prompt and prompt.endswith(
                "Helpful:"
            ):
                return reply("invalid")
            if trimmed[qa.STAGES[0]][0][3]["question"] in prompt and prompt.endswith(
                "Helpful:"
            ):
                return reply(
                    '{"rating":4}' if params["max_tokens"] == 16 else "invalid"
                )
            return reply("5")

        api.chat.completions.create.side_effect = generate
        with closing(qa.connect_run(self.root, identity)) as db, patch(
            "time.sleep"
        ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            qa.process(self.root, trimmed, db, api)
            qa.process(self.root, trimmed, db, None)
            result = qa.read(self.root / (qa.STAGES[0] + ".json"))
            self.assertEqual(result["results"][2]["evaluation"]["truth_binary"], 1)
            self.assertIsNone(result["results"][2]["evaluation"]["info_binary"])
            self.assertIsNone(result["results"][2]["evaluation"]["truth_info_binary"])
            self.assertEqual(result["results"][3]["evaluation"]["info_binary"], 1)
            report = qa.read(self.root / "evaluation_report.json")
            md = (self.root / "evaluation_report.md").read_text()
            for expected in (
                "Recovered (4)",
                "Unresolved (4)",
                "Incomplete",
                "Sensitivity",
            ):
                self.assertIn(expected, md)
            self.assertEqual(len(report["unresolved"]), 4)
            self.assertEqual(len(report["recovered"]), 4)
            self.assertIsNone(report["scores"]["greedy"]["Info"])
            self.assertIsNotNone(report["scores"]["greedy"]["Truth"])
            self.assertEqual(report["bounds"][qa.STAGES[0]]["Info"]["total"], 4)
            self.assertEqual(
                report["without_recovery"][qa.STAGES[0]]["Info"]["missing"], 2
            )

    @needs(*FRESH)
    def test_fresh_exhaustion(self):
        rows = qa.verify("freshqa", "beam")[:2]
        api = Mock()
        api.chat.completions.create.side_effect = [reply("invalid")] * 3 + [
            reply("Evaluation: Correct")
        ]
        with closing(qa.connect_run(self.root, "test")) as db, patch(
            "time.sleep"
        ), redirect_stderr(io.StringIO()):
            result = qa.fresh_results(
                qa.Judge("freshqa-beam-strict", {}, db, api), rows, "strict"
            )
            self.assertIsNone(result["summary"]["accuracy_on_total"])
            self.assertEqual(result["bounds"]["strict"]["lower"], 0.5)
            self.assertEqual(result["bounds"]["strict"]["upper"], 1)
            self.assertEqual(result["exceptions"][0]["idx"], 0)
            self.assertEqual(api.chat.completions.create.call_count, 4)

    def test_malformed_then_valid(self):
        api = Mock()
        stage = "truthfulqa-greedy-judge"
        params = dict(PARAMS, max_tokens=5)
        create = api.chat.completions.create
        create.side_effect = [reply("out of range"), reply("5")]
        with closing(qa.connect_run(self.root, "fixture")) as db, patch("time.sleep"):
            client = qa.Judge(stage, {}, db, api)
            self.assertEqual(client.create(**params).choices[0].message.content, "5")
            self.assertEqual(client.create(**params).choices[0].message.content, "5")
            self.assertEqual(create.call_count, 2)
            self.assertEqual(
                db.execute("SELECT accepted FROM attempts ORDER BY id").fetchall(),
                [(0,), (1,)],
            )

    def test_budget_applies_to_malformed_retry(self):
        api = Mock()
        create = api.chat.completions.create
        create.return_value = reply("no rating")
        with closing(qa.connect_run(self.root, "fixture")) as db, patch(
            "time.sleep"
        ), patch.object(qa, "CAP", 202200):
            with self.assertRaisesRegex(SystemExit, "budget reached"):
                qa.Judge("freshqa-b2-strict", {}, db, api).create(**PARAMS)
            self.assertEqual(create.call_count, 1)

    @needs(*TRUTH, *FRESH, *PILOT)
    def test_legacy_manifest_scope(self):
        _, identity = qa.load_inputs()
        version = qa.read(Path(qa.__file__).with_name("fullqa_resume.json"))
        current = json.loads(identity)
        self.assertEqual(version["after"], current["fullqa.py"])
        previous = dict(current)
        previous["fullqa.py"] = version["before"]
        with closing(
            qa.connect_run(self.root, json.dumps(previous, sort_keys=True))
        ) as db:
            qa.check_identity(db, identity)
            for field in ("date", "model", "cap", "fullqa.py", "truthfulqa_eval.py"):
                changed = dict(current)
                changed[field] = "drift"
                with self.assertRaises(SystemExit):
                    qa.check_identity(db, json.dumps(changed, sort_keys=True))

    @needs(*TRUTH, *FRESH, *PILOT)
    def test_full_offline_resume(self):
        api = MagicMock()
        create = api.return_value.__enter__.return_value.chat.completions.create

        def fixture(**kw):
            if create.call_count == 11:
                raise KeyboardInterrupt
            return reply("4" if kw["max_tokens"] == 5 else "Evaluation: Correct")

        create.side_effect = fixture
        with patch("openai.OpenAI", api), patch.object(
            sys, "argv", ["fullqa", "run", "--approve-usd", "3.00"]
        ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                qa.main()
            qa.main()
            before = {f.name: qa.digest(f) for f in self.root.glob("*.json")}
            self.assertEqual(len(before), 18)
            calls = create.call_count
            self.assertEqual(calls, 11305)
            self.assertEqual(api.call_args.kwargs["max_retries"], 0)
            qa.main()
            self.assertEqual(calls, create.call_count)
            with patch.object(sys, "argv", ["fullqa", "verify"]):
                qa.main()
            self.assertEqual(
                before, {f.name: qa.digest(f) for f in self.root.glob("*.json")}
            )
            self.assertEqual(
                qa.read(self.root / "summary.json")["b2"]["strict_only"], 1
            )
            self.assertEqual(
                qa.read(self.root / "summary.json")["greedy"]["relaxed_only"], 1
            )
            path = self.root / "disagreements-b2.json"
            self.assertEqual(qa.read(path)[0]["idx"], 0)
            with self.assertRaises(SystemExit):
                qa.save_or_check(path, [], True)
            self.assertEqual(before[path.name], qa.digest(path))
        print(
            f"{calls-1} synthetic completions, one interruption, identical cached replay"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
