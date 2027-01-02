"""Network-disabled tests using disposable copies of the original 11,336 attempts."""

import asyncio
import io
import json
import os
import shutil
import socket
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

from . import final_fresh as ff
from . import fullqa as qa
from .test_fullqa import reply
from reimplementation.artifacts import JUDGED, needs

ROOT = qa.OUT


def api(fn):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fn)))


def verdict(label="correct"):
    return reply(json.dumps({"evaluation": label}))


@needs(*JUDGED)
class RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (
            patch.object(
                socket.socket, "connect", side_effect=AssertionError("offline")
            ),
            patch.dict(os.environ, OPENAI_API_KEY="offline"),
        ):
            p.start()
            cls.addClassCleanup(p.stop)
        with qa.readonly(ROOT / "full.sqlite") as db:
            cls.jobs = ff.preflight(db)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.db = sqlite3.connect(self.folder / "full.sqlite")
        self.addCleanup(self.db.close)
        with qa.readonly(ROOT / "full.sqlite") as original:
            original.backup(self.db)
        with self.db:
            self.db.execute("DELETE FROM attempts WHERE id>?", (ff.BASE_ROWS,))
        for f in ROOT.glob("*.json"):
            shutil.copyfile(f, self.folder / f.name)
        p = patch.object(qa, "OUT", self.folder)
        p.start()
        self.addCleanup(p.stop)

    def test_scope_schema_and_prompts(self):
        self.assertEqual(len(self.jobs), 10)
        self.assertEqual(len({j.key for j in self.jobs}), 10)
        for j in self.jobs:
            r = qa.read(ROOT / (j.event["stage"] + ".json"))["results"][j.event["idx"]]
            self.assertIn(r["response"], j.params["messages"][-1]["content"])
            self.assertIn(r["question"], j.params["messages"][-1]["content"])
            self.assertEqual(j.params["model"], qa.SNAPSHOT)
            self.assertEqual(j.params["temperature"], 0)
            self.assertEqual(j.params["max_tokens"], 256)
            self.assertEqual(j.params["response_format"], ff.SCHEMA)
        for raw in (
            "correct",
            '{"evaluation":true}',
            '{"evaluation":"correct","x":1}',
            '{"evaluation":"correct","evaluation":"incorrect"}',
            '{"evaluation":"maybe"}',
        ):
            self.assertIsNone(ff.parse(reply(raw)))
        bad = verdict()
        bad.choices[0].finish_reason = "length"
        self.assertIsNone(ff.parse(bad))
        self.assertEqual(ff.parse(verdict("incorrect")), "FALSE")

    def test_concurrent_sdk_success_replay_and_metrics(self):
        active = peak = 0
        sent = set()

        async def handler(request):
            nonlocal active, peak
            key = qa.request_key(json.loads(request.content))
            self.assertNotIn(key, sent)
            sent.add(key)
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)
            active -= 1
            label = (
                "correct"
                if "Apply the supplied strict rubric"
                in json.loads(request.content)["messages"][-1]["content"]
                else "incorrect"
            )
            return httpx.Response(200, json=verdict(label).model_dump())

        async def run():
            async with openai.AsyncOpenAI(
                api_key="fixture",
                max_retries=0,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            ) as client:
                for _ in range(2):
                    await ff.execute(self.db, self.jobs, client)

        with redirect_stdout(io.StringIO()):
            asyncio.run(run())
            ff.finalize(self.db, self.jobs, True)
            ff.finalize(self.db, self.jobs, False)
        self.assertEqual(peak, 4)
        self.assertEqual(sent, {j.key for j in self.jobs})
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM attempts").fetchone()[0], 11346
        )
        dest = self.folder / ff.DEST
        report = qa.read(dest / "evaluation_report.json")
        self.assertTrue(report["complete"])
        self.assertEqual(report["fresh_known"], 4800)
        self.assertEqual(len(report["recovered"]), 11)
        self.assertEqual(report["scores"]["b2"]["strict"], 0.25)
        self.assertEqual(report["scores"]["b2"]["strict_only"], 13)
        self.assertEqual(
            report["without_recovery"]["freshqa-b2-strict"]["strict"]["missing"], 3
        )
        for stage in qa.STAGES:
            old = qa.read(ROOT / (stage + ".json"))
            new = qa.read(dest / (stage + ".json"))
            for left, right in zip(old["results"], new["results"]):
                if left.get("is_valid", True):
                    self.assertEqual(left, right)
                else:
                    self.assertEqual(left["response"], right["response"])
                    self.assertEqual(left["question"], right["question"])
        ff.verify_baseline(self.db)

    def test_rolling_rate_limit_and_resume(self):
        seen = []
        job = self.jobs[0]

        async def send(**params):
            seen.append(qa.request_key(params))
            if len(seen) == 1:
                resp = httpx.Response(
                    429,
                    request=httpx.Request("POST", "https://example.invalid"),
                    headers={"retry-after": "3"},
                )
                raise openai.RateLimitError("slow", response=resp, body=None)
            return verdict()

        clock = [0]

        async def sleep(seconds):
            clock[0] += seconds

        with patch.object(
            ff, "time", SimpleNamespace(monotonic=lambda: clock[0])
        ), patch.object(asyncio, "sleep", sleep):
            asyncio.run(ff.execute(self.db, [job], api(send)))
        self.assertGreaterEqual(clock[0], 3)
        self.assertEqual(seen, [job.key, job.key])
        r = self.db.execute(
            "select amount,inputs from attempts where id>11336 order by id"
        ).fetchall()
        self.assertTrue(r[0][0] > 0 and r[0][1] is None)
        self.assertEqual(r[1], (8700, 50))
        asyncio.run(ff.execute(self.db, [job], api(send)))
        self.assertEqual(len(seen), 2)

    def test_interrupted_reservation_and_malformed_limit(self):
        job = self.jobs[0]
        ff.reserve(self.db, job)
        calls = []

        async def send(**kw):
            calls.append(kw)
            return reply("no verdict")

        with patch.object(asyncio, "sleep"):
            for _ in range(2):
                asyncio.run(ff.execute(self.db, [job], api(send)))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(ff.history(self.db, job)), 3)

        async def valid(**kw):
            return verdict()

        with redirect_stdout(io.StringIO()):
            asyncio.run(ff.execute(self.db, self.jobs, api(valid)))
        report = ff.derive(self.db, self.jobs)["evaluation_report.json"]
        self.assertFalse(report["complete"])
        self.assertEqual(report["fresh_known"], 4799)
        self.assertIsNone(report["scores"]["greedy"]["strict"])
        self.assertEqual(report["unresolved"][0]["idx"], 282)
        self.assertEqual(report["bounds"][job.event["stage"]]["strict"]["total"], 600)

    def test_atomic_cap_and_integrity(self):
        first, second = self.jobs[:2]
        # Leave enough room for exactly one conservative reservation in this disposable database.
        reserve = ff.reserve(self.db, first)[1]
        with self.db:
            self.db.execute(
                "UPDATE attempts SET amount=amount+?-(select sum(amount) from attempts) WHERE id=1",
                (qa.CAP,),
            )
        with self.assertRaises(SystemExit):
            ff.verify_baseline(self.db)
        other = sqlite3.connect(self.folder / "full.sqlite")
        self.addCleanup(other.close)
        with self.assertRaisesRegex(SystemExit, "ceiling"):
            ff.reserve(other, second)
        self.assertGreater(reserve, 0)
        self.assertEqual(
            other.execute("SELECT sum(amount) FROM attempts").fetchone()[0], qa.CAP
        )

    def test_unexpected_model_stops(self):
        async def send(**kw):
            return reply('{"evaluation":"correct"}', "wrong-snapshot")

        with self.assertRaises(SystemExit):
            asyncio.run(ff.execute(self.db, self.jobs, api(send)))
        self.assertEqual(
            self.db.execute(
                "SELECT sum(accepted) FROM attempts WHERE id>11336"
            ).fetchone()[0],
            0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
