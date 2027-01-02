"""Paid commands rehearsed with a fake judge: no network, temporary folders, real answers."""
import asyncio, io, os, sqlite3, tempfile, unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from . import run as b
from reimplementation.artifacts import BETA0, SCORER, missing, needs


class Flaky(b.Fake):
    """Dies mid-run once, and never grades one FreshQA answer in the original format."""

    def __init__(self, stop=None):
        super().__init__()
        self.stop = stop
        self.models = NS(retrieve=lambda m: self.assert_model(m))

    def assert_model(self, m):
        assert m == "gpt-4o-mini-2024-07-18"

    def create(self, **p):
        if self.calls == self.stop:
            raise KeyboardInterrupt
        r = super().create(**p)
        text = p["messages"][-1]["content"]
        if "response_format" in p:
            r.choices[0].message.content = '{"evaluation":"incorrect"}'
        elif p["max_tokens"] == 256 and BAD in text:
            r.choices[0].message.content = "no verdict"
        return r


if not missing(BETA0):
    OLD = [b.ck.verify("freshqa", m) for m in b.ck.METHODS]
    ROW = next(i for i, r in enumerate(b.rows_for("freshqa")) if all(o[i]["prediction"] != r["prediction"] for o in OLD))
    BAD = b.rows_for("freshqa")[ROW]["prediction"].strip()


class AsyncFake:
    def __init__(self):
        self.calls, self.chat = 0, NS(completions=self)

    async def create(self, **p):
        self.calls += 1
        text = "- He is a person.\n- He was born." if p["max_tokens"] == 512 else "True"
        r = b.Fake().create(**p)
        r.choices[0].message.content = text
        return r


class PaidPath(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.tmp = Path(t.name)
        for c in (patch.object(b, "OUT", self.tmp), patch.dict(os.environ, OPENAI_API_KEY="offline"),
                  patch("time.sleep"), patch("socket.socket.connect", side_effect=AssertionError("network"))):
            c.start(); self.addCleanup(c.stop)

    def go(self, api, live=True):
        with patch.object(b.openai, "OpenAI", return_value=api), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            b.paid("qa", live, 1)

    @needs(*BETA0)
    def test_qa_interrupt_resume_verify_and_cap(self):
        with self.assertRaises(KeyboardInterrupt):
            self.go(Flaky(stop=500))
        second = Flaky(); self.go(second)
        rows = b.ck.read(self.tmp / "qa" / f"freshqa-{b.NAME}-strict.json")
        self.assertEqual(rows["results"][ROW]["rating"], "FALSE")
        self.assertEqual(rows["bounds"]["strict"]["known"], 600)
        # Every answer identical to a Released answer must keep that answer's saved verdict.
        old = b.ck.read(b.qa.OUT / "fresh-final-v1/freshqa-released-strict.json")["results"]
        same = [(x["rating"], y["rating"]) for x, y in zip(rows["results"], old) if x["response"] == y["response"]]
        self.assertGreater(len(same), 300)
        self.assertTrue(all(x == y for x, y in same))
        with closing(sqlite3.connect(self.tmp / "qa/ledger/full.sqlite")) as db:
            n = db.execute("SELECT COUNT(*) FROM attempts WHERE accepted=1").fetchone()[0]
            self.assertLess(second.calls, n - 490)  # accepted replies were not bought twice
        third = Flaky(); self.go(third); self.assertEqual(third.calls, 0)
        self.go(None, live=False)
        with patch.dict(b.CAPS, qa=1_000_000), patch.object(b, "OUT", self.tmp / "cap"):
            tiny = Flaky()
            with self.assertRaises(SystemExit):
                self.go(tiny)
            self.assertGreater(tiny.calls, 0)
            with closing(sqlite3.connect(self.tmp / "cap/qa/ledger/full.sqlite")) as db:
                self.assertLessEqual(db.execute("SELECT SUM(amount) FROM attempts").fetchone()[0], 1_000_000)

    @needs(*BETA0)
    def test_unavailable_model_stops_before_spending(self):
        api = Flaky()
        import httpx
        req = httpx.Request("GET", "https://api.openai.com")
        err = b.openai.NotFoundError("gone", response=httpx.Response(404, request=req), body=None)
        api.models = NS(retrieve=lambda m: (_ for _ in ()).throw(err))
        with self.assertRaises(SystemExit):
            self.go(api)
        self.assertEqual(api.calls, 0)
        # Retired between the lookup and the first request: one reservation, then stop.
        late = Flaky()
        late.create = lambda **p: (_ for _ in ()).throw(err)
        with patch.object(b, "OUT", self.tmp / "late"), self.assertRaises(SystemExit):
            self.go(late)
        # A different snapshot answering must also stop.
        other = Flaky()
        def swap(**p):
            reply = b.Fake.create(other, **p); reply.model = "gpt-4o-mini-2099-01-01"; return reply
        other.create = swap
        with patch.object(b, "OUT", self.tmp / "other"), self.assertRaises(SystemExit):
            self.go(other)
        self.assertEqual(other.calls, 1)

    def test_combined_cap(self):
        self.assertLessEqual(sum(b.CAPS.values()), 2_500_000_000)

    @needs(*BETA0, *SCORER, "outputs/task11_2")
    def test_facts_store_resume_replay_and_finish(self):
        rows = b.rows_for("factscore")
        b.tx.CAP = b.CAPS["facts"]
        with closing(b.tx.connect(self.tmp / "l.sqlite", "x")) as db, b.pipe.engine() as s, redirect_stdout(io.StringIO()):
            api, saved = AsyncFake(), b.saved_facts()
            for stop in (8, 16):  # second pass must only process the new eight
                before = api.calls
                asyncio.run(b.run_facts(s, rows[:stop], db, api, 4, b.frun.records(db, b.NAME), saved))
                self.assertGreater(api.calls, before)
            known = b.frun.records(db, b.NAME)
            self.assertEqual(list(known), list(range(16)))
            asyncio.run(b.run_facts(s, rows[:16], db, None, 1, known, saved))
            b.tx.audit(db)
        # The final report, fed the saved Released decisions, must give the saved Released score.
        old = b.ck.read(b.frun.OUT / "factscore-released-judge.json")
        (self.tmp / "m").mkdir()
        with closing(b.tx.connect(self.tmp / "m/m.sqlite", "x")) as db, redirect_stdout(io.StringIO()):
            b.frun.store(db, b.NAME, [r for r in old["records"] if r["idx"] != 271])
            b.finish_facts(self.tmp, db, rows, True)
        self.assertEqual(b.ck.read(self.tmp / f"factscore-{b.NAME}-judge.json")["scored_only"], old["scored_only"])


if __name__ == "__main__":
    unittest.main()
