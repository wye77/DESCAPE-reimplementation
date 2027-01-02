"""Offline tests, including real pilot replay and a synthetic full run."""

import asyncio
from contextlib import closing, redirect_stdout
import io, json, socket, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import httpx, openai
from . import evidence as ev, pipeline as pipe, transport as tx, run
from reimplementation.artifacts import FACTS, SCORER, needs


def reply(text="True", finish="stop", snapshot=tx.SNAPSHOT):
    return dict(
        id="mock",
        created=1,
        object="chat.completion",
        model=snapshot,
        choices=[
            dict(
                index=0,
                finish_reason=finish,
                message=dict(role="assistant", content=text),
            )
        ],
        usage=dict(
            prompt_tokens=50,
            completion_tokens=2,
            total_tokens=52,
            prompt_tokens_details=dict(cached_tokens=10),
        ),
    )


class Offline(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        net = patch.object(
            socket.socket, "connect", side_effect=AssertionError("network disabled")
        )
        net.start()
        self.addCleanup(net.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "budget.sqlite"
        self.db = tx.connect(self.path, "fixture")
        self.addCleanup(self.db.close)
        self.calls = []
        self.active = self.peak = 0
        self.responses = []

        async def handler(request):
            self.active += 1
            self.peak = max(self.active, self.peak)
            self.calls.append(json.loads(request.content))
            await asyncio.sleep(0)
            self.active -= 1
            return (
                self.responses.pop(0)
                if self.responses
                else httpx.Response(200, json=reply())
            )

        api = openai.AsyncOpenAI(
            api_key="offline",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        self.addAsyncCleanup(api.close)
        self.c = tx.Coordinator(self.db, api, 4, {})

    async def test_workers_cache_restart(self):
        jobs = [str(i) for i in range(26)]
        a, b = await asyncio.gather(
            *(self.c.fill("m", "verify", jobs * 2) for _ in range(2))
        )
        self.assertEqual((a, self.peak, len(self.calls)), (b, 4, 26))
        with closing(tx.connect(self.path, "fixture", True)) as db:
            self.assertEqual(
                a, await tx.Coordinator(db, None, 1, {}).fill("m", "verify", jobs)
            )
        self.c.workers = 2
        self.peak = 0
        await self.c.fill("other", "verify", jobs)
        self.assertEqual((self.peak, len(self.calls)), (2, 52))
        self.assertAlmostEqual(tx.accounting(self.db)["usage_usd"], 52 * 7950 / 1e9)
        with self.assertRaises(ValueError):
            tx.connect(self.path, "changed")

    async def test_recovery_and_exhaustion(self):
        with patch.object(asyncio, "sleep"):
            for kind, good, expected in [
                ("extract", '{"facts":["A.","B."]}', "- A.\n- B."),
                ("verify", '{"supported":false}', "False"),
            ]:
                self.responses = [
                    httpx.Response(200, json=reply(t)) for t in ("maybe", "no", good)
                ]
                self.assertEqual(await self.c.fill("m", kind, ["p"]), {"p": expected})
                self.assertEqual(self.calls[-3], self.calls[-2])
                self.assertEqual(self.calls[-1]["messages"], self.calls[-2]["messages"])
                self.assertTrue(
                    self.calls[-1]["response_format"]["json_schema"]["strict"]
                )
            self.responses = [
                httpx.Response(200, json=reply("True", "length")) for _ in range(3)
            ]
            self.assertEqual(await self.c.fill("m", "verify", ["bad"]), {})
            self.assertEqual(
                await self.c.fill("m", "verify", ["bad", "next"]), {"next": "True"}
            )
            self.assertEqual(
                await tx.Coordinator(self.db, None, 1, {}).fill("m", "verify", ["bad"]),
                {},
            )
            self.assertEqual(len(self.calls), 10)
            self.assertEqual(tx.accounting(self.db)["structured"], 2)

    async def test_rate_limit(self):
        clock = SimpleNamespace(now=0)

        async def wait(t):
            clock.now += t

        self.responses = [
            httpx.Response(
                429, json={"error": {"message": "slow"}}, headers={"Retry-After": "9"}
            )
        ]
        with patch.object(asyncio, "sleep", wait), patch.object(
            tx, "time", SimpleNamespace(monotonic=lambda: clock.now)
        ):
            await self.c.fill("m", "verify", ["x"])
        self.assertGreaterEqual(clock.now, 9)
        self.assertEqual(tx.accounting(self.db)["unsettled"], 1)
        self.assertEqual(len(self.calls), 2)

    async def test_budget_and_interruption(self):
        first = tx.reserve(self.db, "m", "verify", "x")
        with closing(tx.connect(self.path, "fixture")) as db, patch.object(
            tx, "CAP", first[1]
        ):
            with self.assertRaises(ValueError):
                tx.reserve(db, "m", "verify", "y")
            self.assertEqual(tx.accounting(db)["remaining_usd"], 0)
        await self.c.fill("m", "verify", ["x"])
        self.assertEqual(tx.accounting(self.db)["unsettled"], 1)
        for _ in range(5):
            self.assertIsNotNone(tx.reserve(self.db, "m", "verify", "z"))
        self.assertIsNone(tx.reserve(self.db, "m", "verify", "z"))

    async def test_snapshot_and_corruption(self):
        self.responses = [httpx.Response(200, json=reply(snapshot="replacement"))]
        with self.assertRaises(ValueError):
            await self.c.fill("m", "verify", ["q"])
        self.assertEqual(tx.accounting(self.db)["unsettled"], 1)
        await self.c.fill("m", "verify", ["q"])
        self.db.execute("UPDATE attempts SET body='{}' WHERE accepted=1")
        with self.assertRaises(ValueError):
            await self.c.fill("m", "verify", ["q"])

    def test_bounds(self):
        yes = dict(is_supported=True)
        r = pipe.aggregate(
            [
                dict(status="scored", decisions=[yes] * 10),
                dict(status="no_facts", decisions=None),
                dict(status="unresolved", decisions=None),
            ]
        )
        self.assertEqual(r["full_denominator_bounds"], [1 / 3, 1])
        self.assertIsNone(r["score"])
        self.assertEqual(r["scored_only"], 1)
        for bad in ['{"supported":1}', '{"supported":true,"supported":false}', "[]"]:
            self.assertIsNone(
                tx.parse(tx.ChatCompletion.model_validate(reply(bad)), "verify", True)
            )

    async def test_all_rows_resume_and_verify(self):
        rows = {
            m: [
                dict(idx=i, entity=ev.URROZ if i == 271 else str(i)) for i in range(500)
            ]
            for m in run.METHODS
        }

        def scored(r):
            return dict(**r, status="scored", decisions=[dict(is_supported=True)] * 10)

        paired = {m: list(map(scored, v[:2])) for m, v in rows.items()}
        seen = set()
        fail = True

        async def batch(s, c, m, items):
            nonlocal fail
            if fail and seen:
                fail = False
                raise InterruptedError
            for r in items:
                self.assertNotEqual(r["idx"], 271)
                self.assertNotIn((m, r["idx"]), seen)
                seen.add((m, r["idx"]))
            return list(map(scored, items))

        scorer = SimpleNamespace(
            retrieval={pipe.facts.WIKI: SimpleNamespace(cache={}, embed_cache={})}
        )
        manifest = dict(
            evidence="test",
            excluded=ev.EXCLUDED,
            **{m: dict(input="test") for m in rows}
        )
        with patch.object(run, "OUT", self.path.parent), patch.object(
            pipe, "batch", batch
        ), redirect_stdout(io.StringIO()):
            with self.assertRaises(InterruptedError):
                await run.process(scorer, rows, paired, self.c)
            await run.process(scorer, rows, paired, self.c)
            self.assertEqual(len(seen), 1988)
            run.report(self.db, rows, manifest, True)
            summary = json.loads((run.OUT / "summary.json").read_text())
            self.assertEqual(len(summary["unresolved"]), 4)
            for s in summary["scores"].values():
                self.assertEqual(s["full_denominator_bounds"], [499 / 500, 1])
            seen.clear()
            await run.process(scorer, rows, paired, self.c, True)
            run.report(self.db, rows, manifest, False)
            with self.assertRaises(ValueError):
                run.deliver(run.OUT / "summary.json", {}, True)

    async def test_tampered_ledger(self):
        await self.c.fill("m", "verify", ["test"])
        self.assertEqual(self.calls[0]["model"], tx.SNAPSHOT)
        tx.audit(self.db)
        self.db.execute("UPDATE attempts SET amount=0")
        with self.assertRaises(ValueError):
            tx.audit(self.db)

    @needs(*FACTS)
    def test_evidence_gate(self):
        names = ev.titles()
        self.assertEqual(names[271], ev.URROZ)
        with self.assertRaisesRegex(ValueError, "Missing/duplicate"):
            ev.inspect(ev.PILOT, names)
        with patch.object(pipe, "SUBSET", self.path.parent / "absent"):
            with self.assertRaisesRegex(ValueError, "evidence check"):
                pipe.inputs()
        with patch("sys.argv", ["runner", "run"]), self.assertRaisesRegex(
            ValueError, "approve-usd"
        ):
            run.main()

    async def test_concurrent_cap(self):
        with patch.object(tx, "CAP", 1500000):
            with self.assertRaisesRegex(ValueError, "ceiling"):
                await self.c.fill("m", "verify", ["a", "b", "c", "d"])
            self.assertEqual(len(self.calls), 1)
            self.assertEqual(tx.accounting(self.db)["accepted"], 1)
            tx.audit(self.db)

    @needs(*SCORER)
    def test_pilot(self):
        rows, pilots, cache, _ = pipe.inputs(True)
        self.assertEqual(len(ev.eligible(ev.titles())), 499)
        with pipe.engine(ev.PILOT) as scorer:
            result = asyncio.run(pipe.replay(scorer, rows, pilots, cache))
        self.assertEqual(sum(len(r["verify"]) for v in result.values() for r in v), 78)
