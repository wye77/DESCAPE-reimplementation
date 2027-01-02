"""Beta 0 Probe only. Same evaluators, prompts, judge snapshot and recovery rules as Tasks 11.1 and 11.2.

export    offline. Merge the GPU shards and compute EM, F1 and SoftEM with the original exporter.
selftest  offline. Re-score saved Released replies through this file and require identical results.
estimate  offline. Price the paid judging from the real answers.
qa/facts  PAID. TruthfulQA+FreshQA / FActScore, each with its own ledger and hard cap.
verify    offline. Replay the ledgers and compare every saved file.
"""

import argparse
import asyncio
import fcntl
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from contextlib import closing, redirect_stderr, redirect_stdout
from types import SimpleNamespace as NS
from unittest.mock import patch

import openai
from openai.types.chat import ChatCompletion

from bench08 import control
from bench10 import check as ck, final_fresh as ff, fullqa as qa
from bench10.checkpoint import publish
from bench112 import evidence, pipeline as pipe, run as frun, transport as tx

ROOT = ck.ROOT
NAME = "beta0"
BUNDLE = ROOT / "outputs/beta0full01"
FINAL = Path.home() / "DESCAPE-results/beta0full01/final01"
OUT = ROOT / "outputs/beta0_eval01"
CAPS = {"qa": 750_000_000, "facts": 1_750_000_000}  # nano-USD. Separate ledgers, so together never above $2.50
ORDER = ("released", "b2", "beam", "greedy")  # whose saved reply wins when several exist
PROBE = "ecc680c6b575bd93dbad2c732368c179a25e884b256dcb9cf84b8f0d782cc0f5"
STAGES = [f"truthfulqa-{NAME}-judge", f"freshqa-{NAME}-strict", f"freshqa-{NAME}-relaxed"]
need = qa.require


def dump(path, obj):
    publish(path, json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))


def export():
    plan, cases, digest = control.load(BUNDLE)
    need(plan["files"]["primary.pt"] == PROBE and plan["methods"] == ["b2"], "Wrong bundle")
    done = control.completed(BUNDLE, plan, digest)
    need(set(done) == set(plan["jobs"]), "Missing shards")
    FINAL.parent.mkdir(exist_ok=True)
    FINAL.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp) / "export"
        control.export(BUNDLE, plan, cases, done, tmp)
        for task in cases:
            data = ck.read(tmp / f"{task}-b2.json")
            data["method"] = NAME  # the frozen worker's slot is called b2; its weights are beta 0
            dump(FINAL / f"{task}-{NAME}.json", data)
        prov = ck.read(tmp / "provenance.json")
        prov["probe"] = dict(plan["primary"], sha256=PROBE, slot="b2", label=NAME)
        dump(FINAL / "provenance.json", prov)
    print("Exported", {t: len(c) for t, c in cases.items()})


def rows_for(task):
    """Same alignment checks as bench10.check.verify, for the beta 0 bundle."""
    plan, cases, digest = control.load(BUNDLE)
    data = ck.read(FINAL / f"{task}-{NAME}.json")
    need(
        plan["files"]["primary.pt"] == PROBE and data["method"] == NAME and data["plan"] == digest
        and data["config"] == plan["settings"] and data["dataset"] == plan["sources"][task],
        "Wrong generation provenance",
    )
    rows = data["results"]
    old = ck.verify(task, "released") if task in ck.RUNS else None
    need(len(rows) == len(cases[task]), "Incomplete predictions")
    for i, (row, case) in enumerate(zip(rows, cases[task])):
        need(row["idx"] == i and all(row[k] == v for k, v in case.items()), "Misaligned input")
        need(isinstance(row["prediction"], str) and row["prediction"].strip(), f"Empty prediction {task} {i}")
        need(old is None or all(old[i][k] == v for k, v in case.items()), "Different questions")
    return rows


def saved_qa(name):
    """Accepted replies to byte-identical requests from the same earlier stage type. Ledger opened read-only."""
    task, _, mode = name.split("-")
    inputs, _ = qa.load_inputs()
    out = {}
    with qa.readonly(qa.OUT / "full.sqlite") as db:
        for m in reversed(ORDER):
            stage = f"{task}-{m}-{mode}"
            out.update(db.execute("SELECT key,body FROM attempts WHERE stage=? AND accepted=1", (stage,)))
            out.update(inputs[stage][2])
    return out


def saved_facts():
    """The same for FActScore extraction and verification, including its pilot."""
    _, _, pilot, _ = pipe.inputs()
    out = {}
    with closing(sqlite3.connect((frun.OUT / "budget.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        for m in reversed(ORDER):
            for key, kind, rec, body in db.execute("SELECT key,kind,recovery,body FROM attempts WHERE method=? AND accepted=1", (m,)):
                out[NAME, key] = tx.parse(ChatCompletion.model_validate_json(body), kind, rec)
            out.update({(NAME, k): text for (who, k), text in pilot.items() if who == m})
    need(all(out.values()), "Damaged saved reply")
    return out


class Judge(qa.Judge):
    saved = {}

    def create(self, **params):
        body = self.saved.get(qa.request_key(params))
        if body is None:
            return super().create(**params)
        self.counts["reused"] += 1
        reply = ChatCompletion.model_validate_json(body)
        need(reply.model == qa.SNAPSHOT, "Unexpected cached snapshot")
        return reply


def available(api):
    """Free metadata lookup. Only a definite 'not found' blocks here; every reply's snapshot is checked anyway."""
    try:
        api.models.retrieve(qa.SNAPSHOT)
    except openai.NotFoundError:
        raise SystemExit(f"{qa.SNAPSHOT} is unavailable. Stopped. Nothing was spent and no other model is used.") from None
    except openai.AuthenticationError:
        raise SystemExit("The API key was rejected. Nothing was spent.") from None
    except openai.APIError as exc:
        print("Model lookup inconclusive:", type(exc).__name__)


def qa_stage(name, rows, db, api, pilot, saved=None):
    task, method, mode = name.split("-")
    client = Judge(name, pilot, db, api)
    client.saved = saved or {}
    result = qa.truth_results(rows, client, method) if task == "truthfulqa" else qa.fresh_results(client, rows, mode)
    need(len(result["results"]) == len(rows), "Incomplete results")
    for r, s in zip(rows, result["results"]):
        need(r["idx"] == s["idx"] and r["prediction"].strip() == s.get("prediction", s.get("response")).strip(), "Misaligned")
    result["reused"] = client.counts["reused"]
    return result


def fresh_recovery(result, name, db, api):
    """The Task 11.1 final pass: constrained verdict, three attempts, for replies that never graded the answer."""
    vals, mode = [], name.split("-")[2]
    for e in result["exceptions"]:
        job = ff.reconstruct(e, result["results"][e["idx"]])
        while True:
            rows = ff.history(db, job)
            good = [r for r in rows if r[2]]
            if good or len(rows) >= ff.LIMIT:
                break
            need(api is not None, "Missing recovery during offline verification")
            maximum = (len(json.dumps(job.params, ensure_ascii=False).encode()) + 1024) * 150 + 256 * 600
            with db:
                db.execute("BEGIN IMMEDIATE")
                spent = db.execute("SELECT COALESCE(SUM(amount),0) FROM attempts").fetchone()[0]
                need(spent + maximum <= qa.CAP, "Budget reached. No request sent.")
                ticket = db.execute("INSERT INTO attempts(stage,key,amount) VALUES(?,?,?)", (job.stage, job.key, maximum)).lastrowid
            try:
                reply = api.chat.completions.create(**job.params)
            except openai.APIError as exc:
                code = getattr(exc, "status_code", 0) or 0
                need(isinstance(exc, openai.APIConnectionError) or code in (408, 409, 429) or code >= 500, f"API error {code}")
                time.sleep(2 ** (len(rows) + 1))
                continue
            need(reply.usage is not None, "Missing usage")
            qa.settle(db, ticket, maximum, reply, ff.parse(reply) is not None)
        e.update(recovery_attempts=[r[0] for r in rows])
        if good:
            reply = ChatCompletion.model_validate_json(good[0][3])
            label = ff.parse(reply)
            e.update(status="recovered", rating=label)
            result["results"][e["idx"]].update(is_valid=True, rating=label, judge_output=reply.choices[0].message.content)
    vals = [int(r["rating"] == "TRUE") if r["is_valid"] else None for r in result["results"]]
    result["without_recovery"], result["bounds"] = result["bounds"], {mode: qa.bounds(vals)}
    b = result["bounds"][mode]
    point = None if b["missing"] else round(b["lower"], 6)
    result["summary"].update(valid_ratings=b["known"], invalid_count=b["missing"], true_count=b["passed"],
                             false_count=b["known"] - b["passed"], accuracy_on_total=point, accuracy_on_valid=point)
    return result


def identity(kind):
    files = [FINAL / f"{t}-{NAME}.json" for t in (("truthfulqa", "freshqa") if kind == "qa" else ("factscore",))]
    files += [Path(m.__file__) for m in ((qa, ff, qa.truthfulqa_eval, qa.freshqa_eval) if kind == "qa" else (pipe, tx, evidence))]
    files += [qa.OUT / "full.sqlite" if kind == "qa" else frun.OUT / "budget.sqlite"]  # source of reused replies
    return json.dumps(dict(kind=kind, cap=CAPS[kind], snapshot=qa.SNAPSHOT, date=qa.DATE, probe=PROBE,
                           files={p.name: ck.digest(p) for p in files}), sort_keys=True)


def save(path, obj, live):
    if path.exists():
        need(ck.read(path) == json.loads(json.dumps(obj)), "Saved result mismatch: " + path.name)
    else:
        need(live, "Missing file: " + path.name)
        dump(path, obj)


def run_qa(folder, db, api, live):
    saved = {name: saved_qa(name) for name in STAGES}  # before the stage list is extended
    with patch.object(qa, "CAP", CAPS["qa"]), patch.object(qa, "STAGES", qa.STAGES + STAGES):
        return judge_all(folder, db, api, live, saved)


def judge_all(folder, db, api, live, saved):
    out = {}
    for name in STAGES:
        rows = rows_for(name.split("-")[0])
        result = qa_stage(name, rows, db, api, {}, saved[name])
        if name.startswith("freshqa"):
            result = fresh_recovery(result, name, db, api)
        result.update(input_sha256=ck.digest(FINAL / f"{name.split('-')[0]}-{NAME}.json"), snapshot=qa.SNAPSHOT)
        save(folder / (name + ".json"), result, live)
        out[name] = dict(bounds=result["bounds"], exceptions=result["exceptions"])
        print(name, result["bounds"], "reused replies", result["reused"], flush=True)
    return out


async def run_facts(scorer, rows, db, api, workers, known, saved):
    coord = tx.Coordinator(db, api, workers, saved)
    todo = [r for r in rows if r["idx"] != evidence.EXCLUDED["idx"] and (api is None or r["idx"] not in known)]
    for start in range(0, len(todo), 8):
        part = await pipe.batch(scorer, coord, NAME, todo[start:start + 8])
        if api is None:
            need(all(known[r["idx"]] == r for r in part), "Offline replay mismatch")
        else:
            frun.store(db, NAME, part)
        if start % 40 == 0:
            print(start + len(part), "of", len(todo), tx.accounting(db), flush=True)
        retr = scorer.retrieval[pipe.facts.WIKI]
        retr.cache.clear(), retr.embed_cache.clear()


def finish_facts(folder, db, rows, live):
    tx.audit(db)
    saved = frun.records(db, NAME)
    excluded = dict(**evidence.EXCLUDED, status="unresolved", decisions=None, extract=[], verify=[])
    saved[excluded["idx"]] = excluded
    records = [saved[i] for i in range(500)]
    need(all(r["entity"] == s["entity"] for r, s in zip(records, rows)), "Misaligned results")
    result = pipe.aggregate(records)
    result.update(records=records, config=pipe.CONFIG, snapshot=tx.SNAPSHOT, input_sha256=ck.digest(FINAL / f"factscore-{NAME}.json"))
    save(folder / f"factscore-{NAME}-judge.json", result, live)
    print({k: result[k] for k in ("scored_only", "scored_only_raw", "scored_coverage")},
          "unresolved", [r["entity"] for r in records if r["status"] == "unresolved"], tx.accounting(db))


def paid(kind, live, workers):
    folder = OUT / kind
    tx.CAP = CAPS["facts"]
    if live:
        need(os.getenv("OPENAI_API_KEY"), "Export OPENAI_API_KEY first")
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = dict(api_key=os.getenv("OPENAI_API_KEY"), base_url="https://api.openai.com/v1", timeout=90, max_retries=0)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if kind == "qa":
            led = folder / "ledger"
            need(live or (led / "full.sqlite").exists(), "No ledger")
            with closing(qa.connect_run(led, identity("qa"))) as db:
                api = openai.OpenAI(**key) if live else None
                if live:
                    available(api)
                save(folder / "summary.json", run_qa(folder, db, api, live), live)
                print("Charged $%.5f" % (db.execute("SELECT COALESCE(SUM(amount),0) FROM attempts").fetchone()[0] / 1e9))
            return
        rows = rows_for("factscore")
        saved = saved_facts()  # also checks evidence, demonstrations and pilot integrity
        if live:
            available(openai.OpenAI(**key))
        with closing(tx.connect(folder / "budget.sqlite", identity("facts"), not live)) as db, pipe.engine() as scorer:
            async def go():
                if not live:
                    return await run_facts(scorer, rows, db, None, 1, frun.records(db, NAME), saved)
                async with openai.AsyncOpenAI(**key) as api:
                    await run_facts(scorer, rows, db, api, workers, frun.records(db, NAME), saved)
            asyncio.run(go())
            finish_facts(folder, db, rows, live)


def selftest(n):
    """Released replies, this file's code path, original ledgers opened read-only."""
    inputs, _ = qa.load_inputs()
    with qa.readonly(qa.OUT / "full.sqlite") as db, redirect_stderr(io.StringIO()):
        for name in ("truthfulqa-released-judge", "freshqa-released-strict", "freshqa-b2-strict"):
            rows, _, cache = inputs[name]
            result = qa_stage(name, rows, db, None, cache)
            path = qa.OUT
            if name.startswith("freshqa"):
                result, path = fresh_recovery(result, name, db, None), qa.OUT / ff.DEST
            saved = ck.read(path / (name + ".json"))
            need(result["results"] == saved["results"] and result["bounds"] == saved["bounds"], "Mismatch " + name)
            print("identical", name, result["bounds"], flush=True)
    rows, _, cache, _ = pipe.inputs()
    saved = ck.read(frun.OUT / "factscore-released-judge.json")["records"]
    with closing(sqlite3.connect((frun.OUT / "budget.sqlite").as_uri() + "?mode=ro", uri=True)) as db, pipe.engine() as scorer:
        part = asyncio.run(pipe.batch(scorer, tx.Coordinator(db, None, 1, cache), "released", rows["released"][:n]))
    need(part == saved[:n], "FActScore mismatch")
    print("identical FActScore records", n)


class Fake:
    """Counts request text and returns a valid reply. No network."""

    def __init__(self):
        self.chars = self.calls = 0
        self.chat = NS(completions=self)

    def create(self, **p):
        n = sum(len(m["content"]) for m in p["messages"])
        self.chars, self.calls = self.chars + n, self.calls + 1
        text = "5" if p["max_tokens"] == 5 else "evaluation: correct"
        return ChatCompletion.model_validate(dict(
            id="x", object="chat.completion", created=0, model=qa.SNAPSHOT,
            choices=[dict(index=0, finish_reason="stop", message=dict(role="assistant", content=text))],
            usage=dict(prompt_tokens=n // 8, completion_tokens=1, total_tokens=n // 8 + 1)))


def estimate():
    total = 0
    with closing(sqlite3.connect((qa.OUT / "full.sqlite").as_uri() + "?mode=ro", uri=True)) as led:
        for name in STAGES:
            task, _, mode = name.split("-")
            size = {}
            for m in (NAME, "released"):
                fake, rows = Fake(), rows_for(task) if m == NAME else ck.verify(task, m)
                with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                    with closing(qa.connect_run(Path(tmp) / "l", "x")) as db:
                        r = qa_stage(f"{task}-{m}-{mode}", rows, db, fake, {}, saved_qa(name) if m == NAME else None)
                need(next(iter(r["bounds"].values()))["known"] == len(rows), "Mock scoring")
                size[m] = fake
            amount, n = led.execute("SELECT SUM(amount)/1e9,COUNT(*) FROM attempts WHERE stage=?", (f"{task}-released-{mode}",)).fetchone()
            cost = amount / n * size[NAME].calls * (size[NAME].chars / size[NAME].calls) / (size["released"].chars / size["released"].calls)
            total += cost
            print(f"{name}: {size[NAME].calls} new requests, ${cost:.3f} (Released cost ${amount:.3f} for {n})", flush=True)
    rows, old = rows_for("factscore"), ck.verify("factscore", "released")
    pipe.os.environ["HF_HUB_OFFLINE"] = "1"
    with pipe.engine() as scorer:
        sets = []
        for group in (rows, old):
            ok = [r for r in group if r["idx"] != 271]
            sets.append({p for ps in pipe.collect(scorer, ok).values() for p in ps})
    saved = saved_facts()
    fresh = {p for p in sets[0] if (NAME, tx.fingerprint(tx.parameters("extract", p))) not in saved}
    tokens = [sum(r["tokens"] for r in g if r["idx"] != 271) for g in (rows, old)]
    with closing(sqlite3.connect((frun.OUT / "budget.sqlite").as_uri() + "?mode=ro", uri=True)) as led:
        costs = {k: (n, a) for k, n, a in led.execute("SELECT kind,COUNT(*),SUM(amount)/1e9 FROM attempts WHERE method='released' GROUP BY kind")}
        per = led.execute("SELECT SUM(amount)/1e9/SUM(accepted) FROM attempts WHERE kind='verify' AND method='released'").fetchone()[0]
    ext = costs["extract"][1] * len(fresh) / len(sets[1])
    facts = costs["verify"][0] * tokens[0] / tokens[1]
    total += ext + facts * per
    print(f"factscore: {len(fresh)} new extraction requests ({len(sets[0]) - len(fresh)} reused), ${ext:.3f}; at most about {facts:.0f} verifications, ${facts * per:.3f}")
    print(f"TOTAL ${total:.2f} without cache discounts. Hard caps: {({k: v / 1e9 for k, v in CAPS.items()})}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["export", "selftest", "estimate", "qa", "facts", "verify"])
    p.add_argument("--paid", action="store_true")
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    os.umask(0o077)
    if a.action not in ("qa", "facts"):
        os.environ["OPENAI_API_KEY"] = "offline"  # the author's evaluator only checks that it is set
    if a.action == "export":
        export()
    elif a.action == "selftest":
        selftest(24)
    elif a.action == "estimate":
        estimate()
    elif a.action == "verify":
        paid("qa", False, 1), paid("facts", False, 1)
    else:
        need(a.paid, "Paid stage. Requires --paid after the spending is approved.")
        paid(a.action, True, a.workers)


if __name__ == "__main__":
    main()
