"""Separate Task 11.2 entry point. No downloads or paid calls by default."""

import argparse
import asyncio
from contextlib import closing
import fcntl
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

import openai

from bench10.check import METHODS, read
from bench10.checkpoint import publish
from . import pipeline as pipe, transport as tx
from .evidence import BASE, SUBSET, PILOT, GiB, need, EXCLUDED

OUT = BASE / "evaluation-v1"
BATCH = 8


def store(db, method, records):
    with db:
        for r in records:
            db.execute(
                "INSERT INTO results(method,idx,body) VALUES (?,?,?)",
                (method, r["idx"], json.dumps(r, ensure_ascii=False, allow_nan=False)),
            )


def records(db, method):
    return {
        i: json.loads(body)
        for i, body in db.execute(
            "SELECT idx,body FROM results WHERE method=? ORDER BY idx", (method,)
        )
    }


def status(db):
    print(json.dumps(tx.accounting(db), indent=2))
    for m in METHODS:
        done = records(db, m)
        print(
            m,
            len(done),
            "of 500 checkpointed,",
            sum(r["status"] == "unresolved" for r in done.values()),
            "unresolved",
        )


def deliver(path, obj, write):
    if path.exists():
        need(read(path) == obj, "Refusing to replace " + path.name)
    else:
        need(write, "Missing result " + path.name)
        publish(path, json.dumps(obj, allow_nan=False, ensure_ascii=False, indent=2))


async def process(scorer, rows, paired, coord, verify=False):
    db = coord.db
    for method in METHODS:
        known = records(db, method)
        excluded = dict(
            **EXCLUDED, status="unresolved", decisions=None, extract=[], verify=[]
        )
        fixed = paired[method] + [excluded]
        if not verify:
            missing = [r for r in fixed if r["idx"] not in known]
            store(db, method, missing)
        else:
            need(
                len(known) == len(rows[method]), "Incomplete checkpoints for " + method
            )
        for r in fixed:
            if r["idx"] in known:
                need(r == known[r["idx"]], "Changed pilot checkpoint")
        # On resume skip only rows whose entire extraction/verification batch committed.
        todo = [
            r
            for r in rows[method][2:]
            if r["idx"] != EXCLUDED["idx"] and (verify or r["idx"] not in known)
        ]
        for start in range(0, len(todo), BATCH):
            result = await pipe.batch(
                scorer, coord, method, todo[start : start + BATCH]
            )
            if verify:
                need(
                    all(known[r["idx"]] == r for r in result), "Offline replay mismatch"
                )
            else:
                store(db, method, result)
            if start % 40 == 0:
                print(
                    method,
                    start + len(result),
                    "of",
                    len(todo),
                    "remaining rows processed",
                    tx.accounting(db),
                    flush=True,
                )
            # Avoid retaining all article texts and vectors across 2,000 outputs.
            retr = scorer.retrieval[pipe.facts.WIKI]
            retr.cache.clear()
            retr.embed_cache.clear()


def report(db, rows, manifest, write):
    tx.audit(db)
    summaries = {}
    unresolved = []
    for method in METHODS:
        saved = records(db, method)
        need(list(saved) == list(range(500)), "Missing biography")
        ordered = list(saved.values())
        need(
            all(
                r["entity"] == inputs["entity"] and r["idx"] == inputs["idx"]
                for r, inputs in zip(ordered, rows[method])
            ),
            "Misaligned results",
        )
        for r in ordered:
            if r["status"] == "unresolved":
                unresolved.append(
                    dict(
                        method=method,
                        index=r["idx"],
                        entity=r["entity"],
                        reason=r["reason"],
                    )
                )
        result = pipe.aggregate(ordered)
        summaries[method] = {k: v for k, v in result.items() if k != "decisions"}
        summaries[method].update(
            scored=sum(r["status"] == "scored" for r in ordered),
            no_facts=sum(r["status"] == "no_facts" for r in ordered),
            unresolved=sum(r["status"] == "unresolved" for r in ordered),
        )
        result.update(
            config=pipe.CONFIG,
            snapshot=tx.SNAPSHOT,
            input_sha256=manifest[method]["input"],
            evidence=manifest["evidence"],
            excluded=manifest["excluded"],
            records=ordered,
        )
        deliver(OUT / f"factscore-{method}-judge.json", result, write)
    recovered = [
        dict(method=m, kind=k, key=key, attempt=i)
        for i, m, k, key in db.execute(
            "SELECT id,method,kind,key FROM attempts WHERE recovery=1 AND accepted=1 ORDER BY id"
        )
    ]
    summary = dict(
        scores=summaries,
        unresolved=unresolved,
        structured_recoveries=recovered,
        pilot_reused=8,
        excluded=manifest["excluded"],
        accounting=tx.accounting(db),
    )
    deliver(OUT / "summary.json", summary, write)
    print(json.dumps(summaries, indent=2))
    need(
        len(unresolved) == len(METHODS)
        and all(u["index"] == EXCLUDED["idx"] for u in unresolved),
        "Unresolved rows retained. Incomplete method scores withheld.",
    )


async def live(scorer, rows, paired, db, workers, cache):
    async with openai.AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url="https://api.openai.com/v1",
        timeout=90,
        max_retries=0,
    ) as api:
        await process(scorer, rows, paired, tx.Coordinator(db, api, workers, cache))


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pilot", "check", "run", "status", "verify"])
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    parser.add_argument("--approve-usd", choices=["8.00"])
    args = parser.parse_args()
    dbfile = OUT / "budget.sqlite"
    if args.action == "status":
        need(dbfile.exists(), "No Task 11.2 ledger yet")
        with closing(sqlite3.connect(dbfile.as_uri() + "?mode=ro", uri=True)) as db:
            status(db)
        return
    pilot_only = args.action == "pilot"
    write = args.action == "run"
    if write:
        need(
            args.approve_usd == "8.00"
            and sys.prefix != sys.base_prefix
            and os.getenv("OPENAI_API_KEY"),
            "Run requires venv, exported OPENAI_API_KEY and --approve-usd 8.00",
        )
    need(shutil.disk_usage(BASE.parent).free > 2 * GiB, "Insufficient workspace")
    rows, pilots, cache, identity = pipe.inputs(pilot_only)
    manifest = json.loads(identity)
    if not pilot_only:
        print("Unresolved across all methods:", manifest["excluded"])
    with pipe.engine(PILOT if pilot_only else SUBSET) as scorer:
        paired = asyncio.run(pipe.replay(scorer, rows, pilots, cache))
        if args.action in ("pilot", "check"):
            return
        if write:
            OUT.mkdir(mode=0o700, exist_ok=True)
        need(not OUT.is_symlink(), "Refusing linked output folder")
        with (OUT / "run.lock").open("a" if write else "r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with closing(tx.connect(dbfile, identity, not write)) as db:
                try:
                    tx.audit(db)
                    if write:
                        asyncio.run(live(scorer, rows, paired, db, args.workers, cache))
                    else:
                        asyncio.run(
                            process(
                                scorer,
                                rows,
                                paired,
                                tx.Coordinator(db, None, 1, cache),
                                verify=True,
                            )
                        )
                    report(db, rows, manifest, write)
                finally:
                    status(db)


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
