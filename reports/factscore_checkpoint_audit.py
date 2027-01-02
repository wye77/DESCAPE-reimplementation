"""Read-only checkpoint audit. Run as a module from the project root."""

import csv
import itertools
import io
import json
import math
import random
import sqlite3
import tarfile
import zipfile
from contextlib import closing
from types import SimpleNamespace

import numpy as np

from bench10.check import INPUT, METHODS, ROOT, digest, read
from bench112 import pipeline as pipe, run, transport as tx, evidence as ev

DEST = ROOT / "reports/factscore_audit"
PAPER = dict(greedy=40.7, beam=41.4, b2=40.8, released=40.8)
PAIRS = list(itertools.combinations(METHODS[::-1], 2))
PAIRS = [(b, a) if a == "released" and b == "b2" else (a, b) for a, b in PAIRS]


def validate(rows):
    root = ROOT / "outputs/extrafull02"
    plan = read(root / "plan.json")
    for name in ["primary.pt", "released.pt", "code.tar", "cases.json"]:
        assert digest(root / name) == plan["files"][name]
    assert digest(ROOT / "checkpoints/probe_qwen.pt") == plan["files"]["released.pt"]
    with tarfile.open(root / "code.tar") as tar:
        for f in [
            "descape/decoder.py",
            "descape/tasks.py",
            "bench08/worker.py",
            "generate.py",
            "reimplementation/generation.py",
        ]:
            assert tar.extractfile(f).read() == (ROOT / f).read_bytes(), f
    with zipfile.ZipFile(INPUT / "factscore-data.zip") as z:
        src = z.read("data/unlabeled/prompt_entities.txt")
        assert src == (INPUT / "prompt_entities.txt").read_bytes()
        subjects = src.decode().splitlines()
        random.Random(42).shuffle(subjects)
        assert subjects == [r["entity"] for r in rows["greedy"]]
        meta = [
            json.loads(line)
            for name in z.namelist()
            if name.endswith(".jsonl")
            for line in z.read(name).splitlines()
            if b"Francisco Urroz" in line
        ]
        assert len(meta) == 12 and all(
            r["topic"] == ev.URROZ and r["cat"] == ["very rare", "Latin America/Africa"]
            for r in meta
        )
    with closing(sqlite3.connect(ev.SUBSET.as_uri() + "?mode=ro", uri=True)) as db:
        assert {t for t, in db.execute("select title from documents")} == set(
            ev.eligible(subjects)
        )


def upstream(rows, records):
    # Use the pinned aggregation code. Substitute only completed fact decisions.
    official, _ = pipe.facts.import_scorer()
    by_topic = {r["entity"]: r["decisions"] for r in records}

    def lookup(topic, generation, facts, source, **kw):
        assert facts == [a["atom"] for a in by_topic[topic]]
        return 0 if kw else by_topic[topic]

    adapter = SimpleNamespace(
        model_name="retrieval+ChatGPT",
        retrieval={pipe.facts.WIKI: True},
        cost_estimate="consider_cache",
        _get_score=lookup,
        save_cache=lambda: None,
        print_cost_estimates=lambda *args, **kw: None,
    )
    scores = official.FactScorer.get_score(
        adapter,
        list(by_topic),
        [rows[r["idx"]]["prediction"] for r in records],
        atomic_facts=[[a["atom"] for a in d] for d in by_topic.values()],
        gamma=10,
    )
    assert scores.pop("decisions") == list(by_topic.values())
    assert all(math.isfinite(v) for v in scores.values())
    return scores


def compute(db, rows, pilot):
    tx.audit(db)
    saved = read(run.OUT / "summary.json")
    assert tx.accounting(db) == saved["accounting"]
    accepted = {
        (m, k): bool(rec)
        for m, k, rec in db.execute(
            "select method,key,recovery from attempts where accepted=1"
        )
    }
    assert not set(pilot).intersection(accepted)
    allkeys = {**accepted, **dict.fromkeys(pilot, False)}
    used = set()
    result = dict(
        accounting=saved["accounting"],
        excluded=saved["unresolved"],
        denominator=499,
        methods={},
        paired={},
    )
    table = [dict(index=r["idx"], entity=r["entity"]) for r in rows["greedy"]]
    for m in METHODS:
        export = read(run.OUT / f"factscore-{m}-judge.json")
        records = list(run.records(db, m).values())
        assert len(records) == 500 and records == export["records"]
        assert export["decisions"] == [r["decisions"] for r in records]
        assert export["config"] == pipe.CONFIG and export["snapshot"] == tx.SNAPSHOT
        for i, (r, g, t) in enumerate(zip(records, rows[m], table)):
            assert r["idx"] == i and r["entity"] == t["entity"] == g["entity"]
            t[m + "_tokens"] = g["tokens"]
            t[m + "_status"] = r["status"]
            if i == 271:
                assert r == dict(
                    **ev.EXCLUDED,
                    status="unresolved",
                    decisions=None,
                    extract=[],
                    verify=[],
                )
                continue
            d = r["decisions"]
            assert r["status"] == "scored" and d and len(d) == len(r["verify"])
            keys = [(m, k) for k in r["extract"] + r["verify"]]
            used.update(keys)
            assert all(type(a["is_supported"]) is bool for a in d)
            count = sum(a["is_supported"] for a in d)
            raw = count / len(d)
            t[m + "_supported"] = count
            t[m + "_facts"] = len(d)
            t[m + "_raw"] = raw
            t[m + "_score"] = raw * math.exp(min(0, 1 - 10 / len(d)))
            t[m + "_recovery"] = any(allkeys[k] for k in keys)
        valid = [r for r in records if r["status"] == "scored"]
        agg = upstream(rows[m], valid)
        selected = [t for t in table if t["index"] != 271]
        assert len(valid) == 499
        for field, key, target in [
            ("score", "score", "scored_only"),
            ("init_score", "raw", "scored_only_raw"),
        ]:
            assert export[field] is None
            assert np.isclose(
                agg[field],
                np.mean([t[m + "_" + key] for t in selected]),
                rtol=0,
                atol=1e-13,
            )
            assert abs(agg[field] - saved["scores"][m][target]) < 1e-13
        bounds = [(agg["score"] * 499 + i) / 500 for i in (0, 1)]
        assert np.allclose(
            bounds, export["full_denominator_bounds"], rtol=0, atol=1e-13
        )
        result["methods"][m] = dict(
            eligible_499=agg,
            full_500_bounds=bounds,
            paper_percent=PAPER[m],
            delta_pp=agg["score"] * 100 - PAPER[m],
            tokens=np.mean([t[m + "_tokens"] for t in selected]),
            short=sum(t[m + "_facts"] < 10 for t in selected),
            recoveries=sum(t[m + "_recovery"] for t in selected),
            total_facts=sum(t[m + "_facts"] for t in selected),
        )
    assert used == set(allkeys)
    values = []
    clean = np.array([not any(t[m + "_recovery"] for m in METHODS) for t in selected])
    result["no_recovery_topics"] = int(clean.sum())
    for a, b in PAIRS:
        label = a + "_minus_" + b
        for t in selected:
            t[label + "_pp"] = 100 * (t[a + "_score"] - t[b + "_score"])
        v = np.array([t[label + "_pp"] for t in selected])
        values.append(v)
        result["paired"][label] = dict(
            delta_pp=v.mean(),
            wins=int(sum(v > 0)),
            ties=int(sum(v == 0)),
            losses=int(sum(v < 0)),
            no_recovery_delta_pp=v[clean].mean(),
            identical_text=sum(
                rows[a][t["index"]]["prediction"] == rows[b][t["index"]]["prediction"]
                for t in selected
            ),
            full_500_bounds_pp=[(v.sum() + x) / 500 for x in (-100, 100)],
        )
    rng = np.random.default_rng(42)
    data = np.array(values).T
    draws = np.vstack(
        [
            data[rng.integers(0, len(data), (500, len(data)))].mean(axis=1)
            for _ in range(100)
        ]
    )
    result["bootstrap"] = dict(
        seed=42, draws=50000, unit="topic", interval="percentile 95%, marginal"
    )
    for entry, ci in zip(
        result["paired"].values(), np.percentile(draws, [2.5, 97.5], axis=0).T
    ):
        entry["ci95_pp"] = ci.tolist()
    return result, table


def main():
    rows, _, pilot, identity = pipe.inputs()
    validate(rows)
    with closing(tx.connect(run.OUT / "budget.sqlite", identity, readonly=True)) as db:
        result, table = compute(db, rows, pilot)
        variability = {}
        for a, b in PAIRS:
            shared = []
            for kind in ("extract", "verify"):
                pairs = db.execute(
                    """
                    SELECT a.body,b.body,a.recovery,b.recovery FROM attempts a JOIN attempts b ON a.key=b.key
                    WHERE a.method=? AND b.method=? AND a.accepted=1 AND b.accepted=1 AND a.kind=?""",
                    (a, b, kind),
                )
                matches = changes = 0
                for left, right, rl, rr in pairs:
                    x, y = [
                        tx.parse(tx.ChatCompletion.model_validate_json(raw), kind, rec)
                        for raw, rec in [(left, rl), (right, rr)]
                    ]
                    matches += 1
                    if kind == "verify":
                        x, y = x.lower().startswith("true"), y.lower().startswith(
                            "true"
                        )
                    changes += x != y
                shared.append(dict(kind=kind, shared=matches, different=changes))
            identical = [
                t
                for t in table
                if t["index"] != 271
                and rows[a][t["index"]]["prediction"]
                == rows[b][t["index"]]["prediction"]
            ]
            variability[a + "_minus_" + b] = dict(
                shared_full_run_keys=shared,
                identical_predictions=len(identical),
                different_scores=sum(
                    t[a + "_score"] != t[b + "_score"] for t in identical
                ),
            )
    DEST.mkdir(exist_ok=True)
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
    outputs = {
        "per_topic.csv": f.getvalue(),
        "aggregates.json": json.dumps(
            result, indent=2, ensure_ascii=False, allow_nan=False
        ),
        "variability.json": json.dumps(variability, indent=2),
    }
    for name, text in outputs.items():
        path = DEST / name
        if path.exists():
            assert path.read_bytes() == text.encode(), name
        else:
            with path.open("xb") as out:
                out.write(text.encode())
    print(
        "Verified all 2,000 checkpoint rows, four conditional scores and six paired comparisons."
    )


if __name__ == "__main__":
    main()
