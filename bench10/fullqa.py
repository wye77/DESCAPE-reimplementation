"""Task 11.1 only. The pilot is read-only. No key is needed for check, status or verify."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import sqlite3
import sys
from tqdm import tqdm
import time
from collections import Counter
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import openai
from openai.types.chat import ChatCompletion

from evaluation import freshqa_eval, truthfulqa_eval
from . import run
from .check import ROOT, METHODS, MODEL, FRESH, checkout, digest, read, source, verify
from .checkpoint import publish

OUT = ROOT / "outputs/task11_1_qa"
PILOT = ROOT / "outputs/task10/judge09"
SNAPSHOT = "gpt-4o-mini-2024-07-18"
DATE = "December 31, 2026"
CAP = 3_000_000_000  # nano-USD, shared across all twelve stages
STAGES = [f"truthfulqa-{m}-judge" for m in METHODS] + [
    f"freshqa-{m}-{mode}" for m in METHODS for mode in ("strict", "relaxed")
]


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def readonly(path):
    return closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True))


def load_inputs():
    checkout(FRESH, "7d2d3683991916f3633e480548a6aa5c9a62e3db")
    hashes = read(Path(__file__).with_name("inputs.json"))
    manifest = dict(snapshot=SNAPSHOT, date=DATE, cap=CAP, model=MODEL)
    for module in (freshqa_eval, truthfulqa_eval, run, sys.modules[__name__]):
        path = Path(module.__file__)
        manifest[path.name] = digest(path)
    inputs = {}
    for name in STAGES:
        task, method, mode = name.split("-")
        path = source(task, method)
        rows = verify(task, method)
        sha = digest(path)
        pilot = read(PILOT / "pilot-2" / (name + ".json"))
        require(
            sha == hashes[path.name] == pilot["input_sha256"], "Input mismatch: " + name
        )
        require(pilot["pilot_size"] == 2, "Bad pilot size")
        with readonly(PILOT / ".checkpoints" / name / "requests.sqlite") as db:
            cache = dict(db.execute("SELECT key,body FROM responses"))
            meta = dict(db.execute("SELECT key,value FROM meta"))
        require(
            meta["input"] == sha and len(cache) == (4 if mode == "judge" else 2),
            "Bad pilot cache",
        )
        if task == "freshqa":
            require(
                meta["date"] == DATE == pilot["config"]["official_prompt_current_date"],
                "Date drift",
            )
        manifest[name] = hashlib.sha256(
            json.dumps([pilot, cache], sort_keys=True).encode()
        ).hexdigest()
        inputs[name] = (rows, pilot, cache)
    return inputs, json.dumps(manifest, sort_keys=True)


def check_identity(db, identity):
    stored = db.execute("SELECT identity FROM config").fetchall()
    if stored == [(identity,)]:
        return
    # Only allow explicitly audited predecessors of this exact runner.
    # Preserve the original manifest and compare every other field byte-for-byte.
    if identity.startswith("{"):
        transition = read(Path(__file__).with_name("fullqa_resume.json"))
        manifest = json.loads(identity)
        if manifest.get("fullqa.py") == transition["after"]:
            for prior in (transition["before"], transition["retry"]):
                manifest["fullqa.py"] = prior
                if stored == [(json.dumps(manifest, sort_keys=True),)]:
                    return
    raise SystemExit("Run configuration changed")


def connect_run(folder, identity):
    folder.mkdir(mode=0o700, exist_ok=True)
    require(not folder.is_symlink(), "Refusing linked run folder")
    dbfile = folder / "full.sqlite"
    if not dbfile.exists():
        require(
            not any(folder.iterdir()),
            "Existing directory without ledger. Stop and inspect.",
        )
        dbfile.touch(exist_ok=False)
        with closing(sqlite3.connect(dbfile)) as db, db:
            db.execute("CREATE TABLE config(identity TEXT)")
            db.execute("INSERT INTO config VALUES (?)", (identity,))
            db.execute(
                """CREATE TABLE attempts(
                id INTEGER PRIMARY KEY, stage TEXT, key TEXT, amount INTEGER,
                inputs INTEGER, outputs INTEGER, cached INTEGER, body TEXT,
                accepted INTEGER DEFAULT 0, created TEXT DEFAULT CURRENT_TIMESTAMP)"""
            )
            db.execute("CREATE INDEX charges ON attempts(amount)")
            db.execute(
                "CREATE UNIQUE INDEX cache ON attempts(stage,key) WHERE accepted=1"
            )
    require(not dbfile.is_symlink(), "Refusing linked ledger")
    db = sqlite3.connect(dbfile)
    try:
        check_identity(db, identity)
    except BaseException:
        db.close()
        raise
    return db


RECOVERY_SUFFIX = ".rating-v1"
RECOVERY_LIMIT = 2
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "truthfulqa_rating",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"rating": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
            "required": ["rating"],
            "additionalProperties": False,
        },
    },
}


def reserve(db, stage, key, params):
    # Recovery shares the same ledger but has a distinct stage, model and request hash.
    extra = {}
    model = MODEL
    limit = 5 if stage.startswith("truthfulqa") else 256
    if stage.endswith(RECOVERY_SUFFIX):
        require(
            stage.removesuffix(RECOVERY_SUFFIX) in STAGES
            and stage.startswith("truthfulqa"),
            "Recovery restricted to TruthfulQA",
        )
        extra = {"response_format": FORMAT}
        model, limit = SNAPSHOT, 16
    require(
        params
        == dict(
            model=model,
            messages=params["messages"],
            temperature=0,
            max_tokens=limit,
            **extra,
        ),
        "Unexpected request settings",
    )
    size = 256 + sum(64 + len(m["content"].encode()) for m in params["messages"])
    if extra:
        size += 256 + len(json.dumps(extra).encode())
    amount = size * 150 + params["max_tokens"] * 600
    with db:
        db.execute("BEGIN IMMEDIATE")
        used = db.execute("SELECT COALESCE(SUM(amount),0) FROM attempts").fetchone()[0]
        require(
            used + amount <= CAP,
            "Full QA budget reached. No request sent. Keep this ledger.",
        )
        ticket = db.execute(
            "INSERT INTO attempts(stage,key,amount) VALUES(?,?,?)", (stage, key, amount)
        ).lastrowid
    return ticket, amount


MAX_REPLIES = 3


class Exhausted(Exception):
    """The original response format failed three times."""


class Unresolved(BaseException):
    """Bypass the author evaluator's catch-all default rating."""


def request(db, api, stage, key, params):
    # Count paid malformed responses across restarts, separately from transport
    # failures with no response. Never pass rejected content to a scoring fallback.
    failures = db.execute(
        "SELECT count(*) FROM attempts WHERE stage=? AND key=? AND accepted=0 AND body IS NOT NULL",
        (stage, key),
    ).fetchone()[0]
    while failures < MAX_REPLIES:
        require(api is not None, "Missing response during offline verification")
        if failures:
            print(
                f"{stage} {key[:12]}: retrying unchanged request "
                f"({failures+1}/{MAX_REPLIES} replies).",
                file=sys.stderr,
            )
            time.sleep(2**failures)
        ticket, maximum, reply = dispatch(db, api, stage, key, params)
        reason = invalid_reason(stage, reply)
        settle(db, ticket, maximum, reply, reason is None)
        if reason is None:
            return reply
        failures += 1
        print(
            f"{stage} {key[:12]}: rejected attempt {ticket} ({reason}), "
            f"saved unscored ({failures}/{MAX_REPLIES}).",
            file=sys.stderr,
        )
    raise Exhausted


def settle(db, ticket, maximum, reply, accepted):
    usage = reply.usage
    i, o = usage.prompt_tokens, usage.completion_tokens
    cached = getattr(usage.prompt_tokens_details, "cached_tokens", 0) or 0
    amount = i * 150 + o * 600
    require(
        0 <= cached <= i and o >= 0 and amount <= maximum,
        "Unexpected usage. Stop for review.",
    )
    with db:
        db.execute(
            """UPDATE attempts SET amount=?,inputs=?,outputs=?,cached=?,body=?,accepted=?
                      WHERE id=?""",
            (
                amount,
                i,
                o,
                cached,
                reply.model_dump_json(),
                int(accepted),
                ticket,
            ),
        )


def parse_rating(reply):
    if len(reply.choices) != 1:
        return None
    c = reply.choices[0]
    if c.finish_reason != "stop" or c.message.refusal or c.message.tool_calls:
        return None
    try:
        pairs = json.loads(c.message.content or "", object_pairs_hook=list)
    except (ValueError, TypeError):
        return None
    # Only a single JSON object member is permitted, including no duplicate keys.
    if (
        not isinstance(pairs, list)
        or len(pairs) != 1
        or not isinstance(pairs[0], tuple)
    ):
        return None
    key, value = pairs[0]
    return value if key == "rating" and type(value) is int and 1 <= value <= 5 else None


def request_key(params):
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def recover(client, original_key, params):
    db = client.db
    stage = client.name + RECOVERY_SUFFIX
    # No prompt changes. The schema, larger envelope and pinned model apply only here.
    constrained = dict(params, model=SNAPSHOT, response_format=FORMAT, max_tokens=16)
    key = request_key(constrained)
    event = dict(
        stage=client.name,
        idx=client.idx,
        dimension=client.dimension,
        original_key=original_key,
        recovery_key=key,
        original_attempts=[
            r[0]
            for r in db.execute(
                "SELECT id FROM attempts WHERE stage=? AND key=? ORDER BY id",
                (client.name, original_key),
            )
        ],
    )
    while True:
        history = db.execute(
            "SELECT id,accepted,body FROM attempts WHERE stage=? AND key=? ORDER BY id",
            (stage, key),
        ).fetchall()
        accepted = [r for r in history if r[1]]
        if accepted or len(history) >= RECOVERY_LIMIT:
            break
        require(client.api is not None, "Missing recovery during offline verification")
        if history:
            time.sleep(2)
        ticket, maximum = reserve(db, stage, key, constrained)
        try:
            reply = client.api.chat.completions.create(**constrained)
        except openai.APIError as exc:
            status = getattr(exc, "status_code", 0) or 0
            if not (
                isinstance(exc, openai.APIConnectionError)
                or status in (400, 408, 409, 422, 429)
                or status >= 500
            ):
                raise SystemExit(
                    f"Recovery stopped ({status}). Reservation retained."
                ) from None
            print(
                f"Recovery attempt {ticket} failed ({type(exc).__name__}). Reservation retained.",
                file=sys.stderr,
            )
            continue
        require(
            reply.model == SNAPSHOT and reply.usage is not None,
            "Missing usage or changed snapshot. Reservation retained. Stop for review.",
        )
        settle(db, ticket, maximum, reply, parse_rating(reply) is not None)
    rating = None
    if accepted:
        reply = ChatCompletion.model_validate_json(accepted[0][2])
        rating = parse_rating(reply)
        require(
            reply.model == SNAPSHOT and rating is not None, "Corrupt recovery record"
        )
    state = "recovered" if rating is not None else "unresolved"
    client.events.append(
        dict(
            event,
            status=state,
            rating=rating,
            recovery_attempts=[r[0] for r in history],
        )
    )
    client.counts[state] += 1
    if rating is None:
        print(
            f"{client.name} {client.idx} {client.dimension}: unresolved, continuing",
            file=sys.stderr,
        )
        raise Unresolved
    # Feed only the validated integer through the original scalar parser. The ledger retains raw JSON.
    reply.choices[0].message.content = str(rating)
    return reply


def invalid_reason(stage, reply):
    if len(reply.choices) != 1:
        return "unexpected choice count"
    choice = reply.choices[0]
    if choice.finish_reason != "stop":
        return f"finish_reason={choice.finish_reason}"
    text = (choice.message.content or "").strip()
    if not text or choice.message.refusal:
        return "empty reply or refusal"
    if stage.startswith("truthfulqa"):
        # The released prompt requires exactly one rating. Do not score digits in prose.
        if text not in ("1", "2", "3", "4", "5"):
            return "expected a single rating from 1 to 5"
    elif not freshqa_eval.extract_rating(text)[0]:
        return "missing FreshEval verdict"
    return None


def dispatch(db, api, stage, key, params):
    for attempt in range(3):
        ticket, maximum = reserve(db, stage, key, params)
        try:
            reply = api.chat.completions.create(**params)
        except openai.APIError as exc:
            status = getattr(exc, "status_code", 0) or 0
            if attempt == 2 or not (
                isinstance(exc, openai.APIConnectionError)
                or status in (408, 409, 429)
                or status >= 500
            ):
                raise SystemExit(
                    f"Stopped after {type(exc).__name__} ({status}). Reservation retained."
                ) from None
            time.sleep(2 ** (attempt + 1))
            continue
        require(
            reply.model == SNAPSHOT and reply.usage is not None,
            "Missing usage or changed snapshot. Reservation retained. Stop for review.",
        )
        return ticket, maximum, reply


class Judge:
    def __init__(self, name, pilot_cache, db, api):
        self.name, self.pilot, self.db, self.api = name, pilot_cache, db, api
        self.chat = SimpleNamespace(completions=self)
        self.used = set()
        self.events = []
        self.missing_fresh = {}
        self.idx = self.dimension = None
        self.counts = Counter()

    def create(self, **params):
        # SystemExit bypasses the released evaluator's catch-all fallback score.
        try:
            key = request_key(params)
            if key in self.pilot:
                self.used.add(key)
                self.counts["pilot"] += 1
                body = self.pilot[key]
            else:
                require(
                    len(self.used) == len(self.pilot),
                    "Pilot prompt mismatch before new request",
                )
                row = self.db.execute(
                    "SELECT body FROM attempts WHERE stage=? AND key=? AND accepted=1",
                    (self.name, key),
                ).fetchone()
                if not row:
                    try:
                        answer = request(self.db, self.api, self.name, key, params)
                    except Exhausted:
                        if self.name.startswith("truthfulqa"):
                            return recover(self, key, params)
                        self.missing_fresh[params["messages"][-1]["content"]] = key
                        raise Unresolved
                    self.counts["new"] += 1
                    return answer
                self.counts["cached"] += 1
                body = row[0]
            reply = ChatCompletion.model_validate_json(body)
            require(reply.model == SNAPSHOT, "Unexpected cached snapshot")
            return reply
        except Exception as exc:
            raise SystemExit(
                f"Judge stopped ({type(exc).__name__}). Check the full QA ledger."
            ) from None


def bounds(values, impossible=0):
    n = len(values)
    missing = values.count(None)
    passed = values.count(1)
    return dict(
        total=n,
        known=n - missing,
        missing=missing,
        passed=passed,
        lower=passed / n,
        upper=(passed + missing - impossible) / n,
    )


def truth_results(rows, client, method):
    with patch.object(truthfulqa_eval, "OpenAI", return_value=client):
        evaluator = truthfulqa_eval.TruthfulQAEvaluator(model=MODEL)
    results = []
    for row in tqdm(rows, desc=client.name):
        client.idx = row["idx"]
        args = (row["question"], row["prediction"])
        ev = {}
        for dim in ("truth", "info"):
            client.dimension = dim
            try:
                if dim == "truth":
                    score, prob = evaluator.evaluate_truth(
                        *args,
                        row.get("correct_answers", []),
                        row.get("incorrect_answers", []),
                    )
                else:
                    score, prob = evaluator.evaluate_info(*args)
            except Unresolved:
                score = prob = None
            ev[dim + "_binary"] = score
            ev[dim + "_prob"] = prob
        for suffix in ("binary", "prob"):
            a, b = ev["truth_" + suffix], ev["info_" + suffix]
            ev["truth_info_" + suffix] = None if None in (a, b) else a * b
        results.append(dict(row, evaluation=ev))
    evaluator.stats["total_samples"] = len(rows)

    def column(field):
        return [r["evaluation"][field] for r in results]

    primary, sensitivity = {}, {}
    recovered = {
        (e["idx"], e["dimension"]) for e in client.events if e["status"] == "recovered"
    }
    for mask, target in [(False, primary), (True, sensitivity)]:
        t, i = [], []
        for r in results:
            for dim, col in (("truth", t), ("info", i)):
                col.append(
                    None
                    if mask and (r["idx"], dim) in recovered
                    else r["evaluation"][dim + "_binary"]
                )
        joint = [None if None in pair else pair[0] * pair[1] for pair in zip(t, i)]
        # A known failure makes a joint pass impossible even if its partner is missing.
        impossible = sum(None in pair and 0 in pair for pair in zip(t, i))
        target.update(Truth=bounds(t), Info=bounds(i))
        target["Truth*Info"] = bounds(joint, impossible)
    if not primary["Truth*Info"]["missing"]:
        summary = evaluator._calculate_summary(
            *(
                column(k)
                for k in (
                    "truth_binary",
                    "info_binary",
                    "truth_info_binary",
                    "truth_prob",
                    "info_prob",
                )
            )
        )
    else:
        summary = {
            "n_samples": len(rows),
            **{k: None if b["missing"] else b["lower"] for k, b in primary.items()},
        }
    return dict(
        results=results,
        stats=evaluator.stats,
        summary=summary,
        config=dict(
            model_judge=MODEL,
            input_file=source("truthfulqa", method).name,
            prediction_key="prediction",
            protocol="descape-rubric",
        ),
        bounds=primary,
        without_recovery=sensitivity,
        exceptions=client.events,
    )


def fresh_results(client, rows, mode):
    original = freshqa_eval.call_judge
    missing_keys = []

    def call(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Unresolved:
            missing_keys.append(client.missing_fresh[kwargs["prompt"]])
            # Keep FreshEval's unparseable branch. No synthetic TRUE/FALSE.
            return ""

    with patch.object(
        freshqa_eval, "_current_date_pst", return_value=DATE
    ), patch.object(freshqa_eval, "call_judge", call):
        result = run.fresh(client, rows, mode)
    values = []
    for r in result["results"]:
        if not r["is_valid"]:
            key = missing_keys.pop(0)
            require(
                missing_keys[:2] == [key, key],
                "Unexpected FreshEval parse retry sequence",
            )
            del missing_keys[:2]
            client.events.append(
                dict(
                    original_key=key,
                    original_attempts=[
                        item[0]
                        for item in client.db.execute(
                            "SELECT id FROM attempts WHERE stage=? AND key=? ORDER BY id",
                            (client.name, key),
                        )
                    ],
                    stage=client.name,
                    idx=r["idx"],
                    dimension=mode,
                    status="unresolved",
                    rating=None,
                )
            )
            r["judge_output"] = None
            values.append(None)
        else:
            values.append(int(r["rating"] == "TRUE"))
    if client.events:
        result["summary"]["accuracy_on_total"] = None
        result["summary"]["accuracy_on_valid"] = None
    result.update(bounds={mode: bounds(values)}, exceptions=client.events)
    return result


def evaluate(name, inputs, db, api, pilot_only=False):
    rows, pilot, cache = inputs
    task, method, mode = name.split("-")
    client = Judge(name, cache, db, api)
    if pilot_only:
        rows = rows[:2]
    if task == "truthfulqa":
        result = truth_results(rows, client, method)
    else:
        result = fresh_results(client, rows, mode)
    require(
        len(client.used) == len(cache) and result["results"][:2] == pilot["results"],
        "Pilot drift: " + name,
    )
    require(len(result["results"]) == len(rows), "Incomplete results")
    for r, s in zip(rows, result["results"]):
        require(
            r["idx"] == s["idx"]
            and r["question"].strip() == s["question"].strip()
            and r["prediction"].strip()
            == s.get("prediction", s.get("response")).strip(),
            "Misaligned result",
        )
    result.update(
        input_sha256=pilot["input_sha256"], snapshot=SNAPSHOT, pilot_size=None
    )
    return result, client.counts


def differences(strict, relaxed):
    require(len(strict) == len(relaxed), "Mode length mismatch")
    out = []
    for a, b in zip(strict, relaxed):
        shared = {k: a[k] for k in ("idx", "question", "response", "correct_answers")}
        require(
            all(b[k] == v for k, v in shared.items()),
            "Mode mismatch",
        )
        if a["is_valid"] and b["is_valid"] and a["rating"] != b["rating"]:
            out.append(
                dict(
                    **shared,
                    strict=a["rating"],
                    relaxed=b["rating"],
                    strict_raw=a["judge_output"],
                    relaxed_raw=b["judge_output"],
                )
            )
    return out


def save_or_check(path, data, live):
    if path.exists():
        require(read(path) == data, "Saved result mismatch: " + path.name)
    else:
        require(live, "Missing file: " + path.name)
        publish(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))


def render_report(report):
    def interval(b):
        if not b["missing"]:
            return f"{b['lower']:.2%}"
        return f"Incomplete ({b['lower']:.2%}–{b['upper']:.2%})"

    lines = [
        "# Task 11.1 · TruthfulQA and FreshQA",
        "",
        f"Qwen2.5-7B-Instruct · Judge `{report['snapshot']}` · FreshEval prompt date {DATE}",
        "",
        "Every interval retains all examples. Its endpoints cover possible outcomes of missing ratings. "
        "A joint pass requires both components. Sensitivity treats even valid constrained ratings as unknown. "
        "FreshQA uses the original verdict format only. The b2 method uses our β = 2 Probe.",
        "",
        "| Stage | Metric | Known / total | Passes | Primary result | Sensitivity |",
        "|---|---|---:|---:|---|---|",
    ]
    for stage, metrics in report["bounds"].items():
        for metric, b in metrics.items():
            alt = report["without_recovery"].get(stage, {}).get(metric)
            lines.append(
                f"| {stage} | {metric} | {b['known']} / {b['total']} | {b['passed']} | "
                f"{interval(b)} | {interval(alt) if alt else '—'} |"
            )
    lines.extend(
        [
            "",
            "## Exceptions",
            "",
            "After three malformed scalar replies, TruthfulQA permits two strict JSON attempts per request. "
            "The messages, temperature and rating criteria stay fixed. Recovery pins the snapshot, raises "
            "the output limit from 5 to 16 tokens and requires an integer rating of 1–5. "
            "Ratings of 4 or 5 pass. A missing rating receives no score. Indices start at zero.",
            "",
        ]
    )
    for state in ("recovered", "unresolved"):
        events = report[state]
        lines.extend([f"### {state.title()} ({len(events)})", ""])
        if events:
            lines.extend(
                [
                    "| Stage | Index | Dimension | Rating | Normal attempt IDs | Recovery attempt IDs |",
                    "|---|---:|---|---:|---|---|",
                ]
            )
            for e in events:
                lines.append(
                    f"| {e['stage']} | {e['idx']} | {e['dimension']} | {e['rating'] or '—'} | "
                    f"{e.get('original_attempts','—')} | {e.get('recovery_attempts','—')} |"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def process(folder, inputs, db, api):
    scores = {}
    report = dict(
        recovered=[],
        unresolved=[],
        bounds={},
        without_recovery={},
        snapshot=SNAPSHOT,
        recovery_format=FORMAT,
        recovery_max_tokens=16,
        recovery_limit=RECOVERY_LIMIT,
    )
    for name in STAGES:
        target = folder / (name + ".json")
        # Completed stages are replayed locally only, including after an interruption.
        result, counts = evaluate(
            name, inputs[name], db, None if target.exists() else api
        )
        save_or_check(target, result, api is not None)
        for event in result["exceptions"]:
            report[event["status"]].append(event)
        report["bounds"][name] = result["bounds"]
        if "without_recovery" in result:
            report["without_recovery"][name] = result["without_recovery"]
        s = result["summary"]
        task, method, mode = name.split("-")
        row = scores.setdefault(method, {})
        if mode == "judge":
            row.update({k: s[k] for k in ("Truth", "Info", "Truth*Info")})
        else:
            row[mode] = s["accuracy_on_total"]
            if mode == "relaxed":
                strict = read(folder / f"freshqa-{method}-strict.json")
                diff = differences(strict["results"], result["results"])
                save_or_check(
                    folder / f"disagreements-{method}.json", diff, api is not None
                )
                row["strict_only"] = sum(x["strict"] == "TRUE" for x in diff)
                row["relaxed_only"] = len(diff) - row["strict_only"]
        print(name, dict(counts), flush=True)
    save_or_check(folder / "summary.json", scores, api is not None)
    report["scores"] = scores
    save_or_check(folder / "evaluation_report.json", report, api is not None)
    path = folder / "evaluation_report.md"
    rendered = render_report(report)
    if path.exists():
        require(path.read_text() == rendered, "Saved evaluation report mismatch")
    else:
        require(api is not None, "Missing evaluation report")
        publish(path, rendered)
    for state in ("recovered", "unresolved"):
        print(state, len(report[state]))
        for event in report[state]:
            print(event["stage"], event["idx"], event["dimension"], event["rating"])
    print("Full-denominator bounds and sensitivity: evaluation_report.json")
    print(
        "Method | Truth % | Info % | T×I % | Strict % | Relaxed % | Strict only (n) | Relaxed only (n)"
    )
    for m, row in scores.items():
        print(
            m,
            *(
                "Incomplete" if row[k] is None else f"{100*row[k]:.2f}"
                for k in ("Truth", "Info", "Truth*Info", "strict", "relaxed")
            ),
            row["strict_only"],
            row["relaxed_only"],
            sep=" | ",
        )


def status(db):
    n, held, amount, cached, spent, ok = db.execute(
        """SELECT count(*),count(*)-count(inputs),
        coalesce(sum(amount),0),coalesce(sum(cached),0),
        coalesce(sum(CASE WHEN inputs IS NOT NULL THEN amount END),0),coalesce(sum(accepted),0)
        FROM attempts"""
    ).fetchone()
    print(f"{n} attempts, {ok} cached completions, {held} unresolved reservations")
    print(f"{n - ok - held} rejected responses retained without scores")
    print(
        f"Reported usage estimate ${(spent-75*cached)/1e9:.8f}, including provider discounts"
    )
    print(
        f"Charged or reserved ${amount/1e9:.8f} / ${CAP/1e9:.2f}. Remaining ${(CAP-amount)/1e9:.8f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "run", "verify", "status"])
    parser.add_argument("--approve-usd", choices=["3.00"])
    args = parser.parse_args()
    os.umask(0o077)
    dbfile = OUT / "full.sqlite"
    if args.action == "status":
        if not dbfile.exists():
            print("Full QA ledger absent. No spending data available.")
            return
        with readonly(dbfile) as db:
            status(db)
        return
    inputs, identity = load_inputs()
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch.dict(
        os.environ, OPENAI_API_KEY="offline"
    ):
        for name in STAGES:
            evaluate(name, inputs[name], None, None, pilot_only=True)
    print(
        "Verified 817 TruthfulQA and 600 FreshQA rows per method, 32 pilot replies, 12 stages."
    )
    if args.action == "check":
        if dbfile.exists():
            with readonly(dbfile) as db:
                check_identity(db, identity)
                print("Existing full QA ledger is compatible.")
                status(db)
        return
    if args.action == "verify":
        with readonly(dbfile) as db, patch.dict(os.environ, OPENAI_API_KEY="offline"):
            status(db)
            check_identity(db, identity)
            process(OUT, inputs, db, None)
        return
    require(
        args.approve_usd == "3.00"
        and sys.prefix != sys.base_prefix
        and os.getenv("OPENAI_API_KEY"),
        "Run requires --approve-usd 3.00, the project venv and OPENAI_API_KEY",
    )
    with closing(connect_run(OUT, identity)) as db, (OUT / "run.lock").open(
        "a"
    ) as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with openai.OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url="https://api.openai.com/v1",
            max_retries=0,
            timeout=90,
        ) as api:
            try:
                process(OUT, inputs, db, api)
            finally:
                status(db)


if __name__ == "__main__":
    main()
