"""Task 11.2 only. One asyncio loop owns all synchronous SQLite transactions."""

import asyncio
import hashlib
import json
import math
import re
import sqlite3
import time
from contextlib import closing
from email.utils import parsedate_to_datetime

import openai
from openai.types.chat import ChatCompletion
from .evidence import need
from bench10.check import MODEL

CAP = 8_000_000_000
SNAPSHOT = "gpt-4o-mini-2024-07-18"
LIMITS = {"extract": 512, "verify": 2048}
MAX_DISPATCH = 5
MAX_INVALID = 3


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def parameters(kind, prompt, recovery=False):
    p = dict(
        model=MODEL,
        messages=[dict(role="user", content=prompt.strip())],
        max_tokens=LIMITS[kind],
        temperature=0.7,
    )
    if recovery:
        key = "facts" if kind == "extract" else "supported"
        field = (
            {"type": "array", "items": {"type": "string"}}
            if kind == "extract"
            else {"type": "boolean"}
        )
        p.update(
            model=SNAPSHOT,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "factscore_" + kind,
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {key: field},
                        "required": [key],
                        "additionalProperties": False,
                    },
                },
            },
        )
    return p


def parse(reply, kind, recovery=False):
    need(reply.model == SNAPSHOT, "Unexpected model snapshot")
    if len(reply.choices) != 1:
        return None
    c = reply.choices[0]
    text = (c.message.content or "").strip()
    if (
        c.finish_reason != "stop"
        or c.message.refusal
        or c.message.tool_calls
        or not text
    ):
        return None
    if recovery:
        try:
            pairs = json.loads(text, object_pairs_hook=list)
        except ValueError:
            return None
        if (
            not isinstance(pairs, list)
            or len(pairs) != 1
            or not isinstance(pairs[0], tuple)
        ):
            return None
        key, val = pairs[0]
        if kind == "verify":
            return str(val) if key == "supported" and type(val) is bool else None
        if (
            key != "facts"
            or not isinstance(val, list)
            or not val
            or any(
                not isinstance(s, str) or not s.strip() or "- " in s or "\n" in s
                for s in val
            )
        ):
            return None
        text = "\n".join("- " + s.strip() for s in val)
    if kind == "extract":
        # Never let the upstream split("- ") parser silently convert prose to zero facts.
        if any(
            not line.startswith("- ") for line in text.splitlines() if line.strip()
        ) or any(not s.strip() for s in text.split("- ")[1:]):
            return None
    elif not re.match(r"^(true|false)\b", text, re.I) or (
        "true" in text.lower() and "false" in text.lower()
    ):
        return None
    return text


def connect(path, identity, readonly=False):
    if not path.exists():
        need(not readonly, "No full-run ledger")
        need(
            not any(p.name != "run.lock" for p in path.parent.iterdir()),
            "Unexpected files without ledger",
        )
        path.touch(mode=0o600, exist_ok=False)
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript(
                """
            CREATE TABLE config(identity TEXT);
            CREATE TABLE attempts(id INTEGER PRIMARY KEY, method TEXT,kind TEXT,key TEXT,wire TEXT,
              recovery INTEGER,amount INTEGER,inputs INTEGER,outputs INTEGER,cached INTEGER,
              body TEXT,accepted INTEGER DEFAULT 0,error TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE INDEX lookup ON attempts(method,key);
            CREATE INDEX charges ON attempts(amount);
            CREATE UNIQUE INDEX success ON attempts(method,key) WHERE accepted=1;
            CREATE TABLE results(method TEXT,idx INTEGER,body TEXT,PRIMARY KEY(method,idx));
            """
            )
            db.execute("INSERT INTO config VALUES(?)", (identity,))
    need(not path.is_symlink(), "Linked ledger")
    db = sqlite3.connect(
        path.as_uri() + ("?mode=ro" if readonly else "?mode=rw"), uri=True
    )
    if db.execute("SELECT identity FROM config").fetchall() != [(identity,)]:
        db.close()
        raise ValueError("Changed FActScore manifest. Do not reset the ledger.")
    return db


def cached(db, method, key, kind):
    row = db.execute(
        "SELECT body,recovery FROM attempts WHERE method=? AND key=? AND accepted=1",
        (method, key),
    ).fetchone()
    if row is None:
        return None
    result = parse(ChatCompletion.model_validate_json(row[0]), kind, row[1])
    need(result is not None, "Damaged accepted cache entry")
    return result


def reserve(db, method, kind, prompt):
    key = fingerprint(parameters(kind, prompt))
    with db:
        db.execute("BEGIN IMMEDIATE")
        n, bad, done = db.execute(
            """SELECT count(*),count(body)-coalesce(sum(accepted),0),sum(accepted)
            FROM attempts WHERE method=? AND key=?""",
            (method, key),
        ).fetchone()
        if done or bad >= MAX_INVALID or n >= MAX_DISPATCH:
            return None
        recovery = bad >= 2
        params = parameters(kind, prompt, recovery)
        # Keep the logical pilot key but pin its observed snapshot on the wire.
        params["model"] = SNAPSHOT
        maximum = (
            1024 + len(json.dumps(params, ensure_ascii=False).encode())
        ) * 150 + params["max_tokens"] * 600
        used = db.execute("SELECT coalesce(sum(amount),0) FROM attempts").fetchone()[0]
        need(
            used + maximum <= CAP,
            "FActScore ceiling reached. Preserve ledger and review.",
        )
        ticket = db.execute(
            """INSERT INTO attempts(method,kind,key,wire,recovery,amount)
            VALUES (?,?,?,?,?,?)""",
            (method, kind, key, fingerprint(params), int(recovery), maximum),
        ).lastrowid
    return ticket, maximum, params, recovery, n + 1


def settle(db, ticket, maximum, kind, recovery, reply):
    result = parse(reply, kind, recovery)
    u = reply.usage
    need(u is not None, "Missing usage. Reservation retained.")
    i, o = u.prompt_tokens, u.completion_tokens
    discount = getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0
    cost = i * 150 + o * 600
    need(
        0 <= discount <= i and 0 <= o <= LIMITS[kind] and cost <= maximum,
        "Token accounting mismatch",
    )
    with db:
        changed = db.execute(
            """UPDATE attempts SET amount=?,inputs=?,outputs=?,cached=?,body=?,accepted=?
            WHERE id=? AND body IS NULL AND error IS NULL""",
            (
                cost,
                i,
                o,
                discount,
                reply.model_dump_json(),
                int(result is not None),
                ticket,
            ),
        )
        need(changed.rowcount == 1, "Duplicate settlement")
    return result


def retry_delay(exc, n):
    delay = 2**n
    headers = getattr(getattr(exc, "response", None), "headers", {})
    for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1)):
        if key in headers:
            try:
                value = float(headers[key]) * scale
            except ValueError:
                try:
                    value = (
                        parsedate_to_datetime(headers[key]).timestamp() - time.time()
                    )
                except (ValueError, TypeError, OverflowError):
                    value = 60
            if math.isfinite(value):
                delay = max(delay, value)
    return delay


class Coordinator:
    def __init__(self, db, api, workers, pilot):
        need(1 <= workers <= 16, "Choose 1–16 workers")
        self.db, self.api, self.workers, self.pilot = db, api, workers, pilot
        self.cooldown = 0
        self.lock = asyncio.Lock()

    async def fill(self, method, kind, prompts):
        async with self.lock:
            return await self._fill(method, kind, prompts)

    async def _fill(self, method, kind, prompts):
        # Each logical request occurs once per batch. A single process lock covers
        # the run. Never await inside a reservation or settlement transaction.
        output = {}
        jobs = {}
        for p in prompts:
            key = fingerprint(parameters(kind, p))
            text = self.pilot.get((method, key))
            if text is None:
                text = cached(self.db, method, key, kind)
            if text is None:
                if self.api is None:
                    n, bad = self.db.execute(
                        "SELECT count(*), count(body) FROM attempts WHERE method=? AND key=?",
                        (method, key),
                    ).fetchone()
                    if n >= MAX_DISPATCH or bad >= MAX_INVALID:
                        continue
                jobs[key] = p
            else:
                output[p] = text
        need(not jobs or self.api is not None, "Cache miss during offline verification")
        queue = iter(jobs.values())
        errors = []

        async def worker():
            try:
                for prompt in queue:
                    while not errors:
                        while self.cooldown > time.monotonic():
                            await asyncio.sleep(self.cooldown - time.monotonic())
                        if errors:
                            return
                        item = reserve(self.db, method, kind, prompt)
                        if item is None:
                            break
                        ticket, maximum, params, recovery, n = item
                        try:
                            response = await self.api.chat.completions.create(**params)
                        except openai.APIError as exc:
                            code = getattr(exc, "status_code", 0) or 0
                            with self.db:
                                self.db.execute(
                                    "UPDATE attempts SET error=? WHERE id=?",
                                    (f"{type(exc).__name__} {code}", ticket),
                                )
                            if getattr(exc, "code", None) == "insufficient_quota":
                                raise ValueError(
                                    "Provider quota exhausted. Reservation retained."
                                ) from None
                            if not (
                                isinstance(exc, openai.APIConnectionError)
                                or code in (408, 409, 429)
                                or code >= 500
                            ):
                                raise ValueError(
                                    f"Provider error {code}. Reservation retained."
                                ) from None
                            delay = retry_delay(exc, n)
                            if code == 429:
                                self.cooldown = max(
                                    self.cooldown, time.monotonic() + delay
                                )
                            if n < MAX_DISPATCH:
                                await asyncio.sleep(delay)
                            continue
                        text = settle(
                            self.db, ticket, maximum, kind, recovery, response
                        )
                        if text is not None:
                            output[prompt] = text
                            break
                        print("Rejected malformed response", ticket, flush=True)
                        if not recovery:
                            await asyncio.sleep(2)
                    if errors:
                        return
            except Exception as exc:
                errors.append(exc)

        if jobs:
            await asyncio.gather(*(worker() for _ in range(self.workers)))
        if errors:
            raise errors[0]
        return output


def accounting(db):
    n, held, charge, cost, ok, recovered = db.execute(
        """SELECT count(*),count(*)-count(inputs),
    coalesce(sum(amount),0),coalesce(sum(CASE WHEN inputs IS NOT NULL THEN amount-cached*75 END),0),
    coalesce(sum(accepted),0),coalesce(sum(recovery*accepted),0) FROM attempts"""
    ).fetchone()
    return dict(
        attempts=n,
        unsettled=held,
        accepted=ok,
        structured=recovered,
        usage_usd=cost / 1e9,
        reserved_or_charged_usd=charge / 1e9,
        remaining_usd=(CAP - charge) / 1e9,
    )


def audit(db):
    """Check token charges and verdict classifications before resume/publication."""
    need(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "Invalid ledger")
    for k, rec, amount, i, o, discount, body, ok in db.execute(
        "SELECT kind,recovery,amount,inputs,outputs,cached,body,accepted FROM attempts"
    ):
        if body is None:
            need(not ok and i is None and amount > 0, "Invalid reservation")
            continue
        r = ChatCompletion.model_validate_json(body)
        u = r.usage
        need(
            u
            and u.prompt_tokens == i
            and u.completion_tokens == o
            and (getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0) == discount
            and amount == 150 * i + 600 * o
            and ok == (parse(r, k, rec) is not None),
            "Ledger mismatch",
        )
    need(accounting(db)["remaining_usd"] >= 0, "Budget exceeded")
