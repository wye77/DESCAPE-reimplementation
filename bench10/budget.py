"""Persistent pilot ledger. All amounts are integer nano-USD, shared across stages."""
import sqlite3
from contextlib import closing

from .check import MODEL

LIMIT = 100_000_000


def capped_request(path, create, params):
    if params["model"] != MODEL or params.get("n", 1) != 1:
        raise ValueError("Unexpected pilot pricing")
    # Count every UTF-8 byte as a token and reserve extra room for chat framing.
    size = 256 + sum(64 + len(m["content"].encode()) for m in params["messages"])
    reserve = size * 150 + params["max_tokens"] * 600
    with closing(sqlite3.connect(path)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS attempts
                      (id INTEGER PRIMARY KEY, amount INTEGER, inputs INTEGER, outputs INTEGER,
                       cached INTEGER, model TEXT)""")
        with db:
            db.execute("BEGIN IMMEDIATE")
            used = db.execute("SELECT COALESCE(SUM(amount),0) FROM attempts").fetchone()[0]
            if used + reserve > LIMIT:
                raise SystemExit("Pilot budget reached. No further request sent.")
            ticket = db.execute("INSERT INTO attempts(amount) VALUES (?)", (reserve,)).lastrowid
        # A timeout or crash keeps the full reservation. Never retry outside the ledger.
        answer = create(**params)
        usage = answer.usage
        if usage is not None:
            inputs, outputs = usage.prompt_tokens, usage.completion_tokens
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            charge = inputs * 150 + outputs * 600
            with db:
                db.execute("UPDATE attempts SET amount=?, inputs=?, outputs=?, cached=?, model=? WHERE id=?",
                           (charge, inputs, outputs, cached, answer.model, ticket))
            if charge > reserve:
                raise SystemExit("Unexpected provider token count. Review ledger before continuing.")
        return answer
