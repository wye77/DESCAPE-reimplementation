"""Stage-local, durable replay of successful Chat Completions requests."""
import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from types import SimpleNamespace


@contextmanager
def journal(folder):
    import fcntl

    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(folder / "requests.sqlite")
        try:
            db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, body TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            yield db
        finally:
            db.close()


def publish(path, text):
    # Link a complete file without ever replacing an existing result.
    import tempfile

    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8") as tmp:
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


class CachedClient:
    def __init__(self, db, client, stage, ledger=None):
        self.ledger = ledger
        self.db, self.client, self.stage = db, client, stage
        self.chat = SimpleNamespace(completions=self)
        self.hits = self.calls = self.inputs = self.outputs = 0

    def create(self, **params):
        from openai.types.chat import ChatCompletion
        from evaluation.freshqa_eval import extract_rating

        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        try:
            row = self.db.execute("SELECT body FROM responses WHERE key=?", (key,)).fetchone()
            if row:
                self.hits += 1
                return ChatCompletion.model_validate_json(row[0])
            create = self.client.chat.completions.create
            if self.ledger is None:
                response = create(**params)
            else:
                from .budget import capped_request
                response = capped_request(self.ledger, create, params)
            self.calls += 1
            if response.usage:
                self.inputs += response.usage.prompt_tokens
                self.outputs += response.usage.completion_tokens
            choice = response.choices[0]
            text = choice.message.content or ""
            allowed = ("stop", "length") if params.get("logprobs") else ("stop",)
            if choice.finish_reason not in allowed or not text.strip():
                raise ValueError("Incomplete completion")
            if self.stage == "truthfulqa" and not any(c in "12345" for c in text):
                raise ValueError("Unparseable TruthfulQA rating")
            if self.stage in ("strict", "relaxed") and not extract_rating(text)[0]:
                return response  # Let FreshEval retry without replaying a parse failure.
            with self.db:
                self.db.execute("INSERT INTO responses VALUES (?,?)", (key, response.model_dump_json()))
            return response
        except Exception as exc:
            # The author catches Exception and silently assigns a fallback after failures.
            # Stop after SDK retries and suppress potentially sensitive provider error text.
            raise SystemExit(f"Judge stopped ({type(exc).__name__}). Resume with the same command.") from None
