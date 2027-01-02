"""Two-row wiring test with real CPU retrieval and synthetic judge responses only."""
import io
import json
import os
import socket
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken
from openai.types.chat import ChatCompletion

from . import run
from .check import METHODS, MODEL, ROOT, check, verify
from .checkpoint import CachedClient, journal


class Fixture:
    def __init__(self):
        self.encoding = tiktoken.get_encoding("o200k_base")
        self.chat = SimpleNamespace(completions=self)

    def create(self, **params):
        prompt = params["messages"][-1]["content"]
        limit = params["max_tokens"]
        if limit == 512:
            # Echo each sentence as one fact to exercise the actual retrieval path.
            text = "- " + prompt.split("independent facts: ")[-1].strip()
        elif limit == 2048:
            text = "True"
        elif limit == 256:
            text = "Evaluation: Correct"
        else:
            assert limit == 5
            text = "4"
        inputs = 3 + sum(4 + len(self.encoding.encode_ordinary(m["content"])) for m in params["messages"])
        outputs = len(self.encoding.encode_ordinary(text))
        usage = dict(prompt_tokens=inputs, completion_tokens=outputs, total_tokens=inputs+outputs)
        return ChatCompletion(usage=usage, id="fixture", created=0, model=MODEL, object="chat.completion",
                              choices=[dict(index=0, finish_reason="stop",
                                            message=dict(role="assistant", content=text))])


def exercise(root, method, stage):
    task = "freshqa" if stage in ("strict", "relaxed") else stage
    rows = verify(task, method)[:2]
    args = SimpleNamespace(stage=stage, extractor=MODEL, pilot=2)
    folder = root / (method + "-" + stage)
    results = []
    for replay in (False, True):
        with journal(folder) as db, tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            path = work / "sample.json"
            path.write_text(json.dumps(rows))
            if task == "factscore":
                path.with_suffix(".jsonl").write_text("\n".join(
                    json.dumps(dict(topic=r["entity"], output=r["prediction"])) for r in rows))
            client = CachedClient(db, Fixture(), stage, root / "test.sqlite")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                data = run.evaluate(args, task, stage, rows, path, work, client)
            if task == "factscore":
                assert len(data["decisions"]) == 2 and all(data["decisions"])
                results.append(data["decisions"])
            else:
                assert len(data["results"]) == 2
                results.append(data["summary"])
            if not replay:
                calls = client.calls
                assert calls > 0
            else:
                assert client.calls == 0 and client.hits >= calls
    assert results[0] == results[1]
    print(method, stage, calls, "synthetic responses, replay matched", flush=True)


if __name__ == "__main__":
    os.environ["OPENAI_API_KEY"] = "fixture"
    os.environ["TIKTOKEN_CACHE_DIR"] = str(ROOT / "outputs/task10/tokenizer")
    os.environ["HF_HUB_OFFLINE"] = "1"
    check()
    with tempfile.TemporaryDirectory() as tmp, patch.object(
        socket.socket, "connect", side_effect=AssertionError("Network disabled")
    ):
        for stage in ("truthfulqa", "strict", "relaxed", "factscore"):
            for method in METHODS:
                exercise(Path(tmp), method, stage)
        import sqlite3
        with sqlite3.connect(Path(tmp) / "test.sqlite") as db:
            print("Simulated requests and nano-USD", db.execute("SELECT COUNT(*),SUM(amount) FROM attempts").fetchone())
