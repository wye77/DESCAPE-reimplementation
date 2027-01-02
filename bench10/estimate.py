"""Estimate standard API spend without constructing a live client."""
import io
import re
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken
from evaluation import truthfulqa_eval
from .check import METHODS, check, source, verify
from .run import fresh, released_truthfulqa


def price(inputs, outputs):
    return (inputs * .15 + outputs * .60) / 1_000_000


class Counter:
    def __init__(self, encoding):
        self.chat = SimpleNamespace(completions=self)
        self.encoding = encoding
        self.count = self.tokens = 0

    def create(self, *, messages, **kwargs):
        self.count += 1
        self.tokens += 3 + sum(3 + len(self.encoding.encode_ordinary(m["role"]))
                               + len(self.encoding.encode_ordinary(m["content"])) for m in messages)
        text = "4" if len(messages) == 2 else "Evaluation: Correct"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def main():
    check()
    encoding = tiktoken.get_encoding("o200k_base")
    total = 0
    for stage, output in (("truthfulqa", 1), ("strict", 100), ("relaxed", 100)):
        counter = Counter(encoding)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                patch.object(truthfulqa_eval, "OpenAI", return_value=counter), \
                patch.dict("os.environ", OPENAI_API_KEY="offline"):
            for method in METHODS:
                if stage == "truthfulqa":
                    released_truthfulqa(source(stage, method), Path(tmp), 817)
                else:
                    fresh(counter, verify("freshqa", method), stage)
        assert counter.count == (6536 if stage == "truthfulqa" else 2400)
        cost = price(counter.tokens, counter.count * output)
        total += cost
        print(stage, counter.count, "calls,", counter.tokens, "input tokens,", round(cost, 4), "USD")
    texts = [row["prediction"] for method in METHODS for row in verify("factscore", method)]
    sentences = sum(len(re.split(r"(?<=[.!?])\s+|\n+", t.strip())) for t in texts)
    print(len(texts), "biographies,", sentences, "estimated sentences")
    for atoms, extraction, verification in [(2, 800, 650), (4, 1200, 900), (8, 1800, 1400)]:
        cost = sentences * (price(extraction, atoms * 16) + atoms * price(verification, 5))
        print(atoms, "facts/sentence, FActScore USD", round(cost, 2), "total USD", round(total + cost, 2))


if __name__ == "__main__":
    main()
