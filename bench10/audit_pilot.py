"""Replay only the two-row live pilot with read-only caches and disabled networking."""
import hashlib
import io
import json
import math
import os
import socket
import sqlite3
import tempfile
import sys
from collections import Counter, defaultdict
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from openai.types.chat import ChatCompletion

from . import facts, run
from .check import ROOT, METHODS, MODEL, check, digest, read, source, verify

BASE = ROOT / "outputs/task10/judge09"
CACHE = BASE / ".checkpoints"


def query(path, sql):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(sql).fetchall()


class Replay:
    def __init__(self, name, records):
        self.chat = SimpleNamespace(completions=self)
        self.name = name
        self.records = records
        self.saved = dict(query(CACHE / name / "requests.sqlite", "SELECT key,body FROM responses"))

    def create(self, **params):
        key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
        if key not in self.saved or params["model"] != MODEL:
            raise SystemExit(f"Unmatched request in {self.name}: {key}")
        response = ChatCompletion.model_validate_json(self.saved.pop(key))
        assert response.choices[0].finish_reason == "stop"
        usage = response.usage
        kind = {5:"truth", 256:self.name.split("-")[-1], 512:"extract", 2048:"verify"}[params["max_tokens"]]
        self.records.append(dict(stage=self.name, kind=kind, key=key, model=response.model,
                                 inputs=usage.prompt_tokens, outputs=usage.completion_tokens,
                                 cached=usage.prompt_tokens_details.cached_tokens or 0,
                                 answer=response.choices[0].message.content,
                                 target=params["messages"][-1]["content"]))
        return response


def replay(name, records, work):
    task, method, suffix = name.split("-")
    saved = read(BASE / "pilot-2" / (name + ".json"))
    assert saved["pilot_size"] == 2
    path = source(task, method)
    rows = verify(task, method)[:2]
    client = Replay(name, records)
    if task == "truthfulqa":
        sample = work / "sample.json"
        sample.write_text(json.dumps(rows))
        with patch("evaluation.truthfulqa_eval.OpenAI", return_value=client):
            result = run.released_truthfulqa(sample, work, 2)
        author = read(BASE / "pilot-2" / (name + ".work") / "author.json")
        for key in ("summary", "stats", "results"):
            assert result[key] == saved[key] == author[key]
    elif task == "freshqa":
        date = saved["config"]["official_prompt_current_date"]
        with patch("evaluation.freshqa_eval._current_date_pst", return_value=date):
            result = run.fresh(client, rows, suffix)
        assert result["config"] == saved["config"]
        assert result["results"] == saved["results"] and result["summary"] == saved["summary"]
        assert all(r["is_valid"] for r in result["results"])
    else:
        path = path.with_suffix(".jsonl")
        sample = work / "sample.jsonl"
        sample.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")
        scorer, lm, device = facts.prepare(rows, work, pilot=2)
        assert device == saved["config"]["device"] == "cpu"
        facts.transport(lm, client)
        result = facts.score(scorer, sample)
        for key, value in result.items():
            assert value == saved[key], (name, key)
        scores = []
        for row, decisions in zip(rows, result["decisions"]):
            topic = row["entity"]
            texts = [r["text"] for r in scorer.db[facts.WIKI].get_text_from_title(topic)]
            n = len(decisions)
            hits = sum(d["is_supported"] for d in decisions)
            penalty = min(1, math.exp(1 - 10/n))
            scores.append(hits/n * penalty)
            for d in decisions:
                passages = scorer.retrieval[facts.WIKI].get_passages(topic, d["atom"], 5)
                ids = [texts.index(p["text"])+1 for p in passages if p["title"] == topic]
                assert len(set(ids)) == min(5,len(texts))
                d["passages"] = ids
            print(method, topic, hits, n, penalty, scores[-1], file=sys.__stdout__)
        assert math.isclose(sum(scores)/2, result["score"])
        scorer.db[facts.WIKI].close()
    assert saved["input_sha256"] == digest(path) and not client.saved
    return result


def projection(records, totals):
    # Workload sizing only. No scoring or extraction of new facts.
    from factscore.atomic_facts import detect_initials, fix_sentence_splitter, sent_tokenize
    def sentences(rows):
        return [s.strip() for r in rows for p in r["prediction"].splitlines() if p.strip()
                for s in fix_sentence_splitter(sent_tokenize(p.strip()), detect_initials(p.strip()))]
    full = unique = pilot = 0
    for method in METHODS:
        rows = verify("factscore", method)
        items = sentences(rows)
        full += len(items)
        unique += len(set(items))
        pilot += len(set(sentences(rows[:2])))
    assert pilot == totals["extract"]["calls"]
    remaining = unique - pilot
    print("Sentences, distinct within methods, remaining", full, unique, remaining)
    long = mean(r["inputs"] for r in records if r["kind"] == "verify" and r["target"].count("Title: ") == 5)
    print("Five-passage mean", long)
    # Full QA input token counts from the Task 09 offline tokenizer estimate.
    for atoms, long_only, discount in [(3.25, False, True), (3.25, False, False),
                                       (3.25, True, False), (5, True, False)]:
        costs = {}
        for stage, n, total in [("truth",6520,1794414), ("strict",2392,5782337),
                               ("relaxed",2392,5741537), ("extract",remaining,None),
                               ("verify",remaining*atoms,None)]:
            c = totals[stage]
            x = (total-c["inputs"])/n if total else c["inputs"]/c["calls"]
            if stage == "verify" and long_only:
                x = long
            costs[stage] = n * (x*.15 + (.6*c["outputs"] - .075*discount*c["cached"])/c["calls"])/1e6
        print(atoms, long_only, discount, costs, sum(costs.values()))


def main():
    check()
    records, decisions = [], {}
    for task, suffix in (("truthfulqa","judge"), ("freshqa","strict"), ("freshqa","relaxed"), ("factscore","judge")):
        for method in METHODS:
            name = f"{task}-{method}-{suffix}"
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                result = replay(name, records, Path(tmp))
                if task == "factscore":
                    decisions[method] = result["decisions"]
            print(name, "matched", flush=True)
    ledger = query(CACHE / "pilot-budget.sqlite", "SELECT inputs,outputs,cached,model FROM attempts")
    assert Counter(ledger) == Counter((r["inputs"],r["outputs"],r["cached"],r["model"]) for r in records)
    totals = defaultdict(Counter)
    for r in records:
        totals[r["kind"]].update(calls=1,inputs=r["inputs"],outputs=r["outputs"],cached=r["cached"])
    print(dict(totals))
    assert all(r["answer"].strip().lower().startswith(("true", "false"))
               for r in records if r["kind"] == "verify")
    projection(records, totals)
    print("Lopez lead passage", Counter(1 in d["passages"] for pair in decisions.values() for d in pair[1]))
    out = ROOT / "reports/task10_1_atoms.md"
    with out.open("w") as f:
        print("# FActScore pilot evidence\n", file=f)
        print("Passages are numbered from 1 in article order and listed from highest to lowest retrieval score. The judge sees the reverse order. Verdicts reproduce the cached judge, including any questionable decisions.\n", file=f)
        for method, pair in decisions.items():
            for row, group in zip(verify("factscore",method), pair):
                label = {"greedy":"Greedy", "beam":"Beam Search", "b2":"DESCAPE (Our Probe)", "released":"DESCAPE (Released Probe)"}[method]
                print(f"## {label} · {row['entity']}\n", file=f)
                print("| Atomic claim | Passages | Raw verdict | Supported |\n|---|---|---|---|", file=f)
                for d in group:
                    match = [r for r in records if r["stage"] == f"factscore-{method}-judge"
                             and r["kind"] == "verify" and r["target"].endswith("Input: "+d["atom"]+" True or False?\nOutput:")]
                    assert len(match) == 1
                    raw = match[0]["answer"].strip().replace("\n"," ").replace("|","&#124;")
                    atom = d["atom"].replace("\n"," ").replace("|","&#124;")
                    print(f"| {atom} | {', '.join(map(str,d['passages']))} | {raw} | {d['is_supported']} |", file=f)
                print(file=f)


if __name__ == "__main__":
    os.environ.update(OPENAI_API_KEY="offline", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      HF_HOME=str(ROOT/"outputs/task10/hf"), NLTK_DATA=str(ROOT/"outputs/task10/nltk"))
    with patch.object(socket.socket, "connect", side_effect=AssertionError("Network disabled")):
        main()
