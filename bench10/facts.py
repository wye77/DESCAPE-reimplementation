"""Process-local transport adaptation for the pinned FActScore checkout."""

import json
import os
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

from .check import FACT, MODEL, ROOT

DATA = ROOT / "outputs/task10/data"
WIKI = "enwiki-20230401"


def import_scorer():
    # The upstream module downloads punkt on import, even when already installed.
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(FACT))
    import nltk

    with patch.object(nltk, "download", return_value=False):
        from factscore import factscorer, openai_lm
    if Path(factscorer.__file__).resolve() != FACT / "factscore/factscorer.py":
        raise ImportError("Wrong FActScore installation")
    return factscorer, openai_lm


def transport(module, client):
    # Retain OpenAIModel._generate, including the original two token limits.
    def load_model(lm):
        lm.model = lm.model_name

    def request(messages, temperature, limit):
        response = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature, max_tokens=limit
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise ValueError("Incomplete FActScore completion")
        return response.model_dump()

    def extract(prompt, temp=0.7):
        result = request([{"role": "user", "content": prompt}], temp, 512)
        text = result["choices"][0]["message"]["content"]
        return {"choices": [{"text": text}], "response": result}

    def judge(message, temp, max_len):
        return request(message, temp, max_len)

    module.OpenAIModel.load_model = load_model
    module.call_GPT3 = extract
    module.call_ChatGPT = judge


def resources(rows, pilot=None):
    db = DATA / (WIKI + ".db")
    if pilot in (1, 2) and (DATA / "pilot-2" / db.name).exists():
        db = DATA / "pilot-2" / db.name
    demos = DATA / "demos/demons.json"
    for path in (db, demos):
        if not path.is_file():
            raise FileNotFoundError(path)
    if len(json.loads(demos.read_text())) < 7:
        raise ValueError("Missing biography demonstrations")
    connection = sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
    try:
        for row in rows:
            title = row["entity"]
            matches = connection.execute(
                "SELECT text FROM documents WHERE title=?", (title,)
            ).fetchall()
            if len(matches) != 1 or not matches[0][0]:
                raise ValueError("Missing or duplicate title: " + title)
    finally:
        connection.close()
    return db


def prepare(rows, cache, pilot=None):
    db = resources(rows, pilot)
    official, lm = import_scorer()
    import nltk
    import spacy
    import torch

    nltk.sent_tokenize("Check sentence segmentation.")
    spacy.load("en_core_web_sm")
    scorer = official.FactScorer(
        model_name="retrieval+ChatGPT",
        data_dir=str(DATA),
        cache_dir=str(cache),
        abstain_detection_type=None,
    )
    scorer.register_knowledge_source(db_path=str(db))
    retrieval = scorer.retrieval[WIKI]
    if not pilot and torch.cuda.is_available():
        retrieval.load_encoder()
        device = "cuda"
    else:
        # Keep the official embedding and ranking code on machines without CUDA.
        from sentence_transformers import SentenceTransformer

        name = "sentence-transformers/" + retrieval.retrieval_type
        retrieval.encoder = SentenceTransformer(name, device="cpu", local_files_only=True).eval()
        device = "cpu"
    # Upstream estimates use obsolete prices for other models.
    scorer.print_cost_estimates = lambda *args, **kwargs: None
    return scorer, lm, device


def score(scorer, path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    topics = [r["topic"] for r in records]
    generations = [r["output"] for r in records]
    result = scorer.get_score(topics, generations, gamma=10, knowledge_source=WIKI)
    if len(result["decisions"]) != len(records) or not result["respond_ratio"]:
        raise ValueError("Incomplete FActScore result")
    return result
