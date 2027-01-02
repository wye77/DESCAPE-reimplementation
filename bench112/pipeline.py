"""Drive the pinned synchronous scorer using bounded batches of cached chat responses."""

from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from openai.types.chat import ChatCompletion
from bench10 import facts
from bench10.check import (
    ROOT,
    FACT,
    METHODS,
    MODEL,
    VERSION,
    checkout,
    digest,
    read,
    source,
    verify,
)
from . import evidence, transport
from .evidence import SUBSET, need
from .transport import SNAPSHOT, fingerprint, parameters, Coordinator

REV = "51aab2cd10b205ba0f3f1ebaf1d4d5460bbf728d"
HF = ROOT / "outputs/task10/hf"
ENCODER = HF / "hub/models--sentence-transformers--gtr-t5-large/snapshots" / REV
DEMO = facts.DATA / "demos/demons.json"
PILOT = ROOT / "outputs/task10/judge09"
CONFIG = dict(
    model_judge=MODEL,
    extractor=MODEL,
    gamma=10,
    wiki=facts.WIKI,
    device="cpu",
    pipeline="retrieval+ChatGPT",
    revision=VERSION,
    retriever="gtr-t5-large",
    k=5,
)


def inputs(pilot_only=False):
    checkout(FACT, VERSION)
    names = evidence.titles()
    if not pilot_only:
        need(SUBSET.exists(), "Run evidence check before evaluation")
    receipt = (
        {"content_sha256": "pilot"}
        if pilot_only
        else read(evidence.BASE / "evidence.json")
    )
    if not pilot_only:
        need(
            receipt.get("excluded") == evidence.EXCLUDED,
            "Wrong exclusion",
        )
        need(
            receipt["url"] == evidence.URL
            and digest(SUBSET) == receipt["db_sha256"]
            and evidence.coverage(SUBSET, evidence.eligible(names))
            == receipt["content_sha256"],
            "Wrong evidence",
        )
    need(
        digest(DEMO)
        == "9bf5442f694586097bfac3ececd4d982225f56744ba7989b93093c9cda15bf23",
        "Wrong demos",
    )
    need((ENCODER / "model.safetensors").is_file(), "Missing local GTR encoder")
    rows = {}
    pilots = {}
    responses = {}
    manifest = dict(
        protocol=CONFIG,
        encoder=REV,
        snapshot=SNAPSHOT,
        cap=transport.CAP,
        evidence=receipt["content_sha256"],
        excluded=receipt.get("excluded"),
        demos=digest(DEMO),
        limits=transport.LIMITS,
        source_files={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
    )
    for m in METHODS:
        rows[m] = verify("factscore", m)
        path = source("factscore", m).with_suffix(".jsonl")
        name = f"factscore-{m}-judge"
        result = read(PILOT / "pilot-2" / (name + ".json"))
        need(
            result["input_sha256"] == digest(path)
            and result["pilot_size"] == 2
            and result["config"] == CONFIG,
            "Incompatible pilot",
        )
        pilots[m] = result
        cache = PILOT / ".checkpoints" / name / "requests.sqlite"
        with closing(sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True)) as db:
            for key, raw in db.execute("SELECT key,body FROM responses"):
                r = ChatCompletion.model_validate_json(raw)
                need(
                    r.model == SNAPSHOT and r.choices[0].finish_reason == "stop",
                    "Pilot model or finish mismatch",
                )
                responses[m, key] = r.choices[0].message.content
        manifest[m] = dict(
            input=digest(path), pilot=fingerprint(result), cache=digest(cache)
        )
    need(len(responses) == 102, "Incomplete pilot cache")
    return rows, pilots, responses, json.dumps(manifest, sort_keys=True)


class Prompts:
    """Observe the official cost-estimation cache probes, with no network fallback."""

    def __init__(self):
        self.keys = []

    def __contains__(self, key):
        need(key.endswith("_0"), "Unexpected upstream sample key")
        self.keys.append(key[:-2])
        return False


class Lookup:
    def __init__(self):
        self.cache_dict = Prompts()
        self.answers = {}

    def generate(self, prompt):
        return self.answers[prompt.strip()], {}

    def save_cache(self):
        pass


@contextmanager
def engine(database=SUBSET):
    os.environ.update(
        HF_HOME=str(HF),
        HF_HUB_OFFLINE="1",
        NLTK_DATA=str(ROOT / "outputs/task10/nltk"),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    official, _ = facts.import_scorer()
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as scratch:
        scorer = official.FactScorer(
            data_dir=str(facts.DATA),
            cache_dir=scratch,
            model_name=CONFIG["pipeline"],
            abstain_detection_type=None,
            batch_size=256,
        )
        scorer.register_knowledge_source(db_path=str(database))
        scorer.db[facts.WIKI].connection.execute("PRAGMA query_only=ON")
        retr = scorer.retrieval[facts.WIKI]
        need(retr.retrieval_type == CONFIG["retriever"], "Retriever mismatch")
        retr.encoder = SentenceTransformer(
            str(ENCODER), device="cpu", local_files_only=True
        ).eval()
        scorer.af_generator = official.AtomicFactGenerator(
            key_path=None,
            gpt3_cache_file=str(Path(scratch) / "extraction.pkl"),
            demon_dir=str(DEMO.parent),
        )
        scorer.af_generator.openai_lm = Lookup()
        scorer.lm = Lookup()
        scorer.print_cost_estimates = lambda *args, **kwargs: None
        scorer.save_cache = lambda: None
        try:
            yield scorer
        finally:
            scorer.db[facts.WIKI].close()


def collect(scorer, rows, atoms=None):
    lm = scorer.af_generator.openai_lm if atoms is None else scorer.lm
    prompts = {}
    for row in rows:
        lm.cache_dict = Prompts()
        if atoms is None:
            scorer.af_generator.run(row["prediction"], cost_estimate="consider_cache")
        else:
            scorer._get_score(
                row["entity"],
                row["prediction"],
                atoms[row["idx"]],
                facts.WIKI,
                cost_estimate="consider_cache",
            )
        prompts[row["idx"]] = lm.cache_dict.keys
    return prompts


def aggregate(records):
    # As in FactScorer.get_score, average fractions over responding outputs.
    import numpy as np

    complete = all(r["status"] != "unresolved" for r in records)
    ds = [r["decisions"] for r in records]
    responding = [d for d in ds if d]
    raw = [np.mean([a["is_supported"] for a in d]) for d in responding]
    penalized = [
        v * (1.0 if len(d) > 10 else np.exp(1 - 10 / len(d)))
        for v, d in zip(raw, responding)
    ]

    def avg(values):
        return float(np.mean(values)) if values and complete else None

    # Undefined outputs have no assigned score. Bound every missing contribution by [0,1].
    n = len(records)
    unknown = n - len(responding)
    total = float(sum(penalized))
    return dict(
        scored_only=float(np.mean(penalized)) if responding else None,
        scored_only_raw=float(np.mean(raw)) if responding else None,
        scored_coverage=len(responding) / n,
        full_denominator_bounds=[total / n, (total + unknown) / n],
        full_denominator_raw_bounds=[
            float(sum(raw)) / n,
            (float(sum(raw)) + unknown) / n,
        ],
        decisions=ds,
        score=avg(penalized),
        init_score=avg(raw),
        respond_ratio=len(responding) / len(records) if complete else None,
        num_facts_per_response=avg([len(d) for d in responding]),
    )


async def batch(scorer, coord, method, rows):
    gen = scorer.af_generator
    ep = collect(scorer, rows)
    gen.openai_lm.answers = await coord.fill(
        method, "extract", [p for ps in ep.values() for p in ps]
    )
    atoms = {}
    for row in rows:
        i = row["idx"]
        if all(p in gen.openai_lm.answers for p in ep[i]):
            pairs, _ = gen.run(row["prediction"])
            atoms[i] = [a for _, group in pairs for a in group]
    viable = [r for r in rows if atoms.get(r["idx"])]
    vp = collect(scorer, viable, atoms)
    scorer.lm.answers = await coord.fill(
        method, "verify", [p for ps in vp.values() for p in ps]
    )
    output = []
    for row in rows:
        i = row["idx"]
        record = dict(
            idx=i,
            entity=row["entity"],
            status="unresolved",
            decisions=None,
            extract=[fingerprint(parameters("extract", p)) for p in ep[i]],
            verify=[fingerprint(parameters("verify", p)) for p in vp.get(i, [])],
        )
        if i in atoms and not atoms[i]:
            record["status"] = "no_facts"
        elif i in vp and all(p in scorer.lm.answers for p in vp[i]):
            ds = scorer._get_score(
                row["entity"], row["prediction"], atoms[i], facts.WIKI
            )
            need(len(ds) == len(atoms[i]) == len(vp[i]), "Fact coverage mismatch")
            record.update(status="scored", decisions=ds)
        if record["status"] == "unresolved":
            record["reason"] = (
                "extraction_exhausted" if i not in atoms else "verification_exhausted"
            )
        output.append(record)
    return output


async def replay(scorer, rows, pilots, cache):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE attempts(method,key,body,recovery,accepted)")
        coord = Coordinator(db, None, 1, cache)
        used = set()
        pilot_rows = {}
        for m in METHODS:
            pair = rows[m][:2]
            records = await batch(scorer, coord, m, pair)
            for r in records:
                used.update((m, k) for k in r["extract"] + r["verify"])
            scores = aggregate(records)
            actual = scorer.get_score(
                [r["entity"] for r in pair],
                [r["prediction"] for r in pair],
                gamma=10,
                knowledge_source=facts.WIKI,
            )
            need(
                all(scores[k] == v == pilots[m][k] for k, v in actual.items()),
                "Pilot mismatch: " + m,
            )
            pilot_rows[m] = records
        need(used == set(cache), "Incomplete pilot replay")
        print(
            "Eight pilot biographies and all 102 replies reproduced exactly.",
            flush=True,
        )
        return pilot_rows
