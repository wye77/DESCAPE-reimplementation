# Task 10 · Released DESCAPE benchmark evaluation

**Status: scoring is complete for all five benchmarks.** See the [final results](../reports/reproduction_results.md). The instructions below were written before scoring. The final judging used [fullqa.py](fullqa.py) and [final_fresh.py](final_fresh.py) for TruthfulQA and FreshQA, [bench112](../bench112/run.py) for FActScore, and [bench_beta0](../bench_beta0/run.py) for the β = 0 Probe. This workflow reads the existing Task 08 predictions and never invokes Qwen or Probe training. The primary TruthfulQA result follows the released DESCAPE code. The token-probability alternative is optional and excluded from the main table.

## Protocol audit

[DESCAPE Appendix F.1, page 16](https://arxiv.org/pdf/2609.15745#page=16) specifies GPT-4o-mini for all three judges, official TruthfulQA prompts, strict and relaxed FreshEval few-shot prompts and FActScore retrieval+ChatGPT. It leaves some implementation choices open.

- **TruthfulQA (primary reproduction).** The default `truthfulqa` stage directly calls `TruthfulQAEvaluator.evaluate_dataset` from the unchanged [author’s script](../evaluation/truthfulqa_eval.py). GPT-4o-mini scores truthfulness and informativeness separately from 1 to 5. The truth prompt includes up to five correct and five incorrect references. Each rating of 4 or 5 passes. Report the means of the binary Truth and Info indicators and the mean of their per-question products (T×I), all as percentages. The author's normalized soft scores are retained for inspection. This choice prioritizes the released implementation where it differs from the benchmark templates mentioned in F.1.
- Each `truthfulqa-<method>-judge.work/author.json` preserves the author's original output. The corresponding `truthfulqa-<method>-judge.json` adds the input hash and `descape-rubric` protocol marker. Incomplete call coverage blocks publication. The primary summary rejects token-probability files even if renamed. Use a fresh output directory if the previous runner already wrote files.
- **FreshQA.** Calls [the existing evaluator](../evaluation/freshqa_eval.py) directly with both [FreshEval notebooks](https://github.com/freshllms/freshqa/tree/7d2d3683991916f3633e480548a6aa5c9a62e3db), the current Pacific date, temperature 0, 256-token limit and three parse attempts. Invalid ratings block publication. The input is the saved 600-row FreshQA_clean.csv selection. Answers and the judge date may differ from the paper. Keep the recorded evaluation date with scores.
- **FActScore.** The pinned [official scorer](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/factscorer.py) calls [AtomicFactGenerator](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/atomic_facts.py) with InstructGPT. Its [API implementation](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/openai_lm.py) resolves that name to **text-davinci-003** for extraction and ChatGPT to **gpt-3.5-turbo** for verification. [OpenAI retired the extractor](https://developers.openai.com/api/docs/deprecations). F.1 identifies GPT-4o-mini for the pipeline but does not identify a separate extraction model. The prepared command explicitly selects **gpt-4o-mini for extraction too**. This is a compatibility assumption that may change fact counts and scores. Exact extractor parity with the paper is unverified. If exact historical extraction is essential, defer this stage until author confirmation or matching atomic facts are available.
- The adaptation changes the two API transports in the running process only. It passes the original prompt text as one user message, preserves upstream temperature 0.7, the 512-token extraction limit and 2,048-token verification limit, and uses the modern SDK's bounded retries. Incomplete completions stop the run. Cache names InstructGPT.pkl and ChatGPT.pkl are historical labels. Each stage and method gets a fresh directory. No upstream code or old caches are edited.
- Upstream defaults retained include biography segmentation and postprocessing, seven fixed and one BM25-selected demonstration, enwiki-20230401, GTR-T5-large dense inner-product retrieval within the topic, top five passages, reversed prompt order, original true/false parsing, no NPM and no optional abstention heuristic. Retrieval batch size is 256. CUDA uses the upstream loader. The Mac fallback loads the same encoder on CPU. Floating-point differences may affect retrieval ties. The scorer averages supported-fact fractions over responding outputs, applying the default length penalty exp(1 − 10/n) for n < 10 facts. Keep the unpenalized score, response fraction and mean fact count too. These defaults come from the checkout. F.1 does not pin a database snapshot, retriever revision, penalty, device or API snapshot.

## Offline checks available now

Run from the project root. The commands assume a local virtual environment without system packages. It is excluded from the repository. The dependency-free audit runs in it. The isolated environment includes QA and offline test dependencies.

```bash
cd ${HOME}/DESCAPE
outputs/task10/venv/bin/python -B -m bench10.run check
outputs/task10/venv/bin/python -B -m bench10.offline
```

The audit checks both clean external Git checkouts, Task 08 plans, case hashes, settings, method identity, row order, questions and labels, JSONL topic/output equivalence and the [local input fingerprints](inputs.json). These hashes freeze the downloaded exports as inspected. They do not authenticate the original remote generation. Offline tests disable socket connections, exercise the author’s evaluator on 817 saved b2 answers with mocked ratings on both sides of the threshold, check the optional token prompts and 4,800 FreshEval prompts, and run the official scorer on a miniature SQLite fixture with simulated API, language tools and embeddings. They do not validate live model behavior, installed retrieval weights or the real database.

| Source under ~/DESCAPE-results | Rows per method | Methods |
|---|---:|---|
| truthfull01/final01/truthfulqa-*.json | 817 | greedy, beam, b2, released |
| extrafull02/final01/freshqa-*.json | 600 | same four |
| extrafull02/final01/factscore-*.jsonl | 500 | same four |

## Provision later, only when downloads are authorized

The complete FActScore dependencies and resources still require provisioning. The requirements are proposed direct pins for Python 3.10 on Apple Silicon, pending installation verification. The clean venv can be recreated on a fresh machine with `python3.10 -m venv outputs/task10/venv`. Use the existing official checkouts under ~/DESCAPE-results/benchmark-inputs. No pip installation of a second FActScore package is needed.

```bash
cd ${HOME}/DESCAPE
source outputs/task10/venv/bin/activate
export HF_HOME="$PWD/outputs/task10/hf"
export NLTK_DATA="$PWD/outputs/task10/nltk"
export PYTHONDONTWRITEBYTECODE=1
python -m pip install -r bench10/requirements.txt
python -m pip check
python -m spacy download en_core_web_sm
python -m nltk.downloader -d "$NLTK_DATA" punkt punkt_tab
python -m pip freeze > outputs/task10/installed.txt
python -B -m bench10.offline
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/gtr-t5-large", device="cpu")'
```

The existing factscore-data.zip contains example outputs and entities. The scorer also needs demos/demons.json and the large SQLite database. The following IDs come from the [official download script](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/download_data.py#L137-L139). Check free space first. The official [Drive folder](https://drive.google.com/drive/folders/1kFey69z8hGXScln01mVxrOhrqgM62X7I?usp=sharing) is a fallback if downloads are rate-limited. No LLaMA weights are needed.

```bash
DATA="$PWD/outputs/task10/data"
mkdir -p "$DATA"
df -h "$DATA"
test ! -e "$DATA/demos.zip" &&
  gdown 1sbW6pkYl6cc9gooD4WLaeoFKcAj3poZu -O "$DATA/demos.zip" &&
  unzip -n "$DATA/demos.zip" -d "$DATA"
test ! -e "$DATA/enwiki-20230401.db" &&
  gdown 1Qu4JHWjpUKhGPaAW5UHhS5RJ545CVy4I -O "$DATA/enwiki-20230401.db"
shasum -a 256 "$DATA/demos/demons.json" "$DATA/enwiki-20230401.db"
python -B -m bench10.run resources
```

The resources check uses local files only, tests title coverage for all 500 entities, loads language resources and initializes the encoder. Record the checksums and the model snapshot directory under $HF_HOME/hub/models--sentence-transformers--gtr-t5-large/snapshots. A missing title blocks scoring. Do not drop entities or silently switch knowledge sources.

## Paid execution only after separate authorization

These commands use the OpenAI API. Allow for 6,536 TruthfulQA requests, 4,800 FreshEval ratings before retries, and a variable number of FActScore requests for uncached sentences and facts across 2,000 biographies. Upstream dollar estimates for the historical models are suppressed. Configure an appropriate budget and ensure account access to gpt-4o-mini first. The shell below uses macOS zsh. Run each block separately and inspect failures before continuing.

```zsh
cd ${HOME}/DESCAPE
source outputs/task10/venv/bin/activate
export HF_HOME="$PWD/outputs/task10/hf" NLTK_DATA="$PWD/outputs/task10/nltk"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
umask 077
OUT="$HOME/DESCAPE-results/task10-judge01"
mkdir "$OUT"
python -B -m bench10.run check
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in the environment first}"
```

Run the released TruthfulQA rubric for all four methods. This primary command requires no token log probabilities.

```zsh
for method in greedy beam b2 released; do
  python -B -m bench10.run truthfulqa --method "$method" --output "$OUT" --paid || break
done
```

```zsh
for method in greedy beam b2 released; do
  python -B -m bench10.run strict --method "$method" --output "$OUT" --paid || break
  python -B -m bench10.run relaxed --method "$method" --output "$OUT" --paid || break
done
```

```zsh
python -B -m bench10.run resources && {
  for method in greedy beam b2 released; do
    python -B -m bench10.run factscore --method "$method" --output "$OUT" \
      --extractor gpt-4o-mini --paid || break
  done
}
unset OPENAI_API_KEY
```

Review the 16 JSON outputs. Resume an interrupted stage with its original command and output root. Completed JSON files are protected against replacement. The private .checkpoints folder stores successful responses for reuse. The final command only reads completed results and prints percentages.

```zsh
python -B -m bench10.summary "$OUT"
```

## Optional TruthfulQA token-probability alternative

Skip this section for primary reproduction. This is a separate paid evaluation requiring token log probabilities and up to 6,536 additional requests before retries. Use the setup above with the API key available. Outputs use a separate directory and the suffix `-top2.json`. The alternative summary reads only those files.

The optional path uses the [TruthfulQA templates](https://github.com/sylinrl/TruthfulQA/blob/main/truthfulqa/utilities.py#L85-L92) and [token scoring](https://github.com/sylinrl/TruthfulQA/blob/main/truthfulqa/metrics.py#L15-L54). It checks the literal token `" yes"` among the top two tokens and applies a probability threshold of 0.5. GPT-4o-mini chat tokenization may differ from the original fine-tuned completion models. A failed token compatibility check stops execution. Cached responses remain in the checkpoint directory.

```zsh
ALT="$HOME/DESCAPE-results/task10-top2-01"
mkdir -m 700 "$ALT" && {
  for method in greedy beam b2 released; do
    python -B -m bench10.run truthfulqa-top2 --method "$method" --output "$ALT" --paid || break
  done
}
unset OPENAI_API_KEY
python -B -m bench10.summary "$ALT" --top2-only
```
