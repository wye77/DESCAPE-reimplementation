# FActScore checkpoint and reproducibility audit

Qwen2.5-7B-Instruct · 1 January 2027 · Read-only analysis of Task 11.2

**The released Probe is within 0.10 percentage points of the published DESCAPE result.** The paper also ranks Beam above DESCAPE on Qwen. Our β = 2 checkpoint trails Released by 3.4180 points on the same 499 subjects. Nearly all that difference is present before the fact-count penalty. The strongest training concern is B2's highly biased risk output on held-out Dolly data. The stored generations do not establish its causal effect on biography decoding.

## Coverage and score integrity

All 2,000 predictions and checkpoints align. Exactly one subject, **Francisco Urroz**, is unresolved in Greedy, Beam, B2 and Released. It is index 271 (row 272) after shuffling with seed 42. In the original unshuffled data/unlabeled/prompt_entities.txt it is line 343. Twelve original unlabeled JSONL files provide the bare name and only rarity and regional categories. The cached official index contains Francisco Urroz (footballer) and Francisco Urroz (rugby union), without an exact entry for the requested name. Choosing either based on generated biographies would introduce circular evidence.

Each record explicitly says `ambiguous_exact_title` and contains no extraction or verification keys. The [evidence policy](../../bench112/evidence.py) and [checkpoint writer](../../bench112/run.py) deliberately retained those rows. Offline reconstruction from the cached official pages produced a byte-identical evidence database with 499 articles and 6,030 passages. No pages were outstanding. No failed request for this topic exists to retry. **Additional expenditure was $0.00 of $0.25.** Before scoring these four predictions, obtain an authoritative benchmark article identifier or the authors' matching evidence snapshot. A larger API budget cannot settle the identity.

The [new aggregates](aggregates.json) use the pinned [FactScorer.get_score](https://github.com/shmsw25/FActScore/blob/f28272deffcf33efc1f1117d5479c10bb75221a9/factscore/factscorer.py) with saved atomic facts and decisions substituted for model calls. All four `eligible_499.score` and `init_score` values are finite and match independent calculations within 1e−13. Respond ratio 1.0 is conditional on the 499. Overall coverage is 499/500 per method (1,996/2,000). The original full-set fields remain null because a 500-topic point score is undefined. No missing case was treated as an abstention, a zero or a correct answer.

| Method | Paper % | Raw % | Scored % (499) | Δ vs paper, pp | Possible % (500) | Mean tokens | Mean facts | Under 10 facts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 40.7 | 42.0287 | 41.1795 | +0.4795 | 41.0971–41.2971 | 79.91 | 12.14 | 82 |
| Beam Search | 41.4 | 43.3355 | 42.2287 | +0.8287 | 42.1442–42.3442 | 80.04 | 11.66 | 105 |
| DESCAPE B2 | 40.8 | 38.0505 | 37.2830 | −3.5170 | 37.2084–37.4084 | 87.22 | 12.79 | 64 |
| DESCAPE Released | 40.8 | 41.3260 | 40.7010 | −0.0990 | 40.6196–40.8196 | 80.67 | 12.42 | 63 |

Published values are from [Table 1, Qwen2.5 block](https://arxiv.org/pdf/2609.15745#page=6). Both Probe rows use the same published comparator. The paper reports one decimal place. Exact paper sample exclusions are unknown. For observed score sum S in fraction units, the full bounds are [S/500, (S+1)/500]. Even allowing opposite outcomes on Urroz, B2 minus Released lies between −3.6111 and −3.2111 points on these 500 topics. No admissible value reverses the observed ranking.

## Paired comparisons

Every row compares the first method minus the second. Each bootstrap replicate resampled 499 subject indices with replacement, preserving the four paired scores. Intervals are marginal 2.5th and 97.5th percentiles across 50,000 replicates using NumPy default_rng seed 42. No adjustment for six comparisons. These intervals measure topic sampling uncertainty conditional on these outputs and judgments. They omit run-to-run judge, training and generation variation. Descriptive full-set bounds above answer a different question.

| Contrast | Difference, pp | 95% CI, pp | Wins / ties / losses | Without structured recovery, pp |
|---|---:|---:|---:|---:|
| B2 − Released | −3.4180 | [−5.0661, −1.7625] | 190 / 45 / 264 | −3.5711 |
| B2 − Beam | −4.9457 | [−6.7079, −3.2100] | 184 / 38 / 277 | −4.9284 |
| B2 − Greedy | −3.8965 | [−5.5929, −2.2141] | 180 / 36 / 283 | −3.7879 |
| Released − Beam | −1.5277 | [−3.0500, +0.0087] | 203 / 57 / 239 | −1.3573 |
| Released − Greedy | −0.4785 | [−2.0369, +1.0744] | 219 / 52 / 228 | −0.2168 |
| Beam − Greedy | +1.0492 | [−0.2975, +2.4134] | 225 / 75 / 199 | +1.1405 |

The Released–Beam interval barely includes zero. Avoid a general superiority claim. The last column is a sensitivity check restricted to 453 subjects after excluding any topic with a structured recovery in any method. It does not replace the primary comparison. [All 500 subjects](per_topic.csv) retain the original index, status and token counts, with blank score fields for index 271. Scores and raw scores are fractions. Differences are percentage points.

## What matched and what differed

### Model, data and generation

- The training and generation manifests have the same model-directory hash `deaaf1ec347c5646c595dd62dcd9dbe3122141cdf065ad914ff81a9522eeb405`, covering weights, tokenizer and chat files. The [generation worker](../../bench08/worker.py) checks that digest, PyTorch 2.11.0 and Transformers 5.20.2. It loads one FP16 SDPA Qwen2.5-7B-Instruct model and its tokenizer for all methods. The paper identifies the model family without enough information to certify an identical tokenizer revision or hardware execution.
- The generation archive's worker, decoder, task definitions, prompt builder and Probe loader matched the inspected source byte-for-byte. The original [release](https://github.com/hayeonggg/DESCAPE/tree/f0e93efafeaf8822c3e37305fc32f1fdd810b600) matches the inspected DESCAPE modules, generation script and training scripts. The independent reimplementation's beam search did not generate these predictions.
- The unmodified 500-name list matched the original FActScore zip. The [task](../../descape/tasks.py) requests 3–5 concise, verified biographical sentences, followed by the question asking for a biography of the entity. All methods use the same [chat template](../../generate.py), generation marker and no second addition of special tokens. No paper-specific alternative prompt was established.
- Greedy and Beam use deterministic Transformers generation with widths 1 and 5, 256-token cap, 19 required tokens before EOS, tokenizer EOS and repetition penalty 1.0. Beam inherits Transformers' other settings. The [paper, Appendices F–G](https://arxiv.org/pdf/2609.15745#page=16) specifies deterministic Greedy and standard width-five Beam. Other baseline defaults cannot be verified. Beam versus DESCAPE changes several search settings beyond the Probe.

### Probe training and conversion

- Both heads use block 18 after the inclusive 12–18 span, frozen input embeddings and a 7,168 → 256 → 128 → 1 GELU MLP. The released checkpoint hash matches the repository's Qwen file. A CPU comparison of the original head and converted loader on 60 synthetic vectors (seed 42) had maximum absolute difference zero. This checks conversion, not calibration. The first-layer weight norms differ (114.76 B2, 353.86 Released). Norms alone do not measure factual accuracy.
- B2 used full01, 3,000 Dolly QA prompts, 207,348 steps and ten candidates per step. The [full collector](../../reimplementation/cached_collection.py) uses separate original and MLP-ablated KV caches on the same greedy trajectory, ranks original logits and takes original minus ablated log probabilities. Reference length thresholds 15 and 50, 5–128 steps, and the strong-view hidden state agree with [collect_labels.py](../../collect_labels.py). Earlier small-run full-prefix collection differences should not be attributed to full01.
- B2 used 30 epochs, AdamW, 0.0003 learning rate, batch 512, dropout 0.1, gradient clipping at 1, Huber threshold 1 and β = 2 as in [Appendices C–G](https://arxiv.org/pdf/2609.15745#page=15). **Confirmed split discrepancy** — our grouped 80/20 prompt split keeps related instructions and contexts together. The [released trainer](../../train_probe.py) randomly splits candidate pairs, allowing siblings from one prefix on both sides. This changes training membership and validation difficulty. The paper specifies the ratio without establishing the exact membership used for the released file.
- B2 selected epoch 27, pooled validation Spearman 0.0660 versus rank-only 0.2381. Released stores 25 validation correlations ending at a maximum of 0.7256. The checkpoint omits complete training provenance. The series length does not prove a 25-epoch training limit, and those correlations are not a matched comparison.

### Spike weighting and search

- The [local loss](../../reimplementation/probe.py) matches the released signed Huber objective with batch weights proportional to exp(2 max(0,y)). The [100-prompt controlled replay](../reproduction_report.md) found a mean maximum weight share of 77.57%, effective batch size 1.76 and 99.9993% of weight on targets above 3. These are pilot diagnostics. They do not quantify full01 gradient contributions.
- On [425,630 full01 validation pairs](../aggregates/full01.json), B2 mean prediction was 10.7602 against −2.0521 targets, a +12.8123 bias. The minimum prediction was 5.9821. Applying the decoder thresholds to these held-out candidates would activate risk on every candidate, give zero bonuses and subtract 3.8801 on average. No saved biography-level candidate traces establish these rates during FActScore generation.
- The [released decoder](../../descape/decoder.py) matches [Equations 4–6 and §5.1](https://arxiv.org/pdf/2609.15745#page=5). At each step it adds log probability minus 0.5 max(0,s−3) plus 0.3 for 0.5 ≤ s < 3. Each of five beams proposes twelve tokens. Scores accumulate across subword tokens with no entity-level pooling. Repeated tokens, including prompt tokens, receive a 1.2 repetition penalty after prefill. Identical offsets cancel at a fixed depth among active beams. Differences across candidates or sequence lengths can still change rankings.
- The decoder ranks cumulative scores, deduplicates a pool of ten and can duplicate its last choice if the pool runs out. This fallback weakens the paper's uniqueness guarantee. No saved trace shows that it occurred. Parent KV states follow selected beams. EOS is blocked initially and before token 20, then scored and counted in completed length. Finished beams carry their score without repeated EOS charges. Unfinished beams remain eligible at finalization.
- Final scores divide by ((5+T)/6)^0.6. Compared with [Equation 10](https://arxiv.org/pdf/2609.15745#page=15) at constant 5, the denominator convention changes all normalized scores by the same positive factor and preserves ordering. Early stopping compares completed to current active normalized scores. Positive bonuses and length normalization allow later improvement, so this is a heuristic. The two Probe variants shared this code. No sign inversion, swapped heads or alternative β was found.

### Evaluation and attribution

- The [paper's FActScore protocol](https://arxiv.org/pdf/2609.15745#page=16) specifies retrieval+ChatGPT with GPT-4o-mini. Local extraction and verification use gpt-4o-mini-2024-07-18, temperature 0.7, limits 512 and 2,048, CPU GTR-T5-large and up to five within-title passages from April 2023 English Wikipedia. Only 294 of 499 articles contain at least five passages. Exact author snapshot, extractor transport and handling of Urroz remain unverified. The original standalone FActScore package defaults to older models. Local chat extraction, strict malformed-output checks and structured recovery are documented adaptations.
- The ledger contains 30,145 attempts, 29,977 accepted, 168 rejected, 59 structured successes and zero unsettled reservations. The pilot contributes another 102 cached replies. All 24,458 fact decisions agreed with the cached verdicts. Historical estimated usage in the full ledger is $4.59590745. No calls were made during this audit.
- Each biography's supported fraction is multiplied by exp(min(0,1−10/n)), where n is its fact count. The mean weights biographies equally. B2 minus Released was −3.2755 points before the penalty and −3.4180 after. The penalty widened the gap by just 0.1424 points. B2 generated 6.56 more tokens and 0.37 more facts per biography on average. Increased exposure to unsupported details is plausible but unproven.
- **Observed evaluation variability.** [Matching requests](variability.json) used separate method caches. Of 78 shared B2/Released full-run extraction keys, 36 had different parsed text. Of 1,021 shared verification keys, 13 had different verdicts. Both identical B2/Released outputs received different scores. For Jorge Enríquez (166), B2 had 0/8 supported facts and Released 1/9. For Ted Thompson (486), the counts were 9/14 and 12/17. Six of twelve identical Greedy/Beam outputs also scored differently. These matches demonstrate variability without identifying the general noise distribution or explaining the entire gap.

## Next experiments in priority order

1. **Resolve provenance first, negligible compute.** Obtain the exact Urroz mapping, author article snapshot, split indices and release training configuration. If the subject is verified, process only its four existing outputs in separate recovery artifacts under the remaining $0.25 cap. Keep the original comparison for sensitivity.
2. **Compare both heads on identical saved features, CPU if available.** Retrieve an archived held-out shard and its embedding table. Measure bias, within-prefix Spearman, risk and bonus rates, and ranking changes by candidate rank. Use one split and preserve β = 2. The current validation summary alone cannot support this comparison.
3. **Audit matched judgments, offline.** Blindly review the identical outputs and high-gap subjects such as Amr Shabana (481) and Sada Thompson (170). Separate extraction granularity, article evidence and verifier errors before considering new judge calls.
4. **Small diagnostic trace only after approval.** On a preselected mix of wins, losses and ties, compare both heads at shared prefixes. Log score increments, EOS choices, repetition masks, parent selection and normalized stopping margins. Defer retraining and parameter sweeps until this isolates a mechanism.

### Reproduce the audit offline

From the repository root, run the command below. Existing audit exports are checked byte-for-byte. The script opens the evaluation ledger read-only and does not invoke generation, retrieval inference or API evaluation.

```sh
outputs/task10/venv/bin/python -B -m reports.factscore_checkpoint_audit
```
