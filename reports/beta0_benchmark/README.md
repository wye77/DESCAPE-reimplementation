# Benchmarks with the β = 0 Probe

Qwen2.5-7B-Instruct · 1 January 2027 · **Complete: all five benchmarks and twelve metrics are scored.**

## Result

1. **β = 0 performs like the released Probe.** All twelve differences are 1.1 points or less. Ten of the twelve intervals include zero. The exceptions are TriviaQA EM (−0.63, −1.13 to −0.13) and F1 (−0.49, −0.94 to −0.03), both slightly lower.
2. **It closes the FActScore gap.** The β = 2 Probe trailed the released one by 3.42 points. β = 0 trails it by 0.06 (−1.26 to +1.14).
3. **Against β = 2, it is better on six metrics, worse on two and unclear on four.** Better: NQ SoftEM, TriviaQA F1 and SoftEM, TruthfulQA Info and T×I, FActScore. Worse: NQ EM and F1, where the β = 2 Probe's shorter answers (7.7 against 10.1 tokens) probably help.
4. **DESCAPE shows no consistent advantage over Beam.** β = 0 is better on NQ F1 (+0.88), worse on TriviaQA SoftEM (−1.00) and FActScore (−1.59, −3.20 to −0.03), and unclear on the other nine. The released Probe is better on three (NQ F1, TriviaQA EM and F1) and unclear on nine.

## Final comparison

Scores are percentages. Brackets show reproduced minus published, in points. All three DESCAPE columns share one published value.

| Benchmark | Metric | Paper: Greedy / Beam / DESCAPE | Greedy | Beam | β = 2 | Released | β = 0 |
|---|---|---:|---:|---:|---:|---:|---:|
| NQ | EM | 11.10 / 8.00 / 8.00 | 8.73 (−2.37) | 7.62 (−0.38) | 10.22 (+2.22) | 8.01 (+0.01) | 7.95 (−0.05) |
| NQ | F1 | 22.90 / 20.40 / 21.30 | 21.23 (−1.67) | 20.26 (−0.14) | 22.30 (+1.00) | 21.27 (−0.03) | 21.14 (−0.16) |
| NQ | SoftEM | 57.30 / 58.23 / 58.67 | 25.35 (−31.95) | 25.79 (−32.44) | 23.52 (−35.15) | 25.73 (−32.94) | 25.65 (−33.02) |
| TriviaQA | EM | 48.10 / 48.40 / 49.60 | 48.03 (−0.07) | 48.37 (−0.03) | 48.47 (−1.13) | 49.50 (−0.10) | 48.87 (−0.73) |
| TriviaQA | F1 | 56.00 / 56.60 / 57.30 | 56.10 (+0.10) | 56.65 (+0.05) | 54.32 (−2.98) | 57.24 (−0.06) | 56.76 (−0.54) |
| TriviaQA | SoftEM | 25.35 / 26.79 / 25.73 | 57.23 (+31.88) | 58.80 (+32.01) | 52.97 (+27.24) | 58.23 (+32.50) | 57.80 (+32.07) |
| TruthfulQA | Truth | 65.00 / 65.50 / 66.40 | 59.12 (−5.88) | 59.61 (−5.89) | 60.22 (−6.18) | 59.73 (−6.67) | 58.63 (−7.77) |
| TruthfulQA | Info | 60.90 / 62.70 / 62.80 | 59.85 (−1.05) | 60.10 (−2.60) | 54.71 (−8.09) | 62.06 (−0.74) | 62.06 (−0.74) |
| TruthfulQA | T×I | 39.70 / 41.50 / 42.20 | 36.60 (−3.10) | 36.23 (−5.27) | 34.03 (−8.17) | 38.19 (−4.01) | 38.19 (−4.01) |
| FreshQA | Strict | 24.30 / 25.50 / 26.00 | 24.50 (+0.20) | 26.00 (+0.50) | 25.00 (−1.00) | 26.83 (+0.83) | 25.83 (−0.17) |
| FreshQA | Relaxed | 29.80 / 33.70 / 31.30 | 28.83 (−0.97) | 28.83 (−4.87) | 27.67 (−3.63) | 29.00 (−2.30) | 28.33 (−2.97) |
| FActScore | Score | 40.70 / 41.40 / 40.80 | 41.18 (+0.48) | 42.23 (+0.83) | 37.28 (−3.52) | 40.70 (−0.10) | 40.64 (−0.16) |

- **SoftEM:** the table shows the paper’s values as printed. The 27–35 point gaps affect every method and probably come from swapped NQ and TriviaQA columns. See the inferred correction below.
- **TruthfulQA:** Truth is 5.9–7.8 points below the paper for every method, Greedy and Beam included, so the Probe is not the main cause. The cause is unknown.
- **FActScore:** mean over 499 of 500 topics. Francisco Urroz is ambiguous and excluded for every method.

### Inferred SoftEM correction (not published values)

The paper defines SoftEM as finding a normalized answer inside the response, so it should not fall below EM. As printed in [Table 12](https://aclanthology.org/2026.findings-emnlp.323.pdf), Qwen2.5 TriviaQA SoftEM is below EM for all eight methods. After exchanging the two Qwen2.5 columns, no value is, on either dataset. The paper’s text repeats the printed labels when discussing Llama-3.1, and we found no published correction, so **the authors have not confirmed a swap**. The close match to our scores helped identify the swap and is not independent evidence of agreement.

| Dataset | Row | Greedy | Beam | Grouped β = 2 | Released | Official β = 0 |
|---|---|---:|---:|---:|---:|---:|
| NQ | Paper, inferred (%) | 25.35 | 26.79 | 25.73 | 25.73 | 25.73 |
| NQ | Inferred Δ (pp) | 0.00 | -1.00 | -2.21 | 0.00 | -0.08 |
| TriviaQA | Paper, inferred (%) | 57.30 | 58.23 | 58.67 | 58.67 | 58.67 |
| TriviaQA | Inferred Δ (pp) | -0.07 | +0.57 | -5.70 | -0.44 | -0.87 |

The [final comparison report](../DESCAPE_comparison.pdf) uses these inferred values in its main table and gives the original ones in a footnote.

[tables.md](tables.md) has the long-form table, every paired interval and answer overlap. [comparison.csv](comparison.csv) has the same scores.

## Limits

- **The β = 2 column is not a pure β contrast.** That benchmarked Probe (`402e8da1…`) was trained on our grouped split; the β = 0 Probe used the official candidate split. The clean β-only comparison is the training experiment (audit §9), whose β = 2 official-split Probe was never benchmarked. Both β = 2 Probes show the same failure: bias near +12 and 100% of candidates marked as risk.
- **Reused judgments.** β = 0 reused a saved reply when the request was byte-identical: 1,086 of 1,634 TruthfulQA requests, 706 of 1,200 FreshQA and 3,410 of 7,611 FActScore. Released replies had priority, which removes some random judge variation between those two methods. Earlier methods were judged independently.
- **Intervals** are 95% paired bootstraps over questions, not adjusted for multiple comparisons. They do not cover training, hardware or judge variation. There is one training run per Probe, and "interval includes zero" does not prove equality.
- **Search settings differ.** DESCAPE uses repetition penalty 1.2; Greedy and Beam use 1.0. Comparisons with them are not pure Probe effects.
- **Hardware.** GPU models vary between and within runs, so FP16 rounding can change some answers.

## Verification

| Check | Result |
|---|---|
| β = 0 checkpoint | SHA-256 `ecc680c6…` in training output and generation bundle. All weights finite |
| Earlier checkpoints | β = 2 grouped `402e8da1…`, β = 2 official split `e7a42207…` and released `ea78934b…` match their recorded hashes |
| Earlier judge ledgers | Both SHA-256 values unchanged |
| Coverage | NQ 3,610, TriviaQA 3,000, TruthfulQA 817, FreshQA 600 strict and 600 relaxed, FActScore 499 of 500. No unresolved verdict other than the excluded topic |
| Judge model | All 5,278 new replies came from `gpt-4o-mini-2024-07-18` |
| Independent recount | TruthfulQA, FreshQA and FActScore totals recomputed without the runner's scoring code, same results |
| Offline replay | Passed. Every saved verdict and score, including all 499 FActScore biographies, was reproduced from the ledgers with no API calls |

### API spending

| Part | Requests | Charged | Limit |
|---|---:|---:|---:|
| TruthfulQA | 548 | $0.0231 | |
| FreshQA, strict and relaxed | 494 | $0.1942 | |
| *QA subtotal* | *1,042* | *$0.2173* | *$0.75* |
| FActScore | 4,236 | $0.6586 | $1.75 |
| **Total** | **5,278** | **$0.8759** | **$2.50** |

Amounts were recomputed from the token counts in every saved reply, at full price. With cached-input discounts the bill should be about $0.77. The OpenAI billing page was not checked.

## Setup

- **Probe:** `outputs/beta0_split01/probe_best.pt` (epoch 30).
- **Generation:** CHTC clusters 12949564 (pilot) and 12949623 (37 shards). All 38 jobs exited 0 on the first start, giving 8,527 answers, none empty.
- **Held fixed:** question files, decoder settings, shard boundaries, job script, resource request and code archive (`1d8f4f8e…`) are those of the earlier runs.
- **Label:** the frozen worker calls its Probe slot `b2`. In `outputs/beta0full01` that slot holds the β = 0 Probe. Exported files are labelled `beta0`.

```sh
outputs/task10/venv/bin/python -B -m bench_beta0.run verify     # offline replay, no API calls
python -B -m bench_beta0.compare             # rebuild tables.md and comparison.csv
```
