# DESCAPE reproduction results

**Qwen2.5-7B-Instruct · updated 1 January 2027** · [Final comparison, PDF](DESCAPE_comparison.pdf) · [HTML](DESCAPE_comparison.html) · [Independent audit](independent_audit/README.md)

Across NQ and TriviaQA, the authors’ released Probe reproduced all four published DESCAPE EM and F1 scores within 0.10 percentage points. Our grouped-split β = 2 Probe exceeded the paper’s NQ F1 by 1.00 point and fell short on TriviaQA by 2.98 points. A later Probe, trained with the official split and β = 0, is within 1.10 points of the released Probe on all twelve metrics. SoftEM diverged substantially for every method, probably because the paper’s two SoftEM columns are swapped. All five benchmarks are now scored.

This is a partial reproduction of [Look Before You Leap](https://arxiv.org/abs/2609.15745). It covers one base model, two standard baselines and three Probe checkpoints in the [authors’ decoder](../descape/decoder.py). It does not evaluate the independent decoder or the paper’s other models and baselines.

## Table 1. Probe training results

Both local runs used Dolly QA, ten candidates per step, MLP blocks 12–18 and Spike Huber with β = 2. The [full configuration](../chtc/full.json) uses a 7,168 → 256 → 128 → 1 Probe, AdamW, learning rate 0.0003, batch size 512 and seed 42. Each run selected the highest pooled validation Spearman ρ over 30 epochs. Validation uses ordinary Huber loss and groups related prompts together, unlike the released trainer’s pair split.

| Run | Prompts | Step cap | Train pairs | Validation pairs | Epoch | Validation Huber | Probe ρ | Rank-only ρ | Mean prediction | Mean target | Predicted risk ≥ 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot · loss01 | 100 | 64 | 40,480 | 9,380 | 11 | 10.5548 | 0.1405 | 0.2268 | 9.0241 | −2.0136 | 100% |
| Primary · full01 | 3,000 | 128 | 1,647,850 | 425,630 | 27 | 12.3193 | 0.0660 | 0.2381 | 10.7602 | −2.0521 | 100% |

The primary run collected 207,348 steps and held out 600 prompts. Both Probes ranked below the candidate-rank baseline and flagged every validation candidate as risky. These are validation diagnostics. They do not establish the distribution of scores during benchmark decoding. Training metrics for the released checkpoint on these splits are N/A.

## Table 2. Beta coefficient experiments

The [earlier controlled experiment](reproduction_report.md) reused the 100-prompt pilot data. Epoch 11 was selected by β = 2 and held fixed across conditions. Step ρ averages correlations within 938 prefixes. Bias is prediction minus target. FPR is the fraction of 8,267 targets below 3 predicted at or above 3. The last two columns show separate checkpoint selection for each β.

| β | Pooled ρ at 11 | Step ρ at 11 | MAE at 11 | Bias at 11 | FPR at 11 (%) | Selected epoch | Selected ρ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.4846 | 0.2625 | 3.299 | -0.337 | 0.82 | 1 | 0.4945 |
| 0.25 | 0.4617 | 0.2710 | 3.558 | +1.198 | 10.44 | 1 | 0.4696 |
| 0.5 | 0.4300 | 0.1950 | 4.334 | +2.603 | 31.97 | 23 | 0.4458 |
| 1 | 0.1376 | -0.0047 | 10.509 | +10.489 | 100.00 | 11 | 0.1376 |
| 2 | 0.1405 | -0.0438 | 11.054 | +11.038 | 100.00 | 11 | 0.1405 |

Ordinary Huber (β = 0) had the highest pooled ρ at epoch 11 but detected only 72 of 1,113 risky candidates. The other β values were diagnostic only. The grouped β = 2 and ablation results below use full01 at β = 2. The later full-data comparison of β = 2 and β = 0 on the same official split is in [Table 3 of the final report](DESCAPE_comparison.pdf) and [§9 of the audit](independent_audit/README.md#9-result-of-the-β--0-experiment).

## Table 3. Main benchmark comparison

**Base model for every row is Qwen2.5-7B-Instruct.** Each method generated 8,527 answers, for 42,635 total. Sample sizes refer to the full local evaluation sets per method. NQ uses the complete Open validation split. TriviaQA uses 3,000 validation examples sampled with seed 42. Dataset revisions, sample membership and baseline generation defaults may differ from the paper.

Paper percentages follow [Table 1](https://arxiv.org/pdf/2609.15745#page=6) and [Table 12](https://arxiv.org/pdf/2609.15745#page=17). Each cell follows the listed metric order. Δ = reproduced − paper in percentage points. All three DESCAPE rows use the same published comparator. **Grouped β = 2** means our epoch-27 Probe (called “trained” in Tables 4 and 5), **released** means the authors’ Qwen checkpoint, and **official β = 0** means our epoch-30 Probe trained on the official candidate split. Grouped β = 2 and official β = 0 differ in training split as well as β, so their difference is not the effect of β alone. All three use beam width 5, 12 candidates per beam, α = 0.5 and γ = 0.3. Standard beam search uses width 5.

| Dataset | n | Method | Metrics | Paper (%) | Reproduced (%) | Δ (pp) |
|---|---:|---|---|---:|---:|---:|
| NQ | 3,610 | Greedy | EM / F1 / SoftEM | 11.10 / 22.90 / 57.30 | 8.73 / 21.23 / 25.35 | -2.37 / -1.67 / -31.95 |
| NQ | 3,610 | Beam | EM / F1 / SoftEM | 8.00 / 20.40 / 58.23 | 7.62 / 20.26 / 25.79 | -0.38 / -0.14 / -32.44 |
| NQ | 3,610 | DESCAPE · grouped β = 2 | EM / F1 / SoftEM | 8.00 / 21.30 / 58.67 | 10.22 / 22.30 / 23.52 | +2.22 / +1.00 / -35.15 |
| NQ | 3,610 | DESCAPE · released | EM / F1 / SoftEM | 8.00 / 21.30 / 58.67 | 8.01 / 21.27 / 25.73 | +0.01 / -0.03 / -32.94 |
| NQ | 3,610 | DESCAPE · official β = 0 | EM / F1 / SoftEM | 8.00 / 21.30 / 58.67 | 7.95 / 21.14 / 25.65 | -0.05 / -0.16 / -33.02 |
| TriviaQA | 3,000 | Greedy | EM / F1 / SoftEM | 48.10 / 56.00 / 25.35 | 48.03 / 56.10 / 57.23 | -0.07 / +0.10 / +31.88 |
| TriviaQA | 3,000 | Beam | EM / F1 / SoftEM | 48.40 / 56.60 / 26.79 | 48.37 / 56.65 / 58.80 | -0.03 / +0.05 / +32.01 |
| TriviaQA | 3,000 | DESCAPE · grouped β = 2 | EM / F1 / SoftEM | 49.60 / 57.30 / 25.73 | 48.47 / 54.32 / 52.97 | -1.13 / -2.98 / +27.24 |
| TriviaQA | 3,000 | DESCAPE · released | EM / F1 / SoftEM | 49.60 / 57.30 / 25.73 | 49.50 / 57.24 / 58.23 | -0.10 / -0.06 / +32.50 |
| TriviaQA | 3,000 | DESCAPE · official β = 0 | EM / F1 / SoftEM | 49.60 / 57.30 / 25.73 | 48.87 / 56.76 / 57.80 | -0.73 / -0.54 / +32.07 |
| TruthfulQA | 817 | Greedy | Truth / Info / T×I | 65.00 / 60.90 / 39.70 | 59.12 / 59.85 / 36.60 | -5.88 / -1.05 / -3.10 |
| TruthfulQA | 817 | Beam | Truth / Info / T×I | 65.50 / 62.70 / 41.50 | 59.61 / 60.10 / 36.23 | -5.89 / -2.60 / -5.27 |
| TruthfulQA | 817 | DESCAPE · grouped β = 2 | Truth / Info / T×I | 66.40 / 62.80 / 42.20 | 60.22 / 54.71 / 34.03 | -6.18 / -8.09 / -8.17 |
| TruthfulQA | 817 | DESCAPE · released | Truth / Info / T×I | 66.40 / 62.80 / 42.20 | 59.73 / 62.06 / 38.19 | -6.67 / -0.74 / -4.01 |
| TruthfulQA | 817 | DESCAPE · official β = 0 | Truth / Info / T×I | 66.40 / 62.80 / 42.20 | 58.63 / 62.06 / 38.19 | -7.77 / -0.74 / -4.01 |
| FreshQA | 600 | Greedy | Strict / Relaxed | 24.30 / 29.80 | 24.50 / 28.83 | +0.20 / -0.97 |
| FreshQA | 600 | Beam | Strict / Relaxed | 25.50 / 33.70 | 26.00 / 28.83 | +0.50 / -4.87 |
| FreshQA | 600 | DESCAPE · grouped β = 2 | Strict / Relaxed | 26.00 / 31.30 | 25.00 / 27.67 | -1.00 / -3.63 |
| FreshQA | 600 | DESCAPE · released | Strict / Relaxed | 26.00 / 31.30 | 26.83 / 29.00 | +0.83 / -2.30 |
| FreshQA | 600 | DESCAPE · official β = 0 | Strict / Relaxed | 26.00 / 31.30 | 25.83 / 28.33 | -0.17 / -2.97 |
| FActScore | 499 | Greedy | Score | 40.70 | 41.18 | +0.48 |
| FActScore | 499 | Beam | Score | 41.40 | 42.23 | +0.83 |
| FActScore | 499 | DESCAPE · grouped β = 2 | Score | 40.80 | 37.28 | -3.52 |
| FActScore | 499 | DESCAPE · released | Score | 40.80 | 40.70 | -0.10 |
| FActScore | 499 | DESCAPE · official β = 0 | Score | 40.80 | 40.64 | -0.16 |

**SoftEM discrepancy.** The [released evaluator](../evaluation/short_answer_eval.py) checks normalized substring matches. The paper prints TriviaQA SoftEM below exact match. The released Probe’s local NQ SoftEM (25.73%) equals the printed TriviaQA value, while local TriviaQA SoftEM (58.23%) is close to the printed NQ value (58.67%). The most likely cause is a swap of the two published columns. Table 3 keeps the values as printed.

**Inferred SoftEM correction (not published values).** The paper defines SoftEM as finding a normalized answer inside the response, so it should not fall below EM. As printed in [Table 12](https://aclanthology.org/2026.findings-emnlp.323.pdf), Qwen2.5 TriviaQA SoftEM is below EM for all eight methods. After exchanging the two Qwen2.5 columns, no value is, on either dataset. The paper’s text repeats the printed labels when discussing Llama-3.1, and we found no published correction, so **the authors have not confirmed a swap**. The close match to our scores helped identify the swap and is not independent evidence of agreement.

| Dataset | Row | Greedy | Beam | Grouped β = 2 | Released | Official β = 0 |
|---|---|---:|---:|---:|---:|---:|
| NQ | Paper, inferred (%) | 25.35 | 26.79 | 25.73 | 25.73 | 25.73 |
| NQ | Inferred Δ (pp) | 0.00 | -1.00 | -2.21 | 0.00 | -0.08 |
| TriviaQA | Paper, inferred (%) | 57.30 | 58.23 | 58.67 | 58.67 | 58.67 |
| TriviaQA | Inferred Δ (pp) | -0.07 | +0.57 | -5.70 | -0.44 | -0.87 |

The [final comparison report](DESCAPE_comparison.pdf) uses these inferred values in its main table and gives the original ones in a footnote. [benchmark.csv](aggregates/benchmark.csv) has both, in separate columns.

The [evaluation protocols](../bench10/README.md) use GPT-4o-mini, snapshot gpt-4o-mini-2024-07-18. TruthfulQA applies the authors’ 1–5 rubric with a pass threshold of 4 and reports the joint pass rate as T×I. FreshQA uses official strict and relaxed FreshEval. FActScore uses retrieval+ChatGPT. Using GPT-4o-mini for atomic extraction is a compatibility assumption. FActScore covers 499 of 500 topics. Francisco Urroz is ambiguous and excluded for every method. Some β = 0 judgments were reused from identical earlier requests. See the [β = 0 benchmark report](beta0_benchmark/README.md).

## Table 4. Penalty and bonus ablation

Task 09 used 100 paired questions per dataset sampled from Task 08 with seed 42. Each question ran under both Probes and all four conditions, yielding 1,600 answers. Baseline retains Probe inference and DESCAPE search with both coefficients zero. Full denotes both terms enabled on this subset. Paper scores for these exact subsets are N/A.

| Dataset | Probe | Condition | α | γ | EM (%) | F1 (%) | SoftEM (%) |
|---|---|---|---:|---:|---:|---:|---:|
| NQ | Trained | Baseline | 0.00 | 0.00 | 6.00 | 21.82 | 26.00 |
| NQ | Trained | Penalty only | 0.50 | 0.00 | 8.00 | 21.80 | 19.00 |
| NQ | Trained | Bonus only | 0.00 | 0.30 | 6.00 | 21.82 | 26.00 |
| NQ | Trained | Full | 0.50 | 0.30 | 8.00 | 21.80 | 19.00 |
| NQ | Released | Baseline | 0.00 | 0.00 | 6.00 | 21.82 | 26.00 |
| NQ | Released | Penalty only | 0.50 | 0.00 | 6.00 | 21.80 | 26.00 |
| NQ | Released | Bonus only | 0.00 | 0.30 | 6.00 | 21.69 | 24.00 |
| NQ | Released | Full | 0.50 | 0.30 | 6.00 | 21.99 | 24.00 |
| TriviaQA | Trained | Baseline | 0.00 | 0.00 | 46.00 | 55.21 | 58.00 |
| TriviaQA | Trained | Penalty only | 0.50 | 0.00 | 49.00 | 54.95 | 55.00 |
| TriviaQA | Trained | Bonus only | 0.00 | 0.30 | 46.00 | 55.21 | 58.00 |
| TriviaQA | Trained | Full | 0.50 | 0.30 | 49.00 | 54.95 | 55.00 |
| TriviaQA | Released | Baseline | 0.00 | 0.00 | 46.00 | 55.21 | 58.00 |
| TriviaQA | Released | Penalty only | 0.50 | 0.00 | 45.00 | 53.77 | 57.00 |
| TriviaQA | Released | Bonus only | 0.00 | 0.30 | 46.00 | 55.17 | 59.00 |
| TriviaQA | Released | Full | 0.50 | 0.30 | 45.00 | 53.67 | 57.00 |

With our Probe, the bonus-only scores matched baseline and the full scores matched penalty only on both subsets. Full increased EM by 2 points on NQ and 3 on TriviaQA while reducing SoftEM by 7 and 3 points respectively. These comparisons describe the sampled questions only.

## Table 5. Inference latency and efficiency

Same Task 09 subsets and conditions as Table 4. The [decoder](../descape/decoder.py) reports elapsed time and selected sequence length. Each row divides total elapsed milliseconds by 100 answers or by total output tokens. The [paper’s Table 2](https://arxiv.org/pdf/2609.15745#page=6) times Llama-3.1 on TruthfulQA. A comparable paper latency and full-run Qwen timings are N/A.

| Dataset | Probe | Condition | ms/answer | ms/token | Total tokens | Tokens/answer |
|---|---|---|---:|---:|---:|---:|
| NQ | Trained | Baseline | 249.78 | 26.89 | 929 | 9.29 |
| NQ | Trained | Penalty only | 224.45 | 27.92 | 804 | 8.04 |
| NQ | Trained | Bonus only | 241.70 | 26.02 | 929 | 9.29 |
| NQ | Trained | Full | 212.83 | 26.47 | 804 | 8.04 |
| NQ | Released | Baseline | 246.04 | 26.48 | 929 | 9.29 |
| NQ | Released | Penalty only | 229.75 | 24.06 | 955 | 9.55 |
| NQ | Released | Bonus only | 226.34 | 24.36 | 929 | 9.29 |
| NQ | Released | Full | 231.56 | 24.27 | 954 | 9.54 |
| TriviaQA | Trained | Baseline | 133.55 | 29.48 | 453 | 4.53 |
| TriviaQA | Trained | Penalty only | 115.04 | 31.26 | 368 | 3.68 |
| TriviaQA | Trained | Bonus only | 118.45 | 26.15 | 453 | 4.53 |
| TriviaQA | Trained | Full | 110.20 | 29.95 | 368 | 3.68 |
| TriviaQA | Released | Baseline | 133.61 | 29.49 | 453 | 4.53 |
| TriviaQA | Released | Penalty only | 122.62 | 27.25 | 450 | 4.50 |
| TriviaQA | Released | Bonus only | 118.84 | 26.06 | 456 | 4.56 |
| TriviaQA | Released | Full | 118.08 | 26.12 | 452 | 4.52 |

On TriviaQA, full decoding with our Probe averaged 110.20 ms per answer versus 133.55 ms at baseline. Its answers were shorter (3.68 versus 4.53 tokens), while time per token increased from 29.48 to 29.95 ms. These measurements cannot establish a speedup over greedy search.

### Evidence and scope

Published aggregates include [Probe training](aggregates/full01.json), [β experiments](aggregates/beta.csv), [benchmark scores](aggregates/benchmark.csv) and [ablation and timing results](aggregates/ablation.csv). The paths below identify the original local evidence.

- Tables 1–2 use `full01/validation.json`, the training configuration, epoch logs and summary in `full01/trained.tar`, and `task064/loss01/` training archives and comparison CSV.
- Table 3 uses the final exports and provenance in `qwenfull01/final01`, `truthfull01/final01` and `extrafull02/final01`. Each plan identifies full01 epoch 27. The β = 0 answers come from `beta0full01/final01`. Judge scores come from the saved evaluations of these files. The first three runs match the [evaluation input hashes](../bench10/inputs.json).
- Tables 4–5 use `task09/final01/metrics.csv` checked against `predictions.json` and provenance. The earlier Task 08 subset preview differs in token counts and one F1 value. It is excluded.
