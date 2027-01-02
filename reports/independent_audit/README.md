# DESCAPE independent reproduction audit

1 January 2027 · Qwen2.5-7B-Instruct · CPU only, read-only. No training of Probes, GPU jobs, CHTC submissions or API calls. No existing file was changed.

> **Update, same day:** the β = 0 run recommended here has been done and matches the released Probe. See §9, which also corrects the "held out by all three" table in §4.2. The β = 0 Probe has since been benchmarked and closes the FActScore gap (§9.5). The text below is the original audit, with notes where §9 changes it.

## 1. Conclusion

**The reproduction's code is not the cause of the Probe bias. The published training objective (β = 2) is, and the authors' released Qwen Probe was not fitted to that objective.**

| # | Finding | Status |
|---|---|---|
| 1 | Our loss, optimizer step, label collector and benchmark decoder match the official code numerically. | Confirmed |
| 2 | The released Probe was trained on essentially our dataset: the same 3,000 Dolly prompts in the same order, split by the official rule with seed 42. Data construction and split are therefore ruled out as the main cause. | Confirmed (§4.2) |
| 3 | The released Probe is at the optimum of ordinary, unweighted Huber loss (implied β ≈ 0.01) and far from any optimum of the β = 2 loss. | Confirmed for the final weights (§4.3) |
| 4 | Under β = 2, a high constant bias is what the loss asks for. Even the released Probe's ranking, recalibrated to β = 2, would mark 100% of candidates as risk. | Confirmed (§4.4) |
| 5 | The reported ρ = 0.7997 for the released Probe is inflated: about 80% of those rows were in its training set. | Confirmed (§4.2) |
| 6 | Retraining with β = 0 will reproduce the released Probe. | Untested at audit time. **Now confirmed, §9** |

How the authors arrived at an unweighted fit is unknown. Possible explanations include a different configuration, an earlier code version, or a weighting bug in private code. This audit does not show intent or error on their part.

## 2. The original method

Sources: [paper](https://arxiv.org/pdf/2609.15745), main text and appendices A–J, and [official code](https://github.com/hayeonggg/DESCAPE) at commit `f0e93ef`. Both were accessible. The appendix K–M case studies and prompt tables were only skimmed.

- **Motivation.** Early factual errors compound during generation. The authors want a signal internal to the model that flags risky tokens before they are chosen.
- **Ablation and target.** MLP outputs in a seven-layer window are set to zero. The signal for token *v* is δ(v) = log p(v) − log p_ablated(v) on the same prefix. Positive values mean the MLPs supported the token. The window with the largest mean effect on TriviaQA answers is chosen: layers 12–18 for Qwen and Llama, 20–26 for Mistral.
- **Interpretation.** Moderate δ is read as factual recall, and very high δ as a hallucination spike. δ is an attribution measure, not a factuality label.
- **Training data.** Greedy generation on up to 3,000 Dolly QA prompts, with separate caches for the original and ablated models. Each step records the original model's top 10 tokens.
- **Probe.** Input is the block-18 hidden state joined to the candidate's input embedding (2 × 3,584). The network is 7,168 → 256 → 128 → 1 with GELU and dropout 0.1.
- **Training.** AdamW, learning rate 3e-4, batch 512, 30 epochs, gradient clipping at 1, 80/20 split. The checkpoint with the best validation Spearman is kept.
- **Spike Huber loss.** L = Σᵢ pᵢ · Huber₁(δ̂ᵢ − δᵢ), with p = softmax(β · max(0, δ)) over the batch. β multiplies δ *inside an exponential*, so a candidate at δ = 10 outweighs one at δ = 5 by e^(5β): about 22,000 to 1 at β = 2.
- **Scoring.** S = log p − 0.5 · max(0, δ̂ − 3) + 0.3 · 1[0.5 ≤ δ̂ < 3].
- **Search.** Five beams, 12 candidates each, duplicate removal, length normalization with exponent 0.6, and early stopping.
- **Evaluation.** TruthfulQA and FreshQA with a GPT-4o-mini judge, FActScore, and NQ and TriviaQA with EM, F1 and SoftEM.

## 3. Paper, official code and our implementation

### 3.1 Core pipeline

| Component | Paper | Official code | Ours | Verdict |
|---|---|---|---|---|
| Target δ, sign and scale | Eq. 2 | `collect_labels.py:163-172` | `cached_collection.py:50,70-75` | Match |
| MLP zeroing, inclusive span | §3.2 | `collect_labels.py:82,103-110` | `ablation.py:40-58` | Match |
| Hidden state and embedding | Eq. 4 | `collect_labels.py:39`, `train_probe.py:43-45` | `cached_collection.py:27-38`, `probe.py:44-56` | Match |
| Loss | Eq. 3 | `train_probe.py:95-102` | `probe.py:59-74` | Match |
| Optimizer step and clipping | App. G | `train_probe.py:89,116-121` | `probe.py:77-86` | Match |
| Split | "80/20", unit not stated | Candidate pairs, `train_probe.py:151-154` | Whole prompt groups, `train_probe.py:17-51` | Deliberate difference, not the cause |
| Benchmark decoder | §4.2 | `descape/decoder.py` | `bench08/worker.py:20` subclasses the official decoder | Match |

File names in the "Ours" column are under `reimplementation/` unless a folder is shown.

### 3.2 Differences between the paper and the official code

| Topic | Paper | Official code | Consequence |
|---|---|---|---|
| **β for the released Qwen Probe** | 2.0 | Default 2.0, `train_probe.py:69,250` | Contradicted by the released weights (§4.3) |
| **Table 14 correlations** | Qwen 0.8129, Mistral 0.7974, Llama 0.8737 | Peak validation ρ stored in the checkpoints: 0.7256, 0.7237, 0.7853 | Table 14 is not these checkpoints' validation ρ. The trainer's final report (`train_probe.py:284`) scores **all** records, including training rows, which may explain it |
| "Triggered" steps | Steps where attribution spikes | Entropy above 2.0, `collect_labels.py:176` | The triggered-step ρ measures something different from its description |
| Window selection, multi-token answers | Each token scored at its own decoding step | Every answer token scored from the first position only, `find_layer_span.py:137-154` | Can change which window wins. Our `ablation.py:95-114` follows the paper |
| Repetition penalty and minimum length | Not mentioned | 1.2, and a minimum per task, `decoder.py:39-40` | Affects every DESCAPE result |
| Duplicate removal | "Exactly B distinct sequences" | Pool of 2B, then repeats the last candidate if short, `decoder.py:216,257-261` | Uniqueness is not guaranteed |
| Table 12, Qwen SoftEM | NQ 57.30, TriviaQA 25.35 (Greedy) | – | The columns look swapped. We measured NQ 25.35 and TriviaQA 57.23, and the other Qwen methods show the same pattern |

## 4. Numerical evidence

All tests use the archived `outputs/official_split01/validation.npz`: real targets and the predictions of all three Probes on 755,348 rows. Scripts are in this folder.

### 4.1 Our code matches the official code (`parity.py`)

| Test | Result |
|---|---|
| Loss and gradients: official, ours, and a hand-coded Eq. 3, on 150 batches of real targets | Largest difference 3.6e-5 |
| 20 optimizer steps on synthetic features with the same initial weights and dropout | Parameters identical |
| Label collector on a small random Qwen2, float32 and float16, 3,200 rows | Same token IDs, labels within 1e-6 |
| Benchmark decoder adapter against the official decoder | 30 of 30 outputs identical |

The repository's own tests also pass (121 run). The parity tests use a tiny random model, so they check logic rather than GPU numerics on the real one.

### 4.2 The released Probe was trained on our dataset (`search_n.py`, `split_recovery.py`)

A model usually fits its training rows better than its validation rows. I replayed the official seed-42 split for 9,050 possible dataset sizes and looked for the one whose "validation" rows had larger released-Probe errors.

- One size stood out: **2,073,780 rows**, against our 2,073,480. That is 30 decoding steps out of 207,348.
- I then aligned the two datasets prompt by prompt, allowing the row offset to change when a generation differs in length. About 4% of prompts needed a change, which is plausible for float16 runs on different GPUs.
- Offsets fitted on even-numbered steps were tested on odd-numbered steps. The error gap was **z = 34.6**. Five control sizes, including ours and the two nearest neighbours, gave −1.1 to 0.6.

| Recovered partition, 425,630 rows | Rows | Spearman ρ | MAE |
|---|---:|---:|---:|
| Authors' training rows | 340,810 | 0.8178 | 1.82 |
| Authors' validation rows | 84,820 | **0.72556** | 2.33 |
| *Peak validation ρ stored in the released checkpoint* | | ***0.72564*** | |

The stored value was not used in the fit, so this agreement is independent confirmation.

**One loose end.** The offset should finish at +300 rows. It reaches +420, then about +360 near the end. The last 1,290 rows belong to prompts the archive covers only partly, so I could not follow the remaining change. My first, simpler check, which assumed +300 for the whole tail, failed for this reason.

**What this changes.**

- Earlier reports say the released Probe's training membership is unknown (`reports/probe_control/official_split01/README.md:39-42`). It can now be recovered for Qwen.
- In the 84,978-row comparison, 80.2% of rows were in the released Probe's training set. On the 16,862 rows that **all three** Probes held out (`paired_clean.py`), the gap is slightly smaller but the conclusion is the same:

**Correction (§9.3):** about 23% of the rows in this table were released-Probe training rows, so its released ρ is too high. The corrected value is 0.730.

| Held out by all three | ρ | Mean bias | Risk | Bonus |
|---|---:|---:|---:|---:|
| Grouped split, β = 2 | 0.067 | +12.83 | 100% | 0% |
| Official split, β = 2 | 0.073 | +12.03 | 100% | 0% |
| Released | 0.743 | +0.03 | 6.0% | 19.5% |

- Even 0.726–0.743 (corrected: 0.724–0.730) is optimistic. The split is by candidate, so nearly every validation row shares its exact hidden state with training rows. Performance on new prompts is unmeasured here. The paper's own figure on TruthfulQA is 0.519 (Table 16).

### 4.3 The released Probe does not fit the β = 2 loss (`stationarity.py`, `implied_beta.py`)

At a trained optimum, the weighted average of the clipped errors should be near zero, because otherwise shifting the output bias would reduce the loss. The possible range is −1 to +1.

| β used for the weights | Our official-split Probe | Released Probe |
|---:|---:|---:|
| 0 | +0.994 | **+0.009** |
| 0.1 | – | −0.066 |
| 0.5 | +0.569 | −0.643 |
| 1 | +0.053 | −0.920 |
| 2 | **−0.106** | −0.945 |

Each Probe is evaluated on its own training rows. Our Probe passes near its true β, which shows the test works. The released Probe passes only near zero: **implied β = 0.012, 95% interval 0.004–0.019**.

Two other observations agree:

- The released validation curve climbs smoothly from 0.615 to 0.726. Both of our β = 2 curves wander between about −0.07 and +0.07.
- The paper reports a 2.79% false-risk rate for Qwen (Table 16). Our β = 2 Probes give 100%.

I also tried softmax weighting within each step and two simple linear or threshold weightings. None fits the released Probe. The test cannot distinguish Huber from other unweighted losses such as squared error, and it describes the final weights rather than the training history.

### 4.4 Why β = 2 produces the bias (`objective.py`)

- **The loss ignores almost all the data.** At β = 2, 99.999% of the weight falls on the 11.7% of targets above 3. The effective batch size is 1.8 of 512.
- **The loss rewards a high constant.** The best single constant prediction is +11.3, although the mean target is −2.05. Our grouped Probe averages 10.76.
- **Better ranking would not fix the bias.** The best linear recalibration of the released Probe for β = 2 keeps ρ = 0.80 but has a bias of +11.8 and marks 100% of candidates as risk. The bias comes from the objective, not from poor optimization.
- **The poor ranking is a separate problem.** On these rows, our grouped Probe scores 1.403 on its own β = 2 loss, no better than the constant (1.339). With under two effective examples per batch, it learned almost nothing beyond the offset. Its ρ of 0.066 is below the 0.238 obtained from candidate rank alone.

### 4.5 Effect on decoding

The grouped Probe subtracts 3.88 per token on average, and that adjustment varies by only 0.05 among candidates at the same step. On Dolly candidates it therefore acts as a near-constant charge per token, not a factuality signal. The released Probe's adjustment averages about zero.

With the decoder, prompts and judge held fixed, the β = 2 Probe scores 3.42 points below the released one on FActScore (95% interval 1.75–5.03, 499 topics). The released Probe lands within 0.10 points of the paper, so the decoding and evaluation pipeline is sound at that level. How a constant charge lowers the score is not established: a simple length argument predicts shorter outputs, yet these were longer (87.2 tokens against 80.7).

## 5. Discrepancies in our repository

No bug was found that explains the Probe result. These are the items to correct or disclose.

| Severity | Location | Issue |
|---|---|---|
| Medium | `reports/probe_control/official_split01/README.md:39-42`, `reports/probe_control/README.md` | Calls the released Probe's membership unknown and presents ρ = 0.7997 without noting that about 80% of rows were training rows |
| Medium | `bench08/worker.py:73` with `bench08/prepare.py:23` | Greedy and Beam use repetition penalty 1.0, while DESCAPE uses 1.2. "DESCAPE against Beam" therefore mixes the Probe with other search changes. The paper does not say what its baselines used |
| Medium | `reports/aggregates/benchmark.csv`, SoftEM rows | The ±27–35 point gaps come from the paper's apparent column swap, not from our results |
| Low | `reimplementation/train_probe.py:17-51` | Grouped split differs from the release. It is the better design for measuring generalization, but should be labelled as a change |
| Low | `reimplementation/generation.py`, `beam_search.py` | This reference decoder has no repetition penalty or early stopping. It did not produce the benchmark results |
| Low | Layer span | 12–18 was taken from the paper. No record of our own window search was found |

`chtc/official_split.py:30,52-58` fixes β at 2 and rejects anything else, so the β = 0 run needs a small separate variant.

## 6. Hypotheses not yet verified

1. **Training with β = 0 reproduces the released Probe.** Strongly suggested by §4.2–4.3, but not run. *Now confirmed, §9.*
2. **How the unweighted fit arose.** `--spike_weight 0`, older code, or a softmax over the wrong axis (which makes every weight equal) would all look the same in the final weights.
3. **The Llama and Mistral Probes are also unweighted.** Their stored curves are equally smooth, but we have no matching data.
4. **A β = 0 Probe recovers the FActScore gap.** Likely if item 1 holds. *Now supported, §9.5.*
5. **The paper's Table 14 includes training rows.** Consistent with the code. Our estimate over all rows is 0.80 against the published 0.813, so the match is not exact.
6. **High δ indicates hallucination.** This is the paper's central claim. Nothing in this audit or the reproduction tests it.

## 7. Recommended next steps

| Priority | Action | Cost | What it settles |
|---|---|---|---|
| **1** | Retrain on the official split with β = 0 and nothing else changed | One CPU job. The β = 2 run took 94 minutes on 4 CPUs | Hypothesis 1. Expect ρ near 0.62 after epoch 1 and near 0.726 by epoch 25, bias near 0 and risk near 6%. If ρ stays below about 0.65, this audit's explanation is incomplete |
| **2** | Ask the authors for the exact command and commit behind `probe_qwen.pt`, sharing §4.2–4.3 | None | Hypotheses 2, 3 and 5 |
| **3** | Correct the three medium items in §5 | None | Accuracy of our own reports |
| **4** | Train β = 0 on the grouped split | One CPU job | Ranking quality on unseen prompts |
| **5** | If step 1 succeeds, rerun generation and FActScore with that Probe | GPU and paid API, needs approval | Hypothesis 4 |
| **6** | Run DESCAPE's search with α = γ = 0 on the full benchmarks | GPU, needs approval | Separates the Probe's effect from the search changes |
| **7** | Repeat the window search using both scoring rules in §3.2 | GPU, needs approval | Whether 12–18 is robust for Qwen |

*Steps 1 and 5 are done; see §9.* Until step 1 is done, describe the β = 2 result as: *"The published configuration, run with the official trainer on effectively the authors' data, does not reproduce the released Probe."* Do not replace the β = 2 results with β = 0 results. Report both.

## 8. Reproducing this audit

From the repository root. Run `split_recovery.py main` first, because several later scripts read its alignment from `outputs/independent_audit/`. Each takes under a minute on this machine.

```sh
python -B reports/independent_audit/split_recovery.py main   # §4.2; "ctl" runs the controls
python -B reports/independent_audit/search_n.py              # §4.2, dataset-size search
python -B reports/independent_audit/paired_clean.py          # §4.2, rows held out by all three
python -B reports/independent_audit/implied_beta.py          # §4.3
python -B reports/independent_audit/stationarity.py          # §4.3
python -B reports/independent_audit/objective.py             # §4.4
python -B reports/independent_audit/parity.py                # §4.1
```

**Limits.** The original hidden states are not stored locally, so the full-size model was not rerun and label values were checked indirectly: by code parity, and by the released Probe fitting them with slope 1.01 and near-zero bias. Results cover Qwen only.

## 9. Result of the β = 0 experiment

CHTC job 12948755, 1 January 2027. One CPU job, one start, exit code 0, 61 minutes on 8 cores. Outputs are in `outputs/beta0_split01/`.

### 9.1 Setup

The official trainer ran unmodified on the same features, split, seed and settings as the β = 2 official-split run, starting from that run's saved random state. The saved configurations differ only in `spike_weight` (2 → 0). Rows were loaded in batches by worker processes, and 4 compute threads were used instead of 2. Batched loading gave bit-identical weights in a local test, but the thread count can change the last digits.

### 9.2 Training matches the released Probe

The predictions were written in §7 before the run.

| | Predicted | β = 0 | Released | β = 2, same split |
|---|---:|---:|---:|---:|
| Validation ρ, epoch 1 | 0.62 | 0.617 | 0.615 | −0.006 |
| Validation ρ, epoch 25 | 0.726 | 0.723 | 0.726 | 0.007 |
| Best validation ρ | – | 0.7256 (epoch 30) | 0.7256 (epoch 25) | 0.060 (epoch 29) |

Each Probe is scored on its own validation split. Over the 25 epochs stored in the released checkpoint, the two curves never differ by more than 0.003.

### 9.3 Identical rows, and a correction

The pre-written script (`beta0_compare.py`) gave the released Probe a small lead on 16,862 rows held out by both: ρ 0.743 against 0.731. **That lead was an error in this audit.** `split_recovery.py` saves the alignment fitted on even steps only, which was meant as a cross-check. It placed some released-Probe training rows in the held-out set (23% of them, among prompts where the new alignment is stable). The warning sign was a released ρ of 0.740 on rows that should have given about 0.726.

`beta0_clean.py` was written **after** seeing that result. It uses the β = 0 Probe's error to remove row difficulty, cross-fits the alignment, and keeps the 88% of prompts where both fits agree. The train/validation error gap rises from z = 62 to z = 132, and a control dataset size gives −1.9. The released ρ on its validation rows becomes 0.724, close to its stored 0.726.

| 73,700 rows held out by both | ρ | Mean bias | MAE | Risk | Bonus |
|---|---:|---:|---:|---:|---:|
| β = 0 | 0.727 | −0.02 | 2.343 | 5.9% | 18.4% |
| Released | 0.724 | +0.03 | 2.354 | 5.8% | 19.0% |
| β = 2, official split | 0.058 | +12.07 | 12.080 | 100% | 0% |
| β = 2, grouped split † | 0.065 | +12.90 | 12.905 | 100% | 0% |

† Trained on some of these rows. On the 15,830 rows held out by all Probes: β = 0 0.736, released 0.730, official split 0.059, grouped 0.067.

- β = 0 minus released: ρ +0.003 (95% interval 0.000 to 0.006), MAE −0.011 (−0.022 to 0.000). This is a practical tie. The interval covers sampling of prompts, not the remaining alignment error.
- The two Probes' scores correlate at 0.90 and fall in the same decoder zone for 84% of candidates. They are equivalent in quality, not the same Probe.
- On all 414,696 rows of our validation split, the released Probe scores 0.799 against 0.726, because about 80% of those rows were in its training set. On its own validation rows the advantage reverses for the same reason.

The implied-β result (§4.3) survives the correction (`beta0_implied.py`): released 0.017 (0.013 to 0.022). The new Probe, whose true β is 0, gives −0.015 (−0.022 to −0.008), so the method has an error of roughly 0.02 that its interval does not show. The released Probe is therefore consistent with β = 0.

### 9.4 What this settles

- **Confirmed:** changing β from 2 to 0 is enough to remove the bias and reproduce the released Probe's quality and learning curve.
- **Not settled:** how the authors got an unweighted fit. `--spike_weight 0` and a weighting bug would look the same.
- **Not tested:** performance on unseen prompts, and the Llama and Mistral Probes.

### 9.5 Benchmarks

The β = 0 Probe was run on all five benchmarks with the earlier prompts, decoder and judge. Details are in the [benchmark report](../beta0_benchmark/README.md).

- **Against released:** all twelve metrics are within 1.1 points. Two intervals exclude zero, TriviaQA EM (−0.63) and F1 (−0.49).
- **FActScore:** β = 0 40.64, released 40.70, β = 2 37.28. The 3.42-point gap in §4.5 falls to 0.06 (95% interval for β = 0 minus released: −1.26 to +1.14).
- **Limit:** the benchmarked β = 2 Probe used the grouped split, so that contrast changes the split as well as β. The β = 2 official-split Probe has not been benchmarked.

Suggested description: *"The released Qwen Probe is reproduced by the official trainer with β = 0, not with the published β = 2."* Report both runs.

```sh
python -B reports/independent_audit/beta0_compare.py   # pre-written comparison, superseded for held-out rows
python -B reports/independent_audit/beta0_clean.py     # corrected comparison
python -B reports/independent_audit/beta0_implied.py   # implied beta with control
```
