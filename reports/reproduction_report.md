# DESCAPE Probe reproduction and controlled loss ablation

> **Later result:** this report covers the early 100-prompt pilot. With 3,000 prompts and the official split, β = 0 reaches a validation Spearman of 0.726, against 0.060 for β = 2. See the [independent audit, §9](independent_audit/README.md#9-result-of-the-β--0-experiment) and the [final comparison](DESCAPE_comparison.pdf). The numbers below are unchanged.

**Research progress report · 29 December 2026 · Qwen2.5-7B-Instruct · Dolly-15k**  
Source collection `mid01` · CPU replay and paired training `loss01` · Exploratory validation results

## Main finding

The original Spike Huber setting **β = 2 reproduced the earlier run’s failure**. At epoch 11 the Probe ranked candidates worse than a baseline using only candidate rank (pooled Spearman 0.1405 versus 0.2268). Its mean prediction was 9.0241 against a mean target of −2.0136. It classified all 9,380 validation candidates as risky at every epoch.

Changing only β produced a different outcome on the same data. At epoch 11, ordinary Huber (β = 0) raised pooled Spearman to **0.4846**, moved mean within-step Spearman from −0.0438 to **0.2625**, and lowered MAE from 11.054 to **3.299**. Yet it detected only 72 of 1,113 high-attribution candidates. Its selected checkpoint detected none. **Ranking quality and threshold utility led to different conclusions.**

This study reproduces the intermediate Probe experiment and examines its objective. It makes no claim about improved generation, factual accuracy, or reproduction of the paper’s full benchmark suite.

## 1. Research question and design

The [DESCAPE paper](https://arxiv.org/abs/2609.15745) uses a Probe to estimate how much a candidate’s log probability changes when selected MLPs are ablated. We asked whether the positive-target weighting in that regression objective could explain the large positive errors observed in the 100-prompt run. The intervention changed β only. **β = 2 is the original reproduction condition.** Values 0, 0.25, 0.5 and 1 are diagnostic ablations.

| Component | Setting |
|---|---|
| Collection | Qwen2.5-7B-Instruct in FP16, 100 Dolly QA prompts, four shards of 25, greedy prefixes, minimum 5 steps before EOS termination, cap 64 |
| Supervision | 4,986 decoding steps × 10 candidates = 49,860 signed attribution targets |
| Grouped split | Seed 42, nominal 80/20 by source group, 40,480 training pairs and 9,380 validation pairs across 20 held-out groups |
| Probe | 7,168 inputs → 256 → 128 → signed scalar, GELU and dropout 0.1 between linear layers |
| Training | 30 epochs, AdamW, learning rate 0.0003, weight decay 0.01, global gradient norm clipped to 1, Huber transition 1 |
| Updates | 79 batches of 512 and one of 32 each epoch, 2,400 updates per condition |
| Execution | One CPU replay job and five CPU training jobs on CHTC, two Torch threads per job, no additional collection |
| Logged runtime | Python 3.12.3, PyTorch 2.11.0+cu128 on CPU, Transformers 5.20.2, SciPy 1.15.3, NumPy 2.4.6 |

### Implementation audit

The [collector](../reimplementation/probe_dataset.py) filters open, closed and general QA, includes available context and uses reference length to set an answer-length instruction. At each prefix the [ablation code](../reimplementation/ablation.py) zeros MLP outputs in zero-based blocks 12–18 inclusive. For a top-ten token *v* from the original model, the label is

$$
y(v)=\log p_{\mathrm{original}}(v\mid x)-\log p_{\mathrm{ablated}}(v\mid x).
$$

Both views use the same prefix and candidate ID. The [feature hook](../reimplementation/probe_data.py) takes the original last-position block-18 output. The [compact dataset](../reimplementation/compact.py) pairs it with the candidate’s frozen input embedding. The two 3,584-dimensional halves share the same token alignment as the stored label. Float32 log-softmax is applied after the model forward pass. A negative mean across equally counted top-ten tokens is possible because this average does not weight tokens by their model probabilities.

The [local loss](../reimplementation/probe.py) and [released trainer](../train_probe.py) agree on the signed Huber residual and the batch normalization. Given one shuffled batch of candidate pairs,

$$
p_i=\frac{\exp(\beta\max(0,y_i))}{\sum_j\exp(\beta\max(0,y_j))},
\qquad L=\sum_i p_i\,\mathrm{Huber}_1(\hat y_i-y_i).
$$

Only the weight logits clamp negative targets. Multiplication by batch size cancels the mean reduction. A numerically stable softmax can still concentrate nearly all weight on one candidate. The code review found no sign reversal, label clipping in the residual, or extra batch-size factor.

Several choices limit comparisons with the [official release](https://github.com/hayeonggg/DESCAPE/tree/f0e93efafeaf8822c3e37305fc32f1fdd810b600). The local collector recomputes full prefixes, while the release uses dual KV caches and defaults to 128 steps. Ranking log probabilities instead of logits can change ties. The [local split](../reimplementation/train_probe.py) keeps prompts linked by identical normalized instructions or shared nonempty context together. The released trainer splits candidate pairs, so siblings can cross partitions. Its final evaluation also passes all records to the final head. The exact sample membership behind published tables cannot be inferred from this CLI alone.

## 2. What the weight replay showed

[Replay](../reimplementation/task063/weight_replay.py) used the first training shuffle with no Probe fitting. Each update contributes equally. The mean largest share averages the maximum normalized weight in each batch. Effective size averages $1/\sum_i p_i^2$ over batches. It measures weight concentration, not the number of examples read or independent gradient contributions. At β = 0, the short final batch brings the mean from 512 to 506.

| β | Mean largest share | Effective size | Weight on targets > 3 | Slope at zero | Optimal constant |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.23% | 506.00 | 11.4746% | +0.3051 | −1.604 |
| 0.25 | 3.12% | 245.56 | 33.7480% | −0.1101 | +0.687 |
| 0.5 | 20.50% | 25.07 | 74.4972% | −0.7018 | +7.088 |
| 1 | 55.91% | 3.52 | 99.3340% | −0.9952 | +11.027 |
| **2** | **77.57%** | **1.76** | **99.9993%** | **−1.0000** | **+11.477** |

![First-epoch weight concentration, effective size and optimal constant by beta](figures/replay.svg)

*Figure 1. First-shuffle replay. The middle panel uses a logarithmic scale. The horizontal positions denote the five tested settings. The constant minimizes the average replayed batch loss with all predictions constrained to the same value.* [High-resolution PNG](figures/replay.png)

The scalar derivative at zero became negative between the tested settings 0 and 0.25. At β = 2, a zero-valued constant predictor would receive nearly the largest possible upward push from Huber loss. The replay puts 99.9993% of its weight on targets above 3, compared with 11.4746% under uniform within-batch weighting. This is direct evidence of a large shift in the objective. The scalar optimum is a diagnostic reference, not a forecast of the neural network’s mean prediction.

## 3. Fixed-epoch comparisons

Epoch 11 anchors the comparison to the original validation winner. Epoch 30 is the common training endpoint. Epoch 11 was already chosen using these data. Neither comparison is an independent test.

**Reading the tables.** Pool ρ ranks all 9,380 pairs. Step ρ averages tie-aware Spearman correlations within each of 938 complete ten-candidate prefixes. All steps were defined throughout. MAE and bias use natural-log units, with bias defined as prediction minus target. ESS and Max share are the training means for that specific epoch. The other columns use validation data.

**Risk definition.** A value ≥ 3 enters the risk zone. FPR divides false positives by the 8,267 targets below 3. Recall divides true positives by the 1,113 targets at or above 3. I derived true positives by subtracting logged false positives from logged predicted positives. Replay reports strictly greater than 3, a slightly different boundary. These labels measure ablation sensitivity, not independently judged hallucinations.

### Table 1. Epoch 11

| β | Epoch | Pool ρ | Step ρ | MAE | Bias | FPR | Recall | ESS | Max share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11 | 0.4846 | 0.2625 | 3.299 | −0.337 | 0.82% | 6.47% | 506.00 | 0.23% |
| 0.25 | 11 | 0.4617 | 0.2710 | 3.558 | +1.198 | 10.44% | 29.65% | 250.72 | 2.89% |
| 0.5 | 11 | 0.4300 | 0.1950 | 4.334 | +2.603 | 31.97% | 58.13% | 26.00 | 19.11% |
| 1 | 11 | 0.1376 | −0.0047 | 10.509 | +10.489 | 100.00% | 100.00% | 3.37 | 56.07% |
| **2** | 11 | 0.1405 | −0.0438 | 11.054 | +11.038 | 100.00% | 100.00% | 1.69 | 78.57% |

At this epoch, β = 0 exceeded the rank baseline by 0.2578 and β = 2 fell short by 0.0863. β = 0.25 had the highest within-step correlation. Moving from 0 to 0.25 increased true positives from 72 to 330 and false positives from 68 to 863. β = 0.5 detected 647 positives at the cost of 2,643 false positives. Both larger β values flagged every candidate.

### Table 2. Epoch 30

| β | Epoch | Pool ρ | Step ρ | MAE | Bias | FPR | Recall | ESS | Max share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 30 | 0.4811 | 0.2703 | 3.278 | −0.094 | 1.56% | 8.81% | 506.00 | 0.23% |
| 0.25 | 30 | 0.4544 | 0.2718 | 3.478 | +0.875 | 7.89% | 24.26% | 253.00 | 2.75% |
| 0.5 | 30 | 0.4377 | 0.2548 | 3.816 | +1.169 | 16.49% | 37.47% | 27.22 | 17.16% |
| 1 | 30 | 0.1291 | 0.0277 | 8.834 | +8.778 | 99.89% | 99.91% | 3.80 | 51.54% |
| **2** | 30 | 0.1049 | −0.0124 | 11.019 | +11.003 | 100.00% | 100.00% | 1.87 | 73.84% |

The ordering by pooled correlation and MAE persisted. At β = 0.5, within-step ρ rose from 0.1950 to 0.2548 and FPR fell from 31.97% to 16.49%, while recall fell by 20.66 percentage points. At β = 0.25 the within-step lead over ordinary Huber was just 0.0015. The data do not establish a reliable difference of that size.

![Four panels showing validation ranking, absolute error and signed bias through all 30 epochs](figures/training.svg)

*Figure 2. Validation trajectories on the common split. The vertical guide marks epoch 11. The pooled baseline assigns each rank its mean training label. Curves show one seed per condition. Markers indicate epochs 1, 11 and 30.* [High-resolution PNG](figures/training.png)

Pooled and within-step correlations describe different behavior. A model can rank easy versus difficult prefixes while assigning almost the same value to all candidates at a given prefix. At β = 2, within-step correlation remained negative throughout the 30 epochs despite positive pooled correlation at the selected epoch. An additive correction to the prediction mean would leave the ranks unchanged. The observed failure includes both an offset and weak candidate ordering.

## 4. Validation-selected checkpoints

### Table 3. Highest pooled validation Spearman per condition

| β | Epoch | Pool ρ | Step ρ | MAE | Bias | FPR | Recall | ESS | Max share |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 0.4945 | 0.1674 | 3.240 | −0.098 | 0.00% | 0.00% | 506.00 | 0.23% |
| 0.25 | 1 | 0.4696 | 0.1566 | 3.600 | +1.629 | 13.96% | 32.97% | 245.56 | 3.12% |
| 0.5 | 23 | 0.4458 | 0.2450 | 4.030 | +1.432 | 22.78% | 44.92% | 27.71 | 18.06% |
| 1 | 11 | 0.1376 | −0.0047 | 10.509 | +10.489 | 100.00% | 100.00% | 3.37 | 56.07% |
| **2** | 11 | 0.1405 | −0.0438 | 11.054 | +11.038 | 100.00% | 100.00% | 1.69 | 78.57% |

Selection maximized pooled ρ over the same 30 epochs, retaining the earliest tie. All five selected epochs matched the saved best checkpoints. The peak pooled scores at β = 0 and 0.25 occurred at epoch 1 when within-step ranking was substantially weaker than at epoch 30. At β = 0 the selected head marked **zero** candidates risky. Its 0% FPR therefore coexisted with 0% recall. Conversely, the selected β = 2 head’s 100% recall came from marking everything risky. Neither extreme discriminates high from low attribution at this threshold.

## 5. Interpretation and limits

**Supported by this comparison.** On the paired data, reducing β from 2 to 0 substantially reduced positive bias and MAE while improving both ranking metrics at the two common epochs. β = 0, 0.25 and 0.5 all exceeded the candidate-rank baseline at both epochs. β = 1 and 2 stayed below it. Ordinary Huber was strongest for pooled ranking and MAE. No single setting dominated all threshold and ranking measures.

**Mechanism still under investigation.** The replay and the controlled intervention support spike weighting as a major contributor to positive bias here. One plausible explanation for poor within-step ranking is that large weights concentrate updates on unusually positive examples and leave little information about competing tokens. The logs contain no per-example gradients or feature contributions. They cannot separate that explanation from feature scaling, limited data diversity or optimization effects. Weight mass alone cannot establish which examples dominate parameter updates.

**Limits on inference.** The 100-prompt collection contains correlated candidates and repeated prefixes. Only 20 source groups contribute validation observations. The same split informed the first diagnosis, the choice of comparisons and the checkpoint selection. One seed controls randomness across arms but supplies no estimate of run-to-run variation. No independent test set, group-level uncertainty estimate or threshold sweep is available. The short collection cap also changes the population of steps relative to longer runs.

The earlier greedy, beam and DESCAPE example established that the generation pipeline ran. The loss ablation evaluates cached Probe outputs. It does not measure generated-answer quality or establish that a different β improves decoding. A future evaluation could separate threshold calibration from testing, prespecify the ranking and risk objectives, repeat paired seeds and evaluate independent groups before considering any generation claim.

## 6. Artifact verification and reproducibility

The local audit used the downloaded `task064/loss01/` directory read-only. [Audit evidence](audit.json) records input and checkpoint SHA-256 digests. [Full epoch table](epoch_metrics.csv) contains all 150 logged observations plus derived true-positive counts and recall.

| Check | Outcome |
|---|---|
| Manifest and code | The experiment digest matched replay and the five summaries. The wrapper, CPU template and diagnostic archive matched manifest hashes. Archived diagnostic Python files matched the local copies byte for byte. |
| Replay | The two replay JSON files were byte-identical. The β = 2 mean share and effective size differed from the original receipt values recorded in the manifest by less than 0.00000005 each. All five first-epoch training means matched replay within relative tolerance 0.000001. |
| Pairing | The five archives shared collection metadata, group IDs, split hash, runtime and initial parameter hash. Batch-order and Torch RNG hashes matched across arms at each epoch. |
| Logs and tables | Six scheduler logs reported normal exit 0. All 150 epoch records agreed between stdout, archived JSONL and summaries. All 15 CSV rows matched the corresponding records. Logged counts reproduced the FPRs and logged means reproduced signed bias. |
| Checkpoints | Both heads in each of five archives loaded on CPU using weights-only deserialization. All ten state dictionaries fit the Probe strictly with finite float32 tensors. Configurations, groups and metrics matched the relevant best or final epoch. |
| Original reference | β = 2 reproduced the manifest’s original epoch 11, train loss 1.299260, validation Huber 10.554779 and pooled ρ 0.1404776112 exactly at stored precision. |

**Environment warning.** All six stderr files recorded an initial missing Transformers import and a pip conflict between spin 0.17 and click 8.5.1. The wrapper installed job-local dependencies and the recorded runtime agreed across jobs. No job failed. The warning remains a reproducibility concern for future environment builds.

**Verification boundary.** The download lacked the source code.tar, compact shards, embedding table, original validation receipt, original mid01 head and individual validation predictions. The audit verified cross-file agreement and checkpoint integrity. It could not independently regenerate the labels, recompute correlations from candidate-level outputs, or compare the original and repeated model tensors. Source identity for these missing inputs relies on recorded hashes and worker checks.

Run from the repository root with the local project environment. The following command regenerates the audit JSON, epoch CSV and figures in this report directory. It performs no training and writes no checkpoints.

```bash
python -B -m reports.audit ${HOME}/DESCAPE-results/task064/loss01
```

[Audit script](audit.py) · [Figure and table script](plots.py) · [Experiment protocol](../task064/README.md) · [Consolidated results](reproduction_results.md)
