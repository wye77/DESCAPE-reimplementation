# Task 06.3 — Probe diagnostics

> **Historical:** the 3,000-prompt run put on hold below was later completed. See the [results report](../../reports/reproduction_results.md). The analysis is kept as written at the time.

## Decision

Keep the 3,000-prompt run on hold. First isolate the effect of the spike
weights on the existing 100-prompt cache. No sign, candidate indexing,
normalization or output activation bug was found in the paths checked.
There is strong evidence of upward pressure from the objective. Whether this
also explains weak ranking requires a controlled comparison.

The handoff supersedes the pending-results text in the Task 06.2 README.
It reports that mid01 completed Prepare, Collect, Validate, Train and Generate
for Qwen2.5-7B-Instruct on Dolly, with all three decoders completing. No
mid01 files were present locally. The figures below come from that handoff.
The local checkout cannot establish byte identity with the frozen run code.

| Measure | mid01 |
|---|---:|
| Prompts / steps / pairs | 100 / 4,986 / 49,860 |
| Training / validation pairs | 40,480 / 9,380 |
| Best epoch / total | 11 / 30 |
| Validation Spearman / training rank-mean baseline | 0.1404776 / 0.226759 |
| Mean prediction / target / signed error | 9.0241 / −2.0136 / +11.0377 |
| Predictions above 3 | 9,380 / 9,380 |
| Mean batch maximum share / effective size | 77.57% / 1.76 |

At threshold 3 every validation candidate incurs a positive excess penalty
and none qualifies for the factual bonus. This does not imply equal penalties
or that every generated token was penalized. With the reported negative mean
target, some true negatives must exist, and the validation false positive
rate among negatives is 100%. Precision still requires the true risk count.
Subtracting a constant can change threshold decisions but cannot improve
Spearman in exact arithmetic. Treat ranking and calibration separately.

## What follows from the weights alone

[diagnostics.py](../diagnostics.py) simulates the first training shuffle.
The share is a fraction of loss weight, not measured gradient magnitude.
Effective size is the batch average of 1 / sum(p²), not a count of rows read.

There are 79 batches of 512 and one of 32. If the maximum target in a
full batch is at most 1, its maximum share cannot exceed
exp(2) / (511 + exp(2)) ≈ 0.0143. Otherwise the largest share belongs to
a target above 1. Even discarding the short batch's entire contribution,
the **mean mass on targets above 1** is therefore at least
0.7757 − (79 × 0.0143 + 1) / 80 ≈ 0.749. This conservative bound assumes the
reported first-epoch replay and equal weight per update.

For a common scalar prediction c, each batch derivative is
sum(p_i × clip(c − y_i, −1, 1)). At zero, targets above 1 contribute −1
before weighting. All others contribute at most +1. The average derivative
is thus at most about −0.498. Gradient descent pushes a zero constant
**up** even without any features. This does not establish the optimum for
mid01, the actual network gradient or the cause of the full +11.04 error.

## Source and implementation audit

Compared against [Sections 3–4](https://arxiv.org/pdf/2609.15745#page=5),
[Appendices C–D](https://arxiv.org/pdf/2609.15745#page=15) and
[Appendices F–G](https://arxiv.org/pdf/2609.15745#page=16).
The local official files match [upstream f0e93ef](https://github.com/hayeonggg/DESCAPE/tree/f0e93efafeaf8822c3e37305fc32f1fdd810b600).

- **Targets.** [Official collector](../../collect_labels.py) and
  [local collection](../probe_dataset.py) use the same QA categories,
  reference-length hints, strong greedy prefix and minimum-step EOS rule.
  [Ablation](../ablation.py) zeros MLP outputs in inclusive blocks 12–18.
  [Inference](../inference.py) casts logits to float32 before log-softmax.
  Both views use the same candidate IDs for strong minus weak log probability.
  The local top 10 use log probabilities instead of logits, so rounding and
  ties can change ordering. Full-prefix recomputation replaces dual caches.
  The 64-step cap differs from the upstream default of 128. Uniform averaging
  over top-10 candidates is not a probability-weighted KL divergence.
  A negative average is compatible with a correct sign.
- **Features.** [Hook](../probe_data.py) captures the last position of the
  original block 18 output before ablation. [Compact storage](../compact.py)
  expands each prefix with the frozen input embedding for the same rank's
  ID. Alignment hashes check preservation of collected examples, not the
  original probabilities. The official collector stores half precision
  hidden states. Local float32 storage cannot recover precision already
  lost in the fp16 model. Both [heads](../../descape/probe.py) use
  7168 → 256 → 128 → 1 for Qwen with GELU, dropout 0.1 and signed output.
- **Loss.** [Local](../probe.py) and [official](../../train_probe.py)
  use signed Huber errors with threshold 1 and a single softmax over shuffled
  pairs. Only weight logits clamp negatives. Multiplication by batch size
  cancels the mean, leaving sum(p_i × Huber_i). Stable softmax avoids
  naive exponential overflow. Very small shares can round to zero, but
  concentration occurs even in exact arithmetic. Clipping the global
  gradient norm to 1 cannot restore relative weight. Both use AdamW at
  0.0003. The local finite-loss guard runs after the optimizer update.
  This is a robustness limitation, with no evidence of a nonfinite mid01 update.
- **Evaluation.** [Local trainer](../train_probe.py) disables dropout,
  uses ordinary validation Huber and pooled tie-aware Spearman, and selects
  the best defined rho. The rank baseline learns one mean per rank from
  training labels. The Probe has no explicit rank input. The official split
  randomly partitions individual pairs, allowing sibling candidates across
  splits. The local split holds out connected source groups. Official loss
  logs weight batch means equally, local logs weight by row count.
  Upstream main also calls evaluate(records) on the final head over the
  entire collection. That output differs from best validation rho.
  [Table 14](https://arxiv.org/pdf/2609.15745#page=18) uses 1k and 3k samples.
  Its exact evaluation membership cannot be inferred from the CLI alone.
  The official entropy flag uses entropy > 2 by default. Top-1 is a
  different subset and the compact files lack full-distribution entropy.

## Local checks performed

From the repository root, with the project Python environment active, run

```bash
HF_HUB_OFFLINE=1 python -B -m reimplementation.task063.parity
python -B -m reimplementation.task063.weight_replay
```

[Parity check](parity.py) used random CPU Qwen2 weights, one fixed token
prefix, eight steps and ten candidates per step. All 80 IDs matched.
Maximum absolute feature difference after matching upstream hidden rounding
was zero. Maximum target difference was 2.3842e−7. Loss and all parameter
gradients matched exactly for five beta values and both 512 and 32 rows,
including a +60 target. The check substitutes unused dataset and SciPy
imports and pretrained loaders. It does not test tokenization, SciPy metrics,
real fp16 Qwen outputs or the frozen cache.

[Weight replay](weight_replay.py) with no arguments is synthetic. For
511 labels of −2 and one +10, the optimal scalar moved from −1.9980
at beta 0 to +10.0000 at beta 2. This demonstrates a mechanism only.

## Proposed experiments in order

1. **Read-only replay.** On an authorized extracted copy with plan.json,
   validation.json, embeddings.bin and shard directories, use the original
   training environment including SciPy. Run
   `python -B -m reimplementation.task063.weight_replay PATH_TO_COPY`.
   This mode has not been run locally. Check receipt identity, validation
   group IDs against best.pt, counts and beta 2 replay against the figures
   above before interpreting other settings. The script uses only training
   labels for the objective. Compare the zero slope, scalar optimum and risk
   mass across beta. The scalar model gives each update equal weight and
   ignores AdamW dynamics. Inspect large labels by rank, group, EOS and step.
2. **Paired loss comparison.** Recheck original best and last checkpoints.
   Reproduce beta 2, then change only beta to 0, 0.25, 0.5 and 1. Keep the
   receipt, exact ordered indices, seed 42, initialization, batch order,
   dropout stream, CPU environment, delta, optimizer and 30 epochs fixed.
   Override the training argument only, leaving collection metadata intact.
   Use a fresh empty output directory per arm outside mid01. Compare epoch
   11 as the common reference, epoch 30 and each validation winner separately.
   If bias falls but rho stays weak, pursue candidate discrimination next.
3. **Feature controls.** Compare hidden and embedding RMS and first-layer
   contributions on training data. Measure prediction spread within each
   ten-candidate step. At beta 0 and 2 separately, zero each feature half
   in turn at evaluation, then retrain matched masked controls if informative.
   A hidden-only model must tie all ten candidates per step in eval mode.
   If embedding influence is negligible, test one fixed multiplier derived
   from training RMS only. Apply it identically on validation. This is an
   experimental departure from the paper. No extra collection is needed.
4. **Reporting.** Track pooled, top-1, within-step and per-group Spearman,
   counts of undefined correlations, MAE, signed bias, ordinary Huber,
   prediction quantiles, true and predicted risk prevalence, precision and
   false positive rate at 3. Compare with rank means on identical rows.
   Use paired resampling of held-out groups for uncertainty. For seed repeats,
   decouple initialization from split selection first, since the existing
   trainer shares its seed. Keep the validation groups frozen. Treat all
   tuned outcomes as exploratory. Require improved ranking relative to the
   rank baseline and useful risk discrimination before recommending scale-up.
