# Controlled comparison of the Qwen β = 2 and Released Probes

> **Later finding:** statements below that the released Probe’s training membership is unknown are superseded. The [independent audit](../independent_audit/README.md) recovered it: about 80% of the rows compared here were in its training set, so its correlation of 0.800 is too high. On rows it did not train on, it is about 0.724.

1 January 2027 · CPU only · full01, selected epoch 27

**The checkpoints are compatible at the input and architecture level. A paired evaluation is blocked by missing validation arrays.** The local full01 export contains trained.tar, validation.json and projection.json. The training tar contains the winner, last checkpoint, configuration, epoch log and summary. No row-level features, targets or paired prediction vectors were found. The [original handoff instructions](../../chtc/FULL_RUN.md) copied only these three artifacts. No synthetic features, pilot records or alternate datasets were used.

![Checkpoint weights, B2 validation summaries and simulated partition of real indices](comparison.png)

## What was verified on CPU

The archived training/best.pt matches outputs/extrafull02/primary.pt byte for byte. The other head matches checkpoints/probe_qwen.pt. Both SHA-256 values match the generation plan. The winner's collection settings agree with the validation receipt and the model directory fingerprint used for generation. The training summary and validation receipt have the same dataset identity. All 587 validation group IDs match the checkpoint and group correlation keys. Their archived sizes total 425,630 pairs.

Both loaded heads have 1,868,289 finite float32 parameters and use a 7,168 → 256 → 128 → 1 GELU MLP with dropout 0.1 disabled at evaluation. The released parameter conversion preserved every tensor. The expected feature order is the last-position hidden state of original block 18 followed by the candidate input embedding, each with 3,584 components. The [collector](../../reimplementation/cached_collection.py) uses the original model's top ten token IDs and original minus ablated log probabilities on the same prefix, with MLPs 12–18 zeroed in the weak view. The [compact loader](../../reimplementation/compact.py) uses float32 states, embeddings and signed labels, plus int64 token IDs. There is no extra standardization. The receipt records successful alignment and no nonfinite entries. Direct verification of the absent arrays or the authors' training-time preprocessing remains unavailable.

| Weight matrix, Frobenius norm in float64 | B2 | Released |
|---|---:|---:|
| First layer, hidden-state columns | 52.8510 | 60.4365 |
| First layer, candidate-embedding columns | 101.8860 | 348.7223 |
| First layer, all columns | 114.7780 | 353.9206 |
| Second layer | 6.5460 | 17.7077 |
| Output layer | 0.5919 | 1.7665 |

These are direct weight measurements. Weight norms alone cannot establish which head ranks candidates better or how often it applies a penalty.

## Validation measurements available from the archive

B2 values below are archived full01 measurements or exact transformations of their summaries. No new forward pass on validation features was possible. A dash means unavailable on this split.

| Metric on the 425,630 local validation pairs | B2 | Released |
|---|---:|---:|
| Pooled Spearman ρ | 0.065983 | — |
| Pearson r | — | — |
| MAE | — | — |
| RMSE | — | — |
| Mean prediction minus target | +12.812331 | — |
| Predictions strictly above 3 | 100.0000% | — |
| Within-prefix candidate ranking accuracy | — | — |
| Mean risk penalty | 3.880113 | — |
| Fraction receiving factual bonus | 0% | — |

The Released file stores 25 validation correlations with peak 0.725642 on an undocumented split. That value cannot be compared directly to the local validation correlation. The rank-only baseline on full01 was 0.238060. B2's archived top-ranked-token correlation across prefixes was 0.052630. Across 587 source groups the unweighted mean within-group correlation was 0.062399, median 0.043919, and 199 were negative. These group correlations pool many prefixes. They do not measure whether the best candidate within a ten-token set was correctly identified. The archived ordinary Huber loss of 12.319316 is a separate metric. Neither marginal quantiles nor Spearman determine Pearson, MAE or RMSE.

| Quantity | Mean | SD | Min | P1 | P25 | P50 | P75 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Target | −2.0521 | 5.0086 | −34.9053 | −17.0571 | −4.6816 | −1.1609 | 1.0482 | 8.0504 | 22.1902 |
| B2 prediction | 10.7602 | 0.9849 | 5.9821 | 8.5385 | 10.1286 | 10.7388 | 11.3589 | 13.2946 | 19.3482 |
| Implied B2 penalty | 3.8801 | 0.4924 | 1.4910 | 2.7692 | 3.5643 | 3.8694 | 4.1794 | 5.1473 | 8.1741 |

Only 49,711 targets (11.6794%) exceeded 3. Every B2 prediction exceeded 3, so the [decoder](../../descape/decoder.py) penalty 0.5 × max(0, prediction − 3) is affine throughout this validation distribution. The reported penalty moments and quantiles follow directly. No validation candidate qualifies for the 0.3 bonus on [0.5, 3). These measurements concern Dolly validation candidates. They do not establish penalty rates on benchmark trajectories.

## Split and leakage audit

| Property | B2 archived split | Official rule replayed on local indices |
|---|---:|---:|
| Unit assigned | Source group | Candidate pair |
| Training pairs | 1,647,850 | 1,658,784 |
| Validation pairs | 425,630 | 414,696 |
| Prompts spanning both sides | 0 by construction | 3,000 / 3,000 |
| Prefixes spanning both sides | 0 by construction | 185,140 / 207,348 |
| Validation pairs with a training sibling at the same step | 0 by construction | 414,696 / 414,696 |

**Local procedure.** [Source grouping](../../reimplementation/probe_dataset.py) case-folds and collapses whitespace in instructions and contexts. Identical nonempty values within each field link prompts transitively. [Training](../../reimplementation/train_probe.py) shuffles first-seen group IDs with Python Random(42) and holds out floor(0.2 × 2,938) = 587 groups, covering 600 prompts and 42,563 whole steps. Replaying the shuffle in receipt order recovered exactly the stored IDs. This guards against exact normalized duplicates and sibling overlap. It cannot rule out semantic duplicates or leakage from using the selection split for reporting.

**Official rule.** [train_probe.py](../../train_probe.py) flattens each prefix into ten pairs before torch.utils.data.random_split with seed 42 and a 20% validation tail. The CPU replay applied exactly that rule to the archived lengths and ordered indices using PyTorch 2.11.0. No models were fitted. The resulting overlap gives validation candidates training counterparts with identical hidden states and different candidate embeddings. This can favor models exploiting prefix-level regularities and make validation appear easier. Neither the size of any score inflation nor overlap in the actual Released training run is established. The file lacks its sampled IDs, split and row hashes. Even if both heads were run on full01 validation features, those rows could have been training data for Released.

**Training evidence.** The full01 receipt's first-shuffle weight diagnostics over 3,219 batches give mean maximum weight share 79.3342% and mean effective size 1.7107. Concentration and positive bias are observed. The conjecture that spike weighting caused the checkpoint discrepancy cannot be isolated from data membership, optimization and training randomness using these summaries alone.

## Required inputs for the paired comparison

The original compact layout requires the following existing artifacts, whose remote retention has not been checked.

- The full01 collection plan.json with plan ID `0d37d9a4b035e37f023811482b5c6f8dc7387b3dd67986b67f7b4918a2330de4`. The local generation plan is a different file.
- Original full01 shard-0000.tar through shard-0059.tar, containing manifest.json, hidden.bin, token_ids.bin and targets.bin. The documented run directory is `DESCAPE_task05/full_probe01/chtc/runs/full01` on the training host.
- The exact float32 table descape062-mid01.bin, staged as embeddings.bin, shape 152,064 × 3,584 and SHA-256 `31fb3e7de74f3efe6ab4f1f8a9ba55039c6886550ae9ae1336499e369596e5b3`.

An existing verified validation-only export would also suffice if it preserves all 42,563 prefixes, ten ordered candidates per prefix, aligned features and targets, group and prompt IDs, and original collection provenance. The older 64-step pilot is incompatible. No downloads or remote access were attempted.

With verified rows, evaluate both heads in CPU evaluation mode on identical batches, check B2 against its archived statistics, then compute paired metrics including top-candidate agreement and within-prefix pairwise order accuracy with explicit ties. Use the same fixed decoder thresholds throughout. No intervention has been launched.

[Machine-readable results](diagnostics.json) · [CPU audit script](audit.py)

From the repository root, reproduce the available diagnostics with the existing local interpreter.

```sh
python -B -m reports.probe_control.audit
```
