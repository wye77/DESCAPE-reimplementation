# Qwen2.5-7B-Instruct · Official-split Probe comparison

> **Later finding:** statements below that the released Probe’s training membership is unknown are superseded. The [independent audit](../../independent_audit/README.md) recovered it: about 80% of the rows compared here were in its training set, so its correlation of 0.800 is too high. On rows it did not train on, it is about 0.724.

**Changing to the official candidate-level split did not recover the released Probe's behavior.** On the same 84,978 candidate rows, both local heads activated the risk penalty on every candidate and awarded no factual bonuses. The authors' head penalized 5.99% and rewarded 19.20%. These measurements describe archived Dolly candidates. They do not establish activation rates during benchmark decoding.

## Run verification

CHTC training job 12946312.0 exited normally with code 0. All 30 epochs agree between the log and the full-precision archive at printed precision. Epoch 29 had the highest validation Spearman (0.060136). Epoch 30 ended at −0.005812. We retained the selected weights (`outputs/official_split01/probe_best.pt`, not published) and the final weights (`outputs/official_split01/probe_final.pt`, not published) separately. SHA-256 digests, checkpoint structures and finite tensors passed verification. See [integrity record](integrity.json), [loss and log analysis](training.md) and [30-epoch CSV](epochs.csv).

![Training convergence and matched validation behavior](comparison.png)

## Matched candidate comparison

CPU-only job 12948347.0 exited with code 0. It evaluated three frozen heads without fitting, using full01's original hidden states, candidate IDs, embedding table and signed attribution targets. The [inference script](../../../chtc/compare_split.py) verified checkpoint digests, the collection plan, all 60 shard manifests, array hashes and the embedding table. The local replay file matched its worker SHA-256, `34255401605ecd3562a19944a35cbdaba5b79248b03467ef71e0b4923e6f8202`. Each local model's own recorded validation Spearman was reproduced to within 3 × 10⁻¹¹.

The primary comparison uses the intersection of the grouped validation IDs and the seed-42 candidate split's validation indices. It covers 84,978 candidates across 600 prompts and 37,959 prefixes. The mean target is −2.0650. Every head sees identical rows in the same order.

| Metric | Grouped β = 2, epoch 27 | Official split β = 2, epoch 29 | Authors' Released |
|---|---:|---:|---:|
| Spearman ρ | 0.06281 | 0.05468 | 0.79967 |
| Pearson r | 0.06642 | 0.05986 | 0.84574 |
| Mean prediction | 10.7568 | 9.9541 | −2.0596 |
| Mean error, prediction − target | +12.8218 | +12.0191 | +0.0054 |
| MAE | 12.8278 | 12.0261 | 1.9223 |
| RMSE | 13.7809 | 13.0370 | 2.6793 |
| Correct within-prefix pair ordering | 54.02% | 54.10% | 70.96% |
| Positive risk penalty | 100.00% | 100.00% | 5.99% |
| Active factual bonus | 0.00% | 0.00% | 19.20% |
| Mean penalty | 3.8784 | 3.4770 | 0.0454 |
| Median penalty | 3.8677 | 3.4585 | 0.0000 |
| 95th percentile penalty | 4.6486 | 4.2157 | 0.1473 |
| Mean bonus minus penalty | −3.8784 | −3.4770 | +0.0122 |

The decoder subtracts 0.5 × max(0, s − 3) and adds 0.3 when 0.5 ≤ s < 3. A score of exactly 3 contributes neither adjustment. Pair ordering compares the signs of prediction and target differences within the same prefix. The denominator is 76,326 unordered pairs with distinct targets across 26,521 prefixes. There were no prediction ties. See the [partition-level metrics](metrics.csv) and [pair counts](pairwise.csv).

## What the comparison establishes

- The official-split head's mean bias is 0.8027 lower than the grouped head's. Its mean penalty is 0.4014 lower. Neither change moved a candidate out of the penalty region. Pooled correlation remained low and within-prefix ordering changed by just 0.08 percentage points.
- Training loss fell in both local runs. Validation loss remained variable. The official-split minimum validation Huber was 10.8728 at epoch 26. Its selected epoch 29 had Huber 11.5571. The Released checkpoint contains 25 historical correlations and no losses. Its peak historical ρ of 0.72564 and matched ρ of 0.79967 refer to different data.
- The comparison is paired at the candidate level. It is not an independent prompt-level test. The [split audit](../README.md) established that all official validation candidates have a training sibling sharing their prefix. Grouped validation excludes these siblings for the grouped head. Released training membership remains unknown. Nothing here demonstrates leakage in the authors' actual run.
- The full validation partitions overlap the other local head's training set outside the intersection. Their cross-head scores in metrics.csv are diagnostic. Different random streams and split membership prevent attributing the changes solely to splitting. Concentrated Spike Huber weighting remains a plausible cause of positive bias. This experiment kept β = 2 fixed and cannot isolate its effect.

No additional training, generation, GPU work or paid API evaluation was performed. The next diagnostic with the highest value is to verify the released model's training provenance and label/weight preprocessing against full01 before changing any hyperparameters.
