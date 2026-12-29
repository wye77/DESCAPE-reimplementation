# Proposed addition to the repository README

Insert the section below near the top of the root README. Links in the proposed text are relative to the repository root.

---

## Independent reproduction progress

This fork includes an independent [DESCAPE implementation](reimplementation/README.md) and a controlled [Probe loss study](reports/reproduction_report.md). The original authors’ benchmark results and this fork’s exploratory results have different evaluation protocols.

We collected 49,860 candidate pairs from 100 Dolly prompts with Qwen2.5-7B-Instruct. Five CPU runs reused the same training data, 20 held-out source groups, initialization and shuffled batch order. Only the spike-weight parameter β changed.

| Condition at epoch 11 | Pooled Spearman | Within-step Spearman | MAE | Risk FPR | Risk recall |
|---|---:|---:|---:|---:|---:|
| β = 2, original reproduction | 0.1405 | −0.0438 | 11.054 | 100.00% | 100.00% |
| β = 0, ordinary Huber diagnostic | 0.4846 | 0.2625 | 3.299 | 0.82% | 6.47% |

The original condition assigned 77.57% of the weight to the largest-weight candidate on average in the first training shuffle. It flagged every validation candidate as risky throughout training. Ordinary Huber improved ranking on this split but missed most high-attribution candidates at threshold 3.

The [research report](reports/reproduction_report.md) compares all five conditions at epochs 11 and 30 and reports selected checkpoints separately. The [epoch table](reports/epoch_metrics.csv) contains the complete training histories. Results use one seed and a reused validation split. They establish neither a gain in generation quality nor full reproduction of the paper’s benchmarks.
