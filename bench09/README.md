# Task 09 · DESCAPE penalty and bonus ablation

[Final paired results and timings](../reports/reproduction_results.md) cover all four conditions. The following preparation notes describe the original run.

## Design

Run Qwen2.5-7B-Instruct with both the full01 β=2 Probe (3,000 Dolly prompts, epoch 27) and the released Qwen Probe. For each of NQ and TriviaQA, start a fresh Python random.Random(42) and sample 100 distinct zero-based row indices from the original Task 08 order (3,610 and 3,000 rows respectively). The bundle freezes the indices in plan.json under origin.source_indices and the corresponding records in cases.json. Every arm uses the same 200 questions.

| Condition | α penalty | γ bonus |
|---|---:|---:|
| baseline | 0 | 0 |
| penalty | 0.5 | 0 |
| bonus | 0 | 0.3 |
| full | 0.5 | 0.3 |

The decoder subtracts α × max(0, score − 3) and adds γ when 0.5 ≤ score < 3. Even the baseline runs the same Probe and cached DESCAPE search, so it measures the effect of zeroing both coefficients. Task 08 greedy and standard beam outputs are ineligible. Keep beam width 5, 12 candidates per beam, repetition penalty 1.2, length penalty 0.6, task prompts and stopping rules, FP16 and SDPA. Each question runs all new arms on the same GPU with order rotated by sample position.

## Local preparation

The original run used **outputs/task09**. This local bundle is excluded from the repository. To reproduce locally, use fresh output names. Preparation checks the frozen Task 08 input hashes, model revision, training metadata and checkpoint identities against the existing full01 training archive and checkpoints/probe_qwen.pt. It checks decoding code, settings, export provenance, dataset identity, every question, gold value and index. Keep the original directories intact.

```bash
cd ${HOME}/DESCAPE
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2
/opt/anaconda3/bin/python -B -m unittest bench09.test_ablation
/opt/anaconda3/bin/python -B -m bench09.prepare outputs/task09_rebuild \
  --source outputs/qwenfull01 --training ~/DESCAPE-results/full01 \
  --exports ~/DESCAPE-results/qwenfull01/final01 --preview outputs/task09_preview_rebuild
```

The default schedules 1,600 generations. Task 08 final exports contain predictions and token counts but omit latency. The preview rescored those rows and leaves timing blank. Regenerating all eight arms gives comparable timing within a job.

**Optional reuse** saves 400 generations if you have the complete original Task 08 raw results directory. To retrieve it manually if still available at the original location and build a separate bundle, run the following on the Mac. Use outputs/task09_reuse as BUNDLE below only if preparation succeeds. This mode checks the full shard inventory and SHA-256 values against final01/provenance.json, checks plan and coverage, then verifies selected text, token counts and valid timings. It labels both full rows per task as Task 08 raw. Their timings come from different jobs and may reflect different GPUs.

```bash
cd ${HOME}/DESCAPE
RAW=${HOME}/DESCAPE-results/task09_input/results
mkdir -p ${HOME}/DESCAPE-results/task09_input
mkdir "$RAW" && scp 'USERNAME@HOST:/home/USERNAME/DESCAPE_task05/qwenfull01/results/*.json' "$RAW/" &&
HF_HUB_OFFLINE=1 /opt/anaconda3/bin/python -B -m bench09.prepare outputs/task09_reuse --raw "$RAW"
```

## Upload from the Mac

Use an unused destination. The bundle is about 15 MiB. Jobs reuse the existing 15,255,941,120-byte /staging/INITIAL/USERNAME/descape_inputs.tar through OSDF. No model upload or training is needed. The Task 08 wrapper keeps Hub access offline and may install pinned Python packages in scratch.

```bash
cd ${HOME}/DESCAPE
set -o pipefail
AP=USERNAME@HOST
DEST=/home/USERNAME/DESCAPE_task05/task09
BUNDLE=outputs/task09
ssh "$AP" "mkdir -m 700 '$DEST'" &&
COPYFILE_DISABLE=1 tar -C "$BUNDLE" --exclude='.DS_Store' -cf - . | ssh "$AP" "cd '$DEST' && tar -xf -" &&
ssh "$AP"
```

## Pilot on the access point

Check site quotas and inspect the generated file and dry run before each submission. The planner checks home plus staging with 2 GB headroom under 100 GB. Each slot requests one GPU with at least 24,000 MB, two CPUs, 48 GB RAM and 60 GB scratch. Only the explicit condor_submit commands without -dry-run enqueue jobs.

```bash
cd /home/USERNAME/DESCAPE_task05/task09
umask 077
quota -s
python3 -B -m bench09.control pilot &&
cat pilot.sub && condor_submit -dry-run /dev/null pilot.sub
```

```bash
condor_submit pilot.sub
condor_q -nobatch
```

After the pilot exits, inspect the four NQ and four TriviaQA examples. Check text, token counts, positive timings and matching baseline predictions across heads. Resolve holds or errors in logs/ before continuing.

```bash
condor_q -hold
python3 -B -m bench09.control status
```

## Main on the access point

Four jobs each process another 24 questions per dataset. The pilot counts toward the 100.

```bash
cd /home/USERNAME/DESCAPE_task05/task09
python3 -B -m bench09.control main &&
cat main.sub && condor_submit -dry-run /dev/null main.sub
```

```bash
condor_submit main.sub
condor_q -nobatch
```

After the previous jobs have left the queue and all transfers have finished, use `python3 -B -m bench09.control main --retry` for missing shards only (or pilot --retry for a failed pilot). Inspect, dry-run and submit the newly printed timestamped filename. Avoid resubmitting the old file. Duplicate results block export.

## Export on the access point

```bash
cd /home/USERNAME/DESCAPE_task05/task09
python3 -B -m bench09.control status
python3 -B -m bench09.control export --output final01 && cat final01/metrics.md
```

Download from a local terminal into a fresh directory.

```bash
mkdir ${HOME}/DESCAPE-results/task09 &&
scp -r USERNAME@HOST:/home/USERNAME/DESCAPE_task05/task09/final01 ${HOME}/DESCAPE-results/task09/
```

- metrics.csv and metrics.md contain 16 rows with 100 predictions each. EM, token F1 and SoftEM use the Task 08 functions, averaged on a 0–100 scale. SoftEM checks normalized answer containment.
- Latency uses the original decoder wall clock after prompt encoding. Report mean milliseconds per answer and total milliseconds divided by total generated tokens. Length is the winning beam's reported token count, summed and averaged. Timing includes search and Probe work and can vary with GPU and warm-up.
- predictions.json contains sample and source indices, predictions, scores, seconds and tokens. provenance.json records the plan, hashes, job and GPU identities and baseline_disagreements. Investigate any nonempty disagreement list before interpreting differences.
- Compare penalty versus baseline and full versus bonus to isolate the penalty at each bonus setting. Compare bonus versus baseline and full versus penalty for the bonus. Keep tasks and Probes separate. No paid scoring service is involved.
