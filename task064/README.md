# Task 06.4 — Controlled loss ablation on mid01

> **Historical:** this experiment has been completed. Results are in the [β ablation report](../reports/reproduction_report.md). The instructions below are kept as written before the run.

Exploratory diagnostics on a reused validation split. The training comparison
uses 40,480 training pairs and 9,380 held-out pairs from the original 100
prompts. These comparisons cannot establish final benchmark performance.

**Deployment and submission are pending approval.** The commands below are
manual. No helper connects to CHTC or submits a job.

## Design

[plan.py](plan.py) freezes the following conditions into experiment.json.
The four ablations and the reproduction all start from scratch.

| Job | β | Interpretation |
|---|---:|---|
| b0 | 0 | Diagnostic ablation, ordinary Huber |
| b025 | 0.25 | Diagnostic ablation |
| b05 | 0.5 | Diagnostic ablation |
| b1 | 1 | Diagnostic ablation |
| b2 | 2 | Original reproduction |

The first CPU job replays the original first shuffle on training labels only.
It verifies the source checkpoint's collection and groups, recomputes the
weight statistics at all five betas and checks β=2 against validation.json
at relative tolerance 1e-6. Expect 80 updates, including a final 32 pairs.
The archived β=2 means were approximately 0.7757 maximum share and 1.76
effective size. For β=0 expect 506 effective examples averaged across updates.
Inspect the constant Huber optimum, slope at zero and mass on labels strictly
above 3. The scalar optimum weights each batch equally and ignores optimizer
dynamics. See [weight_replay.py](../reimplementation/task063/weight_replay.py).

The second submission queues five independent CPU jobs. Each job uses the
original mid01 code.tar and the same small diagnostic overlay. The Probe,
loss, train_step, split, cache integrity checks and checkpoint format come
from the frozen code. [experiment.py](experiment.py) records extra metrics
around each update. No source checkpoint initializes a new model.

The settings are seed 42, grouped validation ratio 0.2, batch 512, 30 epochs,
hidden plus input embedding features, 7168 → 256 → 128 → 1, GELU, dropout
0.1, AdamW at 0.0003, default decay 0.01, clipping norm 1 and Huber delta 1.
The source collection metadata always retains beta 2. The training config
records the actual beta. Review verifies the split, runtime versions,
initial parameter hash, ordered training indices and Torch RNG state each
epoch. Small cross-host numerical differences can remain. Check the β=2
reproduction against the original best epoch 11 and pooled rho 0.1404776
before interpreting ablations.

## Local checks from the repository root

```bash
cd ${HOME}/DESCAPE
bash -n task064/run.sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 python -B -m unittest task064.test_experiment -v
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 python -B -m unittest discover -s . -t .
```

The synthetic test uses four tiny shards, 11 epochs and five conditions.
It checks grouped replay, the trainer's best and last tensors against β=2,
threshold and tie handling, duplicate prevention and the comparison CSV.

## After approval only — upload from the Mac in Bash

Use a fresh sibling of task062_run01. A failed mkdir stops the upload.
The existing source directory stays in place. Only the diagnostic scripts
and the Task 06.3 replay helper are transferred from the Mac.

```bash
cd ${HOME}/DESCAPE
set -eo pipefail
AP=USERNAME@HOST
DEST=/home/USERNAME/DESCAPE_task05/task064_run01
ssh "$AP" "mkdir -m 700 '$DEST'"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='.DS_Store' -cf - task064 reimplementation/task063/weight_replay.py | ssh "$AP" "cd '$DEST' && tar -xf -"
ssh "$AP"
```

## On the access point — prepare and inspect

Use the standard-library planner only. Keep the plan and logs private.
The original code, plan, validation receipt and four shard archives transfer
from the source directory. Only replay receives trained.tar. Each job also
reads the same staging table through OSDF. There are six table transfers
and no new staging table. No job requests a GPU, the base model or Dolly.
The wrapper follows the original container and job-local dependency setup,
including pip access if the pinned packages are missing. Each job requests
four CPUs, 24 GB memory and 28 GB disk with two Torch threads.

```bash
cd /home/USERNAME/DESCAPE_task05/task064_run01
umask 077
SRC=/home/USERNAME/DESCAPE_task05/task062_run01/chtc/runs/mid01
OUT=outputs/task064/loss01
quota -s
ls -lh "$SRC"/{code.tar,plan.json,validation.json,trained.tar,shard-*.tar}
ls -lh /staging/INITIAL/USERNAME/"$(cat "$SRC/table.ref")"
python3 -B -m task064.plan loss01 init --source "$SRC"
cat "$OUT/experiment.json" "$OUT/replay.sub"
(cd "$OUT" && condor_submit -dry-run /dev/null replay.sub)
```

Inspect the dry run. After approval submit once.

```bash
(cd "$OUT" && condor_submit replay.sub)
condor_q -nobatch
condor_q -hold
```

Wait for successful output transfer. For a fresh shell, repeat the cd and
OUT assignment above. Run the following in order and stop on any error.

```bash
ls -lh "$OUT"/logs "$OUT"/replay-*.json
python3 -B -m task064.plan loss01 show-replay
```

Review the five rows and confirm the original reference. Then prepare the
five-job submission once. This freezes a copy of the successful replay.

```bash
python3 -B -m task064.plan loss01 train
cat "$OUT/train.sub"
(cd "$OUT" && condor_submit -dry-run /dev/null train.sub)
```

After inspecting the queue and confirming authorization, submit once.

```bash
(cd "$OUT" && condor_submit train.sub)
condor_q -nobatch
condor_q -hold
```

## Review after all five successful transfers

```bash
cd /home/USERNAME/DESCAPE_task05/task064_run01
OUT=outputs/task064/loss01
ls -lh "$OUT"/logs "$OUT"/b*-*.tar
python3 -B -m task064.plan loss01 review
cat "$OUT/comparison.csv"
tar -tf "$OUT"/b2-*.tar
tar -xOf "$OUT"/b2-*.tar training/epochs.jsonl
```

Each tar contains training/config.json, epochs.jsonl, summary.json, best.pt
and last.pt under training/. The CSV gives three rows per condition for
epoch 11, epoch 30 and the best defined pooled validation Spearman, using
the earliest tie and minimum ordinary Huber if all correlations are undefined.
Compare common epochs first. Selection on the same validation data can inflate
the apparent winner. Compare against the rank-only baseline of 0.226759.

- Pooled Spearman uses all held-out predictions. Within-step Spearman ranks
  the ten candidates of each prefix with average ties and averages the
  defined correlations equally. Constant vectors are excluded and counted.
- MAE and signed bias use all held-out pairs. Bias is prediction minus target.
- Risk FPR is the count of predictions ≥ 3 with target < 3 divided by all
  targets < 3. Exactly 3 enters the risk zone. Undefined metrics are JSON
  null or blank CSV cells.
- For each training batch, p is softmax of β times the positive part of the
  labels. Report the epoch means of 1 / sum(p²) and max(p), plus the largest
  individual share. Shares are fractions. The final short batch counts once.

An existing experiment directory blocks initialization. Cluster and process
IDs distinguish transferred files. Review rejects duplicate or missing arms
and retains an existing CSV. Inspect held jobs and transfer errors before
retrying. Avoid resubmitting a live queue. For a clean retry use a new run
name such as loss02 throughout, retaining the prior directory unchanged.
The 3,000-prompt experiment is outside this workflow.
