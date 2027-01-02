# Task 06.2 — CHTC operator guide

> **Historical:** this guide covers the completed 100-prompt pilot. For the 3,000-prompt run, see [FULL_RUN.md](FULL_RUN.md).

Only the user submits jobs. The helper prints a command and never invokes the
scheduler. Run these blocks one at a time. Use a new directory separate from the
pilot. Do not run Python model code on the access point.

## Upload from the Mac

Run in Bash. A failed mkdir means the destination exists or its parent is
unavailable. Stop and choose a fresh path. The transfer excludes the model,
datasets, pilot, logs, .git, and published heads.

```bash
cd ${HOME}/DESCAPE
set -eo pipefail
AP=USERNAME@HOST
DEST=/home/USERNAME/DESCAPE_task05/task062_run01
ssh "$AP" "mkdir -m 700 '$DEST'"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='chtc/runs' --exclude='.DS_Store' \
  -cf - chtc reimplementation | ssh "$AP" "cd '$DEST' && tar -xf -"
ssh "$AP"
```

## Preflight on the AP

```bash
cd /home/USERNAME/DESCAPE_task05/task062_run01
umask 077
chmod +x chtc/run.sh
ls -lh /staging/INITIAL/USERNAME/descape_inputs.tar
quota -s
du -sh "$HOME" /staging/INITIAL/USERNAME
python3 -B -m chtc.storage chtc/intermediate.json
python3 -B -m chtc.storage chtc/full.json
```

Check remaining home and staging quotas against the estimates including prior
artifacts. The frozen configuration assumes a trusted uncompressed tar with
at most 20 GB expanded payload. The execute wrapper checks sizes before
extraction. Use the existing archive. The default lookup requires exactly
one Qwen2 config directory containing weights and tokenizer and a single
Dolly-named JSONL or JSON array training export. Check the pilot's tar paths.
If needed, set model_dir and dataset_file in the corresponding JSON before
init to their relative paths inside the tar without the inputs/ prefix.
Other formats require an adapter. The controller uses only the Python standard
library. The execution image is docker://pytorch/pytorch:2.11.0-cuda12.8-cudnn9-devel. The wrapper
sets the three pilot UID/cache variables, keeps the Hub offline, and uses
job-local pip for Transformers 5.20.2 and SciPy 1.15.3 plus dependencies if
missing. Confirm package access on the execute node or provide the matching
pilot environment. No model or dataset download is performed by the Hub.

## Submit the 100-prompt experiment manually

Each stage prints an exact **(cd ... && condor_submit ...)** command. Inspect
the uniquely named .sub file, then paste the printed line once. Wait for
successful output transfers before continuing. Check condor_q -nobatch,
condor_q -hold and the run's logs directory. A fresh run freezes code,
configuration, wrapper and templates. Each submitted job has its own scratch
directory. A dry run from the run folder is possible with
`condor_submit -dry-run /dev/null FILE.sub`.

**1. Plan and export one embedding table on CPU.**

```bash
python3 -B -m chtc.plan mid01 init --profile intermediate --expanded-gb 20
cat chtc/runs/mid01/estimate.json
python3 -B -m chtc.plan mid01 prepare
```

Submit the printed command. Plan.json contains selected prompts and contexts.
Keep it private. After the job exits verify both files.

**2. Collect four GPU shards of 25 prompts each.**

```bash
test -s chtc/runs/mid01/plan.json
ls -lh /staging/INITIAL/USERNAME/"$(cat chtc/runs/mid01/table.ref)"
python3 -B -m chtc.plan mid01 collect
```

Submit the printed command. Never overlap queues for the same shard. To
inspect one shard first, generate `collect --only 0` instead and then use
ordinary collect after it finishes. The helper skips existing shard archives.

**3. Validate on CPU after all four transfers finish.**

```bash
ls -lh chtc/runs/mid01/shard-*.tar
python3 -B -m chtc.plan mid01 validate
```

Submit the printed command. Review the receipt for 100 prompts, candidate
counts, group separation, alignment, finite labels, EOS and tail statistics.

**4. Train on CPU from the validated cache.**

```bash
python3 -m json.tool chtc/runs/mid01/validation.json
python3 -B -m chtc.plan mid01 train
```

Submit the printed command. The train and validate stages receive one table
and all the shard tars, with no 7B model archive.

**5. Review the epoch history, then compare decoders on one GPU.**

```bash
python3 -B -m chtc.review mid01
python3 -B -m chtc.plan mid01 generate
```

Submit the printed command only when ready. This compares greedy, ordinary
beam and DESCAPE on the same question with the selected Probe. After it exits:

```bash
python3 -B -m chtc.review mid01
du -sh chtc/runs/mid01
ls -lh /staging/INITIAL/USERNAME/"$(cat chtc/runs/mid01/table.ref)"
```

## Artifacts and recovery

- `chtc/runs/ID` retains the frozen code.tar, experiment.json, table.ref,
  estimate.json, executable, rendered submits, manifests, logs and per-job
  timing JSON. GPU jobs request one GPU with at least 24,000 MB of memory.
  GPU collection and generation and CPU preparation request 60 GB of scratch.
  CPU validation and training request 28 GB. Inspect the HTCondor event log
  separately for preemption and transfer delays.
- A single staging table uses [CHTC personal staging transfers](https://chtc.cs.wisc.edu/uw-research-computing/htc-job-file-transfer/).
  The original input tar and shared table should remain immutable. Individual
  shards under 100 MB, receipts, checkpoints and logs transfer via home.
  All jobs transfer outputs only on success. Protect logs and retain the archive,
  table, plan, launch configuration and timing reports with the results.
- The independent collection unit is a shard. Resolve held processes first.
  To regenerate only a missing shard, use `python3 -B -m chtc.plan mid01 collect --only 2`
  for shard-0002.tar. Wait for the prior queue to clear first. Preserve any
  damaged file in a new separate quarantine directory before retrying. Never
  resubmit stale descriptions. If dependent artifacts already exist, preserve
  these as well. A code or input change requires a fresh run ID.
- Inspect `tar -tf chtc/runs/mid01/trained.tar` and
  `tar -xOf chtc/runs/mid01/trained.tar training/epochs.jsonl`.
  The archive contains both best.pt and last.pt plus configuration and summary.
  Validation pins the shard set. Reusing the cache does not require repeated
  ablation. There is no optimizer-state resume or within-shard resume.

For another run with the same model revision, use
`python3 -B -m chtc.plan mid02 init --reuse mid01` with a fresh run ID.
This verifies the previous table and avoids publishing another copy. Keep
the source run and its staging table available to all downstream runs.

## Full profile — human review required

Stop after the 100-prompt report. Review all epochs, the reloaded correlation,
group sizes, rank baseline, outliers, wall time, available storage, selection
bias and all three responses. If explicitly approved later, initialize a new
run with the completed intermediate ID:

```bash
python3 -B -m chtc.plan final01 init --profile full --reviewed mid01 --expanded-gb 20
```

The gate checks for intermediate artifacts. Human review remains essential.
Only after approval apply the same individual gates with final01 in place of
mid01. The larger profile plans 60 disjoint 50-prompt shards. Preparation
checks the previous model and embedding hashes and reuses the staging table.
The new 128-step plan must have its own shards, receipt, logs and checkpoints.
The previous 64-step labels are never silently mixed into this profile.
