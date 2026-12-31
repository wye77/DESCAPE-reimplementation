# Full Probe reproduction · 3,000 Dolly prompts · β = 2

The commands below are manual. They target a fresh project directory and preserve mid01, loss01 and earlier Task 08 runs. The planner never submits. Run each block only after the previous stage exits successfully and transfers its files. Check the generated description and dry run before each submission.

## Scientific settings

- [Paper §§4–5 and Appendices C, D, G](https://arxiv.org/pdf/2609.15745) and [released collector](../collect_labels.py). Use Qwen2.5-7B-Instruct in FP16, the same three Dolly QA categories, context and answer-length hints, and seeded sampling without replacement from the original export. The plan requires exactly 3,000 sampled prompts. Keep the original chat template and the EOS rule with minimum 5 and maximum 128 generated tokens.
- [Collection](../reimplementation/cached_collection.py) keeps two separate KV caches for one prompt. Each view sees the original greedy continuation. Zero only the MLP outputs of blocks 12–18 inclusive in the weak view. Capture the original last-position block-18 output. Compute float32 log probabilities for both views and gather original minus ablated values for the same ten original top-logit IDs. Keep only the final logits during prefill. Discard both caches at each prompt boundary. No prompt truncation or candidate filtering is added.
- [Compact storage](../reimplementation/compact.py) saves one hidden state and 10 IDs and labels per step. Reuse the verified original input embedding table. Each of 60 shards contains 50 prompts. New 128-step labels are collected for the complete sample. The previous 64-step shards cannot be substituted, even for overlapping prompts.
- [Probe](../reimplementation/probe.py) concatenates the original state and frozen candidate embedding, then applies 7168 → 256 → 128 → 1 with GELU, dropout 0.1 and a signed output. Spike Huber uses δ = 1 and β = 2 over all pairs in each shuffled batch. Only weight logits clamp negative labels. The original loss function is unchanged.
- [Training](../reimplementation/train_probe.py) uses CPU float32, seed 42, 30 epochs, AdamW at 0.0003, decay 0.01, gradient clipping at 1, batch size 512 including a possibly shorter final batch. Select highest defined pooled validation Spearman and retain the earliest tie. Verify the saved winner after reloading.
- The [released trainer](../train_probe.py) splits pairs. We retain the project's source-group 80/20 split to avoid sibling leakage, so exact pair counts are unknown until validation. The span is fixed from the release. Library versions, the Dolly snapshot, split, tie handling and random streams may differ from the authors' run. The GPU collector now uses the release's cache strategy and ranks logits. The earlier 100-prompt collector recomputed prefixes and ranked log probabilities. These protocol differences limit comparisons across scales. No β tuning is scheduled.

## Space and timing

All units below are decimal GB. These are projections, not remote quota readings.

| Quantity | Evidence or estimate |
|---|---:|
| Existing staged model and Dolly archive, recorded in loss01 checkpoint | 15.255941120 GB |
| Existing table, 152064 × 3584 × 4 bytes | 2.179989504 GB |
| Actual bytes received by each loss01 training job, including the table | 2.252548775 GB |
| Received bytes excluding table, including control files | 0.072559271 GB |
| mid01 numeric payload, 4,986 observed steps × 14,480 bytes | 0.072197280 GB |
| New numeric payload if mean length remains 49.86 | 2.165918400 GB |
| New numeric payload at 384,000 steps / 3.84 million pairs | 5.560320000 GB |
| Maximum numeric payload of one new shard | 0.092672000 GB |
| Model archive + shared table + mid01 payload + maximum new payload | 23.068447904 GB |
| Additional operational allowance for manifests, logs, checkpoints and outputs | 2 GB |

Each step costs 4 × 3584 bytes for hidden state, 24 for provenance and 10 × 12 for IDs and labels. The previous observation is length-censored at 64 steps. The 2.17 GB projection is a scenario. Budget against the cap. No duplicate staging table or persistent model copy is allocated.

The four source tars are remote. At init the planner measures their actual sizes and reads the receipt and manifests. With S equal to the measured bytes it records 30 × S and S × 384000 / 4986 in projection.json. The planner checks home plus staging usage via du and reserves the larger cap projection plus 2 GB, subtracting already collected archives on later stages. It refuses a projected total at or above 100 GB. Check site-specific quotas separately. Disk usage can change between submissions.

| Stage | Job resources | Time basis |
|---|---|---|
| Prepare | 2 CPUs, 48 GB memory, 60 GB scratch | One archive transfer, extraction, model load and revision check |
| Collect | 60 jobs, each one ≥24,000 MB GPU, 2 CPUs, 48 GB memory, 60 GB scratch | At an assumed 0.05–0.15 seconds per two-view step, about 2.1–6.2 GPU-hours at the previous mean or 5.3–16.0 GPU-hours at the cap |
| Validate | 2 CPUs, 16 GB memory, 28 GB scratch | One full pass over all archives, table and alignment hashes |
| Train | 4 CPUs, 24 GB memory, 28 GB scratch | Approximately 1.3–1.6 hours at previous mean or 3.3–4.1 hours at the cap, plus restart and I/O costs |

The five downloaded 30-epoch CPU training logs show 156–192 seconds for 49,860 pairs. The training estimate scales those times by pair count. GPU seconds per step are planning assumptions. With ten concurrent GPUs the cap scenario gives roughly 0.53–1.6 hours of decoding alone, excluding the initial standalone pilot. The status command projects remaining aggregate GPU-hours from completed full-scale worker timings, including model loading but excluding scheduler wait and initial transfer. The previous four GPU timing files are summarized at init when available.

Allow extra time for queueing, preemption and transfers. The 60 collection jobs read approximately 915 GB in aggregate before caching, independent of the persistent quota. Training scratch at the cap is about 21.30 GB including tars, extracted arrays, the table and 8 GB workspace. Collection scratch is about 43.26 GB under the assumed 20 GB expanded archive limit. These estimates exclude other users' workloads. Only a real pilot can establish GPU memory and throughput.

For a January 6 handoff, target setup and shard zero on December 30, the other 59 shards immediately after review, validation and training by January 2, benchmark generation January 3–4 and review on January 5. If delayed, prioritize NQ and TriviaQA, with no further ablation training. There is no guaranteed queue completion time.

## 1 · Upload from the Mac in Bash

```bash
cd ${HOME}/DESCAPE
set -eo pipefail
umask 077
AP=USERNAME@HOST
DEST=/home/USERNAME/DESCAPE_task05/full_probe01
ssh "$AP" "mkdir -m 700 '$DEST'"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='chtc/runs' --exclude='.DS_Store' -cf - chtc reimplementation | ssh "$AP" "cd '$DEST' && tar -xf -"
ssh "$AP"
```

## 2 · Read the original sizes and prepare the plan

On the access point, use Bash. In a new shell repeat the cd, umask and RUN lines. The source is /home/USERNAME/DESCAPE_task05/task062_run01/chtc/runs/mid01. Keep the new plan private because it contains prompt text.

```bash
cd /home/USERNAME/DESCAPE_task05/full_probe01
umask 077
RUN=chtc/runs/full01
quota -s
du -sk "$HOME" /staging/INITIAL/USERNAME
ls -lh /staging/INITIAL/USERNAME/descape_inputs.tar
python3 -B -m chtc.full_run full01 init
cat "$RUN/projection.json" "$RUN/experiment.json"
ls -lh /staging/INITIAL/USERNAME/"$(cat "$RUN/table.ref")"
python3 -B -m chtc.full_run full01 prepare
(cd "$RUN" && cat prepare-ready.sub && condor_submit -dry-run /dev/null prepare-ready.sub)
```

After inspection:

```bash
(cd "$RUN" && condor_submit prepare-ready.sub)
condor_q -nobatch
```

## 3 · GPU pilot, then remaining shards

```bash
test -s "$RUN/plan.json" && python3 -B -m chtc.full_run full01 pilot
(cd "$RUN" && cat pilot-ready.sub && condor_submit -dry-run /dev/null pilot-ready.sub)
(cd "$RUN" && condor_submit pilot-ready.sub)
condor_q -nobatch
```

Wait for shard zero. Inspect its actual disk size, GPU peak and timing. Confirm normal termination before proceeding.

```bash
condor_q -hold
python3 -B -m chtc.full_run full01 status
ls -lh "$RUN/shard-0000.tar"
tail -n 10 "$RUN"/logs/collect-0-*.err
python3 -m json.tool "$RUN"/collect-0-*.json
python3 -B -m chtc.full_run full01 collect
(cd "$RUN" && cat collect-ready.sub && condor_submit -dry-run /dev/null collect-ready.sub)
(cd "$RUN" && condor_submit collect-ready.sub)
condor_q -nobatch
```

The collector skips complete archives. Each shard returns only on success. A failed or evicted GPU job restarts its current 50 prompts. If jobs are held, resolve those first. When no jobs are live, use `python3 -B -m chtc.full_run full01 collect --retry` to print a new timestamped command for missing shards only. Inspect it and submit it once. Never resubmit an old queue. Preserve a damaged archive separately for investigation before retrying its ID.

## 4 · Validate all 60, then train

```bash
python3 -B -m chtc.full_run full01 status
python3 -B -m chtc.full_run full01 validate
(cd "$RUN" && cat validate-ready.sub && condor_submit -dry-run /dev/null validate-ready.sub)
(cd "$RUN" && condor_submit validate-ready.sub)
condor_q -nobatch
```

Wait for validation. Confirm 3,000 prompts, finite data, aligned examples, split sizes and concentration diagnostics.

```bash
python3 -B -m chtc.full_run full01 status
python3 -m json.tool "$RUN/validation.json" | less
python3 -B -m chtc.full_run full01 train
(cd "$RUN" && cat train-ready.sub && condor_submit -dry-run /dev/null train-ready.sub)
(cd "$RUN" && condor_submit train-ready.sub)
condor_q -nobatch
```

Submit training **once**. After epochs 10 and 20, the worker exits with code 85 and requests [HTCondor self-checkpointing](https://htcondor.readthedocs.io/en/latest/users-manual/self-checkpointing-applications.html). The checkpoint includes model, AdamW, random states, epoch log, winner and dataset identity. The scheduler manages restart within that job. A newly submitted independent job does not inherit a previous job's spool. Final success returns trained.tar only after all 30 epochs. Inspect the event log if the restart is held. The final timing JSON covers the final invocation only.

```bash
python3 -B -m chtc.review full01
tar -tf "$RUN/trained.tar"
tail -n 35 "$RUN"/logs/train-*.log
```

## 5 · Retrieve the winner and integrate Task 08

On the Mac, copy the small training archive and receipt only. The new bundle reads the verified winner, never the final epoch by default. It checks all 30 log rows, the training controls, collection metadata, validation groups and checkpoint hash. The existing loss01 default and all older bundles stay usable.

```bash
cd ${HOME}/DESCAPE
umask 077
AP=USERNAME@HOST
SRC=/home/USERNAME/DESCAPE_task05/full_probe01/chtc/runs/full01
LOCAL=${HOME}/DESCAPE-results/full01
mkdir -m 700 "$LOCAL"
scp "$AP:$SRC/trained.tar" "$AP:$SRC/validation.json" "$AP:$SRC/projection.json" "$LOCAL/"
```

Choose **one** preparation command. If the original Task 08 questions and baseline predictions already exist, keep their exact order and generate only the new β=2 predictions:

```bash
/opt/anaconda3/bin/python -B -m bench08.prepare outputs/qwenfull01 --full-run "$LOCAL" --reuse-cases outputs/qwen01 --only-primary
```

Omit `--only-primary` if the earlier bundle has questions but its baselines have not run. If there is no original question bundle, this alternative streams public validation data on the Mac and includes the baselines and released reference:

```bash
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
/opt/anaconda3/bin/python -B -m bench08.prepare outputs/qwenfull01 --full-run "$LOCAL" --tasks nq triviaqa
```

Deploy the chosen bundle into a new directory:

```bash
DEST=/home/USERNAME/DESCAPE_task05/qwenfull01
ssh "$AP" "mkdir -m 700 '$DEST'"
COPYFILE_DISABLE=1 tar -C outputs/qwenfull01 --exclude='.DS_Store' -cf - . | ssh "$AP" "cd '$DEST' && tar -xf -"
ssh "$AP"
```

On CHTC, wait for the benchmark pilot and review it before continuing with main. Wait for all 18 results before the final export.

```bash
cd /home/USERNAME/DESCAPE_task05/qwenfull01
umask 077
python3 -B -m bench08.control pilot
condor_submit -dry-run /dev/null pilot.sub
condor_submit pilot.sub
```

```bash
python3 -B -m bench08.control status
python3 -B -m bench08.control main
condor_submit -dry-run /dev/null main.sub
condor_submit main.sub
```

```bash
python3 -B -m bench08.control status
python3 -B -m bench08.control export --output final01
cat final01/comparison.md
```

The new table identifies the 3,000-prompt winner and selected epoch. Primary-only export contains only the new method. Keep the old baselines in their original comparison table. See the [Task 08 protocol](../bench08/README.md) for metric definitions and separate judge requirements. A larger training set does not by itself establish better calibration or improved generation.
