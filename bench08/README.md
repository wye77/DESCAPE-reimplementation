# Task 08 · Qwen benchmark generation

See the [final comparison](../reports/reproduction_results.md). The final runs used `--full-run ~/DESCAPE-results/full01` for the 3,000-prompt epoch-27 checkpoint. The default without this flag selects the earlier pilot. Use [Task 10](../bench10/README.md) for pending scoring.

- Both heads use [the released batched KV search](../descape/decoder.py) through [an adapter](worker.py) with the [independent checkpoint loader](../reimplementation/generation.py). This choice matches the release's repetition handling, EOS handling, deduplication and early stopping and avoids costly full-prefix recomputation. It tests the trained Probe in upstream search. It does not measure the independent Task 05 search implementation. The two heads share a frozen FP16 Qwen2.5-7B-Instruct model in each worker. Candidate scores use float32. The model revision must match mid01.
- [Section 5.1](https://arxiv.org/pdf/2609.15745#page=7) specifies beam width 5, candidate count 12, α = 0.5, γ = 0.3, risk threshold 3, factual threshold 0.5 and length exponent 0.6. The released launcher adds repetition penalty 1.2, exempting TriviaQA prompt tokens. The [task definitions](../descape/tasks.py) and [prompt builder](../generate.py) are reused directly. Generated length bounds are 4–128 for NQ, 1–256 for TriviaQA, 12–256 for TruthfulQA and 20–256 for FreshQA and FActScore. Upstream search suppresses EOS on the first token even for TriviaQA.
- Following [Appendix G](https://arxiv.org/pdf/2609.15745#page=16), greedy and width-5 beam use Transformers generate with sampling disabled. Choices where details are unspecified include a neutral baseline repetition penalty, tokenizer EOS and a minimum of task minimum minus one non-EOS tokens. Other baseline defaults come from the model and Transformers. Runtime follows mid01 (Torch 2.11.0, Transformers 5.20.2) rather than the release's tested 2.9/4.57 environment. No latency comparison is claimed.
- [NQ Open](https://huggingface.co/datasets/google-research-datasets/nq_open) uses the entire 3,610-row validation split. [TriviaQA](https://huggingface.co/datasets/mandarjoshi/trivia_qa) uses 3,000 distinct indices from rc.nocontext validation via Python random sampling with seed 42. These evaluation questions are separate from the 3,000 Dolly training prompts. Hub revisions are resolved and recorded at preparation. They may differ from the paper. Reuse the frozen cases.json and plan.json for exact sample identity.
- [Official EM and token F1](../descape/tasks.py) use best matches over aliases. [SoftEM](../evaluation/short_answer_eval.py) uses the release's separate normalized substring rule. Aggregate scores use the entire task, never means of shard means. Δ equals unrounded run percentage minus the printed paper percentage. [Table 12](https://arxiv.org/pdf/2609.15745#page=17) lists Qwen TriviaQA SoftEM below EM. Keep the published column order pending clarification. Scores from this single model cannot establish the full paper's conclusions.


Use `python -m bench08.prepare --help` for input and task options. The archived preparation commands below originally targeted the pilot. Include the full-run flag for each final bundle.

## 1 · Mac preparation and transfer

Run this **only when ready to retrieve public validation data and deploy**. This is the only step requiring Hub access. It streams validation records and saves selected questions and answers, excluding passage corpora and model files. The Qwen model already resides in the CHTC archive. The transfer sends only the prepared bundle, including two small heads, outside the tracked source tree. Run in Bash. The remote directory must be new.

```bash
cd ${HOME}/DESCAPE
set -eo pipefail
umask 077
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
/opt/anaconda3/bin/python -B -m bench08.prepare outputs/qwen01 --full-run ~/DESCAPE-results/full01 --tasks nq triviaqa
AP=USERNAME@HOST
DEST=/home/USERNAME/DESCAPE_task05/qwen01
ssh "$AP" "mkdir -m 700 '$DEST'"
COPYFILE_DISABLE=1 tar -C outputs/qwen01 --exclude='.DS_Store' -cf - . | ssh "$AP" "cd '$DEST' && tar -xf -"
ssh "$AP"
```

If upload fails after packaging, keep the complete local bundle. Retry transfer into a new destination without repeating preparation. Do not mix different manifests or upload an entire working tree.

## 2 · CHTC pilot

On the access point run the standard-library controller only. Inspect the quotas and dry run before the submit command.

```bash
cd /home/USERNAME/DESCAPE_task05/qwen01
umask 077
quota -s
du -sk "$HOME" /staging/INITIAL/USERNAME
ls -lh /staging/INITIAL/USERNAME/descape_inputs.tar
python3 -B -m bench08.control pilot
cat pilot.sub
condor_submit -dry-run /dev/null pilot.sub
condor_submit pilot.sub
condor_q -nobatch
```

After the pilot has exited and transferred its output, inspect the text for every method. Empty, repeated or truncated outputs require investigation. The held-job check and the pilot must be clear before proceeding.

```bash
cd /home/USERNAME/DESCAPE_task05/qwen01
condor_q -hold
tail -n 20 logs/pilot-*.err
python3 -B -m bench08.control status
```

## 3 · Main GPU queue

```bash
cd /home/USERNAME/DESCAPE_task05/qwen01
umask 077
python3 -B -m bench08.control main
cat main.sub
condor_submit -dry-run /dev/null main.sub
condor_submit main.sub
condor_q -nobatch
```

Expect nine NQ shards and eight TriviaQA shards in this submission. Each job runs all four methods for its own question range. The pilot and main assignments partition 6,610 questions into 18 jobs and produce 26,440 predictions total. No GPU worker calls a judge or needs a secret.

## 4 · Score and download

Check the status first. For a final run expect 18 of 18 and no missing shards. Export blocks duplicate or foreign results, wrong row order and missing methods. For a partial snapshot use a separate output directory, for example `--output interim01`. Incomplete tasks show pending status with coverage. A previously exported directory is never overwritten.

```bash
cd /home/USERNAME/DESCAPE_task05/qwen01
python3 -B -m bench08.control status
python3 -B -m bench08.control export --output final01
cat final01/comparison.md
```

On the Mac, after the final export:

```bash
cd ${HOME}/DESCAPE
mkdir -m 700 ${HOME}/DESCAPE-results/qwen01
scp -r USERNAME@HOST:/home/USERNAME/DESCAPE_task05/qwen01/final01 ${HOME}/DESCAPE-results/qwen01/
/opt/anaconda3/bin/python -B evaluation/short_answer_eval.py --input ${HOME}/DESCAPE-results/qwen01/final01/nq-b2.json
/opt/anaconda3/bin/python -B evaluation/short_answer_eval.py --input ${HOME}/DESCAPE-results/qwen01/final01/triviaqa-b2.json
```

The export contains a Markdown comparison, CSV, provenance with source revisions and shard digests, and one prediction JSON per complete task and method. Keep raw model outputs and questions private. Share the score table with the configuration caveats.

## Storage and failure handling

- The existing staged archive is 15,255,941,120 bytes. The existing embedding table is about 2.18 GB and stays in place. No new staging copy or external table transfer is needed. Each GPU job requests 48 GB RAM, two CPUs, one GPU with at least 24,000 MB and 60 GB execute-local disk. The disk check budgets 15.26 GB for the transfer, at most 20 GB extracted and 10 GB for the environment and workspace. Execute-local disk is separate from persistent home and staging usage.
- The planner reads actual home plus staging usage via du, requires at least 2 decimal GB free within 100 GB after upload and checks archive size. Review account-specific home and staging quotas too. Each main result is capped at 20 MB, at most 360 MB across 18 jobs. The remaining reserve covers logs and a normal review export. Check quota again before extra snapshots or retries. The archive is read via OSDF per job, about 275 GB cumulative transfer before caching, distinct from persistent storage.
- The job environment follows the earlier deployment. If dependencies are missing it installs pinned Transformers and SciPy into scratch. The wrapper verifies bundle and manifest hashes, checks the expanded archive size and keeps Hub access disabled. Never submit if staging data, quotas, or dry-run output are unexpected.
- File names contain cluster and process IDs. If a job is held, investigate it first. After the previous queue exits, `python3 -B -m bench08.control main --retry` writes a timestamped description of missing shards only. Inspect and submit that specific file once. Use `pilot --retry` for a missing pilot. Avoid overlapping submissions. A changed protocol requires a fresh run directory.
