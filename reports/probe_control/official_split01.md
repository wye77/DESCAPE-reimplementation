# Official candidate-split Probe experiment

> **Later finding:** statements below that the released Probe’s training membership is unknown are superseded. The [independent audit](../independent_audit/README.md) recovered it: about 80% of the rows compared here were in its training set, so its correlation of 0.800 is too high. On rows it did not train on, it is about 0.724.

CHTC job **12946312.0** was submitted on 1 January 2027 after a successful single-job dry run. The separate directory is `/home/USERNAME/DESCAPE_task05/full_probe01/chtc/runs/official_split01`. The request is four CPUs, 24 GiB memory, 28 GiB scratch and no GPU.

## Inputs and checks

The access point retained full01's plan, validation receipt and all 60 archives. The original table is `/staging/INITIAL/USERNAME/descape062-mid01.bin`. Its length matched 2,179,989,504 bytes. All 60 manifests reproduced the local collection identity. Each archive's array lengths matched its manifest. The original grouped winner and Released checkpoint were left in place. Neither initializes this run.

The local preflight checked the byte identity of train_probe.py, descape/probe.py and collect_labels.py against [release f0e93ef](https://github.com/hayeonggg/DESCAPE/tree/f0e93efafeaf8822c3e37305fc32f1fdd810b600). Four offline tests passed, including candidate order, frozen embeddings, official settings and refusal on missing data. The submitted source archive SHA-256 is `c2fbdecd2a7fb0bdb9979f948778a4bfbea4bd4b1fd6a29973eed4c465b31436`. The [worker](../../chtc/official_split.py) also checks the actual table, array hashes, row order and per-prompt feature alignment on the execution node before training. It compares the first and last step in every shard against the original dataset constructor.

During the first input transfer, the submission helper had expanded the public staging path to a filesystem mount path. OSDF rejected that URL before the worker started. The corrected submission description passed a second dry run. The scheduler's TransferInput was updated to the original osdf:///chtc/staging/INITIAL/USERNAME/descape062-mid01.bin URL and verified before releasing the same job. The local helper now preserves the staging path. Use corrected.sub for the corrected remote description. No second job was submitted.

## Configuration and remaining differences

| Component | Official-split experiment |
|---|---|
| Collection | Original full01 Dolly QA, 3,000 prompts, 207,348 steps, ten ordered candidates each |
| Split | PyTorch random_split over 2,073,480 pairs, generator seed 42, 1,658,784 train and 414,696 validation |
| Input | Original block 18 hidden state concatenated with frozen input embedding, MLP ablation span 12–18 |
| Head | New 7,168 → 256 → 128 → 1 DeltaProbeHead, GELU, dropout 0.1 |
| Loss | Signed Huber δ = 1. Spike weights use batch softmax of 2 × max(0, target), scaled by batch size |
| Optimization | Official AdamW defaults, learning rate 0.0003, weight decay 0.01, clip norm 1.0 |
| Schedule | 30 epochs, batches of 512, shuffled training, ordered validation, two loader workers |
| Selection | First strictly highest pooled validation Spearman, ordinary Huber for validation. Save best and final separately |

The release's ProbeTrainer constructor, loss, training loop, loaders, validation, optimizer and checkpoint writer execute from the pinned source. The adapter supplies the hash-verified frozen table instead of loading the entire language model and maps compact rows lazily instead of storing roughly 59.45 GB of expanded features. Feature generation used the project's original full01 dual-cache collector. No new generation is needed. The tokenizer, labels, numeric environment and sample membership cannot be compared byte-for-byte with the authors' private training artifacts.

The official trainer seeds only the split generator. The worker saves the initial CPU RNG state and leaves initialization, dropout and shuffle under the official global RNG behavior. This differs from the earlier grouped run's global seeding. CPU float32 is explicit. Numerical differences from other devices and global random streams are possible. The experiment records the training curves and two checkpoints. It omits the CLI's separate post-training evaluation on all training and validation records because the compact data lack entropy-trigger flags. That evaluation does not select the winner. No scheduler-level epoch resume is added to the official loop. Successful completion returns `official-split-12946312.tar` with probe_best.pt, probe_final.pt, initial_cpu_rng.pt, config.json and summary.json under official_split01.

## Interpretation and leakage

[The split replay](README.md) found all 3,000 prompts and 185,140 of 207,348 decoding steps represented on both sides. All 414,696 validation candidates have a training sibling sharing their prompt, prefix and hidden state. Their candidate tokens differ. This weakens independence and may inflate validation correlation. The magnitude and direction of any performance change require measurement. **The released checkpoint's actual training membership is unknown.** This experiment does not establish leakage in the authors' checkpoint.

Do not compare the new pair-split validation correlation to grouped validation as if they measured the same generalization task. Even the original grouped holdout can overlap the new training partition. A fair independent comparison requires data unseen by both heads. No paid evaluation is part of the job.

## Monitoring from the access point

```bash
cd /home/USERNAME/DESCAPE_task05/full_probe01/chtc/runs/official_split01
condor_q 12946312 -af ClusterId ProcId JobStatus HoldReason
tail -n 20 train-12946312.log train-12946312.out train-12946312.err
condor_history 12946312 -limit 1 -af JobStatus ExitCode
```

A zero exit and the returned archive must be verified before reporting a new score.

## Last verified status

On 1 January 2027 the corrected transfer completed at 14:14:19 CST. HTCondor logged execution at 14:14:20 on an execution node, status 2, with four CPUs and zero GPUs. This confirms worker startup. Completion of data checks, optimizer progress and final scores remain unverified.
