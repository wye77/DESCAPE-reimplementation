# Official candidate split · Training verification

> **Later finding:** statements below that the released Probe’s training membership is unknown are superseded. The [independent audit](../../independent_audit/README.md) recovered it: about 80% of the rows compared here were in its training set, so its correlation of 0.800 is too high. On rows it did not train on, it is about 0.724.

## Job and checkpoint integrity

HTCondor recorded job 12946312.0 as completed (status 4, exit 0, no signal). The event log (`outputs/official_split01/retrieved/train-12946312.log`, not published) shows one execution after correcting a staging URL, output transfer at 15:48:22 CST and normal termination at 15:48:25 CST on 1 January 2027. Execution took 5,642 seconds with four CPUs and no GPU. Standard error (`outputs/official_split01/retrieved/train-12946312.err`, not published) includes ignored macOS tar metadata, an initial missing Transformers import and an unrelated spin/Click dependency warning. The wrapper installed the runtime packages locally in the worker. The pinned version checks and full01 alignment verification succeeded before training. Standard output (`outputs/official_split01/retrieved/train-12946312.out`, not published) contains all 30 training epochs.

The local result tar SHA-256 matches the access point's digest. Its source archive matches the submission receipt. The output metadata matches the full01 collection identity and the three pinned source hashes. Loading both new checkpoints in weights-only CPU mode gave finite parameters and strict matching state dictionaries for the 1,868,289-parameter head. Both hashes agree with the worker summary. The best and final validation histories agree with the first 29 and all 30 summary values respectively. Every epoch's three printed metrics match its full-precision summary after rounding to four decimal places. The two previous checkpoint files still match the generation bundle. See [hashes and scheduler history](integrity.json) and full training configuration (`outputs/official_split01/config.json`, not published).

## Loss convergence and validation history

| Quantity | Grouped β = 2 | Official split β = 2 | Released |
|---|---:|---:|---:|
| History length | 30 | 30 | 25 entries |
| Highest recorded ρ | 0.065983 | 0.060136 | 0.725642 |
| Peak position | 27 | 29 | 25 |
| Last recorded ρ | 0.057470 | −0.005812 | 0.725642 |
| First → final weighted training loss | 1.7812 → 1.0031 | 1.8129 → 0.9569 | Unavailable |
| Mean weighted training loss, first → last five | 1.4923 → 1.0077 | 1.4956 → 0.9634 | Unavailable |
| Mean validation Huber, first → last five | 11.9866 → 11.9753 | 12.7093 → 11.8587 | Unavailable |
| Minimum validation Huber (epoch) | 10.6762 (2) | 10.8728 (26) | Unavailable |
| Validation Huber at selected epoch | 12.3193 | 11.5571 | Unavailable |
| Mean ρ over final five entries | 0.0444 | 0.0138 | 0.7236 |

The [epoch export](epochs.csv) preserves every recorded correlation and loss. Released has no stored loss curve and no entries after 25. Its history alone does not establish the total training duration. The new run's weighted objective decreased substantially. Ordinary validation Huber fluctuated and its lowest value preceded the best ranking by three epochs. Training and validation losses use different weightings. Grouped validation uses a pooled mean while the official trainer averages per-batch means, including the smaller last batch. Each historical ρ is measured on its own split. The official run kept the first strictly highest ρ as configured, so the epoch 29 winner (`outputs/official_split01/probe_best.pt`, not published) is the comparison head. The epoch 30 checkpoint (`outputs/official_split01/probe_final.pt`, not published) is preserved separately.

The [submission record](../official_split01.md) documents the configuration. Neither the difference in validation membership nor the uncontrolled initialization, dropout and batch order can be isolated from one run per split. The authors' training membership remains unknown.
