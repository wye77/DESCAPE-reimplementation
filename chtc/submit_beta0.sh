#!/bin/bash
# Submit the single beta 0 run. Usage: submit_beta0.sh SSH_SOCKET. Refuses to run twice.
set -euo pipefail
umask 077
export COPYFILE_DISABLE=1
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
cp outputs/official_split01/initial_cpu_rng.pt "$tmp/"
cp checkpoints/probe_qwen.pt "$tmp/released.pt"
cp chtc/beta0_split.sh chtc/beta0_split.sub "$tmp/"
tar --no-xattrs -cf "$tmp/beta0-code.tar" train_probe.py collect_labels.py descape/{__init__,probe}.py chtc/{__init__,official_split,compare_split,beta0_split}.py reimplementation/{__init__,compact,cached_collection,ablation,inference,probe,probe_dataset,probe_data}.py -C "$tmp" initial_cpu_rng.pt released.pt
hash=$(shasum -a 256 "$tmp/beta0-code.tar" | cut -d' ' -f1)
# The bundle must import and verify on its own, outside the repository.
mkdir "$tmp/check" && tar -xf "$tmp/beta0-code.tar" -C "$tmp/check"
(cd "$tmp/check" && "${PYTHON:-python3}" -B -c 'from pathlib import Path; from chtc import beta0_split as b; b.base.source_check(Path.home()/"DESCAPE-results/full01/validation.json"); assert b.file_hash("initial_cpu_rng.pt")==b.RNG and b.file_hash("released.pt")==b.RELEASED')
if [[ "${1:-}" == "--package-only" ]]; then echo "$tmp $hash"; exit 0; fi
# Site settings: DESCAPE_AP=user@access-point, DESCAPE_RUNS=remote chtc/runs folder, DESCAPE_TABLE=/staging/... embedding table.
: "${DESCAPE_AP:?}" "${DESCAPE_RUNS:?}" "${DESCAPE_TABLE:?}"
remote='set -euo pipefail
umask 077
cd @RUNS@
mkdir beta0_split01
cd beta0_split01
tar -xf -
echo "HASH  beta0-code.tar" | sha256sum -c -
features=$(sed -n "s/^transfer_input_files = official-code.tar, //p" ../official_split01/corrected.sub)
echo "$features" | grep -q "osdf:///chtc@TABLE@"
condor_submit -dry-run dry.ad digest=HASH "features=$features" beta0_split.sub
grep -E "^(RequestCpus|RequestMemory|RequestDisk|RequestGpus|Args|Arguments)" dry.ad
grep -c "^ProcId\|^ClusterId" dry.ad || true
condor_submit digest=HASH "features=$features" beta0_split.sub | tee submission.txt'
remote=${remote//@RUNS@/$DESCAPE_RUNS}
remote=${remote//@TABLE@/$DESCAPE_TABLE}
tar --no-xattrs -cf - -C "$tmp" beta0_split.sh beta0_split.sub beta0-code.tar | ssh -S "$1" -o BatchMode=yes -o StrictHostKeyChecking=yes "$DESCAPE_AP" "${remote//HASH/$hash}"
