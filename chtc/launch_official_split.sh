#!/bin/bash
# Verify and submit a single CPU-only run. Authenticate in Terminal if needed.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 COPYFILE_DISABLE=1
python_bin=${PYTHON:-python3}
"$python_bin" -B -m chtc.official_split source
"$python_bin" -B -m unittest chtc.test_official_split
bundle=$(mktemp -d)
tar -cf "$bundle/official-code.tar" train_probe.py collect_labels.py descape/{__init__,probe}.py chtc/{__init__,official_split}.py reimplementation/{__init__,compact,cached_collection,ablation,inference,probe,probe_dataset,probe_data}.py
cp chtc/official_split.sh chtc/official_submit.py "$bundle/"
code_hash=$(shasum -a 256 "$bundle/official-code.tar" | cut -d' ' -f1)
echo "Training source archive $code_hash"
if [[ "${1:-}" == "--package-only" ]]; then
    echo "$bundle"
    exit 0
fi
# Site settings: DESCAPE_AP=user@access-point, DESCAPE_RUNS=remote chtc/runs folder, DESCAPE_TABLE=/staging/... embedding table.
: "${DESCAPE_AP:?}" "${DESCAPE_RUNS:?}" "${DESCAPE_TABLE:?}"
ssh_args=(-o StrictHostKeyChecking=yes)
if [[ -n "${DESCAPE_SOCKET:-}" ]]; then
    ssh_args+=(-S "$DESCAPE_SOCKET" -o BatchMode=yes)
fi
remote='set -euo pipefail
umask 077
src=@RUNS@/full01
table=@TABLE@
test -r "$src/validation.json" && test -r "$table" || { echo "Missing input files"; exit 1; }
cd @RUNS@
mkdir official_split01
cd official_split01
tar -xf -
echo "HASH  official-code.tar" | sha256sum -c -
python3 -B official_submit.py "$src" "$table"
condor_submit -dry-run /dev/null train.sub
condor_submit train.sub | tee submission.txt
cluster=$(awk "/submitted to cluster/ { print \$NF }" submission.txt | tr -d ".")
if [[ "$cluster" =~ ^[0-9]+$ ]]; then condor_q "$cluster" -af ClusterId ProcId JobStatus RequestCpus RequestMemory RequestDisk; fi'
remote=${remote//@RUNS@/$DESCAPE_RUNS}
remote=${remote//@TABLE@/$DESCAPE_TABLE}
tar -C "$bundle" -cf - official-code.tar official_split.sh official_submit.py |
    ssh "${ssh_args[@]}" "$DESCAPE_AP" "${remote/HASH/$code_hash}"
