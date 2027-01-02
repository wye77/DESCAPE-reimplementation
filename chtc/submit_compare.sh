#!/bin/bash
set -euo pipefail
umask 077
export COPYFILE_DISABLE=1
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
cp outputs/extrafull02/primary.pt "$tmp/grouped.pt"
cp checkpoints/probe_qwen.pt "$tmp/released.pt"
cp outputs/official_split01/probe_best.pt "$tmp/official.pt"
cp outputs/official_split01/checks.json chtc/compare_split.sh chtc/compare_split.sub "$tmp/"
tar -cf "$tmp/comparison.tar" descape/{__init__,probe}.py chtc/{__init__,compare_split}.py -C "$tmp" grouped.pt official.pt released.pt checks.json
hash=$(shasum -a 256 "$tmp/comparison.tar" | cut -d' ' -f1)
# Site settings: DESCAPE_AP=user@access-point, DESCAPE_RUNS=remote chtc/runs folder, DESCAPE_TABLE=/staging/... embedding table.
: "${DESCAPE_AP:?}" "${DESCAPE_RUNS:?}" "${DESCAPE_TABLE:?}"
remote='set -euo pipefail
umask 077
cd @RUNS@
mkdir compare_12946312
cd compare_12946312
tar -xf -
echo "HASH  comparison.tar" | sha256sum -c -
features=$(sed -n "s/^transfer_input_files = official-code.tar, //p" ../official_split01/corrected.sub)
test -n "$features"
echo "$features" |grep -q "osdf:///chtc@TABLE@"
condor_submit -dry-run /dev/null digest=HASH "features=$features" compare_split.sub
condor_submit digest=HASH "features=$features" compare_split.sub | tee submission.txt'
remote=${remote//@RUNS@/$DESCAPE_RUNS}
remote=${remote//@TABLE@/$DESCAPE_TABLE}
tar -cf - -C "$tmp" compare_split.sh compare_split.sub comparison.tar | ssh -S "$1" -o BatchMode=yes -o StrictHostKeyChecking=yes "$DESCAPE_AP" "${remote//HASH/$hash}"
