#!/bin/bash
set -euo pipefail
umask 077
export USER="${USER:-descape}" LOGNAME="${LOGNAME:-descape}" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
echo "$1  comparison.tar" | sha256sum -c -
tar -xf comparison.tar
python -u -B -m chtc.compare_split
sha256sum validation.npz
