#!/bin/bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' LOGNAME=USERNAME USER=USERNAME JOB_ID="$2"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.torchinductor"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/packages:$PWD" HF_HOME="$PWD/.hf"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
printf '%s  %s\n' "$3" code.tar "$4" diagnostics.tar "$5" experiment.json | sha256sum -c -
tar -xf code.tar
tar -xf diagnostics.tar
read -r table < table.ref
[[ "$table" =~ ^[a-zA-Z0-9_-]+\.bin$ ]]
mv "$table" embeddings.bin
if ! python -c 'import transformers, scipy; assert transformers.__version__ == "5.20.2" and scipy.__version__ == "1.15.3"'; then
    python -m pip install --no-cache-dir --target "$PWD/packages" --only-binary=:all: \
        transformers==5.20.2 scipy==1.15.3
fi
python -u -B -m task064.experiment "$1"
