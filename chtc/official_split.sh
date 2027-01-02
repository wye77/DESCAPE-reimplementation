#!/bin/bash
# Run in a private HTCondor execution sandbox with the transferred full01 files.
set -euo pipefail
umask 077
export USER="${USER:-descape}" LOGNAME="${LOGNAME:-descape}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
export TMPDIR="$PWD" HF_HOME="$PWD/.hf" TORCHINDUCTOR_CACHE_DIR="$PWD/.torchinductor"
export PYTHONPATH="$PWD/packages:$PWD"
echo "$1  official-code.tar" | sha256sum -c -
tar -xf official-code.tar
if ! python -c 'import transformers, scipy; assert transformers.__version__=="5.20.2" and scipy.__version__=="1.15.3"'; then
    python -m pip install --disable-pip-version-check --no-cache-dir --target "$PWD/packages" --only-binary=:all: transformers==5.20.2 scipy==1.15.3
fi
python -B -c 'import torch, transformers, scipy; assert torch.__version__.split("+")[0]=="2.11.0" and transformers.__version__=="5.20.2" and scipy.__version__=="1.15.3"'
python -B -m chtc.official_split train --folder "$PWD" --table "$PWD/descape062-mid01.bin" --output "$PWD/official_split01"
tar -cf result.tar official_split01
