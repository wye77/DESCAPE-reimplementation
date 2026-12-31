#!/bin/bash
set -euo pipefail

# PyTorch cannot always resolve the container UID on a CHTC execution node.
export LOGNAME=USERNAME
export USER=USERNAME
export TORCHINDUCTOR_CACHE_DIR="$PWD/.torchinductor"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export PYTHONPATH="$PWD/packages:$PWD"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_HOME="$PWD/.hf"
export JOB_ID="$3"
stage="$1"
index="$2"

date -u
echo "Container starting $stage for index $index in job $JOB_ID"
df -k .
python -B - <<'CHECK'
import hashlib
import json
from pathlib import Path

config = json.loads(Path("experiment.json").read_text())
code = Path("code.tar").read_bytes()
if hashlib.sha256(code).hexdigest() != config["expected_code"]:
    raise ValueError("Code archive changed")
CHECK
tar -xf code.tar
if [[ -f descape_inputs.tar ]]; then
    python -B -m chtc.storage experiment.json --check-tar < /dev/null
    mkdir inputs
    tar -xf descape_inputs.tar -C inputs
    du -sk inputs
fi
if [[ -f table.ref ]]; then
    read -r table_name < table.ref
    [[ "$table_name" =~ ^[a-zA-Z0-9_-]+\.bin$ ]]
    if [[ -f "$table_name" ]]; then
        mv "$table_name" embeddings.bin
    fi
    test -s embeddings.bin
fi
# Prefer the existing pilot packages. Only install small runtime dependencies
# in the job's scratch directory if the container does not already supply them.
if ! python -c 'import transformers, scipy; assert transformers.__version__ == "5.20.2" and scipy.__version__ == "1.15.3"'; then
    python -m pip install --no-cache-dir --target "$PWD/packages" --only-binary=:all: \
        transformers==5.20.2 scipy==1.15.3
fi
python -u -B -m chtc.worker "$stage" "$index"
du -sk .
date -u
