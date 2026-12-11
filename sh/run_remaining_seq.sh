#!/bin/bash
# Remaining owned experiments on this Mac: E3 IID poison CNN, then E4 Non-IID poison CNN.
# Skip Adult MLP (data path) and CIFAR ResNet18 (too slow / previously hung).
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

echo "[$(date)] python=$(command -v python)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mps', torch.backends.mps.is_available())"

echo "[$(date)] === E3 IID poison CNN ξ=0.1/0.2/0.3 + CKA/cosine ==="
bash sh/E3_iid_poison.sh
echo "[$(date)] === E3 exit $? ==="

echo "[$(date)] === E4 Non-IID poison CNN ξ=0.1/0.2/0.3 + CKA/cosine ==="
bash sh/E4_noniid_poison.sh
echo "[$(date)] === E4 exit $? ==="

echo "[$(date)] === remaining CNN poison experiments finished ==="
