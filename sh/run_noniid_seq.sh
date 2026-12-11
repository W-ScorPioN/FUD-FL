#!/bin/bash
# Run non-IID CNN -> MLP -> ResNet18 sequentially (do not add --iid).
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

echo "[$(date)] python=$(command -v python)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mps', torch.backends.mps.is_available())"

echo "[$(date)] === start sh/FL_cnn_noniid.sh ==="
# Foreground so MLP waits; original script backgrounds with &.
python FL.py --dataset mnist --model cnn --epochs 150 --gpu 0 --num_run 2 --num_users 500 --frac 0.2 --bs 128 --num_channels 1 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --task_id mnist_cnn_noniid_frac02
echo "[$(date)] === cnn exit $? ==="

echo "[$(date)] === start sh/FL_mlp_noniid.sh ==="
bash sh/FL_mlp_noniid.sh
echo "[$(date)] === mlp exit $? ==="

echo "[$(date)] === start sh/FL_resnet18_noniid.sh ==="
bash sh/FL_resnet18_noniid.sh
echo "[$(date)] === resnet18 exit $? ==="

echo "[$(date)] === all three scripts finished ==="
