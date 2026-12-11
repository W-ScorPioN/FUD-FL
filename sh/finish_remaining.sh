#!/bin/bash
# Finish leftover paper tasks: ResNet poison30 CKA plot + BERT AG News.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}

echo "[$(date)] redo ResNet Non-IID poison30 CKA plot"
python aggregator.py --dataset cifar --model resnet18 --epochs 100 --num_users 100 \
  --frac 0.2 --bs 512 --n_clusters 3 --gpu "${GPU}" --local_ep 1 --lr 0.01 \
  --load_task_id cifar_r18gn_noniid_poison30 --similarity CKA --task_id cifar_r18gn_noniid_poison30_CKA

echo "[$(date)] start BERT AG News"
exec bash sh/run_bert_only.sh
