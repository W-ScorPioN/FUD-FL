#!/bin/bash
# Retry BERT + AG News only (Adult already finished). MPS needs eager attention.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
echo "[$(date)] retry BERT AG News"
python FL.py --dataset ag_news --model bert-base-uncased --epochs 20 --gpu "${GPU}" --num_run 2 \
  --num_users 100 --frac 0.2 --bs 16 --local_bs 4 --local_ep 1 --lr 2e-5 --num_classes 4 \
  --stopping_rounds 8 --min_delta 0.2 --min_epochs 8 --save_last_only \
  --task_id agnews_bert_noniid_frac02
python aggregator.py --dataset ag_news --model bert-base-uncased --epochs 20 --num_users 100 \
  --frac 0.2 --bs 16 --lr 2e-5 --n_clusters 3 --gpu "${GPU}" --num_classes 4 \
  --load_task_id agnews_bert_noniid_frac02 --similarity cosine --task_id agnews_bert_noniid_frac02_cosine
python aggregator.py --dataset ag_news --model bert-base-uncased --epochs 20 --num_users 100 \
  --frac 0.2 --bs 16 --lr 2e-5 --n_clusters 3 --gpu "${GPU}" --num_classes 4 \
  --load_task_id agnews_bert_noniid_frac02 --similarity CKA --task_id agnews_bert_noniid_frac02_CKA
echo "[$(date)] BERT AG News retry finished"
