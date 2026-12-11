#!/bin/bash
# Paper lineup besides CNN-MNIST and ResNet-CIFAR:
#   MLP + Adult, BERT + AG News (THUCNews replacement).
# Do not run Covid / Celeba / AlexNet.
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
NUM_USERS=${NUM_USERS:-500}

echo "[$(date)] python=$(command -v python)"
python -c "from utils.download import ensure_adult, ensure_ag_news, ensure_bert; print('adult', ensure_adult()); print('ag_news', ensure_ag_news()); print('bert', ensure_bert())"

echo "[$(date)] === Adult MLP Non-IID clean + CKA/cosine ==="
python FL.py --dataset adult --model mlp --epochs 40 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac 0.2 --bs 128 --num_classes 2 \
  --stopping_rounds 10 --min_delta 0.1 --min_epochs 15 \
  --task_id adult_mlp_noniid_frac02
python aggregator.py --dataset adult --model mlp --epochs 40 --num_users "${NUM_USERS}" \
  --frac 0.2 --bs 128 --n_clusters 3 --gpu "${GPU}" --num_classes 2 \
  --load_task_id adult_mlp_noniid_frac02 --similarity cosine --task_id adult_mlp_noniid_frac02_cosine
python aggregator.py --dataset adult --model mlp --epochs 40 --num_users "${NUM_USERS}" \
  --frac 0.2 --bs 128 --n_clusters 3 --gpu "${GPU}" --num_classes 2 \
  --load_task_id adult_mlp_noniid_frac02 --similarity CKA --task_id adult_mlp_noniid_frac02_CKA

echo "[$(date)] === Adult MLP IID/Non-IID poison ξ=0.1/0.2/0.3 ==="
for iid_flag in "--iid" ""; do
  tag="iid"
  [ -z "${iid_flag}" ] && tag="noniid"
  for xi in 0.1 0.2 0.3; do
    pct=$(python -c "print(int(${xi} * 100))")
    tid="adult_mlp_${tag}_poison${pct}"
    echo "[$(date)] Adult ${tag} poison ξ=${xi} task_id=${tid}"
    python FL.py --dataset adult --model mlp --epochs 40 --gpu "${GPU}" --num_run "${NUM_RUN}" \
      --num_users "${NUM_USERS}" --frac 0.2 --bs 128 --num_classes 2 \
      --stopping_rounds 10 --min_delta 0.1 --min_epochs 15 \
      ${iid_flag} --poison_fraction "${xi}" --task_id "${tid}"
    python aggregator.py --dataset adult --model mlp --epochs 40 --num_users "${NUM_USERS}" \
      --frac 0.2 --bs 128 --n_clusters 3 --gpu "${GPU}" --num_classes 2 \
      ${iid_flag} --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
    python aggregator.py --dataset adult --model mlp --epochs 40 --num_users "${NUM_USERS}" \
      --frac 0.2 --bs 128 --n_clusters 3 --gpu "${GPU}" --num_classes 2 \
      ${iid_flag} --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
  done
done

echo "[$(date)] === BERT + AG News Non-IID (THUCNews replacement), Mac-scale 100 users ==="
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

echo "[$(date)] === paper rest (Adult + BERT/AG News) finished ==="
