#!/bin/bash
# E3: IID 标签翻转投毒，然后对最后一轮模型做 CKA vs cosine。
# 恶意客户端占比 ξ = 10% / 20% / 30%；只毒这些客户端的本地标签。
# Usage: GPU=0 bash sh/E3_iid_poison.sh

set -uo pipefail
GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
NUM_USERS=${NUM_USERS:-500}

run_cnn() {
  local xi=$1
  local pct
  pct=$(python -c "print(int(${xi} * 100))")
  local tid="mnist_cnn_iid_poison${pct}"
  echo "[$(date)] E3 CNN IID poison ξ=${xi} task_id=${tid}"
  python FL.py --dataset mnist --iid --model cnn --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac 0.2 --bs 128 --num_channels 1 \
    --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 \
    --poison_fraction "${xi}" --task_id "${tid}"
  python aggregator.py --dataset mnist --iid --model cnn --epochs 150 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 128 --num_channels 1 --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset mnist --iid --model cnn --epochs 150 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 128 --num_channels 1 --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

run_resnet() {
  local xi=$1
  local pct
  pct=$(python -c "print(int(${xi} * 100))")
  local tid="cifar_resnet18_iid_poison${pct}"
  echo "[$(date)] E3 ResNet18 IID poison ξ=${xi} task_id=${tid}"
  python FL.py --dataset cifar --iid --model resnet18 --epochs 100 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac 0.2 --bs 512 \
    --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --save_last_only \
    --poison_fraction "${xi}" --task_id "${tid}"
  python aggregator.py --dataset cifar --iid --model resnet18 --epochs 100 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 512 --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset cifar --iid --model resnet18 --epochs 100 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 512 --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

# 主实验：CNN
run_cnn 0.1
run_cnn 0.2
run_cnn 0.3

# ResNet18 较慢，需要时取消注释
# run_resnet 0.1
# run_resnet 0.2
# run_resnet 0.3
