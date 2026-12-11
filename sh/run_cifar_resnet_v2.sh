#!/bin/bash
# CIFAR-10 × ResNet-18 v2.
# Table IV Non-IID client-scale sweep: sh/run_table4_noniid_scale.sh
# This script: IID/Non-IID poison matrix at N=100 (Table V / Fig. 4 Non-IID) plus IID clean.
#
# Keep: CIFAR 3x3 stem + GroupNorm, crop+flip, lr=0.01, mom 0.9, wd 5e-4.
# Change vs v1: frac=0.1 (paper 10% participation); IID E=5;
#               Non-IID: Dirichlet α=0.5 + E=5 (2-shard + E=1 stayed at chance);
#               150 rounds + ES; local_bs=64; task_id cifar_r18v2_*.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
NUM_USERS=${NUM_USERS:-100}
FRAC=${FRAC:-0.1}
ES="--stopping_rounds 15 --min_delta 0.2 --min_epochs 40 --save_last_only"
TID_SUFFIX=${TID_SUFFIX:-}
SIM_EVERY_ROUND=${SIM_EVERY_ROUND:-}
FL_EXTRA=""
if [ -n "${SIM_EVERY_ROUND}" ]; then
  FL_EXTRA="--sim_every_round ${SIM_EVERY_ROUND}"
fi
OPT="--lr 0.01 --local_bs 64 --momentum 0.9 --weight_decay 5e-4"
IID_E="--local_ep 5"
NIID_E="--local_ep 5 --noniid_alpha 0.5"

echo "[$(date)] ResNet v2 python=$(command -v python) users=${NUM_USERS} frac=${FRAC} runs=${NUM_RUN}"

sim() {
  local tid=$1
  local iid_flag=$2
  python aggregator.py --dataset cifar ${iid_flag} --model resnet18 --epochs 150 --num_users "${NUM_USERS}" \
    --frac "${FRAC}" --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset cifar ${iid_flag} --model resnet18 --epochs 150 --num_users "${NUM_USERS}" \
    --frac "${FRAC}" --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

SKIP_IID_CLEAN=${SKIP_IID_CLEAN:-0}
SKIP_NONIID_CLEAN=${SKIP_NONIID_CLEAN:-0}

if [ "${SKIP_IID_CLEAN}" != "1" ]; then
echo "[$(date)] === v2 IID clean ==="
python FL.py --dataset cifar --iid --model resnet18 --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 512 ${ES} ${OPT} ${IID_E} \
  --task_id "cifar_r18v2_iid_frac01${TID_SUFFIX}" ${FL_EXTRA}
sim "cifar_r18v2_iid_frac01${TID_SUFFIX}" "--iid"
fi

echo "[$(date)] === v2 IID poison ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_r18v2_iid_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset cifar --iid --model resnet18 --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 512 ${ES} ${OPT} ${IID_E} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" "--iid"
done

if [ "${SKIP_NONIID_CLEAN}" != "1" ]; then
echo "[$(date)] === v2 Non-IID clean ==="
python FL.py --dataset cifar --model resnet18 --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 512 ${ES} ${OPT} ${NIID_E} \
  --task_id "cifar_r18v2_noniid_frac01${TID_SUFFIX}" ${FL_EXTRA}
sim "cifar_r18v2_noniid_frac01${TID_SUFFIX}" "--noniid_alpha 0.5"
fi

echo "[$(date)] === v2 Non-IID poison ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_r18v2_noniid_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset cifar --model resnet18 --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 512 ${ES} ${OPT} ${NIID_E} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" "--noniid_alpha 0.5"
done

echo "[$(date)] ResNet v2 queue finished"
