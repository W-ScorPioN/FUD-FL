#!/bin/bash
# Paper Task 4: CIFAR-10 × All-CNN (AllConvNet in models/Nets.py).
# Same partition / poison / CKA protocol as ResNet v2. Not Adult-MLP.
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
ES="--stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --save_last_only"
TID_SUFFIX=${TID_SUFFIX:-}
SIM_EVERY_ROUND=${SIM_EVERY_ROUND:-}
FL_EXTRA=""
if [ -n "${SIM_EVERY_ROUND}" ]; then
  FL_EXTRA="--sim_every_round ${SIM_EVERY_ROUND}"
fi
OPT="--lr 0.01 --local_bs 10 --momentum 0.5"
IID_E="--local_ep 5"
NIID_E="--local_ep 5"
MODEL="--model AllConvNet --num_channels 3 --num_classes 10"

echo "[$(date)] skip All-CNN v2 (dropped from paper slice)"
exit 0
echo "[$(date)] All-CNN CIFAR python=$(command -v python)"

sim() {
  local tid=$1
  local iid_flag=$2
  python aggregator.py --dataset cifar ${iid_flag} ${MODEL} --epochs 150 --num_users "${NUM_USERS}" \
    --frac "${FRAC}" --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset cifar ${iid_flag} ${MODEL} --epochs 150 --num_users "${NUM_USERS}" \
    --frac "${FRAC}" --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

SKIP_IID_CLEAN=${SKIP_IID_CLEAN:-0}
SKIP_NONIID_CLEAN=${SKIP_NONIID_CLEAN:-0}

if [ "${SKIP_IID_CLEAN}" != "1" ]; then
echo "[$(date)] === All-CNN IID clean ==="
python FL.py --dataset cifar --iid ${MODEL} --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 128 ${ES} ${OPT} ${IID_E} \
  --task_id "cifar_allcnnv2_iid_frac01${TID_SUFFIX}" ${FL_EXTRA}
sim "cifar_allcnnv2_iid_frac01${TID_SUFFIX}" "--iid"
fi

echo "[$(date)] === All-CNN IID poison ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_allcnnv2_iid_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset cifar --iid ${MODEL} --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 128 ${ES} ${OPT} ${IID_E} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" "--iid"
done

if [ "${SKIP_NONIID_CLEAN}" != "1" ]; then
echo "[$(date)] === All-CNN Non-IID clean ==="
python FL.py --dataset cifar ${MODEL} --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 128 ${ES} ${OPT} ${NIID_E} \
  --task_id "cifar_allcnnv2_noniid_frac01${TID_SUFFIX}" ${FL_EXTRA}
sim "cifar_allcnnv2_noniid_frac01${TID_SUFFIX}" ""
fi

echo "[$(date)] === All-CNN Non-IID poison ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_allcnnv2_noniid_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset cifar ${MODEL} --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --bs 128 ${ES} ${OPT} ${NIID_E} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" ""
done

echo "[$(date)] All-CNN queue finished"
