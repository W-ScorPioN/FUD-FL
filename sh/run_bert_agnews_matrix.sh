#!/bin/bash
# BERT × AG News: remaining paper cells after THUCNews replacement.
# Table IV Non-IID scale (10/50/100/500) is sh/run_table4_noniid_scale.sh.
# This script: Table V / Fig. 4 Non-IID poison + IID counterparts.
# Already done (different frac): Non-IID clean 100 users frac=0.2.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
NUM_USERS=${NUM_USERS:-100}
FRAC=${FRAC:-0.1}
SKIP_IID_CLEAN=${SKIP_IID_CLEAN:-0}
TID_SUFFIX=${TID_SUFFIX:-}
SIM_EVERY_ROUND=${SIM_EVERY_ROUND:-}
FL_EXTRA=""
if [ -n "${SIM_EVERY_ROUND}" ]; then
  FL_EXTRA="--sim_every_round ${SIM_EVERY_ROUND}"
fi
ES="--stopping_rounds 8 --min_delta 0.2 --min_epochs 8 --save_last_only"
BT="--local_ep 1 --lr 2e-5 --local_bs 4 --bs 16 --num_classes 4"
FT=$(python -c "x=float('${FRAC}'); print('frac%02d' % int(round(x*100)))")

echo "[$(date)] BERT AG News matrix python=$(command -v python) users=${NUM_USERS} frac=${FRAC}"

sim() {
  local tid=$1
  local iid_flag=$2
  python aggregator.py --dataset ag_news ${iid_flag} --model bert-base-uncased --epochs 20 \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --lr 2e-5 --bs 16 --n_clusters 3 --gpu "${GPU}" \
    --num_classes 4 --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset ag_news ${iid_flag} --model bert-base-uncased --epochs 20 \
    --num_users "${NUM_USERS}" --frac "${FRAC}" --lr 2e-5 --bs 16 --n_clusters 3 --gpu "${GPU}" \
    --num_classes 4 --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

if [ "${SKIP_IID_CLEAN}" != "1" ]; then
echo "[$(date)] === BERT IID clean ==="
python FL.py --dataset ag_news --iid --model bert-base-uncased --epochs 20 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac "${FRAC}" ${ES} ${BT} \
  --task_id "agnews_bert_iid_${FT}${TID_SUFFIX}" ${FL_EXTRA}
sim "agnews_bert_iid_${FT}${TID_SUFFIX}" "--iid"
fi

echo "[$(date)] === BERT IID poison ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="agnews_bert_iid_${FT}_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset ag_news --iid --model bert-base-uncased --epochs 20 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" ${ES} ${BT} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" "--iid"
done

echo "[$(date)] === BERT Non-IID poison (clean already done) ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="agnews_bert_noniid_${FT}_poison${pct}${TID_SUFFIX}"
  python FL.py --dataset ag_news --model bert-base-uncased --epochs 20 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac "${FRAC}" ${ES} ${BT} \
    --poison_fraction "${xi}" --task_id "${tid}" ${FL_EXTRA}
  sim "${tid}" ""
done

echo "[$(date)] BERT AG News matrix finished"
