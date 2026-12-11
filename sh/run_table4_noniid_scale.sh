#!/bin/bash
# Table IV Non-IID (unbiased) + Fig. 5 Non-IID time.
# Paper Table IV columns: 10 / 50 / 100 / 500 clients, 10% participation, 3 runs.
# This script is the Non-IID counterpart (2-shard). After each train, cosine then CKA
# (aggregator logs wall-clock -> Fig. 5).
#
# Skip a cell: MODELS="cnn" N_LIST="10 50" bash sh/run_table4_noniid_scale.sh
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
FRAC=${FRAC:-0.1}
N_LIST=${N_LIST:-"10 50 100 500"}
MODELS=${MODELS:-"cnn allcnn resnet bert"}
DIST=${DIST:-noniid}
TID_SUFFIX=${TID_SUFFIX:-}
SIM_EVERY_ROUND=${SIM_EVERY_ROUND:-}
FL_EXTRA=""
if [ -n "${SIM_EVERY_ROUND}" ]; then
  FL_EXTRA="--sim_every_round ${SIM_EVERY_ROUND}"
fi
IID_FLAG=""
TAG="noniid"
if [ "${DIST}" = "iid" ]; then
  IID_FLAG="--iid"
  TAG="iid"
fi

echo "[$(date)] Table IV ${TAG} scale GPU=${GPU} frac=${FRAC} runs=${NUM_RUN} N=${N_LIST} models=${MODELS}"

sim() {
  local dataset=$1 model=$2 epochs=$3 n=$4 frac=$5 extra=$6 tid=$7
  python aggregator.py --dataset "${dataset}" ${IID_FLAG} --model "${model}" --epochs "${epochs}" \
    --num_users "${n}" --frac "${frac}" --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine" ${extra}
  python aggregator.py --dataset "${dataset}" ${IID_FLAG} --model "${model}" --epochs "${epochs}" \
    --num_users "${n}" --frac "${frac}" --n_clusters 3 --gpu "${GPU}" \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA" ${extra}
}

FT=$(python -c "x=float('${FRAC}'); print('frac%02d' % int(round(x*100)))")

fl_done() {
  local dataset=$1 model=$2 epochs=$3 n=$4 tid=$5
  local last=$((NUM_RUN - 1))
  local g="./save/FL/global_models/${dataset}_${model}_${epochs}_${n}_${FRAC}_${tid}_${last}.pkl"
  local l="./save/FL/local_models/${dataset}_${model}_${epochs}_${n}_${FRAC}_${tid}_${last}.pkl"
  [[ -f "${g}" && -f "${l}" ]]
}

run_cnn() {
  local n=$1
  local tid="mnist_cnn_${TAG}_${FT}_u${n}${TID_SUFFIX}"
  echo "[$(date)] Table IV ${TAG} CNN N=${n} tid=${tid}"
  if fl_done mnist cnn 150 "${n}" "${tid}"; then
    echo "[$(date)] skip train (models exist) tid=${tid}"
  else
    python FL.py --dataset mnist --model cnn --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
      --num_users "${n}" --frac "${FRAC}" --bs 128 --num_channels 1 \
      --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 ${IID_FLAG} \
      --task_id "${tid}" ${FL_EXTRA}
  fi
  sim mnist cnn 150 "${n}" "${FRAC}" "--bs 128 --num_channels 1" "${tid}"
}

run_resnet() {
  local n=$1
  local tid="cifar_r18v2_${TAG}_${FT}_u${n}${TID_SUFFIX}"
  local ep="--local_ep 5"
  local niid=""
  [ "${DIST}" != "iid" ] && niid="--noniid_alpha 0.5"
  echo "[$(date)] Table IV ${TAG} ResNet18 N=${n} tid=${tid} ${niid}"
  if fl_done cifar resnet18 150 "${n}" "${tid}"; then
    echo "[$(date)] skip train (models exist) tid=${tid}"
  else
    python FL.py --dataset cifar --model resnet18 --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
      --num_users "${n}" --frac "${FRAC}" --bs 512 --save_last_only \
      ${ep} ${niid} --lr 0.01 --local_bs 64 --momentum 0.9 --weight_decay 5e-4 \
      --stopping_rounds 15 --min_delta 0.2 --min_epochs 40 ${IID_FLAG} \
      --task_id "${tid}" ${FL_EXTRA}
  fi
  sim cifar resnet18 150 "${n}" "${FRAC}" "--bs 512 --lr 0.01 ${niid}" "${tid}"
}

run_allcnn() {
  echo "[$(date)] skip All-CNN v2 (dropped from paper slice) N=$1"
  return 0
}

run_bert() {
  local n=$1
  local tid="agnews_bert_${TAG}_${FT}_u${n}${TID_SUFFIX}"
  echo "[$(date)] Table IV ${TAG} BERT-AGNews N=${n} tid=${tid}"
  # N=500, frac=0.1 -> 50 BERT state_dicts in RAM (~20GB) and Mac kill -9.
  if [ "${n}" -ge 500 ]; then
    echo "[$(date)] skip BERT N=${n}: 50 local BERT copies OOM on this Mac (kill -9 after round 0)"
    return 0
  fi
  if fl_done ag_news bert-base-uncased 20 "${n}" "${tid}"; then
    echo "[$(date)] skip train (models exist) tid=${tid}"
  else
    python FL.py --dataset ag_news --model bert-base-uncased --epochs 20 --gpu "${GPU}" --num_run "${NUM_RUN}" \
      --num_users "${n}" --frac "${FRAC}" --bs 16 --local_bs 4 --local_ep 1 --lr 2e-5 --num_classes 4 \
      --stopping_rounds 8 --min_delta 0.2 --min_epochs 8 --save_last_only ${IID_FLAG} \
      --task_id "${tid}" ${FL_EXTRA}
  fi
  sim ag_news bert-base-uncased 20 "${n}" "${FRAC}" "--bs 16 --lr 2e-5 --num_classes 4" "${tid}"
}

for n in ${N_LIST}; do
  echo "${MODELS}" | grep -qw cnn && run_cnn "${n}"
  echo "${MODELS}" | grep -qw allcnn && run_allcnn "${n}"
  echo "${MODELS}" | grep -qw resnet && run_resnet "${n}"
  echo "${MODELS}" | grep -qw bert && run_bert "${n}"
done

echo "[$(date)] Table IV ${TAG} scale + Fig.5 times finished"
