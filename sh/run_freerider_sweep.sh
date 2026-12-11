#!/bin/bash
# Free-rider cosine vs CKA on saved Table IV N=100 checkpoints.
# No retraining. All-CNN v2 skipped (invalid first round).
# Grid: CNN / ResNet v2 / BERT  ×  IID / Non-IID  ×  noise 0.01/0.1/1.0  ×  mode global/local  ×  run 0/1.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."
export MPLCONFIGDIR="${PWD}/save/FL/log/.mplconfig"
mkdir -p "${MPLCONFIGDIR}"

GPU="${GPU:-0}"
NUM_RUN="${NUM_RUN:-2}"
FR_FRAC="${FR_FRAC:-0.3}"
NOISE_LIST="${NOISE_LIST:-0.01 0.1 1.0}"
MODE_LIST="${MODE_LIST:-global local}"
DIST_LIST="${DIST_LIST:-iid noniid}"
MODELS="${MODELS:-cnn resnet bert}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

LOG="${PWD}/save/FL/log/run_freerider_sweep.log"
STATUS="${PWD}/save/FL/log/run_freerider.status"
mkdir -p save/FL/log save/FL/freerider
exec >>"${LOG}" 2>&1

skip_flag=""
if [ "${SKIP_EXISTING}" = "1" ]; then
  skip_flag="--skip_existing"
fi

phase() {
  echo
  echo "========== [$(date)] $* =========="
  echo "$* | $(date)" > "${STATUS}"
}

run_cell() {
  local extra="$1"
  shift
  echo "[$(date)] python free-rider.py ${extra} $*"
  if python free-rider.py ${extra} "$@"; then
    echo "[$(date)] ok $*"
  else
    echo "[$(date)] FAIL $*"
  fi
}

echo "========== [$(date)] START free-rider sweep gpu=${GPU} runs=${NUM_RUN} frac=${FR_FRAC} =========="

last=$((NUM_RUN - 1))

if echo "${MODELS}" | grep -qw cnn; then
  for dist in ${DIST_LIST}; do
    iid_flag=""
    tag="noniid"
    if [ "${dist}" = "iid" ]; then
      iid_flag="--iid"
      tag="iid"
    fi
    tid="mnist_cnn_${tag}_frac10_u100"
    phase "FR CNN ${tag}"
    for run in $(seq 0 "${last}"); do
      for noise in ${NOISE_LIST}; do
        for mode in ${MODE_LIST}; do
          run_cell "${iid_flag}" --dataset mnist --model cnn --epochs 150 --num_users 100 --frac 0.1 \
            --bs 128 --num_channels 1 --gpu "${GPU}" --load_task_id "${tid}" --load_run "${run}" \
            --noise_level "${noise}" --poison_fraction "${FR_FRAC}" --free_rider_mode "${mode}" \
            --task_id "${tid}_fr" ${skip_flag}
        done
      done
    done
  done
fi

if echo "${MODELS}" | grep -qw resnet; then
  for dist in ${DIST_LIST}; do
    iid_flag=""
    tag="noniid"
    if [ "${dist}" = "iid" ]; then
      iid_flag="--iid"
      tag="iid"
    fi
    tid="cifar_r18v2_${tag}_frac10_u100"
    phase "FR ResNet ${tag}"
    for run in $(seq 0 "${last}"); do
      for noise in ${NOISE_LIST}; do
        for mode in ${MODE_LIST}; do
          run_cell "${iid_flag}" --dataset cifar --model resnet18 --epochs 150 --num_users 100 --frac 0.1 \
            --bs 512 --lr 0.01 --gpu "${GPU}" --load_task_id "${tid}" --load_run "${run}" \
            --noise_level "${noise}" --poison_fraction "${FR_FRAC}" --free_rider_mode "${mode}" \
            --task_id "${tid}_fr" ${skip_flag}
        done
      done
    done
  done
fi

if echo "${MODELS}" | grep -qw bert; then
  for dist in ${DIST_LIST}; do
    iid_flag=""
    tag="noniid"
    if [ "${dist}" = "iid" ]; then
      iid_flag="--iid"
      tag="iid"
    fi
    tid="agnews_bert_${tag}_frac10_u100"
    phase "FR BERT ${tag}"
    for run in $(seq 0 "${last}"); do
      for noise in ${NOISE_LIST}; do
        for mode in ${MODE_LIST}; do
          run_cell "${iid_flag}" --dataset ag_news --model bert-base-uncased --epochs 20 --num_users 100 --frac 0.1 \
            --bs 16 --lr 2e-5 --num_classes 4 --gpu "${GPU}" --load_task_id "${tid}" --load_run "${run}" \
            --noise_level "${noise}" --poison_fraction "${FR_FRAC}" --free_rider_mode "${mode}" \
            --task_id "${tid}_fr" ${skip_flag}
        done
      done
    done
  done
fi

echo "[$(date)] skip All-CNN v2 (dropped from paper slice)"

phase "FR summarize"
python summarize_freerider.py
python compile_paper_report.py

echo "========== [$(date)] FREE-RIDER SWEEP FINISHED =========="
echo "DONE | $(date)" > "${STATUS}"
