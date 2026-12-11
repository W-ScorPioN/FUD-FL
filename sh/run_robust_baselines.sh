#!/bin/bash
# Byzantine-robust aggregators (R3): Krum / trimmed mean / FLTrust under label-flip poison.
# Does NOT use --online_filter (orthogonal to FUD scoring).
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
NUM_RUN="${NUM_RUN:-1}"
LOG="${PWD}/save/FL/log/run_robust_baselines.log"
mkdir -p save/FL/log
exec >>"${LOG}" 2>&1

echo "========== [$(date)] START robust baselines =========="

run_fl() {
  local tid=$1
  shift
  echo "[$(date)] TRAIN tid=${tid}"
  python FL.py --gpu "${GPU}" --num_run "${NUM_RUN}" --save_last_only --task_id "${tid}" "$@" \
    || echo "[$(date)] FAIL tid=${tid}"
}

# Tractable slice for paper Table VI' first (N=100, same poison protocol): fast feedback.
cnn_small="--dataset mnist --model cnn --epochs 150 --num_users 100 --frac 0.1 --bs 128 --num_channels 1 --lr 0.01 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40"

small_cell() {
  local tag=$1 agg=$2 xi=$3
  local iid_flag=""
  local dist="noniid"
  [ "${tag}" = "iid" ] && iid_flag="--iid" && dist="iid"
  local pct
  pct=$(python -c "print(int(float('${xi}')*100))")
  local tid="mnist_cnn_${dist}_u100_poison${pct}_${agg}"
  run_fl "${tid}" ${cnn_small} ${iid_flag} --poison_fraction "${xi}" --aggregation "${agg}"
}

for tag in iid noniid; do
  for xi in 0.2; do
    for agg in krum trimmed_mean fltrust fedavg; do
      small_cell "${tag}" "${agg}" "${xi}"
    done
  done
done

# Task 1: MNIST CNN N=500 frac=0.2 (align with poison table)
cnn_es="--dataset mnist --model cnn --epochs 150 --num_users 500 --frac 0.2 --bs 128 --num_channels 1 --lr 0.01 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40"

robust_cell() {
  local tag=$1 agg=$2 xi=$3
  local iid_flag=""
  local dist="noniid"
  [ "${tag}" = "iid" ] && iid_flag="--iid" && dist="iid"
  local pct
  pct=$(python -c "print(int(float('${xi}')*100))")
  local tid="mnist_cnn_${dist}_poison${pct}_${agg}"
  run_fl "${tid}" ${cnn_es} ${iid_flag} --poison_fraction "${xi}" --aggregation "${agg}"
}

for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    for agg in krum trimmed_mean fltrust; do
      robust_cell "${tag}" "${agg}" "${xi}"
    done
  done
done

echo "========== [$(date)] END robust baselines =========="
