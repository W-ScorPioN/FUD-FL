#!/bin/bash
# R2: LOO + truncated Shapley vs cosine/CKA on saved vanilla poison checkpoints (N<=100 recommended).
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
cd "$(dirname "$0")/.."

LOAD_TASK_ID="${1:?usage: score_contribution_baselines.sh <load_task_id> [run]}"
RUN="${2:-0}"
shift 2
SHAPLEY_SAMPLES="${SHAPLEY_SAMPLES:-32}"
export SHAPLEY_SAMPLES

# Example: ./sh/score_contribution_baselines.sh mnist_cnn_iid_u100_poison20_fedavg 0
# Any further flags are forwarded verbatim. Hyperparameters must match the checkpoint.
python contribution_baselines.py \
  --load_task_id "${LOAD_TASK_ID}" \
  --load_run "${RUN}" \
  --dataset mnist --model cnn --epochs 150 --num_users 100 --frac 0.1 \
  --bs 128 --num_channels 1 --lr 0.01 --gpu "${GPU:-0}" \
  "$@"
