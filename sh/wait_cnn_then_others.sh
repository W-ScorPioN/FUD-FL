#!/bin/bash
# Wait for the CNN remaining_seq parent, then start CIFAR ResNet18 / other datasets.
set -uo pipefail
CNN_PID=${1:?usage: bash sh/wait_cnn_then_others.sh <cnn_parent_pid>}
cd "$(dirname "$0")/.."
echo "[$(date)] waiting for CNN queue pid ${CNN_PID}"
while kill -0 "${CNN_PID}" 2>/dev/null; do
  sleep 30
done
echo "[$(date)] CNN queue ${CNN_PID} finished, start other models"
exec bash sh/run_other_models_seq.sh
