#!/bin/bash
set -uo pipefail
RESNET_PID=${1:?usage: bash sh/wait_resnet_then_paper_rest.sh <pid>}
cd "$(dirname "$0")/.."
echo "[$(date)] waiting for ResNet/other-models queue pid ${RESNET_PID}"
while kill -0 "${RESNET_PID}" 2>/dev/null; do
  sleep 30
done
echo "[$(date)] pid ${RESNET_PID} finished, start Adult + BERT/AG News"
exec bash sh/run_paper_rest.sh
