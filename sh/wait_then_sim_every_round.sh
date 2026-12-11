#!/bin/bash
# Block until the paper-gap Mac queue writes DONE, then start every-round cosine/CKA.
set -euo pipefail
cd "$(dirname "$0")/.."
STATUS="${PWD}/save/FL/log/run_all_seq_mac.status"
WAIT_LOG="${PWD}/save/FL/log/wait_then_sim_every_round.log"
mkdir -p save/FL/log
exec >>"${WAIT_LOG}" 2>&1

echo "[$(date)] waiting for current queue DONE in ${STATUS}"
while true; do
  if [ -f "${STATUS}" ] && grep -q '^DONE' "${STATUS}"; then
    echo "[$(date)] current queue is DONE, starting every-round cosine/CKA"
    break
  fi
  if [ -f "${STATUS}" ]; then
    echo "[$(date)] still running: $(cat "${STATUS}")"
  else
    echo "[$(date)] status file missing, keep waiting"
  fi
  sleep 120
done

caffeinate -dims bash sh/run_sim_every_round.sh
