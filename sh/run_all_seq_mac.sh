#!/bin/bash
# One-at-a-time paper-gap queue on this Mac (MPS). NUM_RUN=2, frac=0.1.
# Order: Table IV Non-IID then IID per model, then Table V poison.
# CNN IID/Non-IID poison at 500 frac=0.2 already finished — skip those.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

mkdir -p save/FL/log
LOG="${PWD}/save/FL/log/run_all_seq_mac.log"
STATUS="${PWD}/save/FL/log/run_all_seq_mac.status"
exec >>"${LOG}" 2>&1

export GPU="${GPU:-0}"
export NUM_RUN="${NUM_RUN:-2}"
export FRAC="${FRAC:-0.1}"
START_FROM="${START_FROM:-1}"

phase() {
  echo
  echo "========== [$(date)] $* =========="
  echo "$* | $(date)" > "${STATUS}"
}

run_from() {
  local n=$1
  [ "${n}" -ge "${START_FROM}" ]
}

echo "========== [$(date)] START python=$(command -v python) runs=${NUM_RUN} frac=${FRAC} start_from=P${START_FROM} =========="

if run_from 1; then
phase "P1 Table IV Non-IID CNN N=10/50/100/500"
MODELS=cnn N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh
fi

if run_from 2; then
phase "P2 Table IV IID CNN N=10/50/100/500"
MODELS=cnn N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh
fi

if run_from 3; then
phase "P3 Table IV Non-IID All-CNN v2 N=10/50/100/500"
MODELS=allcnn N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh
fi

if run_from 4; then
phase "P4 Table IV IID All-CNN v2 N=10/50/100/500"
MODELS=allcnn N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh
fi

if run_from 5; then
phase "P5 Table V All-CNN v2 poison N=100"
SKIP_IID_CLEAN=1 SKIP_NONIID_CLEAN=1 NUM_USERS=100 bash sh/run_allconv_cifar.sh
fi

if run_from 6; then
phase "P6 Table IV Non-IID ResNet v2 N=10/50/100/500"
MODELS=resnet N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh
fi

if run_from 7; then
phase "P7 Table IV IID ResNet v2 N=10/50/100/500"
MODELS=resnet N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh
fi

if run_from 8; then
phase "P8 Table V ResNet v2 poison N=100 (clean already in Table IV)"
SKIP_IID_CLEAN=1 SKIP_NONIID_CLEAN=1 NUM_USERS=100 bash sh/run_cifar_resnet_v2.sh
fi

if run_from 9; then
phase "P9 Table IV Non-IID BERT-AGNews N=10/50/100/500"
MODELS=bert N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh
fi

if run_from 10; then
phase "P10 Table IV IID BERT-AGNews N=10/50/100/500"
MODELS=bert N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh
fi

if run_from 11; then
phase "P11 Table V BERT poison N=100 (clean already in Table IV)"
SKIP_IID_CLEAN=1 NUM_USERS=100 bash sh/run_bert_agnews_matrix.sh
fi

# All-CNN v2 dropped from this slice. Keep phase numbers so START_FROM stays stable.
if run_from 12; then
phase "P12 skip All-CNN v2 (dropped)"
fi
if run_from 13; then
phase "P13 skip All-CNN v2 (dropped)"
fi
if run_from 14; then
phase "P14 skip All-CNN v2 (dropped)"
fi

echo "========== [$(date)] ALL QUEUE FINISHED =========="
echo "DONE | $(date)" > "${STATUS}"
