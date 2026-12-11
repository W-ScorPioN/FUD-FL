#!/bin/bash
# After the paper-gap queue (BERT poison DONE):
#   1) free-rider cosine/CKA on saved N=100 checkpoints (no retrain)
#   2) re-train every cell with cosine+CKA every round (_epr)
# New task_id suffix _epr so existing Table IV/V checkpoints are not overwritten.
set -euo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

export GPU="${GPU:-0}"
export NUM_RUN="${NUM_RUN:-2}"
export FRAC="${FRAC:-0.1}"

LOG="${PWD}/save/FL/log/run_sim_every_round.log"
STATUS="${PWD}/save/FL/log/run_sim_every_round.status"
mkdir -p save/FL/log
exec >>"${LOG}" 2>&1

phase() {
  echo
  echo "========== [$(date)] $* =========="
  echo "$* | $(date)" > "${STATUS}"
}

echo "========== [$(date)] START post-P11: free-rider then every-round cosine/CKA =========="

# BERT poison is done and GPU is free. Do not retrain. Inserted before _epr.
phase "FR-0 free-rider CKA vs cosine on saved N=100 checkpoints"
bash sh/run_freerider_sweep.sh

# Every-round cosine/CKA dropped. CNN Table IV _epr (EPR-1/2) already finished;
# EPR-3 was stopped mid poison30; ResNet/BERT _epr will not run.
echo "========== [$(date)] skip remaining every-round cosine/CKA (dropped) =========="
echo "SKIPPED remaining every-round cosine/CKA | $(date)" > "${STATUS}"
exit 0

export TID_SUFFIX="_epr"
export SIM_EVERY_ROUND="cosine,CKA"

echo "========== [$(date)] START every-round cosine/CKA suffix=${TID_SUFFIX} =========="

phase "EPR-1 Table IV Non-IID CNN"
MODELS=cnn N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh

phase "EPR-2 Table IV IID CNN"
MODELS=cnn N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh

phase "EPR-3 CNN poison N=500 frac=0.2 IID+Non-IID"
for dist_flag in "--iid" ""; do
  tag="noniid"
  [ -n "${dist_flag}" ] && tag="iid"
  for xi in 0.1 0.2 0.3; do
    pct=$(python -c "print(int(${xi} * 100))")
    tid="mnist_cnn_${tag}_poison${pct}${TID_SUFFIX}"
    echo "[$(date)] CNN poison ${tag} xi=${xi} tid=${tid}"
    python FL.py --dataset mnist --model cnn --epochs 150 --gpu "${GPU}" --num_run "${NUM_RUN}" \
      --num_users 500 --frac 0.2 --bs 128 --num_channels 1 \
      --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 ${dist_flag} \
      --poison_fraction "${xi}" --task_id "${tid}" --sim_every_round "${SIM_EVERY_ROUND}"
    python aggregator.py --dataset mnist ${dist_flag} --model cnn --epochs 150 --num_users 500 \
      --frac 0.2 --bs 128 --num_channels 1 --n_clusters 3 --gpu "${GPU}" \
      --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
    python aggregator.py --dataset mnist ${dist_flag} --model cnn --epochs 150 --num_users 500 \
      --frac 0.2 --bs 128 --num_channels 1 --n_clusters 3 --gpu "${GPU}" \
      --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
  done
done

phase "EPR-4 Table IV Non-IID ResNet v2"
MODELS=resnet N_LIST="10 50 100 500" DIST=noniid bash sh/run_table4_noniid_scale.sh

phase "EPR-5 Table IV IID ResNet v2"
MODELS=resnet N_LIST="10 50 100 500" DIST=iid bash sh/run_table4_noniid_scale.sh

phase "EPR-6 Table V ResNet v2 poison N=100"
SKIP_IID_CLEAN=1 SKIP_NONIID_CLEAN=1 NUM_USERS=100 bash sh/run_cifar_resnet_v2.sh

phase "EPR-7 Table IV Non-IID BERT"
MODELS=bert N_LIST="10 50 100" DIST=noniid bash sh/run_table4_noniid_scale.sh

phase "EPR-8 Table IV IID BERT"
MODELS=bert N_LIST="10 50 100" DIST=iid bash sh/run_table4_noniid_scale.sh

phase "EPR-9 Table V BERT poison N=100"
SKIP_IID_CLEAN=1 NUM_USERS=100 bash sh/run_bert_agnews_matrix.sh

phase "EPR-10 skip All-CNN v2 (dropped)"
phase "EPR-11 skip All-CNN v2 (dropped)"
phase "EPR-12 skip All-CNN v2 (dropped)"

phase "EPR-13 compare last-round vs every-round"
python compare_sim_rounds.py

echo "========== [$(date)] EVERY-ROUND QUEUE FINISHED =========="
echo "DONE | $(date)" > "${STATUS}"
