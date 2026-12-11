#!/bin/bash
# Retrain with per-round CKA/cosine clustering filter (FUD-FL) and train-time free-riders.
# Vanilla cells already exist; this queue only runs filtered / FR-injection jobs.
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
cd "$(dirname "$0")/.."

GPU="${GPU:-0}"
NUM_RUN="${NUM_RUN:-1}"
LOG="${PWD}/save/FL/log/run_online_filter.log"
STATUS="${PWD}/save/FL/log/run_online_filter.status"
mkdir -p save/FL/log save/FL/online_filter
exec >>"${LOG}" 2>&1

PAUSE_FILE="${PWD}/save/FL/log/run_online_filter.pause"
if [ -f "${PAUSE_FILE}" ]; then
  echo "[$(date)] PAUSED: ${PAUSE_FILE} present; exit without training"
  echo "PAUSED | $(date)" > "${STATUS}"
  exit 0
fi

echo "========== [$(date)] START online-filter python=$(command -v python) runs=${NUM_RUN} =========="
echo "START | $(date)" > "${STATUS}"

phase() {
  echo
  echo "========== [$(date)] $* =========="
  echo "$* | $(date)" > "${STATUS}"
}

tid_done() {
  local tid=$1
  python - "$tid" "${NUM_RUN}" <<'PY'
import glob, os, sys
tid, nrun = sys.argv[1], int(sys.argv[2])
hits = [p for p in glob.glob('save/FL/log/*.log')
        if os.path.basename(p).endswith('_' + tid + '.log')]
n = 0
for p in hits:
    with open(p, 'r', errors='replace') as f:
        n += f.read().count('Testing accuracy:')
sys.exit(0 if n >= nrun else 1)
PY
}

run_fl() {
  local tid=$1
  shift
  if [ -f "${PAUSE_FILE}" ]; then
    echo "[$(date)] PAUSED before tid=${tid}"
    exit 0
  fi
  if tid_done "${tid}"; then
    echo "[$(date)] skip done tid=${tid}"
    return 0
  fi
  echo "[$(date)] TRAIN tid=${tid}"
  python FL.py --gpu "${GPU}" --num_run "${NUM_RUN}" --n_clusters 3 --save_last_only --task_id "${tid}" "$@" \
    || echo "[$(date)] FAIL tid=${tid}"
}

# --- CNN MNIST (N=500 frac=0.2, same as vanilla poison) ---
cnn_es="--dataset mnist --model cnn --epochs 150 --num_users 500 --frac 0.2 --bs 128 --num_channels 1 --lr 0.01 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --filter_warmup 5"

cnn_cell() {
  local tag=$1 xi=$2 kind=$3
  local iid_flag="" 
  local dist="noniid"
  if [ "${tag}" = "iid" ]; then iid_flag="--iid"; dist="iid"; fi
  local pct
  pct=$(python -c "print(int(float('${xi}')*100))")
  local tid="mnist_cnn_${dist}_poison${pct}_fud${kind}"
  [ "${pct}" = "0" ] && tid="mnist_cnn_${dist}_frac02_fud${kind}"
  if [ "${kind}" = "cka" ]; then
    run_fl "${tid}" ${cnn_es} ${iid_flag} --poison_fraction "${xi}" --online_filter CKA
  else
    run_fl "${tid}" ${cnn_es} ${iid_flag} --poison_fraction "${xi}" --online_filter cosine
  fi
}

# --- ResNet v2 (N=100 frac=0.1) ---
r18_base="--dataset cifar --model resnet18 --epochs 150 --num_users 100 --frac 0.1 --bs 512 --lr 0.01 --local_bs 64 --momentum 0.9 --weight_decay 5e-4 --stopping_rounds 15 --min_delta 0.2 --min_epochs 40 --filter_warmup 5"

r18_cell() {
  local tag=$1 xi=$2 kind=$3
  local iid_flag="" ep="--local_ep 5" dist="noniid" niid="--noniid_alpha 0.5"
  if [ "${tag}" = "iid" ]; then iid_flag="--iid"; niid=""; dist="iid"; fi
  local pct
  pct=$(python -c "print(int(float('${xi}')*100))")
  local tid="cifar_r18v2_${dist}_poison${pct}_fud${kind}"
  [ "${pct}" = "0" ] && tid="cifar_r18v2_${dist}_frac10_u100_fud${kind}"
  if [ "${kind}" = "cka" ]; then
    run_fl "${tid}" ${r18_base} ${iid_flag} ${ep} ${niid} --poison_fraction "${xi}" --online_filter CKA
  else
    run_fl "${tid}" ${r18_base} ${iid_flag} ${ep} ${niid} --poison_fraction "${xi}" --online_filter cosine
  fi
}

# --- BERT AG News ---
bert_base="--dataset ag_news --model bert-base-uncased --epochs 20 --num_users 100 --frac 0.1 --local_ep 1 --lr 2e-5 --local_bs 4 --bs 16 --num_classes 4 --stopping_rounds 8 --min_delta 0.2 --min_epochs 8 --filter_warmup 2"

bert_cell() {
  local tag=$1 xi=$2 kind=$3
  local iid_flag="" dist="noniid"
  if [ "${tag}" = "iid" ]; then iid_flag="--iid"; dist="iid"; fi
  local pct
  pct=$(python -c "print(int(float('${xi}')*100))")
  local tid="agnews_bert_${dist}_frac10_poison${pct}_fud${kind}"
  [ "${pct}" = "0" ] && tid="agnews_bert_${dist}_frac10_u100_fud${kind}"
  if [ "${kind}" = "cka" ]; then
    run_fl "${tid}" ${bert_base} ${iid_flag} --poison_fraction "${xi}" --online_filter CKA
  else
    run_fl "${tid}" ${bert_base} ${iid_flag} --poison_fraction "${xi}" --online_filter cosine
  fi
}

# --- train-time free-rider σ=0.1, 30% ---
fr_cnn() {
  local tag=$1 filt=$2
  local iid_flag="" dist="noniid"
  [ "${tag}" = "iid" ] && iid_flag="--iid" && dist="iid"
  local tid="mnist_cnn_${dist}_onfr10_${filt}"
  if [ "${filt}" = "nofilter" ]; then
    run_fl "${tid}" ${cnn_es} ${iid_flag} --train_free_rider 0.3 --noise_level 0.1
  else
    run_fl "${tid}" ${cnn_es} ${iid_flag} --train_free_rider 0.3 --noise_level 0.1 --online_filter CKA
  fi
}

fr_r18() {
  local tag=$1 filt=$2
  local iid_flag="" ep="--local_ep 5" dist="noniid" niid="--noniid_alpha 0.5"
  [ "${tag}" = "iid" ] && iid_flag="--iid" && niid="" && dist="iid"
  local tid="cifar_r18v2_${dist}_onfr10_${filt}"
  if [ "${filt}" = "nofilter" ]; then
    run_fl "${tid}" ${r18_base} ${iid_flag} ${ep} ${niid} --train_free_rider 0.3 --noise_level 0.1
  else
    run_fl "${tid}" ${r18_base} ${iid_flag} ${ep} ${niid} --train_free_rider 0.3 --noise_level 0.1 --online_filter CKA
  fi
}

fr_bert() {
  local tag=$1 filt=$2
  local iid_flag="" dist="noniid"
  [ "${tag}" = "iid" ] && iid_flag="--iid" && dist="iid"
  local tid="agnews_bert_${dist}_onfr10_${filt}"
  if [ "${filt}" = "nofilter" ]; then
    run_fl "${tid}" ${bert_base} ${iid_flag} --train_free_rider 0.3 --noise_level 0.1
  else
    run_fl "${tid}" ${bert_base} ${iid_flag} --train_free_rider 0.3 --noise_level 0.1 --online_filter CKA
  fi
}

phase "F1 CNN CKA-filter poison IID+Non-IID"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    cnn_cell "${tag}" "${xi}" cka
  done
done

phase "F2 CNN cosine-filter poison IID+Non-IID"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    cnn_cell "${tag}" "${xi}" cos
  done
done

phase "F3 CNN train-time free-rider σ=0.1"
for tag in iid noniid; do
  fr_cnn "${tag}" nofilter
  fr_cnn "${tag}" fudcka
done

phase "F4 ResNet CKA-filter poison"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    r18_cell "${tag}" "${xi}" cka
  done
done

phase "F5 ResNet cosine-filter poison"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    r18_cell "${tag}" "${xi}" cos
  done
done

phase "F6 ResNet train-time free-rider σ=0.1"
for tag in iid noniid; do
  fr_r18 "${tag}" nofilter
  fr_r18 "${tag}" fudcka
done

phase "F7 BERT CKA-filter poison"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    bert_cell "${tag}" "${xi}" cka
  done
done

phase "F8 BERT cosine-filter poison"
for tag in iid noniid; do
  for xi in 0 0.1 0.2 0.3; do
    bert_cell "${tag}" "${xi}" cos
  done
done

phase "F9 BERT train-time free-rider σ=0.1"
for tag in iid noniid; do
  fr_bert "${tag}" nofilter
  fr_bert "${tag}" fudcka
done

echo "========== [$(date)] ONLINE FILTER QUEUE FINISHED =========="
echo "DONE | $(date)" > "${STATUS}"
python update_fud_docs.py || echo "[$(date)] update_fud_docs.py failed"
