#!/bin/bash
# Repair CIFAR ResNet-18 Non-IID (2-shard stayed at ~16–19% ≈ chance).
# Protocol: Dirichlet α=0.5 + local_ep=5. Same task_ids as before so reports pick them up.
# After vanilla Non-IID cells finish, resume the paused online-filter queue.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
export MPLCONFIGDIR="${PWD}/save/FL/log/.mplconfig"
mkdir -p "${MPLCONFIGDIR}" save/FL/log

GPU="${GPU:-0}"
NUM_RUN="${NUM_RUN:-2}"
ALPHA="${ALPHA:-0.5}"
SMOKE_MIN_ACC="${SMOKE_MIN_ACC:-35}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
RESUME_FILTER="${RESUME_FILTER:-1}"
LOG="${PWD}/save/FL/log/run_resnet_noniid_fix.log"
STATUS="${PWD}/save/FL/log/run_resnet_noniid_fix.status"
exec >>"${LOG}" 2>&1

phase() {
  echo
  echo "========== [$(date)] $* =========="
  echo "$* | $(date)" > "${STATUS}"
}

archive_old() {
  local stamp dest
  stamp=$(date +%Y%m%d_%H%M%S)
  dest="save/FL/archive_r18_noniid_2shard_${stamp}"
  mkdir -p "${dest}/log" "${dest}/models" "${dest}/acc" "${dest}/freerider"
  phase "archive old 2-shard ResNet Non-IID → ${dest}"
  shopt -s nullglob
  local f
  for f in save/FL/log/*r18v2_noniid*; do
    [[ "$(basename "$f")" == *dirichlet_smoke* ]] && continue
    mv -f "$f" "${dest}/log/"
  done
  for f in save/FL/global_models/*r18v2_noniid* save/FL/local_models/*r18v2_noniid*; do
    [[ -e "$f" ]] || continue
    mv -f "$f" "${dest}/models/"
  done
  for f in save/FL/acc/*r18v2_noniid* save/FL/acc_train1/*r18v2_noniid* \
           save/FL/train_loss/*r18v2_noniid* save/FL/test_loss/*r18v2_noniid*; do
    [[ -e "$f" ]] || continue
    mv -f "$f" "${dest}/acc/"
  done
  for f in save/FL/freerider/*r18v2_noniid*; do
    [[ -e "$f" ]] || continue
    mv -f "$f" "${dest}/freerider/"
  done
  echo "[$(date)] archived to ${dest}"
}

OPT="--lr 0.01 --local_bs 64 --momentum 0.9 --weight_decay 5e-4"
ES="--stopping_rounds 15 --min_delta 0.2 --min_epochs 40 --save_last_only"
NIID="--local_ep 5 --noniid_alpha ${ALPHA}"
R18="--dataset cifar --model resnet18 --epochs 150 --gpu ${GPU} --num_run ${NUM_RUN} --frac 0.1 --bs 512 ${ES} ${OPT} ${NIID}"

sim() {
  local n=$1 tid=$2
  python aggregator.py --dataset cifar --model resnet18 --epochs 150 --num_users "${n}" \
    --frac 0.1 --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} --noniid_alpha "${ALPHA}" \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine" \
    || echo "[$(date)] FAIL aggregator cosine tid=${tid}"
  python aggregator.py --dataset cifar --model resnet18 --epochs 150 --num_users "${n}" \
    --frac 0.1 --bs 512 --n_clusters 3 --gpu "${GPU}" ${OPT} --noniid_alpha "${ALPHA}" \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA" \
    || echo "[$(date)] FAIL aggregator CKA tid=${tid}"
}

train_cell() {
  local n=$1 tid=$2 extra=${3:-}
  phase "TRAIN tid=${tid} N=${n} ${extra}"
  python FL.py ${R18} --num_users "${n}" --task_id "${tid}" ${extra} \
    || echo "[$(date)] FAIL tid=${tid}"
  sim "${n}" "${tid}"
}

echo "========== [$(date)] START ResNet Non-IID fix alpha=${ALPHA} runs=${NUM_RUN} =========="

if [ "${SKIP_SMOKE}" != "1" ]; then
  phase "smoke Dirichlet α=${ALPHA} N=100 E=5 12 rounds"
  python FL.py --dataset cifar --model resnet18 --epochs 12 --gpu "${GPU}" --num_run 1 \
    --num_users 100 --frac 0.1 --bs 512 --save_last_only ${OPT} ${NIID} \
    --stopping_rounds 0 --min_epochs 12 \
    --task_id cifar_r18v2_noniid_dirichlet_smoke
  python - "${SMOKE_MIN_ACC}" <<'PY'
import glob, os, re, sys
need = float(sys.argv[1])
hits = glob.glob('save/FL/log/*cifar_r18v2_noniid_dirichlet_smoke.log')
if not hits:
    print('smoke log missing')
    sys.exit(1)
text = open(hits[-1], errors='replace').read()
accs = [float(x) for x in re.findall(r'Testing accuracy:\s*([0-9.]+)', text)]
print('smoke Testing accuracy values:', accs)
if not accs or accs[-1] < need:
    print('SMOKE FAIL: last acc {} < {}'.format(accs[-1] if accs else None, need))
    sys.exit(1)
print('SMOKE OK last acc={:.2f}'.format(accs[-1]))
PY
fi

archive_old

# Main table first (N=100), then poison, then remaining scale.
train_cell 100 cifar_r18v2_noniid_frac10_u100
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(float('${xi}')*100))")
  train_cell 100 "cifar_r18v2_noniid_poison${pct}" "--poison_fraction ${xi}"
done
for n in 10 50 500; do
  train_cell "${n}" "cifar_r18v2_noniid_frac10_u${n}"
done

phase "free-rider on new Non-IID N=100 checkpoint"
SKIP_EXISTING=0 MODELS=resnet DIST_LIST=noniid NUM_RUN="${NUM_RUN}" GPU="${GPU}" \
  bash sh/run_freerider_sweep.sh || echo "[$(date)] free-rider sweep failed"

if [ "${RESUME_FILTER}" = "1" ]; then
  phase "resume online-filter queue (skip-done will continue F2)"
  rm -f save/FL/log/run_online_filter.pause
  echo "RESUMING_AFTER_RESNET_NONIID_FIX | $(date)" > save/FL/log/run_online_filter.status
  exec bash sh/run_online_filter.sh
fi

echo "========== [$(date)] ResNet Non-IID fix finished (filter not resumed) =========="
echo "DONE | $(date)" > "${STATUS}"
