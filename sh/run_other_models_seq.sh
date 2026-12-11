#!/bin/bash
# Paper CIFAR-10 + ResNet18. CNN/MNIST is unchanged.
# Recipe (still FedAvg): CIFAR stem + GroupNorm, E=1, lr=0.1, 100 users
# (500 imgs/client). 500-user 2-shard + E=5 was collapsing to 10%.
set -uo pipefail
export PATH="/Users/caiyichen/.pyenv/versions/3.11.8/bin:$PATH"
unset PYTHONPATH PYTHONHOME
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

GPU=${GPU:-0}
NUM_RUN=${NUM_RUN:-2}
NUM_USERS=${NUM_USERS:-100}
ES="--stopping_rounds 12 --min_delta 0.2 --min_epochs 20 --save_last_only"
# GN needs lr=0.01 (0.1 does not learn). E=1 limits 2-shard client drift.
RS="--local_ep 1 --lr 0.01 --local_bs 50 --momentum 0.9 --weight_decay 5e-4"

echo "[$(date)] python=$(command -v python)"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'mps', torch.backends.mps.is_available())"

sim_resnet() {
  local tid=$1
  local iid_flag=$2
  python aggregator.py --dataset cifar ${iid_flag} --model resnet18 --epochs 100 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 512 --n_clusters 3 --gpu "${GPU}" ${RS} \
    --load_task_id "${tid}" --similarity cosine --task_id "${tid}_cosine"
  python aggregator.py --dataset cifar ${iid_flag} --model resnet18 --epochs 100 --num_users "${NUM_USERS}" \
    --frac 0.2 --bs 512 --n_clusters 3 --gpu "${GPU}" ${RS} \
    --load_task_id "${tid}" --similarity CKA --task_id "${tid}_CKA"
}

echo "[$(date)] === ResNet18 CIFAR IID clean + CKA/cosine ==="
python FL.py --dataset cifar --iid --model resnet18 --epochs 100 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac 0.2 --bs 512 ${ES} ${RS} \
  --task_id cifar_r18gn_iid_frac02
sim_resnet cifar_r18gn_iid_frac02 "--iid"

echo "[$(date)] === ResNet18 CIFAR IID poison ξ=0.1/0.2/0.3 + CKA/cosine ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_r18gn_iid_poison${pct}"
  echo "[$(date)] E3 ResNet18 IID poison ξ=${xi} task_id=${tid}"
  python FL.py --dataset cifar --iid --model resnet18 --epochs 100 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac 0.2 --bs 512 ${ES} ${RS} \
    --poison_fraction "${xi}" --task_id "${tid}"
  sim_resnet "${tid}" "--iid"
done

echo "[$(date)] === ResNet18 CIFAR Non-IID clean + CKA/cosine ==="
python FL.py --dataset cifar --model resnet18 --epochs 100 --gpu "${GPU}" --num_run "${NUM_RUN}" \
  --num_users "${NUM_USERS}" --frac 0.2 --bs 512 ${ES} ${RS} \
  --task_id cifar_r18gn_noniid_frac02
sim_resnet cifar_r18gn_noniid_frac02 ""

echo "[$(date)] === ResNet18 CIFAR Non-IID poison ξ=0.1/0.2/0.3 + CKA/cosine ==="
for xi in 0.1 0.2 0.3; do
  pct=$(python -c "print(int(${xi} * 100))")
  tid="cifar_r18gn_noniid_poison${pct}"
  echo "[$(date)] E4 ResNet18 Non-IID poison ξ=${xi} task_id=${tid}"
  python FL.py --dataset cifar --model resnet18 --epochs 100 --gpu "${GPU}" --num_run "${NUM_RUN}" \
    --num_users "${NUM_USERS}" --frac 0.2 --bs 512 ${ES} ${RS} \
    --poison_fraction "${xi}" --task_id "${tid}"
  sim_resnet "${tid}" ""
done

echo "[$(date)] SKIP Adult/BERT here; paper rest queue starts after this script."
echo "[$(date)] === other models/datasets queue finished ==="
