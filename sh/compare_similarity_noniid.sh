#!/bin/bash
# After non-IID FL training finishes, run CKA vs cosine on the saved last-round models.
# Usage:
#   bash sh/compare_similarity_noniid.sh [load_task_id] [frac] [dataset] [model] [epochs] [n_clusters] [gpu]
# Example (matches the default CNN non-IID run):
#   bash sh/compare_similarity_noniid.sh mnist_cnn_noniid_frac02 0.2 mnist cnn 150 3 0

LOAD_TASK_ID=${1:-mnist_cnn_noniid_frac02}
FRAC=${2:-0.2}
DATASET=${3:-mnist}
MODEL=${4:-cnn}
EPOCHS=${5:-150}
N_CLUSTERS=${6:-3}
GPU=${7:-0}
NUM_USERS=${8:-500}
BS=${9:-128}

COMMON="--dataset ${DATASET} --model ${MODEL} --epochs ${EPOCHS} --num_users ${NUM_USERS} --frac ${FRAC} --bs ${BS} --n_clusters ${N_CLUSTERS} --gpu ${GPU} --load_task_id ${LOAD_TASK_ID}"
if [ "${DATASET}" = "mnist" ]; then
  COMMON="${COMMON} --num_channels 1"
fi

python aggregator.py ${COMMON} --similarity cosine --task_id ${LOAD_TASK_ID}_cosine
python aggregator.py ${COMMON} --similarity CKA --task_id ${LOAD_TASK_ID}_CKA
