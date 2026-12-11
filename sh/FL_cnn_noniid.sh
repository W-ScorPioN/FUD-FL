#!/bin/bash
# Non-IID counterpart of sh/FL_cnn.sh (omit --iid).
# Pathological non-IID: 2 shards / client, typically ~2 classes.
# Fixed task_id so aggregator.py can load models for CKA vs cosine.

# nohup python FL.py --dataset mnist --model cnn --epochs 150 --gpu 0 --num_run 2 --num_users 500 --frac 0.02 --bs 128 --num_channels 1 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --task_id mnist_cnn_noniid_frac002 > ModelSimilarity_noniid1.out 2>&1 &
# nohup python FL.py --dataset mnist --model cnn --epochs 150 --gpu 0 --num_run 2 --num_users 500 --frac 0.1 --bs 128 --num_channels 1 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --task_id mnist_cnn_noniid_frac01 > ModelSimilarity_noniid2.out 2>&1 &
nohup python FL.py --dataset mnist --model cnn --epochs 150 --gpu 0 --num_run 2 --num_users 500 --frac 0.2 --bs 128 --num_channels 1 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --task_id mnist_cnn_noniid_frac02 > ModelSimilarity_noniid3.out 2>&1 &
# nohup python FL.py --dataset mnist --model cnn --epochs 150 --gpu 0 --num_run 2 --num_users 500 --frac 1 --bs 128 --num_channels 1 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --task_id mnist_cnn_noniid_frac1 > ModelSimilarity_noniid4.out 2>&1 &
