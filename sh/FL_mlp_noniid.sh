#!/bin/bash
# Non-IID counterpart of sh/FL_mlp.sh (omit --iid).

python FL.py --dataset adult --model mlp --epochs 40 --gpu 0 --num_run 2 --num_users 500 --frac 0.02 --bs 128 --task_id adult_mlp_noniid_frac002
python FL.py --dataset adult --model mlp --epochs 40 --gpu 0 --num_run 2 --num_users 500 --frac 0.1 --bs 128 --task_id adult_mlp_noniid_frac01
python FL.py --dataset adult --model mlp --epochs 40 --gpu 0 --num_run 2 --num_users 500 --frac 0.2 --bs 128 --task_id adult_mlp_noniid_frac02
python FL.py --dataset adult --model mlp --epochs 40 --gpu 0 --num_run 2 --num_users 500 --frac 1 --bs 128 --task_id adult_mlp_noniid_frac1
