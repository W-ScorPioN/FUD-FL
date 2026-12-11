#!/bin/bash
# Non-IID counterpart of sh/FL_resnet18.sh (omit --iid). Main setting: frac=0.2.

# python FL.py --dataset cifar --model resnet18 --epochs 100 --gpu 0 --num_run 2 --num_users 500 --frac 0.1 --bs 512 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --save_last_only --task_id cifar_resnet18_noniid_frac01
python FL.py --dataset cifar --model resnet18 --epochs 100 --gpu 0 --num_run 2 --num_users 500 --frac 0.2 --bs 512 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --save_last_only --task_id cifar_resnet18_noniid_frac02
# python FL.py --dataset cifar --model resnet18 --epochs 100 --gpu 0 --num_run 2 --num_users 500 --frac 1 --bs 512 --stopping_rounds 15 --min_delta 0.1 --min_epochs 40 --save_last_only --task_id cifar_resnet18_noniid_frac1
