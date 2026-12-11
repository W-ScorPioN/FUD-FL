#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse
import datetime
from utils.info import install_beijing_logging
import logging

def args_parser():
    install_beijing_logging()
    logtime = datetime.datetime.now()
    parser = argparse.ArgumentParser()

    # federated arguments
    parser.add_argument('--epochs', type=int, default=10, help="rounds of training")
    parser.add_argument('--num_users', type=int, default=100, help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.1, help="the fraction of clients: C")
    parser.add_argument('--local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=10, help="local batch size: B")
    parser.add_argument('--bs', type=int, default=128, help="test batch size")
    parser.add_argument('--lr', type=float, default=0.01, help="learning rate")
    parser.add_argument('--momentum', type=float, default=0.5, help="SGD momentum (default: 0.5)")
    parser.add_argument('--weight_decay', type=float, default=0.0, help="SGD weight decay")
    parser.add_argument('--split', type=str, default='user', help="train-test split type, user or sample")
    parser.add_argument('--poison_fraction', type=float, default=0.0, help="fraction of malicious clients (label-flip local data)")
    parser.add_argument('--noise_level', type=float, default=0.0, help="the noise level of free-rider")
    parser.add_argument('--free_rider_mode', type=str, default='',
                        help="free-rider base: global (noisy global) or local (noisy local). Empty: env FREE_RIDER_MODE or global")
    parser.add_argument('--skip_existing', action='store_true', help="skip free-rider cell if result json already has detection metrics")
    parser.add_argument('--n_clusters', type=int, default=2, help="number of cluster")
    parser.add_argument('--similarity', type=str, default='cosine', help="Type of model similarity. cosine, CKA")
    parser.add_argument('--load_task_id', type=str, default='', help="task id of saved FL models to load; defaults to task_id")
    parser.add_argument('--load_run', type=int, default=0, help="which FL run index to load for similarity / test")


    # model arguments
    parser.add_argument('--model', type=str, default='mlp', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9, help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to use for convolution')
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than strided convolutions")

    # other arguments
    parser.add_argument('--dataset', type=str, default='mnist', help="name of dataset")
    parser.add_argument('--iid', action='store_true', help='whether i.i.d or not')
    parser.add_argument('--noniid_alpha', type=float, default=0.0,
                        help='Dirichlet label-skew α for Non-IID (0 = 2-shard). Use 0.5 for CIFAR ResNet.')
    parser.add_argument('--num_classes', type=int, default=10, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=3, help="number of channels of imges")
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID, -1 for CPU")
    parser.add_argument('--stopping_rounds', type=int, default=10, help='early-stop patience (0 disables)')
    parser.add_argument('--min_delta', type=float, default=0.1, help='min test-acc gain (percentage points) to reset patience')
    parser.add_argument('--min_epochs', type=int, default=30, help='do not early-stop before this many rounds')
    parser.add_argument('--verbose', action='store_true', help='verbose print')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--num_run', type=int, default=1, help='The number of runnning times')
    # parser.add_argument('--task_id', type=str, default='mnist', help="name of dataset")

    parser.add_argument('--all_clients', action='store_true', help='aggregation over all clients')
    parser.add_argument('--save_last_only', action='store_true', help='only save best/last-round models (needed for ResNet)')
    parser.add_argument('--sim_every_round', type=str, default='',
                        help='comma-separated similarities to compute every FL round (cosine,CKA). Empty = last-round aggregator only')
    parser.add_argument('--aggregation', type=str, default='fedavg',
                        help='round aggregation: fedavg, krum, trimmed_mean, fltrust (no online_filter)')
    parser.add_argument('--byz_tolerance', type=int, default=0,
                        help='Krum Byzantines f; 0 = infer from round size and poison_fraction')
    parser.add_argument('--trim_ratio', type=float, default=0.1,
                        help='fraction trimmed from each tail for trimmed_mean')
    parser.add_argument('--fltrust_root_size', type=int, default=512,
                        help='number of test samples for server root update (FLTrust)')
    parser.add_argument('--online_filter', type=str, default='',
                        help='per-round robust aggregation: CKA or cosine. Empty = vanilla FedAvg')
    parser.add_argument('--filter_warmup', type=int, default=5,
                        help='do not drop clients before this many rounds (0-based: skip rounds 0..warmup-1)')
    parser.add_argument('--train_free_rider', type=float, default=0.0,
                        help='each round, this fraction of selected clients submit noisy global (0=off)')
    parser.add_argument('--task_id', type=str, default=str(logtime.year)+str(logtime.month)+str(logtime.day)+str(logtime.hour)+str(logtime.minute)+str(logtime.second), help='task id')
    args = parser.parse_args()
    return args
