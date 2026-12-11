#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Post-hoc contribution baselines: cosine, CKA, LOO, truncated Shapley."""

import ast
import json
import logging
import os
import sys

import numpy as np
import torch

from utils.contribution_scores import score_all_methods
from utils.dataset import load_dataset2
from utils.info import load_models, fl_log_path, setup_file_logging
from utils.model import create_model
from utils.options import args_parser
from utils.sim_round import make_probe


def _load_malicious_mask(task_id, run_i, participant_users):
    path = './save/FL/malicious/{}_{}.txt'.format(task_id, run_i)
    if not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read().strip()
    try:
        malicious = set(ast.literal_eval(raw))
    except (SyntaxError, ValueError):
        logging.warning('malicious file parse failed: %s', path)
        return None
    return np.array([int(u) in malicious for u in participant_users], dtype=bool)


def main():
    args = args_parser()
    load_task_id = args.load_task_id if args.load_task_id else args.task_id
    setup_file_logging(fl_log_path(args, task_id=load_task_id, suffix='contrib'))
    if torch.cuda.is_available() and args.gpu != -1:
        args.device = torch.device('cuda:{}'.format(args.gpu))
    elif args.gpu != -1 and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        args.device = torch.device('mps')
    else:
        args.device = torch.device('cpu')

    global_models = load_models('./save/FL/global_models/', args, args.load_run, load_task_id)
    local_models = load_models('./save/FL/local_models/', args, args.load_run, load_task_id)
    if global_models is None or local_models is None:
        raise FileNotFoundError('Models not found for task_id=' + load_task_id)

    w_global = global_models[-1]
    local_sds = local_models[-1]
    n = len(local_sds)
    if n > 30:
        logging.warning('n=%d clients: LOO/Shapley costly; prefer N<=100 cells', n)

    ru_path = './save/FL/round_users/{}_{}.json'.format(load_task_id, args.load_run)
    participant_users = list(range(n))
    if os.path.isfile(ru_path):
        with open(ru_path, 'r', encoding='utf-8') as f:
            participant_users = json.load(f).get('users', participant_users)
    if len(participant_users) != n:
        logging.warning('round_users len %d != local models %d; AUROC may be wrong', len(participant_users), n)
        participant_users = participant_users[:n] if len(participant_users) >= n else participant_users

    packed = load_dataset2(args)
    dataset_test = packed[1]
    net = create_model(args).to(args.device)
    probe = make_probe(args, dataset_test)

    mask = _load_malicious_mask(load_task_id, args.load_run, participant_users)
    shapley_samples = int(os.environ.get('SHAPLEY_SAMPLES', '32'))
    out = score_all_methods(
        args, net, w_global, local_sds, dataset_test, probe,
        malicious_mask=mask, shapley_samples=shapley_samples)

    os.makedirs('./save/FL/contribution', exist_ok=True)
    out_path = './save/FL/contribution/{}_{}.json'.format(load_task_id, args.load_run)
    serial = {
        'task_id': load_task_id,
        'run': int(args.load_run),
        'n_clients': n,
        'users': [int(u) for u in participant_users],
        'scores': {k: v.tolist() if hasattr(v, 'tolist') else v for k, v in out.items() if k not in ('time_sec', 'auroc')},
        'time_sec': out.get('time_sec', {}),
        'auroc': out.get('auroc', {}),
        'acc_full': out.get('acc_full'),
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(serial, f, indent=2)
    logging.info('wrote %s', out_path)
    if out.get('auroc'):
        logging.info('AUROC: %s', out['auroc'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
