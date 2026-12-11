#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Simulate free-riders on saved FL checkpoints, then score cosine / CKA vs global.

Does not retrain. After the BERT poison queue, GPU/MPS is free and should be used.

  python free-rider.py --dataset mnist --model cnn --epochs 150 --num_users 100 --frac 0.1 \
    --bs 128 --num_channels 1 --iid --gpu 0 --load_task_id mnist_cnn_iid_frac10_u100 \
    --load_run 0 --noise_level 0.1 --poison_fraction 0.3 --free_rider_mode global
"""
import gc
import json
import logging
import os
import time

import numpy as np
import torch

from utils.CKA import compute_linear_CKA
from utils.dataset import load_dataset2
from utils.info import load_models, setup_file_logging, fl_log_path
from utils.options import args_parser
from utils.sim_round import cosine_state_dicts, make_probe


def add_noise_to_state_dict(state_dict, noise_level, generator):
    noisy = {}
    for key, value in state_dict.items():
        tensor = value.detach().cpu().float().clone()
        noisy[key] = tensor + torch.randn(tensor.shape, generator=generator) * float(noise_level)
    return noisy


def summarize(scores, mask, name):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    chosen = scores[mask] if mask.any() else np.array([], dtype=np.float64)
    if chosen.size == 0:
        logging.info('{}: n=0'.format(name))
        return None
    rec = {
        'n': int(chosen.size),
        'mean': float(chosen.mean()),
        'min': float(chosen.min()),
        'max': float(chosen.max()),
        'std': float(chosen.std()),
    }
    logging.info(
        '{}: n={} mean={:.6f} min={:.6f} max={:.6f} std={:.6f}'.format(
            name, rec['n'], rec['mean'], rec['min'], rec['max'], rec['std']))
    return rec


def detection_stats(scores, fr_mask):
    """Lower score = more suspicious. AUROC uses -score so FR is the positive class."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    mask = np.asarray(fr_mask, dtype=bool)
    honest = scores[~mask]
    fr = scores[mask]
    out = {
        'gap': None,
        'auroc': None,
        'fr_below_honest_min': None,
        'cohens_d': None,
    }
    if honest.size == 0 or fr.size == 0:
        return out
    gap = float(honest.mean() - fr.mean())
    out['gap'] = gap
    out['fr_below_honest_min'] = float((fr < honest.min()).mean())
    if honest.size > 1 and fr.size > 1:
        pooled = np.sqrt(
            ((honest.size - 1) * honest.var(ddof=1) + (fr.size - 1) * fr.var(ddof=1))
            / max(honest.size + fr.size - 2, 1))
        out['cohens_d'] = float(gap / pooled) if pooled > 1e-12 else None
    try:
        from sklearn.metrics import roc_auc_score
        out['auroc'] = float(roc_auc_score(mask.astype(int), -scores))
    except Exception as exc:
        logging.warning('AUROC skipped: {}'.format(exc))
    return out


def result_path(load_task_id, load_run, noise_level, fr_frac, fr_mode):
    return './save/FL/freerider/{}_run{}_noise{}_frac{}_{}.json'.format(
        load_task_id, load_run, noise_level, fr_frac, fr_mode)


def n_params_of(state_dict):
    return int(sum(int(np.prod(v.shape)) for v in state_dict.values()))


if __name__ == '__main__':
    gc.collect()
    args = args_parser()
    if torch.cuda.is_available() and args.gpu != -1:
        args.device = torch.device('cuda:{}'.format(args.gpu))
    elif args.gpu != -1 and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        args.device = torch.device('mps')
    else:
        args.device = torch.device('cpu')

    load_task_id = args.load_task_id if args.load_task_id else args.task_id
    args.load_task_id = load_task_id
    os.makedirs('./save/FL/log', exist_ok=True)
    os.makedirs('./save/FL/freerider', exist_ok=True)
    setup_file_logging(fl_log_path(args, suffix='freerider'))

    fr_frac = float(args.poison_fraction)
    if fr_frac <= 0:
        fr_frac = 0.3
    fr_mode = (args.free_rider_mode or os.environ.get('FREE_RIDER_MODE', 'global')).strip()
    if fr_mode not in ('global', 'local'):
        raise ValueError('free_rider_mode must be global or local')

    out_path = result_path(load_task_id, args.load_run, args.noise_level, fr_frac, fr_mode)
    if args.skip_existing and os.path.isfile(out_path):
        try:
            with open(out_path, 'r', encoding='utf-8') as f:
                old = json.load(f)
            if old.get('detection', {}).get('CKA', {}).get('auroc') is not None:
                logging.info('skip existing {}'.format(out_path))
                print('skip', out_path)
                raise SystemExit(0)
        except SystemExit:
            raise
        except Exception:
            pass

    logging.info('device={} load_task_id={} load_run={}'.format(args.device, load_task_id, args.load_run))
    logging.info('noise_level={} free_rider_fraction={} mode={}'.format(args.noise_level, fr_frac, fr_mode))

    global_epochs = load_models('./save/FL/global_models/', args, args.load_run, load_task_id)
    local_epochs = load_models('./save/FL/local_models/', args, args.load_run, load_task_id)
    if global_epochs is None or local_epochs is None:
        raise FileNotFoundError('FL checkpoints not found for {}'.format(load_task_id))

    global_sd = global_epochs[-1]
    local_sds = list(local_epochs[-1])
    n_local = len(local_sds)
    n_fr = max(1, int(round(fr_frac * n_local)))
    rng = np.random.RandomState(args.seed + 17 * int(args.load_run))
    fr_idx = np.sort(rng.choice(n_local, n_fr, replace=False))
    fr_mask = np.zeros(n_local, dtype=bool)
    fr_mask[fr_idx] = True
    logging.info('n_local={} n_free_rider={} ids={}'.format(n_local, n_fr, fr_idx.tolist()))

    gen = torch.Generator()
    gen.manual_seed(args.seed + 10007)
    mixed = []
    for i, sd in enumerate(local_sds):
        if not fr_mask[i]:
            mixed.append(sd)
            continue
        base = global_sd if fr_mode == 'global' else sd
        mixed.append(add_noise_to_state_dict(base, args.noise_level, gen))

    packed = load_dataset2(args)
    probe = make_probe(args, packed[1])

    t0 = time.time()
    cosine = cosine_state_dicts(mixed, global_sd)
    t_cos = time.time() - t0
    t1 = time.time()
    cka = np.asarray(compute_linear_CKA(args, mixed, global_sd, probe), dtype=np.float64).reshape(-1)
    t_cka = time.time() - t1
    logging.info('cosine time={:.4f}s  CKA time={:.4f}s'.format(t_cos, t_cka))
    logging.info('cosine scores: {}'.format(np.array2string(cosine, precision=6)))
    logging.info('CKA scores: {}'.format(np.array2string(cka, precision=6)))

    det_cos = detection_stats(cosine, fr_mask)
    det_cka = detection_stats(cka, fr_mask)
    logging.info('cosine detection {}'.format(det_cos))
    logging.info('CKA detection {}'.format(det_cka))

    acc_block = None
    try:
        from models.Fed import FedAvg
        from models.test import test_img, test_text
        from utils.model import create_model

        def score_checkpoint(sd):
            net = create_model(args)
            net.load_state_dict(sd)
            net.to(args.device)
            net.eval()
            if args.dataset in ('ag_news', 'thucnews', 'imdb'):
                acc, _ = test_text(net, packed[1], args)
            else:
                acc, _ = test_img(net, packed[1], args)
            del net
            gc.collect()
            if args.device.type == 'mps':
                torch.mps.empty_cache()
            return float(acc)

        acc_global = score_checkpoint(global_sd)
        acc_mixed = score_checkpoint(FedAvg(mixed))
        acc_block = {
            'global': acc_global,
            'fedavg_mixed': acc_mixed,
            'drop': acc_global - acc_mixed,
        }
        logging.info('test acc global={:.4f} fedavg_mixed={:.4f} drop={:.4f}'.format(
            acc_global, acc_mixed, acc_block['drop']))
    except Exception as exc:
        logging.warning('free-rider test acc skipped: {}'.format(exc))

    out = {
        'load_task_id': load_task_id,
        'load_run': int(args.load_run),
        'dataset': args.dataset,
        'model': args.model,
        'iid': bool(args.iid),
        'num_users': int(args.num_users),
        'frac': float(args.frac),
        'n_params': n_params_of(global_sd),
        'noise_level': float(args.noise_level),
        'free_rider_fraction': fr_frac,
        'mode': fr_mode,
        'n_local': n_local,
        'free_rider_ids': fr_idx.tolist(),
        'device': str(args.device),
        'cosine': {
            'time': t_cos,
            'all': cosine.tolist(),
            'honest': summarize(cosine, ~fr_mask, 'cosine honest'),
            'free_rider': summarize(cosine, fr_mask, 'cosine free-rider'),
        },
        'CKA': {
            'time': t_cka,
            'all': cka.tolist(),
            'honest': summarize(cka, ~fr_mask, 'CKA honest'),
            'free_rider': summarize(cka, fr_mask, 'CKA free-rider'),
        },
        'detection': {
            'cosine': det_cos,
            'CKA': det_cka,
        },
        'test_acc': acc_block,
    }
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    logging.info('wrote {}'.format(out_path))
    print('wrote', out_path)
    print('cosine honest', out['cosine']['honest'], 'free-rider', out['cosine']['free_rider'], 'det', det_cos)
    print('CKA    honest', out['CKA']['honest'], 'free-rider', out['CKA']['free_rider'], 'det', det_cka)
    if args.device.type == 'mps':
        torch.mps.empty_cache()
    gc.collect()
