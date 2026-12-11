#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Post-hoc client contribution scores: LOO and truncated Shapley (validation accuracy)."""

import copy
import logging
import os
import time

import numpy as np
import torch

from models.Fed import FedAvg
from models.test import test_img, test_text, test_tabular
from utils.CKA import compute_linear_CKA
from utils.sim_round import cosine_state_dicts


def _test_acc(net, dataset_test, args):
    if args.dataset in ('thucnews', 'ag_news'):
        return float(test_text(net, dataset_test, args)[0])
    if args.dataset == 'adult' and args.model == 'mlp':
        return float(test_tabular(net, dataset_test, args)[0])
    return float(test_img(net, dataset_test, args)[0])


def coalition_accuracy(net_template, w_global, local_sds, subset, dataset_test, args):
    if not subset:
        return 0.0
    chosen = [local_sds[i] for i in subset]
    if len(chosen) == 1:
        sd = chosen[0]
    else:
        sd = FedAvg(chosen)
    net = copy.deepcopy(net_template)
    net.load_state_dict(sd)
    net.to(args.device)
    return _test_acc(net, dataset_test, args)


def loo_validation_scores(net_template, w_global, local_sds, dataset_test, args):
    n = len(local_sds)
    full = list(range(n))
    v_all = coalition_accuracy(net_template, w_global, local_sds, full, dataset_test, args)
    scores = []
    for i in range(n):
        sub = [j for j in full if j != i]
        v_loo = coalition_accuracy(net_template, w_global, local_sds, sub, dataset_test, args)
        scores.append(v_all - v_loo)
    return np.asarray(scores, dtype=np.float64), float(v_all)


def truncated_shapley(net_template, w_global, local_sds, dataset_test, args, n_samples=32, seed=42):
    n = len(local_sds)
    rng = np.random.RandomState(int(seed))
    phi = np.zeros(n, dtype=np.float64)
    for _ in range(int(n_samples)):
        perm = rng.permutation(n)
        coalition = []
        prev = coalition_accuracy(net_template, w_global, local_sds, [], dataset_test, args)
        for j in perm:
            coalition.append(int(j))
            cur = coalition_accuracy(net_template, w_global, local_sds, coalition, dataset_test, args)
            phi[j] += cur - prev
            prev = cur
    phi /= float(max(1, int(n_samples)))
    return phi


def _val_loss_grad(net_template, w_global, dataset_test, args, max_batches=None):
    """Gradient of the validation (test) loss w.r.t. all parameters, at the global model."""
    net = copy.deepcopy(net_template)
    net.load_state_dict(w_global)
    net.to(args.device)
    net.train()  # grads are zeroed by eval() for BN-free CNN only; keep params requiring grad
    if args.dataset in ('thucnews', 'ag_news'):
        loader = torch.utils.data.DataLoader(dataset_test, batch_size=args.bs)
        criterion = torch.nn.CrossEntropyLoss()
        batches = ((input_id.to(args.device), mask.to(args.device), label.to(args.device))
                   for input_id, mask, label in loader)
    elif args.dataset == 'adult' and args.model == 'mlp':
        loader = torch.utils.data.DataLoader(dataset_test, batch_size=args.local_bs)
        criterion = torch.nn.BCEWithLogitsLoss()
        batches = ((xs.to(args.device), ys.to(args.device)) for xs, ys in loader)
    else:
        loader = torch.utils.data.DataLoader(dataset_test, batch_size=args.bs)
        criterion = torch.nn.CrossEntropyLoss()
        batches = ((data.to(args.device), target.to(args.device)) for data, target in loader)

    grads = [torch.zeros_like(p) for p in net.parameters()]
    n_batches = 0
    for batch in batches:
        if max_batches is not None and n_batches >= int(max_batches):
            break
        if len(batch) == 3:
            input_id, mask, target = batch
            out = net(input_id, mask)
        else:
            target = batch[1]
            out = net(batch[0])
        loss = criterion(out, target.long() if not target.is_floating_point() else target)
        net.zero_grad(set_to_none=True)
        loss.backward()
        for acc, p in zip(grads, net.parameters()):
            if p.grad is not None:
                acc += p.grad.detach()
        n_batches += 1
    if n_batches == 0:
        return np.zeros(sum(p.numel() for p in net.parameters()), dtype=np.float64)
    flat = torch.cat([g.reshape(-1) for g in grads]) / float(n_batches)
    return flat.detach().cpu().numpy().astype(np.float64)


def influence_scores(net_template, w_global, local_sds, dataset_test, args, max_batches=None):
    """First-order influence (TracIn-style) on the validation loss.

    Removing client i's update moves the global model to w_global - delta_i / n, so the
    validation loss changes by -(1/n) * grad_val . delta_i to first order. We report the
    negative of that, i.e. the loss reduction attributable to client i, so that a higher
    score means a more useful client (same direction as cosine/CKA/LOO/Shapley).
    """
    w_global_flat = np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1)
                                    for v in _state_dict_values(w_global)])
    grad = _val_loss_grad(net_template, w_global, dataset_test, args, max_batches=max_batches)
    n = max(1, len(local_sds))
    scores = np.zeros(len(local_sds), dtype=np.float64)
    for i, sd in enumerate(local_sds):
        delta = np.concatenate([np.asarray(v, dtype=np.float64).reshape(-1)
                                for v in _state_dict_values(sd)]) - w_global_flat
        scores[i] = -float(np.dot(grad, delta)) / float(n)
    return scores


def _state_dict_values(sd):
    return [sd[k] for k in sorted(sd.keys()) if torch.is_tensor(sd[k])]


def detection_auroc(scores, malicious_mask):
    from sklearn.metrics import roc_auc_score
    malicious_mask = np.asarray(malicious_mask, dtype=bool).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if malicious_mask.size != scores.size:
        raise ValueError('malicious_mask length {} != scores {}'.format(malicious_mask.size, scores.size))
    if malicious_mask.sum() == 0 or malicious_mask.sum() == malicious_mask.size:
        return float('nan')
    # higher anomaly score should mean more likely malicious
    return float(roc_auc_score(malicious_mask.astype(int), -scores))


def score_all_methods(args, net_template, w_global, local_sds, dataset_test, probe, malicious_mask=None, shapley_samples=32):
    out = {}
    t0 = time.time()
    out['cosine'] = np.asarray(cosine_state_dicts(local_sds, w_global), dtype=np.float64)
    t1 = time.time()
    out['CKA'] = np.asarray(compute_linear_CKA(args, local_sds, w_global, probe), dtype=np.float64)
    t2 = time.time()
    out['loo'], out['acc_full'] = loo_validation_scores(net_template, w_global, local_sds, dataset_test, args)
    t3 = time.time()
    out['shapley'] = truncated_shapley(
        net_template, w_global, local_sds, dataset_test, args, n_samples=shapley_samples, seed=args.seed)
    t4 = time.time()
    out['influence'] = influence_scores(
        net_template, w_global, local_sds, dataset_test, args,
        max_batches=int(os.environ.get('IF_MAX_BATCHES', '0')) or None)
    t5 = time.time()
    out['time_sec'] = {
        'cosine': t1 - t0,
        'CKA': t2 - t1,
        'loo': t3 - t2,
        'shapley': t4 - t3,
        'influence': t5 - t4,
        'total': t5 - t0,
    }
    if malicious_mask is not None:
        mask = np.asarray(malicious_mask, dtype=bool)
        out['auroc'] = {}
        for name in ('cosine', 'CKA', 'loo', 'shapley', 'influence'):
            out['auroc'][name] = detection_auroc(out[name], mask)
    logging.info('contribution scores done in %.2fs (n=%d)', t5 - t0, len(local_sds))
    return out
