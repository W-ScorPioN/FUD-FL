#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Byzantine-robust aggregators: Multi-Krum, trimmed mean, FLTrust."""

import copy
import logging

import numpy as np
import torch

from models.Fed import FedAvg


def _sorted_keys(state_dict):
    return sorted(state_dict.keys())


def flatten_delta(w_new, w_ref):
    parts = []
    for k in _sorted_keys(w_ref):
        parts.append((w_new[k].detach().float() - w_ref[k].detach().float()).reshape(-1))
    return torch.cat(parts)


def _pairwise_sq_dists(vectors):
    n = vectors.shape[0]
    if n <= 1:
        return np.zeros((n, n), dtype=np.float64)
    diff = vectors[:, None, :] - vectors[None, :, :]
    d2 = (diff * diff).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    return d2


def _krum_scores(vectors, f):
    n = int(vectors.shape[0])
    k = max(1, n - f - 2)
    k = min(k, max(1, n - 1))
    d2 = _pairwise_sq_dists(vectors)
    scores = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nearest = np.partition(d2[i], k - 1)[:k]
        scores[i] = float(np.sum(nearest))
    return scores


def multi_krum(w_locals, f=0, m=None):
    n = len(w_locals)
    if n <= 1:
        return FedAvg(w_locals)
    f = max(0, min(int(f), max(0, n // 2 - 1)))
    if m is None:
        m = max(1, min(n - f - 2, n))
    else:
        m = max(1, min(int(m), n))
    vecs = []
    for w in w_locals:
        vecs.append(torch.cat([w[k].detach().float().reshape(-1) for k in _sorted_keys(w)]).cpu().numpy())
    mat = np.stack(vecs, axis=0)
    scores = _krum_scores(mat, f)
    chosen = np.argsort(scores)[:m]
    picked = [w_locals[int(i)] for i in chosen]
    logging.debug('multi_krum: n=%d f=%d m=%d chosen=%s', n, f, m, chosen.tolist())
    return FedAvg(picked)


def trimmed_mean(w_locals, trim_ratio=0.1):
    n = len(w_locals)
    if n <= 1:
        return FedAvg(w_locals)
    keys = _sorted_keys(w_locals[0])
    trim = int(np.floor(float(trim_ratio) * n))
    trim = max(0, min(trim, (n - 1) // 2))
    w_avg = copy.deepcopy(w_locals[0])
    for k in keys:
        stack = torch.stack([w[k].detach().float() for w in w_locals], dim=0)
        if trim > 0 and n > 2 * trim:
            vals, _ = torch.sort(stack, dim=0)
            trimmed = vals[trim:n - trim]
            w_avg[k] = trimmed.mean(dim=0).to(dtype=w_locals[0][k].dtype)
        else:
            w_avg[k] = stack.mean(dim=0).to(dtype=w_locals[0][k].dtype)
    return w_avg


def fltrust(w_global, w_locals, root_direction, min_cos=0.0):
    """Weighted FedAvg; trust = max(min_cos, cos(client_delta, root_delta))."""
    root = root_direction.detach().float().reshape(-1)
    r_norm = float(torch.linalg.norm(root)) + 1e-12
    weights = []
    for wl in w_locals:
        delta = flatten_delta(wl, w_global)
        c = float(torch.dot(delta.reshape(-1), root) / ((float(torch.linalg.norm(delta)) + 1e-12) * r_norm))
        weights.append(max(float(min_cos), c))
    s = sum(weights)
    if s <= 1e-12:
        logging.warning('FLTrust: all trust scores ~0; fallback to FedAvg')
        return FedAvg(w_locals)
    w_avg = copy.deepcopy(w_global)
    for k in _sorted_keys(w_global):
        acc = torch.zeros_like(w_global[k], dtype=torch.float32)
        for wl, wt in zip(w_locals, weights):
            acc = acc + float(wt) * wl[k].detach().float()
        w_avg[k] = (acc / s).to(dtype=w_global[k].dtype)
    return w_avg


def aggregate(method, w_global, w_locals, args, root_direction=None):
    method = (method or 'fedavg').strip().lower()
    if method in ('fedavg', 'avg'):
        return FedAvg(w_locals)
    if method == 'krum':
        f = int(getattr(args, 'byz_tolerance', 0) or 0)
        if f <= 0 and getattr(args, 'poison_fraction', 0) > 0:
            f = max(1, int(round(args.poison_fraction * len(w_locals))))
        return multi_krum(w_locals, f=f)
    if method in ('trimmed_mean', 'trimmean', 'trim'):
        beta = float(getattr(args, 'trim_ratio', 0.1))
        return trimmed_mean(w_locals, trim_ratio=beta)
    if method == 'fltrust':
        if root_direction is None:
            raise ValueError('FLTrust requires root_direction')
        return fltrust(w_global, w_locals, root_direction)
    raise ValueError('Unknown aggregation: {}'.format(method))
