#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Keep the K-means cluster with the highest mean similarity (honest ≈ global)."""
import json
import os
import numpy as np
from sklearn.cluster import KMeans
import torch


def add_noise_to_state_dict(state_dict, noise_level, generator):
    noisy = {}
    for key, value in state_dict.items():
        tensor = value.detach().cpu().float().clone()
        noisy[key] = tensor + torch.randn(tensor.shape, generator=generator) * float(noise_level)
    return noisy


def keep_highest_mean_cluster(scores, n_clusters=3):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    n = int(scores.size)
    if n == 0:
        return np.array([], dtype=bool), np.array([], dtype=int)
    if n <= 2:
        return np.ones(n, dtype=bool), np.zeros(n, dtype=int)
    k = min(int(n_clusters), n)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(scores.reshape(-1, 1))
    means = []
    for c in range(k):
        sel = scores[labels == c]
        means.append(float(sel.mean()) if sel.size else -np.inf)
    keep_c = int(np.argmax(means))
    mask = labels == keep_c
    if int(mask.sum()) == 0:
        mask = np.ones(n, dtype=bool)
    return mask, labels


def inject_free_riders(w_locals, global_sd, frac, noise_level, rng, generator):
    n = len(w_locals)
    n_fr = max(1, int(round(float(frac) * n)))
    n_fr = min(n_fr, n - 1) if n > 1 else n
    idx = np.sort(rng.choice(n, n_fr, replace=False))
    mixed = list(w_locals)
    for j in idx:
        mixed[j] = add_noise_to_state_dict(global_sd, noise_level, generator)
    return mixed, idx.tolist()


def save_filter_hist(args, run_i, rows):
    os.makedirs('./save/FL/online_filter', exist_ok=True)
    path = './save/FL/online_filter/{}_{}.json'.format(args.task_id, run_i)
    payload = {
        'task_id': args.task_id,
        'run': int(run_i),
        'online_filter': getattr(args, 'online_filter', ''),
        'filter_warmup': int(getattr(args, 'filter_warmup', 0)),
        'n_clusters': int(getattr(args, 'n_clusters', 3)),
        'poison_fraction': float(args.poison_fraction),
        'train_free_rider': float(getattr(args, 'train_free_rider', 0) or 0),
        'noise_level': float(args.noise_level),
        'rounds': rows,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f)
    return path
