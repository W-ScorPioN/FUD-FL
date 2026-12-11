#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.9

"""
按客户端做标签翻转：只污染指定恶意客户端的本地样本，不改全局数据集。
poison_fraction 表示恶意客户端占比 ξ，而不是全数据集样本占比。
"""

import numpy as np
import torch


def select_malicious_users(num_users, poison_fraction, seed):
    n_malicious = int(poison_fraction * num_users)
    if n_malicious <= 0:
        return np.array([], dtype=np.int64)
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(num_users, n_malicious, replace=False))


def _to_int_label(label):
    if torch.is_tensor(label):
        return int(label.item())
    return int(label)


def build_label_flip_map(dataset, idxs, num_classes, seed):
    """Map original sample index -> flipped label. Does not mutate dataset."""
    rng = np.random.RandomState(seed)
    mapping = {}
    n_cls = 2 if num_classes <= 2 else num_classes
    for idx in idxs:
        idx = int(idx)
        sample = dataset[idx]
        label = sample[-1]
        orig = _to_int_label(label)
        if n_cls <= 2:
            mapping[idx] = 1 - orig
        else:
            choices = [c for c in range(n_cls) if c != orig]
            mapping[idx] = int(rng.choice(choices))
    return mapping


def poison_labels(dataset, poison_fraction, num_classes):
    """Deprecated global-sample poison. Kept only for compatibility; do not use in FL."""
    num_poison = int(len(dataset) * poison_fraction)
    if num_poison <= 0:
        return np.array([], dtype=np.int64)
    poison_indices = np.random.choice(len(dataset), num_poison, replace=False)
    return poison_indices
