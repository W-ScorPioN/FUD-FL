#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6


import numpy as np
import torch
from torch.utils.data import Subset, TensorDataset
from torchvision import datasets, transforms


def _to_numpy_labels(labels):
    if torch.is_tensor(labels):
        return labels.detach().cpu().numpy()
    if hasattr(labels, 'numpy'):
        return labels.numpy()
    return np.array(labels)


def get_dataset_labels(dataset):
    """Extract label array from common torchvision / custom dataset types."""
    if isinstance(dataset, Subset):
        return get_dataset_labels(dataset.dataset)[np.array(dataset.indices)]

    if hasattr(dataset, 'targets'):
        return _to_numpy_labels(dataset.targets)
    if hasattr(dataset, 'train_labels'):
        return _to_numpy_labels(dataset.train_labels)
    if isinstance(dataset, TensorDataset) and len(dataset.tensors) >= 2:
        return _to_numpy_labels(dataset.tensors[1])
    if hasattr(dataset, 'y'):
        return _to_numpy_labels(dataset.y)
    if hasattr(dataset, 'labels'):
        return _to_numpy_labels(dataset.labels)

    return np.array([int(dataset[i][1]) for i in range(len(dataset))])


def shard_noniid(dataset, num_users, shards_per_user=2):
    """
    Pathological non-IID: sort by label, split into shards, give each client
    `shards_per_user` shards (FedAvg-style, typically 2 classes per client).
    Shard count scales with num_users so 500-client experiments work.
    """
    labels = get_dataset_labels(dataset).reshape(-1)
    n_data = len(labels)
    num_shards = num_users * shards_per_user
    num_imgs = n_data // num_shards
    if num_imgs < 1:
        raise ValueError(
            'Not enough samples for non-IID shards: '
            'n_data={}, num_users={}, shards_per_user={}'.format(
                n_data, num_users, shards_per_user))

    idxs = np.arange(n_data)
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :num_shards * num_imgs]

    idx_shard = list(range(num_shards))
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    for i in range(num_users):
        rand_set = set(np.random.choice(idx_shard, shards_per_user, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)
        for rand in rand_set:
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)
    return dict_users


def mnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def mnist_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    return shard_noniid(dataset, num_users)


def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def cifar_noniid(dataset, num_users):
    return shard_noniid(dataset, num_users)


def dirichlet_noniid(dataset, num_users, alpha=0.5, min_size=10, seed=1):
    """Label-skew Non-IID: each class is split across clients with Dirichlet(alpha).

    alpha → 0 is more heterogeneous; alpha → ∞ approaches IID. CIFAR-10 ResNet-18
    cannot learn under 2-shard (each client has 2 classes only); Dirichlet is the
    standard Non-IID protocol for this backbone.
    """
    labels = get_dataset_labels(dataset).reshape(-1)
    n_classes = int(labels.max()) + 1
    idx_c = [np.where(labels == c)[0] for c in range(n_classes)]
    alpha = float(alpha)
    if alpha <= 0:
        raise ValueError('dirichlet alpha must be > 0, got {}'.format(alpha))

    last = None
    for attempt in range(200):
        rng = np.random.default_rng(int(seed) + attempt)
        dict_users = {i: [] for i in range(num_users)}
        for c in range(n_classes):
            idx = idx_c[c].copy()
            rng.shuffle(idx)
            props = rng.dirichlet([alpha] * num_users)
            counts = np.floor(props * len(idx)).astype(int)
            remainder = int(len(idx) - counts.sum())
            if remainder > 0:
                counts[np.argsort(-props)[:remainder]] += 1
            start = 0
            for i in range(num_users):
                take = int(counts[i])
                if take:
                    dict_users[i].extend(idx[start:start + take].tolist())
                start += take
        sizes = [len(v) for v in dict_users.values()]
        last = dict_users
        if min(sizes) >= int(min_size):
            return {i: np.asarray(v, dtype=np.int64) for i, v in dict_users.items()}
    return {i: np.asarray(v, dtype=np.int64) for i, v in last.items()}


def split_noniid(dataset, num_users, alpha=0.0, seed=1):
    """alpha>0 → Dirichlet; otherwise 2-shard."""
    if alpha and float(alpha) > 0:
        return dirichlet_noniid(dataset, num_users, alpha=float(alpha), seed=seed)
    return shard_noniid(dataset, num_users)


def partition_stats(dataset, dict_users, n_preview=3):
    labels = get_dataset_labels(dataset).reshape(-1)
    n_classes = int(labels.max()) + 1
    sizes = [len(idxs) for idxs in dict_users.values()]
    n_cls = []
    preview = []
    for i, idxs in dict_users.items():
        lab = labels[np.asarray(list(idxs), dtype=np.int64)]
        counts = np.bincount(lab, minlength=n_classes)
        n_present = int((counts > 0).sum())
        n_cls.append(n_present)
        if len(preview) < n_preview:
            preview.append('client{} n={} classes={} hist={}'.format(
                i, int(counts.sum()), n_present, counts.tolist()))
    return {
        'n_clients': len(dict_users),
        'size_min': int(min(sizes) if sizes else 0),
        'size_mean': float(np.mean(sizes) if sizes else 0),
        'size_max': int(max(sizes) if sizes else 0),
        'classes_per_client_mean': float(np.mean(n_cls) if n_cls else 0),
        'preview': preview,
    }
    

def miniImagenet_iid(dataset, num_users):
    """
    Sample I.I.D. client data from Mini-Imagenet dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def fashionMnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from Fashion-MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def fashionMnist_noniid(dataset, num_users):
    """
    Sample non-I.I.D client data from Fashion-MNIST dataset
    :param dataset:
    :param num_users:
    :return:
    """
    return shard_noniid(dataset, num_users)



if __name__ == '__main__':
    dataset_train = datasets.MNIST('../data/mnist/', train=True, download=True,
                                   transform=transforms.Compose([
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,), (0.3081,))
                                   ]))
    num = 100
    d = mnist_noniid(dataset_train, num)
