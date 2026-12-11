#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.9

"""
使用前提：
    1. 保存本地模型；
    2. 保存全局模型；
功能：
    1. 基于余弦相似度，计算每个客户端对全局模型的贡献度；
    2. 根据相似性结果，用K-Means算法聚类得分相近的本地模型
"""
import gc
import logging
import os
import matplotlib
matplotlib.use('Agg')
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from utils.options import args_parser
from utils.CKA import compute_linear_CKA
from utils.info import load_models, fl_log_path, fl_log_stem, setup_file_logging
from utils.dataset import load_dataset2
from torch.utils.data import DataLoader

import time


class ModelAggregator:
    def __init__(self, n_clusters=2):
        self.n_clusters = n_clusters

    def compute_similarity(self, arg, similarity, local_models, global_model):

        _similarities = None
        # 计算本地模型与全局模型之间的余弦相似度
        if similarity == 'cosine':
            global_params = np.asarray(self._flatten_model_params(global_model), dtype=np.float32)
            g_norm = float(np.linalg.norm(global_params)) + 1e-12
            logging.info('Global params shape: {}'.format(global_params.shape))
            sims = []
            for model in local_models:
                local_params = np.asarray(self._flatten_model_params(model), dtype=np.float32)
                denom = (float(np.linalg.norm(local_params)) + 1e-12) * g_norm
                sims.append(float(np.dot(local_params, global_params) / denom))
                del local_params
            _similarities = np.asarray(sims, dtype=np.float64)

        elif similarity == 'CKA':
            # Probe on a mixed test batch, not a single client. Under non-IID,
            # client 0 only has ~2 classes, which would bias CKA vs cosine.
            packed = load_dataset2(arg)
            dataset_test = packed[1]
            probe_loader = DataLoader(dataset_test, batch_size=arg.bs, shuffle=True, num_workers=0)
            sample_probe = None
            for batch in probe_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 3:
                    ids, mask, _ = batch
                    sample_probe = (ids.to(arg.device), mask.to(arg.device))
                else:
                    images, _ = batch
                    sample_probe = images.to(arg.device)
                break
            if sample_probe is None:
                raise RuntimeError('Failed to sample probe data for CKA')

            _similarities = compute_linear_CKA(arg, local_models, global_model, sample_probe)
            logging.info('_similarities: {}'.format(_similarities))
        else:
            raise ValueError('Unknown similarity type: {}'.format(similarity))
        return _similarities.flatten()



    @staticmethod
    def _flatten_model_params(model):
        try:
            # 展平模型参数
            state_dict = model.state_dict() if isinstance(model, torch.nn.Module) else model
            # params = np.concatenate([param.flatten().numpy() for param in state_dict.values()])
            params = np.concatenate([param.flatten().cpu().numpy() for param in state_dict.values()])
            return params
        except Exception as e:
            print(f"Error in flattening model params: {e}")
            return None

    def get_flattened_model_params(self, models, max_dim=4096):
        flats = []
        idx = None
        rng = np.random.default_rng(42)
        for model in models:
            p = self._flatten_model_params(model)
            if p is None:
                continue
            p = np.asarray(p, dtype=np.float32)
            if p.size > max_dim:
                if idx is None:
                    idx = rng.choice(p.size, size=max_dim, replace=False)
                p = p[idx]
            flats.append(p)
        return flats


def plot_clusters(args, data, labels, title='Cluster Plot'):
    """
    使用t-SNE对数据降维并绘制聚类结果。

    :param data: 原始高维数据。
    :param labels: 聚类标签。
    :param title: 图的标题。
    """
    num_samples = len(data)
    if num_samples < 2:
        logging.warning('skip t-SNE cluster plot: n_samples=%d', num_samples)
        return
    perplexity_value = min(30, num_samples - 1)

    # 使用 t-SNE 进行降维（sklearn>=1.5 用 max_iter，旧版用 n_iter）
    tsne_kwargs = dict(n_components=2, perplexity=perplexity_value, random_state=42,
                       early_exaggeration=24.0, init='pca')
    try:
        tsne = TSNE(max_iter=1000, **tsne_kwargs)
    except TypeError:
        tsne = TSNE(n_iter=1000, **tsne_kwargs)
    reduced_data = tsne.fit_transform(data)

    # 绘制集群
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(reduced_data[:, 0], reduced_data[:, 1], c=labels, cmap='viridis')
    plt.title(title)
    plt.colorbar(scatter)
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    os.makedirs('./save/kmeans_clustering/png', exist_ok=True)
    png_name = '{}_{}.png'.format(fl_log_stem(args, getattr(args, 'load_task_id', None) or args.task_id), args.similarity)
    png_path = os.path.join('./save/kmeans_clustering/png', png_name)
    plt.savefig(png_path)
    plt.close()
    logging.info('Cluster plot saved: {}'.format(png_path))

if __name__ == '__main__':
    gc.collect()
    torch.cuda.empty_cache()

    # parse args
    args = args_parser()
    os.makedirs('./save/kmeans_clustering', exist_ok=True)
    load_task_id = args.load_task_id if args.load_task_id else args.task_id
    args.load_task_id = load_task_id
    setup_file_logging(
        fl_log_path(args, task_id=load_task_id),
        fl_log_path(args, task_id=load_task_id, suffix=args.similarity),
    )
    if torch.cuda.is_available() and args.gpu != -1:
        args.device = torch.device('cuda:{}'.format(args.gpu))
    elif args.gpu != -1 and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        args.device = torch.device('mps')
    else:
        args.device = torch.device('cpu')
    logging.info('device={}'.format(args.device))
    model_name = '{}_{}_{}_{}_{}_{}_{}.pkl'.format(
        args.dataset, args.model, args.epochs, args.num_users, args.frac, load_task_id, args.load_run)
    logging.info('-------------------- {} similarity --------------------'.format(args.similarity))
    logging.info('iid={}, similarity={}, load_task_id={}, load_run={}, n_clusters={}'.format(
        args.iid, args.similarity, load_task_id, args.load_run, args.n_clusters))
    logging.info('FL models: ./save/FL/{{global,local}}_models/{}'.format(model_name))

    global_models = load_models('./save/FL/global_models/', args, args.load_run, load_task_id)
    local_models = load_models('./save/FL/local_models/', args, args.load_run, load_task_id)
    if global_models is None or local_models is None:
        raise FileNotFoundError(
            'Saved FL models not found. Check --load_task_id / --num_users / --frac / --epochs. '
            'Expected: ./save/FL/{{global,local}}_models/{}_{}_{}_{}_{}_{}_{}.pkl'.format(
                args.dataset, args.model, args.epochs, args.num_users, args.frac, load_task_id, args.load_run))
    global_model_train = global_models[-1]
    local_models_train = local_models[-1]

    aggregator = ModelAggregator(n_clusters=args.n_clusters)
    start = time.time()
    similarities = aggregator.compute_similarity(args, args.similarity, local_models_train, global_model_train)
    end = time.time()

    logging.info(f'The time cost of {args.similarity} similarity computation is: {(end - start):6.6f}')
    logging.info(f'{args.similarity} similarity: \n {similarities}')

    logging.info('similarities.shape: {}'.format(similarities.shape))
    sim_x = similarities.reshape(-1, 1)
    n_samples = sim_x.shape[0]
    n_clusters = min(int(args.n_clusters), n_samples)
    if n_samples < 2 or n_clusters < 2:
        labels = np.zeros(n_samples, dtype=int)
        logging.warning(
            'skip KMeans: n_samples=%d requested_clusters=%d (frac=%.3f, num_users=%s)',
            n_samples, args.n_clusters, args.frac, args.num_users)
    else:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(sim_x)
    logging.info(f"Cluster labels: {labels}")
    logging.info(f"Cluster sizes: {dict(zip(*np.unique(labels, return_counts=True)))}")

    # 将所有模型参数展平并组合成一个数据矩阵
    local_param = aggregator.get_flattened_model_params(local_models_train)

    # 绘制聚类结果
    data = np.array(local_param)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    plot_clusters(args, data, labels, title='Model Clustering Result')
    logging.info('-------------------- {} similarity done --------------------'.format(args.similarity))