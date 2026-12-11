#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-round cosine / CKA during FL. Does not keep extra epoch checkpoints."""
import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader


def parse_sim_kinds(raw):
    return [x.strip() for x in (raw or '').split(',') if x.strip()]


def make_probe(args, dataset_test):
    """Fixed mixed test batch (dedicated RNG so FL training seed is unchanged)."""
    g = torch.Generator()
    g.manual_seed(1234 + int(getattr(args, 'seed', 1)))
    loader = DataLoader(dataset_test, batch_size=args.bs, shuffle=True, num_workers=0, generator=g)
    for batch in loader:
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            ids, mask, _ = batch
            return (ids.to(args.device), mask.to(args.device))
        images, _ = batch
        return images.to(args.device)
    raise RuntimeError('Failed to sample probe data for CKA')


def cosine_state_dicts(local_sds, global_sd):
    aggregator_flat = _flatten_sd
    g = np.asarray(aggregator_flat(global_sd), dtype=np.float32)
    g_norm = float(np.linalg.norm(g)) + 1e-12
    sims = []
    for sd in local_sds:
        loc = np.asarray(aggregator_flat(sd), dtype=np.float32)
        sims.append(float(np.dot(loc, g) / ((float(np.linalg.norm(loc)) + 1e-12) * g_norm)))
        del loc
    return np.asarray(sims, dtype=np.float64)


def _flatten_sd(model):
    state_dict = model.state_dict() if isinstance(model, torch.nn.Module) else model
    return np.concatenate([param.flatten().cpu().numpy() for param in state_dict.values()])


def round_sim_stats(scores, elapsed, round_idx, user_ids):
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    return {
        'round': int(round_idx),
        'n': int(scores.size),
        'mean': float(scores.mean()) if scores.size else None,
        'min': float(scores.min()) if scores.size else None,
        'max': float(scores.max()) if scores.size else None,
        'std': float(scores.std()) if scores.size else None,
        'time': float(elapsed),
        'users': [int(u) for u in user_ids],
        'scores': [float(x) for x in scores],
    }


def save_sim_hist(args, run_i, kind, best_round, rows):
    os.makedirs('./save/FL/sim_every_round', exist_ok=True)
    path = './save/FL/sim_every_round/{}_{}_{}.json'.format(args.task_id, run_i, kind)
    payload = {
        'task_id': args.task_id,
        'run': int(run_i),
        'similarity': kind,
        'best_round': int(best_round),
        'n_rounds': len(rows),
        'dataset': args.dataset,
        'model': args.model,
        'iid': bool(args.iid),
        'num_users': int(args.num_users),
        'frac': float(args.frac),
        'poison_fraction': float(args.poison_fraction),
        'rounds': rows,
    }
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f)
    return path
