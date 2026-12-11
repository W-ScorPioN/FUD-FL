#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare last/best-round cosine/CKA vs every-round trajectories."""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = './save/FL/sim_every_round'
OUT_PLOTS = os.path.join(ROOT, 'plots')
OUT_MD = os.path.join(ROOT, '每轮vs最后一轮对照.md')


def load_all():
    by_key = defaultdict(dict)
    if not os.path.isdir(ROOT):
        return by_key
    for fn in os.listdir(ROOT):
        if not fn.endswith('.json'):
            continue
        path = os.path.join(ROOT, fn)
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        key = (data['task_id'], data['run'])
        by_key[key][data['similarity']] = data
    return by_key


def series(data, field):
    rounds = [r['round'] for r in data['rounds']]
    vals = [r[field] for r in data['rounds']]
    return rounds, vals


def summarize_one(cos, cka):
    rows = {}
    for name, data in (('cosine', cos), ('CKA', cka)):
        if data is None or not data.get('rounds'):
            continue
        rr = data['rounds']
        means = np.array([x['mean'] for x in rr], dtype=float)
        mins = np.array([x['min'] for x in rr], dtype=float)
        last = rr[-1]
        best_i = int(data.get('best_round', last['round']))
        at_best = next((x for x in rr if x['round'] == best_i), last)
        first_low = next((x['round'] for x in rr if x['min'] is not None and x['min'] < 0.5), None)
        rows[name] = {
            'n_rounds': len(rr),
            'best_round': best_i,
            'last_mean': last['mean'],
            'last_min': last['min'],
            'best_mean': at_best['mean'],
            'best_min': at_best['min'],
            'traj_mean': float(means.mean()),
            'traj_min_mean': float(mins.mean()),
            'traj_range': float(means.max() - means.min()) if means.size else 0.0,
            'first_min_lt_0.5': first_low,
            'last_time': last['time'],
            'sum_time': float(sum(x['time'] for x in rr)),
        }
    return rows


def plot_pair(task_id, run, cos, cka, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    best = None
    for ax, field, title in (
        (axes[0], 'mean', 'mean similarity'),
        (axes[1], 'min', 'min similarity (outliers)'),
    ):
        for data, color, label in ((cos, '#3B6D9A', 'cosine'), (cka, '#C45C26', 'CKA')):
            if data is None or not data.get('rounds'):
                continue
            xs, ys = series(data, field)
            ax.plot(xs, ys, 'o-', color=color, markersize=3, linewidth=1.2, label=label)
            best = int(data.get('best_round', xs[-1] if xs else 0))
        if best is not None:
            ax.axvline(best, color='#555', linestyle='--', linewidth=0.9, label='best round')
        ax.set_title(title)
        ax.set_xlabel('round')
        ax.set_ylabel('similarity')
        ax.grid(True, alpha=0.25, linewidth=0.6)
        ax.legend(frameon=False)
    fig.suptitle('{} run {}'.format(task_id, run), y=1.03, fontsize=11)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, '{}_{}.png'.format(task_id, run))
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    return path


def main():
    grouped = load_all()
    if not grouped:
        print('no trajectories in', ROOT)
        return
    os.makedirs(OUT_PLOTS, exist_ok=True)
    lines = [
        '# 每一轮 cosine/CKA vs 最后一轮（最佳轮快照）',
        '',
        '「最后一轮」在 `save_last_only` 下实际是 **best_round 的本地模型 vs 当时全局模型**。',
        '每一轮轨迹含 early-stop 之前的全部 round；表里同时给出轨迹最后一格、best_round 那一格、以及全轨迹均值。',
        '',
        '| task | run | 度量 | 轨迹轮数 | best_round | 轨迹最后 mean | best-round mean | 全轨迹 mean | 轨迹最后 min | best-round min | 首次 min<0.5 | 每轮合计耗时(s) |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for (task_id, run) in sorted(grouped):
        bundle = grouped[(task_id, run)]
        cos = bundle.get('cosine')
        cka = bundle.get('CKA')
        plot_pair(task_id, run, cos, cka, OUT_PLOTS)
        stats = summarize_one(cos, cka)
        for kind in ('cosine', 'CKA'):
            s = stats.get(kind)
            if not s:
                continue
            lines.append(
                '| {} | {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {:.2f} |'.format(
                    task_id, run, kind, s['n_rounds'], s['best_round'],
                    s['last_mean'], s['best_mean'], s['traj_mean'],
                    s['last_min'], s['best_min'],
                    s['first_min_lt_0.5'] if s['first_min_lt_0.5'] is not None else '—',
                    s['sum_time'],
                )
            )
    lines.extend([
        '',
        '## 怎么读',
        '',
        '- **cosine 轨迹几乎水平、贴近 1**：最后一轮和全轨迹均值差不多，多轮计算没有新信息。',
        '- **CKA 的 min 若在中途掉下去**：投毒/离群在 best_round 之前就已经可见；只看最后一轮会晚一拍，但方向通常一致。',
        '- **best-round mean vs 轨迹最后 mean**：early-stop 之后几轮若还在跑，最后一格不等于论文里 aggregator 用的那一格。对比请看 **best-round** 列。',
        '- 图在 `plots/`：每个 task×run 一张，左 mean、右 min，虚线是 best_round。',
        '',
    ])
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', OUT_MD, 'n=', len(grouped))


if __name__ == '__main__':
    main()
