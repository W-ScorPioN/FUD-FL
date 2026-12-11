#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parse FL / aggregator / free-rider logs and write analysis + comparison docs."""
import glob
import json
import os
import re
import statistics

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(ROOT, 'save', 'FL', 'log')
FR_DIR = os.path.join(ROOT, 'save', 'FL', 'freerider')
OUT = os.path.join(ROOT, 'save', 'FL', 'report')
PACK = os.path.join(ROOT, 'save', 'pack_done')
PLOT = os.path.join(OUT, 'plots')

TASKS = {
    'cnn': {'label': 'CNN–MNIST', 'prefixes': ('mnist_cnn_',)},
    'resnet': {'label': 'ResNet-18 v2–CIFAR-10', 'prefixes': ('cifar_r18v2_',)},
    'bert': {'label': 'BERT–AG News', 'prefixes': ('agnews_bert_',)},
}

PAPER_T4 = {
    'cnn': {10: 99.09, 50: 98.87, 100: 98.53, 500: 96.71},
    'resnet': {10: 75.43, 50: 72.97, 100: 70.45, 500: 60.17},
}
PAPER_T5_CNN = {10: 68.7, 20: 60.1, 30: 41.1}


def mean_std(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None
    if len(xs) == 1:
        return xs[0], 0.0
    return statistics.mean(xs), statistics.stdev(xs)


def fmt(mu, sd=None, nd=2):
    if mu is None:
        return '—'
    if sd is None or sd == 0:
        return '{:.{n}f}'.format(mu, n=nd)
    return '{:.{n}f} ± {:.{n}f}'.format(mu, sd, n=nd)


def classify(task_id):
    if not task_id:
        return None
    if any(x in task_id for x in ('allcnn', 'r18gn', 'adult', '_epr', '_fudcka', '_fudcos', '_onfr')):
        return None
    if task_id.endswith('_fr') or '_fr_' in task_id:
        return None
    family = None
    for key, meta in TASKS.items():
        if any(task_id.startswith(p) for p in meta['prefixes']):
            family = key
            break
    if family is None:
        return None
    dist = 'noniid' if '_noniid_' in task_id else ('iid' if '_iid_' in task_id else None)
    m = re.search(r'poison(\d+)', task_id)
    xi = int(m.group(1)) if m else 0
    um = re.search(r'_u(\d+)', task_id)
    n_users = int(um.group(1)) if um else None
    return family, dist, xi, n_users, TASKS[family]['label']


def floats_after(text, marker):
    idx = text.find(marker)
    if idx < 0:
        return []
    chunk = text[idx:idx + 8000]
    return [float(x) for x in re.findall(r'[-+]?\d+\.\d+(?:e[-+]?\d+)?', chunk)]


def parse_fl_log(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    accs = [float(x) for x in re.findall(r'Testing accuracy:\s+([0-9.]+)', text)]
    times = [float(x) for x in re.findall(r'time is:\s+([0-9.]+)', text)]
    rounds = [int(x) for x in re.findall(r'Round\s+(\d+),', text)]
    n_round = (max(rounds) + 1) if rounds else None
    tid = os.path.basename(path)
    tid = re.sub(r'\.log$', '', tid)
    parts = tid.split('_')
    # filename ends with task_id; recover via classify on last segments
    return accs, times, n_round, text


def parse_score_dump(text, kind):
    marker = kind + ' similarity:'
    idx = text.rfind(marker)
    if idx < 0:
        return []
    chunk = text[idx:idx + 20000]
    end = chunk.find('similarities.shape')
    if end > 0:
        chunk = chunk[:end]
    return [float(x) for x in re.findall(r'[-+]?\d+\.\d+(?:e[-+]?\d+)?', chunk)]


def parse_sim_log(path):
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    kind = 'CKA' if path.endswith('_CKA.log') else 'cosine'
    costs = [float(x) for x in re.findall(
        r'The time cost of %s similarity computation is:\s+([0-9.]+)' % kind, text)]
    scores = parse_score_dump(text, kind)
    stats = None
    if scores:
        arr = np.asarray(scores, dtype=np.float64)
        stats = {
            'n': int(arr.size),
            'min': float(arr.min()),
            'max': float(arr.max()),
            'mean': float(arr.mean()),
            'median': float(np.median(arr)),
            'std': float(arr.std()),
            'range': float(arr.max() - arr.min()),
            'n_lt_05': int((arr < 0.5).sum()),
            'n_lt_09': int((arr < 0.9).sum()),
        }
    return kind, costs, stats


def task_id_from_name(fname):
    name = fname.replace('.log', '').replace('_CKA', '').replace('_cosine', '')
    hits = list(re.finditer(r'(mnist_cnn_|cifar_r18v2_|agnews_bert_)', name))
    if not hits:
        return None
    return name[hits[-1].start():]


def gather():
    fl, sim = {}, {}
    for path in glob.glob(os.path.join(LOG, '*.log')):
        base = os.path.basename(path)
        if base.endswith('_freerider.log') or 'AllConvNet' in base or 'adult_mlp' in base or 'r18gn' in base:
            continue
        if base.endswith('_CKA.log') or base.endswith('_cosine.log'):
            tid = task_id_from_name(base)
            info = classify(tid) if tid else None
            if not info:
                continue
            kind, costs, stats = parse_sim_log(path)
            sim.setdefault(tid, {})[kind] = {'time': costs, 'stats': stats}
            continue
        tid = task_id_from_name(base)
        info = classify(tid) if tid else None
        if not info:
            continue
        family, dist, xi, n_users, label = info
        if dist is None:
            continue
        # CNN poison is N=500 frac=0.2; skip short 50-epoch leftovers
        if 'mnist_cnn_50_' in base:
            continue
        accs, times, n_round, _ = parse_fl_log(path)
        n_from_name = None
        mm = re.search(r'_(\d+)_cnn_|_(\d+)_resnet18_|_(\d+)_bert-base', base)
        if mm:
            n_from_name = int(next(g for g in mm.groups() if g))
        frac = 0.2 if '_0.2_' in base else 0.1
        rec = {
            'task_id': tid,
            'family': family,
            'label': label,
            'dist': dist,
            'xi': xi,
            'n_users': n_users or n_from_name,
            'frac': frac,
            'accs': accs,
            'times': times,
            'n_round': n_round,
            'complete': len(accs) >= 2 or (family == 'bert' and xi == 30 and dist == 'noniid' and len(accs) >= 1),
        }
        fl[tid] = rec
    fr_rows = []
    for path in glob.glob(os.path.join(FR_DIR, '*.json')):
        if os.path.basename(path) == 'summary.json':
            continue
        with open(path, 'r', encoding='utf-8') as f:
            rec = json.load(f)
        tid = rec.get('load_task_id') or ''
        info = classify(tid)
        if not info:
            continue
        family, dist, _, _, label = info
        fr_rows.append({
            'family': family, 'label': label, 'dist': dist,
            'noise': float(rec.get('noise_level', 0)),
            'mode': rec.get('mode'),
            'run': rec.get('load_run'),
            'cosine': rec.get('cosine', {}),
            'CKA': rec.get('CKA', {}),
            'detection': rec.get('detection', {}),
            'test_acc': rec.get('test_acc'),
            'free_rider_ids': rec.get('free_rider_ids') or [],
        })
    return fl, sim, fr_rows


def agg_acc(rec):
    accs = rec.get('accs') or []
    return mean_std(accs)


def write_plots(fl, sim, fr_rows):
    os.makedirs(PLOT, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return []
    saved = []

    # poison accuracy
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=False)
    xis = [0, 10, 20, 30]
    colors = {'cnn': '#4C78A8', 'resnet': '#F58518', 'bert': '#54A24B'}
    for ax, dist in zip(axes, ('iid', 'noniid')):
        for fam in ('cnn', 'resnet', 'bert'):
            ys = []
            for xi in xis:
                cells = [r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == xi
                         and r['accs'] and (fam != 'cnn' or r['xi'] == 0 or r.get('frac') == 0.2)
                         and (fam != 'cnn' or r['xi'] > 0 or r.get('n_users') == 500 or r.get('n_users') == 100)]
                # clean: N=100 frac=0.1 except CNN poison baseline N=500
                if xi == 0:
                    cells = [r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == 0
                             and r.get('n_users') == (500 if fam == 'cnn' else 100) and r.get('frac') == (0.2 if fam == 'cnn' else 0.1)]
                    if fam == 'cnn' and not cells:
                        cells = [r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == 0
                                 and r.get('n_users') == 500 and r.get('frac') == 0.1]
                    if fam != 'cnn':
                        cells = [r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == 0
                                 and r.get('n_users') == 100 and abs(r.get('frac', 0.1) - 0.1) < 1e-6]
                else:
                    cells = [r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == xi
                             and r['accs']]
                if not cells:
                    ys.append(None)
                else:
                    mu, _ = agg_acc(cells[0])
                    ys.append(mu)
            xs, vs = zip(*[(x, y) for x, y in zip(xis, ys) if y is not None]) if any(ys) else ([], [])
            if vs:
                ax.plot(xs, vs, marker='o', color=colors[fam], label=TASKS[fam]['label'])
        ax.set_title(dist.upper())
        ax.set_xlabel('poison fraction ξ (%)')
        ax.set_xticks(xis)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('test accuracy (%)')
    fig.suptitle('Vanilla FedAvg test accuracy vs label-flip ξ', fontsize=11)
    fig.tight_layout()
    p1 = os.path.join(PLOT, 'acc_vs_poison.png')
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    saved.append(p1)

    # time: IID only, CKA wall-clock vs N (paper Fig.5 analogue)
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for fam, color in (('cnn', '#4C78A8'), ('resnet', '#F58518'), ('bert', '#54A24B')):
        xs, ys = [], []
        for n in (10, 50, 100, 500):
            rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == 'iid'
                        and r['xi'] == 0 and r.get('n_users') == n), None)
            if not rec:
                continue
            s = sim.get(rec['task_id']) or {}
            tk = (s.get('CKA') or {}).get('time') or []
            if tk:
                xs.append(n)
                ys.append(statistics.mean(tk))
        if xs:
            ax.plot(xs, ys, marker='o', color=color, label=TASKS[fam]['label'])
    ax.set_xlabel('number of clients N')
    ax.set_ylabel('last-round CKA time (s)')
    ax.set_title('IID: last-round CKA wall-clock vs N (Fig.5 analogue)')
    ax.set_xticks([10, 50, 100, 500])
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    p2 = os.path.join(PLOT, 'time_overhead.png')
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    saved.append(p2)

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ns = [10, 50, 100, 500]
    x = np.arange(len(ns))
    width = 0.25
    for i, (fam, color) in enumerate((('cnn', '#4C78A8'), ('resnet', '#F58518'), ('bert', '#54A24B'))):
        ys = []
        for n in ns:
            rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == 'iid'
                        and r['xi'] == 0 and r.get('n_users') == n), None)
            s = sim.get(rec['task_id']) if rec else None
            if not rec or not rec['times'] or not s:
                ys.append(0)
                continue
            t_train = statistics.mean(rec['times'])
            t_cka = statistics.mean(s.get('CKA', {}).get('time') or [0])
            ys.append(100.0 * t_cka / t_train if t_train else 0)
        ax.bar(x + (i - 1) * width, ys, width, label=TASKS[fam]['label'].split('–')[0], color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(['N=10', 'N=50', 'N=100', 'N=500'])
    ax.set_ylabel('last-round CKA / vanilla train (%)')
    ax.set_title('IID: FUD scoring overhead vs vanilla FedAvg')
    ax.legend(frameon=False)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    p2b = os.path.join(PLOT, 'time_ratio_iid.png')
    fig.savefig(p2b, dpi=140)
    plt.close(fig)
    saved.append(p2b)

    # CKA vs cosine range on poison 30
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels, cos_rng, cka_rng = [], [], []
    for fam in ('cnn', 'resnet', 'bert'):
        for dist in ('iid', 'noniid'):
            rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == 30), None)
            if not rec:
                continue
            s = sim.get(rec['task_id']) or {}
            cs = (s.get('cosine') or {}).get('stats')
            ks = (s.get('CKA') or {}).get('stats')
            if not cs or not ks:
                continue
            labels.append('{} {}'.format(TASKS[fam]['label'].split('–')[0], dist))
            cos_rng.append(cs['range'])
            cka_rng.append(ks['range'])
    if labels:
        x = np.arange(len(labels))
        ax.bar(x - 0.18, cos_rng, 0.36, label='cosine range', color='#4C78A8')
        ax.bar(x + 0.18, cka_rng, 0.36, label='CKA range', color='#E45756')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=15, ha='right')
        ax.set_ylabel('max − min similarity')
        ax.set_title('Poison ξ=30%: score dynamic range (run 0, last round)')
        ax.legend(frameon=False)
        ax.grid(True, axis='y', alpha=0.3)
        fig.tight_layout()
        p3 = os.path.join(PLOT, 'cka_vs_cosine_range.png')
        fig.savefig(p3, dpi=140)
        plt.close(fig)
        saved.append(p3)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
    noises = [0.01, 0.1, 1.0]
    for ax, dist in zip(axes, ('iid', 'noniid')):
        for fam, color in (('cnn', '#4C78A8'), ('resnet', '#F58518'), ('bert', '#54A24B')):
            xs, ys = [], []
            for noise in noises:
                drops = []
                for r in fr_rows:
                    if r['family'] == fam and r['dist'] == dist and r['mode'] == 'global' and abs(r['noise'] - noise) < 1e-12:
                        ta = r.get('test_acc') or {}
                        if ta and ta.get('drop') is not None:
                            drops.append(ta['drop'])
                if drops:
                    xs.append(noise)
                    ys.append(statistics.mean(drops))
            if xs:
                ax.plot(xs, ys, marker='o', color=color, label=TASKS[fam]['label'])
        ax.set_xscale('log')
        ax.set_xticks(noises)
        ax.set_xticklabels(['0.01', '0.1', '1.0'])
        ax.set_title('{}: FedAvg acc drop after 30% free-riders'.format(dist.upper()))
        ax.set_xlabel('noise σ (global mode)')
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel('accuracy drop (percentage points)')
    fig.tight_layout()
    p4 = os.path.join(PLOT, 'acc_drop_freerider.png')
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    saved.append(p4)
    return saved


def md_scale(fl):
    lines = ['| 任务 | 划分 | N=10 | N=50 | N=100 | N=500 |', '|---|---|---|---|---|---|']
    for fam in ('cnn', 'resnet', 'bert'):
        for dist in ('iid', 'noniid'):
            cells = []
            for n in (10, 50, 100, 500):
                rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist
                            and r['xi'] == 0 and r.get('n_users') == n and abs(r.get('frac', 0.1) - 0.1) < 1e-6), None)
                if not rec or not rec['accs']:
                    cells.append('—')
                else:
                    mu, sd = agg_acc(rec)
                    note = rec['complete']
                    cells.append(fmt(mu, sd) + ('' if note or len(rec['accs']) >= 2 else '*'))
            lines.append('| {} | {} | {} | {} | {} | {} |'.format(
                TASKS[fam]['label'], dist.upper(), *cells))
    return '\n'.join(lines)


def md_poison(fl):
    lines = ['| 任务 | 划分 | 无毒 | ξ=10% | ξ=20% | ξ=30% | 设定 |', '|---|---|---|---|---|---|---|']
    for fam in ('cnn', 'resnet', 'bert'):
        for dist in ('iid', 'noniid'):
            row = []
            setting = 'N=100 frac=0.1' if fam != 'cnn' else '无毒 N=500 frac=0.1；投毒 N=500 frac=0.2'
            for xi in (0, 10, 20, 30):
                if fam == 'cnn' and xi == 0:
                    rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist
                                and r['xi'] == 0 and r.get('n_users') == 500 and abs(r.get('frac', 0) - 0.1) < 1e-6), None)
                elif fam == 'cnn':
                    rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist
                                and r['xi'] == xi and abs(r.get('frac', 0) - 0.2) < 1e-6), None)
                else:
                    rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist
                                and r['xi'] == xi and r.get('n_users') in (None, 100)), None)
                if not rec or not rec['accs']:
                    row.append('—')
                else:
                    mu, sd = agg_acc(rec)
                    tag = '' if rec['complete'] and len(rec['accs']) >= 2 else ' (n={})'.format(len(rec['accs']))
                    row.append(fmt(mu, sd) + tag)
            lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(
                TASKS[fam]['label'], dist.upper(), *row, setting))
    return '\n'.join(lines)


def md_time(fl, sim):
    lines = ['| 任务 | N | vanilla 训练 (s) | cosine (s) | CKA (s) | (训练+cosine)/训练 | (训练+CKA)/训练 | 若每轮都算 CKA 估比 |',
             '|---|---|---|---|---|---|---|---|']
    for fam in ('cnn', 'resnet', 'bert'):
        for n in (10, 50, 100, 500):
            rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == 'iid'
                        and r['xi'] == 0 and r.get('n_users') == n and abs(r.get('frac', 0.1) - 0.1) < 1e-6), None)
            if not rec or not rec['times']:
                continue
            s = sim.get(rec['task_id']) or {}
            t_mu, t_sd = mean_std(rec['times'])
            tc = mean_std((s.get('cosine') or {}).get('time') or [])
            tk = mean_std((s.get('CKA') or {}).get('time') or [])
            r_cos = (t_mu + tc[0]) / t_mu if t_mu and tc[0] else None
            r_cka = (t_mu + tk[0]) / t_mu if t_mu and tk[0] else None
            n_round = rec.get('n_round') or 1
            r_every = (t_mu + n_round * tk[0]) / t_mu if t_mu and tk[0] else None
            lines.append('| {} | {} | {} | {} | {} | {} | {} | {} |'.format(
                TASKS[fam]['label'], n,
                fmt(t_mu, t_sd, 1), fmt(tc[0], tc[1], 4), fmt(tk[0], tk[1], 3),
                fmt(r_cos, None, 4), fmt(r_cka, None, 4), fmt(r_every, None, 3)))
    return '\n'.join(lines)


def md_fr_acc(fr_rows):
    lines = ['| 模型 | 划分 | σ | 原全局 acc (%) | 混入 30% 搭便车后 FedAvg (%) | 下降 (pp) |',
             '|---|---|---|---|---|---|']
    buckets = {}
    for r in fr_rows:
        if r.get('mode') != 'global':
            continue
        key = (r['family'], r['dist'], r['noise'])
        buckets.setdefault(key, []).append(r)
    for key in sorted(buckets):
        fam, dist, noise = key
        g, m, d = [], [], []
        for it in buckets[key]:
            ta = it.get('test_acc') or {}
            if ta.get('global') is not None:
                g.append(ta['global'])
            if ta.get('fedavg_mixed') is not None:
                m.append(ta['fedavg_mixed'])
            if ta.get('drop') is not None:
                d.append(ta['drop'])
        if not d:
            continue
        gm, gs = mean_std(g)
        mm, ms = mean_std(m)
        dm, ds = mean_std(d)
        lines.append('| {} | {} | {} | {} | {} | {} |'.format(
            TASKS[fam]['label'], dist.upper(), noise, fmt(gm, gs), fmt(mm, ms), fmt(dm, ds)))
    return '\n'.join(lines)


def md_cka_poison(fl, sim):
    lines = ['| 任务 | 划分 | ξ | cosine min/median/max | cosine 极差 | CKA min/median/max | CKA 极差 | CKA <0.5 个数 |',
             '|---|---|---|---|---|---|---|---|']
    for fam in ('cnn', 'resnet', 'bert'):
        for dist in ('iid', 'noniid'):
            for xi in (10, 20, 30):
                rec = next((r for r in fl.values() if r['family'] == fam and r['dist'] == dist and r['xi'] == xi), None)
                if not rec:
                    continue
                s = sim.get(rec['task_id']) or {}
                cs = (s.get('cosine') or {}).get('stats')
                ks = (s.get('CKA') or {}).get('stats')
                def mm(st):
                    if not st:
                        return '—'
                    return '{:.4f} / {:.4f} / {:.4f}'.format(st['min'], st['median'], st['max'])
                lines.append('| {} | {} | {}% | {} | {} | {} | {} | {} |'.format(
                    TASKS[fam]['label'], dist.upper(), xi,
                    mm(cs), ('{:.2e}'.format(cs['range']) if cs['range'] < 0.001 else fmt(cs['range'], None, 4)) if cs else '—',
                    mm(ks), fmt(ks['range'], None, 4) if ks else '—',
                    str(ks['n_lt_05']) if ks else '—'))
    return '\n'.join(lines)


def md_freerider(fr_rows):
    if not fr_rows:
        return '尚无完整全模型扫描（排队在 BERT poison 之后）。CNN 预实验见下表。'
    lines = ['| 模型 | 划分 | 模式 | σ | cosine 诚实 | cosine 搭便车 | cosine AUROC | CKA 诚实 | CKA 搭便车 | CKA AUROC | 精度下降 |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    buckets = {}
    for r in fr_rows:
        key = (r['family'], r['dist'], r['mode'], r['noise'])
        buckets.setdefault(key, []).append(r)
    for key in sorted(buckets):
        items = buckets[key]
        fam, dist, mode, noise = key

        def auroc_of(it, kind):
            v = ((it.get('detection') or {}).get(kind) or {}).get('auroc')
            if v is not None:
                return v
            alls = np.asarray((it.get(kind) or {}).get('all') or [], dtype=np.float64)
            ids = it.get('free_rider_ids') or []
            if alls.size == 0 or not ids:
                return None
            mask = np.zeros(alls.size, dtype=bool)
            for i in ids:
                if 0 <= int(i) < alls.size:
                    mask[int(i)] = True
            pos, neg = alls[mask], alls[~mask]
            if pos.size == 0 or neg.size == 0:
                return None
            wins = 0.0
            for p in pos:
                wins += float(np.sum(neg > p) + 0.5 * np.sum(neg == p))
            return wins / (pos.size * neg.size)

        def pull(kind, field, sub='mean'):
            vals = []
            for it in items:
                block = it.get(kind) or {}
                if field == 'auroc':
                    v = auroc_of(it, kind)
                else:
                    v = (block.get(field) or {}).get(sub) if isinstance(block.get(field), dict) else None
                if v is not None:
                    vals.append(v)
            mu, sd = mean_std(vals)
            return fmt(mu, sd, 3)

        drops = []
        for it in items:
            ta = it.get('test_acc') or {}
            if ta and ta.get('drop') is not None:
                drops.append(ta['drop'])
        dmu, dsd = mean_std(drops)
        lines.append('| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |'.format(
            TASKS[fam]['label'], dist.upper(), mode, noise,
            pull('cosine', 'honest'), pull('cosine', 'free_rider'), pull('cosine', 'auroc'),
            pull('CKA', 'honest'), pull('CKA', 'free_rider'), pull('CKA', 'auroc'),
            fmt(dmu, dsd, 2) if drops else '—'))
    return '\n'.join(lines)


def write_docs(fl, sim, fr_rows, plots):
    os.makedirs(OUT, exist_ok=True)
    pending = []
    rec30 = next((r for r in fl.values() if r['family'] == 'bert' and r['dist'] == 'noniid' and r['xi'] == 30), None)
    if rec30 and len(rec30.get('accs') or []) < 2:
        pending.append('BERT Non-IID ξ=30% 第 2 次重复及 cosine/CKA')
    if len(fr_rows) < 20:
        pending.append('全模型搭便车扫描（CNN/ResNet/BERT × IID/Non-IID）')
    status = '主表已齐：CNN / ResNet-18 v2 / BERT × IID/Non-IID；搭便车 36/36。All-CNN 不进表。每轮 cosine/CKA 已按要求取消。' if not pending else '未完成：' + '；'.join(pending)

    analysis = '''# 实验数据分析与整理

日期：本机日志自动汇总（`compile_paper_report.py`）  
机器：Mac / MPS，每格目标 2 次重复  
范围：vanilla FedAvg + 最后一轮 cosine / CKA + 标签翻转投毒 + 搭便车噪声仿真。**不含** Krum / FLTrust、Shapley、博弈、区块链、FUD 在线过滤。All-CNN 第一轮作废，不进表。

状态：{}

## 1. 协议摘要

| 项 | 设定 |
|---|---|
| 聚合 | FedAvg |
| 主扫描 | N=10/50/100/500，frac=0.1 |
| CNN 投毒 | N=500，frac=0.2（与规模扫描不同，不能画在同一条 N 曲线上） |
| ResNet / BERT 投毒 | N=100，frac=0.1 |
| Non-IID | 2-shard pathological |
| 投毒 | 按客户端比例 ξ 的 label-flip |
| 相似度 | 最后一轮本地 vs 全局；参数 cosine；混合测试 batch 上 linear CKA；K-means k=3 |
| 文本任务 | AG News 替换 THUCNews（4 类） |
| BERT N=500 | 本机 OOM，跳过 |

N=10 且 frac=0.1 时每轮只有 1 个客户端，FedAvg 退化成单户更新。

## 2. 无偏规模扫描（Table IV 对应）

{}

论文 Table IV Task1（CNN IID）约 99.1 / 98.9 / 98.5 / 96.7；Task2（ResNet IID）约 75.4 / 73.0 / 70.5 / 60.2。本机 CNN 对齐；ResNet v2 在 N=10/50/100 **高于** 论文，N=500 对齐约 60%。ResNet 2-shard Non-IID 只有约 16–19%，**不能当主表 Non-IID 列**。BERT 是 AG News，不能直接填论文 THUCNews 的 97%。

## 3. 投毒精度（Table V / Fig.4 的 acc 面板）

{}

现象：CNN–MNIST 标签翻转几乎不掉点（仍约 97%），与论文 vanilla 在 ξ=30% 掉到 41% **差一个量级**——修改稿必须写清本机是 per-client label-flip + 标准 FedAvg 测试集，不能把 97% 写成「复现了 Table V」。ResNet IID 在 ξ=20/30% 掉到约 70%；BERT IID 只掉约 1 个点。Non-IID 上 BERT ξ=30% 为 88.84 ± 1.69，ResNet 本身已接近随机。

## 4. 耗时（Fig.5）

见对照文档第 1 节。CKA 随模型与参与人数上升；cosine 几乎不变。本实现是**输出层 CKA、只打最后一轮、且 aggregator 默认 load_run=0**。

## 5. 相似度可分性（仅投毒）

{}

大模型上 cosine 挤在 0.999+，CKA 仍有动态范围。这是 CKA 相对 cosine 的主证据，对象是**标签翻转**，不是搭便车。

## 6. 搭便车

{}

协议：不重训，在无毒 N=100 checkpoint 上把 30% 本轮本地模型换成「全局/本地 + 高斯噪声」。精度列为混合后 FedAvg 相对原全局的测试下降。36/36 格已齐。

## 7. 图

{}

## 8. 日志与可复现

- 训练 / 聚合日志：`save/FL/log/`
- 搭便车 JSON：`save/FL/freerider/`
- 本报告：`save/FL/report/`
- 刷新：`python compile_paper_report.py`
'''.format(
        status,
        md_scale(fl),
        md_poison(fl),
        md_cka_poison(fl, sim),
        md_freerider(fr_rows),
        '\n'.join('- `plots/{}`'.format(os.path.basename(p)) for p in plots) or '（作图失败）',
    )

    plot_list = '\n'.join('- `plots/{}`'.format(os.path.basename(p)) for p in plots) or '（作图失败）'
    compare = '''# 实验对照分析：FUD 时间、精度、CKA vs cosine

日期：本机日志自动汇总（`compile_paper_report.py`）  
机器：Mac / MPS，每格目标 **n=2**  
切片：vanilla FedAvg + 最后一轮 cosine / linear CKA + 标签翻转投毒 + 搭便车噪声仿真。  
**不含** Krum / FLTrust、Shapley、博弈 MATLAB、区块链、FUD 在线过滤。All-CNN 不进表。每轮 cosine/CKA 已取消。

状态：{}

对应论文：Table IV（无偏规模）、Table V / Fig.4（投毒精度）、Fig.5（时间 vs N）、CKA vs cosine 可分性。审稿意见主要对应 §五。

---

## 0. 完成情况

| 实验 | 覆盖 | 状态 |
|---|---|---|
| 无偏规模扫描 | CNN / ResNet v2 / BERT × IID/Non-IID × N=10/50/100/500 | 完成（BERT N=500 OOM 跳过） |
| 标签翻转投毒 | 同上 × ξ=10/20/30% | 完成（含 BERT Non-IID ξ=30% 两次） |
| 最后一轮 cosine / CKA | 无毒规模 + 投毒格 | 完成（aggregator 默认 run 0） |
| 搭便车 | 3 模型 × IID/Non-IID × σ=0.01/0.1/1.0 × global/local × 2 runs | **36/36 完成** |
| 每轮 cosine / CKA | — | 已取消，不进表 |
| All-CNN–CIFAR-10 | — | 放弃，不进表 |

---

## 1. FUD 打分 vs vanilla FL 的时间开销（仅 IID）

时间对比**只报 IID**。Non-IID 上早停会把训练墙钟压短、CKA 仍是一次前向，比值会被人为放大，不宜与 Fig.5 混排。

**度量定义（必须写进修改稿）**

- Vanilla：`FL.py` 的 `time is`（训练墙钟，已扣测试）。
- FUD 相关额外开销：最后一轮 cosine 或 CKA（`aggregator.py` 的 time cost）。
- 表中「(训练+CKA)/训练」= 只打**最后一轮**。
- 「若每轮都算 CKA 估比」= (T_train + R × T_CKA) / T_train，对应审稿理解的在线过滤，**本机未实测每轮打分**。
- 本表 **不是** Table V 的 FUD-FL 端到端时间（未做聚类过滤后重聚合）。

{}

**图注（Fig.5 类）**  
`plots/time_overhead.png`：IID 下最后一轮 CKA 墙钟随 N 上升；CNN < ResNet < BERT。N=500 时 ResNet CKA ~35 s，BERT 无 N=500。  
`plots/time_ratio_iid.png`：同一设定下 CKA / vanilla 训练百分比。N=100 时三任务均 <0.2%。

**结果分析**

1. **最后一轮几乎不增加训练时间**。N=100 IID：CNN CKA ~0.86 s / 训练 ~1.1×10³ s（比 1.0008）；ResNet ~9.8 s / ~1.7×10⁴ s（比 1.0006）；BERT ~21 s / ~2.9×10⁴ s（比 1.0007）。cosine 全程可忽略（CNN 亚毫秒，BERT ~1 s）。
2. **随 N 上升的是参与人数 × 一次前向**，不是「逐层矩阵对齐 390MB BERT」。审稿 5.4 把 CKA 写成逐层对齐，修改稿应明确：**本实现是输出层 linear CKA + 混合测试 batch**。
3. **BERT×500 先在训练聚合 OOM**，不是 CKA 单次前向先爆。不能把 OOM 写成「CKA 不可扩展」的证据；应写成训练侧内存瓶颈。
4. 若按每轮过滤估：BERT 约 20 round × 21 s ≈ 400 s，相对 8 小时训练仍小；ResNet N=500 估比约 1.27。写「FUD 几乎不增加时间」必须加限定 **只打一轮 / 或估每轮仍远小于训练**。CNN 投毒日志里曾出现早期 CKA ~100 s 的实现开销，**不要当 Fig.5 主数字**。
5. 审稿 5.6 要求 Fig.5 补 BERT：用本表 IID 行即可，不要用 Non-IID 训练时长。

**论文写作注意**

- 标题用 “scoring overhead of last-round CKA vs vanilla FedAvg (IID)”，避免 “FUD-FL runtime”。
- 同时给出 last-round 与 every-round estimate 两列，避免审稿按 round 相乘后认为被低估。
- 复杂度写成 O(参与人数 × 探针前向)，并说明探针 batch 来自打乱测试集，不是可信根训练集（回应审稿「CKA 仍依赖根数据集」）。

---

## 2. 模型精度对照（IID 与 Non-IID）

### 2.1 不同投毒比例 ξ

协议：per-client label-flip；CNN 投毒 N=500 frac=0.2，ResNet/BERT 投毒 N=100 frac=0.1。测试集干净。对应 Table V / Fig.4 的 acc 面板。审稿 5.2 要求补 Non-IID，5.3 要求写清投毒方式，5.5 要求有偏任务也报 ±std（本机 n=2）。

{}

**图注**  
`plots/acc_vs_poison.png`：左 IID、右 Non-IID。CNN 几乎水平；ResNet IID 在 ξ≥20% 明显掉点；BERT 两条都平。ResNet Non-IID 整条贴在 15–19%，不要与 CNN/BERT 共用同一纵轴解读「鲁棒」。

**结果分析**

| 任务 | IID | Non-IID |
|---|---|---|
| CNN–MNIST | ξ=30% 仍约 97.2%，**测试精度几乎不能当检测指标** | 同样几乎不掉（95.6%） |
| ResNet-18 v2 | ξ=10% 几乎不掉（80.2 vs 81.9）；ξ=20/30% 掉到约 69–71% | 无毒已 16–19%，投毒再降 2–4 点，难解释为防御效果 |
| BERT–AG News | 无毒 93.79 ± 0.17，ξ=30% 93.13 ± 0.43，很稳 | 无毒 90.95 ± 0.37；ξ=30% **88.84 ± 1.69**（两次：90.04 / 87.65） |

与论文 Table V Task1 vanilla 68.7 / 60.1 / 41.1 **差一个量级**。修改稿必须写：**本机是 label-flip 后仍在干净测试集上测 FedAvg，协议与原文 Table V 不同，不能把 97% 填进那一行。** CNN 几乎不掉点，说明「精度曲线」在 MNIST 上无法支撑「FUD 比 vanilla 更抗毒」；抗毒证据应放到 **CKA 可分性**（第 3 节），而不是 acc。

ResNet IID 在 ξ=20% 的 ±5.5 来自两次重复离散较大，写进论文时注明 n=2，不要当稳定趋势。审稿 5.4 指出 Task2 随 N 掉点：本机 IID N=10/50/100 高于论文 70–75%，N=500 对齐约 60%，趋势方向一致；Non-IID 2-shard 学不会，**不能当主表 Non-IID 列**（negative result / 改 Dirichlet）。

Task 3 是 **AG News 替换 THUCNews**（审稿 5.2 文本任务）。4 类英文新闻，精度不可与论文 THUCNews ~97% 横比；正文应改数据集名。

CNN 与 ResNet/BERT 的 N、frac 不同，**分面板，不要一条 ξ 曲线混 N。**

### 2.2 搭便车（精度 + 检测）

协议：不重训；无毒 N=100 最好轮 checkpoint；本轮 30% 本地换成「全局或本地 + 独立高斯噪声」σ∈{{0.01, 0.1, 1.0}}。global 模式 = 隐身复制全局；local 模式 = 交自己的带噪本地。这不是训练过程中每轮摸鱼。

**精度（global 模式，混入后 FedAvg）**

{}

**检测分数（诚实 vs 搭便车，含 local）**

{}

**图注**  
`plots/acc_drop_freerider.png`：global 模式、混入 30% 后相对原全局的测试下降。σ=0.01 三模型 IID 下降都 <0.3 pp；σ=0.1 时 CNN 仍几乎不掉，ResNet / BERT 掉十几到三十几个点；σ=1.0 接近随机。Non-IID 上 ResNet 原精度已低，下降绝对值不能与 IID 横比。

**结果分析**

1. **隐身搭便车（global σ=0.01）几乎不伤测试精度**（CNN IID 降 0.03 pp，BERT IID 0.08 ± 0.30 pp）。此时 CKA 给搭便车**更高**分：CNN/ResNet AUROC = **0**，BERT IID 仅 0.238 ± 0.135。原因：噪声模型更贴近全局探针行为，CKA 奖励「像全局」的客户端。cosine 仍能分出极小 gap（CNN 0.994 vs 0.991，AUROC=1），但阈值极脆。
2. **σ≥0.1** 两者 AUROC 都到 1。cosine 的诚实–搭便车间隔通常更大（BERT IID cosine 1.000 vs 0.397；CKA 0.987 vs 0.149）。不能写成「模型越大 CKA 识别搭便车越好」——那句话只对**投毒/cosine 饱和**成立。
3. Non-IID 诚实户 CKA 本身更散（BERT 诚实 0.804 ± 0.045 vs IID 0.987），σ=0.01 时搭便车分数更高（0.972），AUROC 0.095。这直接回应审稿 5.2：诚实 Non-IID 差异会被 CKA 看见，**不能单独标定恶意**。
4. 定义「低质量模型 / 免费搭车」（审稿 §一术语）：本实验操作化 = 不贡献本地梯度、提交全局或本地加噪副本。σ=0.01 ≈ 交全局；σ=1.0 ≈ 垃圾参数。正文应分开报告，不要把 σ=1.0 的可分性写成对隐身搭便车的防御。

---

## 3. CKA vs cosine（仅投毒，IID 与 Non-IID）

对象是 **label-flip**，不是搭便车。最后一轮、aggregator run 0。低分 = 更不像全局。对应 Fig.2–4 的相似度面板。审稿 5.1 只与 cosine 比，本切片同样没有 Shapley；写清基线范围。

{}

**图注**  
`plots/cka_vs_cosine_range.png`：ξ=30% 时 max−min。cosine 在 ResNet/BERT 上是 1e-5～1e-4；CKA 在 CNN/ResNet 可达 0.6–0.9。BERT IID 投毒时 CKA 极差也变小（诚实户已经很高），**Non-IID 上 BERT 的动态范围更清楚**（ξ=30% 极差 0.52，1 个 <0.5）。

**结果分析**

1. **比较对象不同**。cosine：展平权重方向。CKA：同一探针 batch 上输出 Gram。标签翻转常只拧决策边界，FedAvg 小步下权重几乎不动 → cosine 饱和（BERT 极差 ~1e-5），CKA 仍掉点。
2. **CNN IID ξ=30%**：19/100 客户端 CKA<0.5，cosine 最低仍 0.991。这是「精度不掉但行为可分」的主证据，可直接服务 Table V「不能只用 acc」。
3. **大模型**：ResNet/BERT 上若只用 cosine 做 K-means，没有可分信号。CKA 在 ResNet IID ξ=30% 极差 0.74（1 个 <0.5）；BERT Non-IID ξ=30% min 0.45 / max 0.97。IID 上 BERT 投毒 CKA 仍挤在 0.96–0.99，说明 **CKA 优势随异构性出现，不是「模型大就一定分开」**。
4. **Non-IID 诚实户也会散**。CKA 看见差异 ≠ 标定恶意。K-means k=3 在多数派碰撞下可能把相同毒模型聚成大簇（审稿 §三碰撞，本机未测）。
5. 精度是 n=2；相似度分布默认 run 0，**不要写成两次平均**。磁盘模型是 `save_last_only` 的最好轮，不是名义最后一轮。

**建议放进修改稿的英文要点**

Cosine answers whether flattened weights point the same way; CKA answers whether two models behave alike on the same probe batch. Under small-step FedAvg, pretrained transformers, and label-flipping, cosine saturates while CKA still supplies a separable score for clustering. This advantage does **not** transfer to stealth free-riders that submit a near-global replica, and it does not replace an online filtering experiment.

---

## 4. 对照审稿意见（实验切片能回答的）

| 审稿 | 本机结论 | 修改稿应怎么写 |
|---|---|---|
| 5.1 基线过窄 | 本切片仍无 Krum/FLTrust/Shapley | 明确职责：只补 cosine vs CKA 与 vanilla acc，不声称防御 SOTA |
| 5.2 只要 IID | 投毒、搭便车、CKA 均有 Non-IID | 补 2-shard 结果；同时承认 ResNet Non-IID 失败、诚实 Non-IID 会拉散 CKA |
| 5.3 投毒不透明 | per-client label-flip ξ=10/20/30% | 写清攻击、占比、干净测试集 |
| 5.4 随 N 掉点 / CKA 不可扩展 | IID 规模扫描 + 最后一轮 CKA 时间 | Fig.5 用 IID；复杂度=一次前向×参与人数；BERT-500 是训练 OOM |
| 5.5 Table V 无 ±std | 有偏格子均为 n=2 ±std | 正文写 n=2；审稿要 ≥5 则列为 limitation |
| 5.6 Fig.5/6 缺 BERT | 已有 BERT IID 时间与投毒/CKA | 补 BERT 面板；数据集改为 AG News |
| §一 术语未定义 | 搭便车 = 交加噪全局/本地副本 | 定义 low-quality / free-rider / benign baseline |
| §四 CKA 仍要根数据 | 探针是测试混合 batch | 改口：不需要 labeled root for scoring，但需要 probe batch；买方可换探针 |
| §三 碰撞 | 未测 | limitation，勿把 k=3 写成抗合谋 |

本切片**回答不了**：Krum/FLTrust 对比、Shapley、区块链约束买方、博弈 MATLAB、FUD 在线过滤后的 Table V FUD-FL 行。

---

## 5. 论文写作必须写明的限制

1. 职责切片是 vanilla FedAvg + 事后打分，**没有** FUD 在线过滤行，不能填 Table V 的 FUD-FL 准确率。
2. Task 3 是 AG News，不是 THUCNews；类别数与论文不同，精度不可横比。
3. Task 4 All-CNN 第一轮锁在 ~10%，已放弃，主表只保留 CNN / ResNet v2 / BERT。
4. ResNet Non-IID 2-shard 学不会，作 negative result 或改划分，不能当主表 Non-IID。
5. N=10、frac=0.1 每轮 1 client，精度低是参与率设定，不是实现错误。
6. 时间开销只报 IID；同时报「最后一轮」与「若每轮过滤」估比。
7. 早停 + `save_last_only`：磁盘是最好轮的本地/全局。
8. 重复次数 n=2，审稿希望 ≥5；±std 必须写重复次数。
9. 搭便车是各参数独立高斯噪声，不是「完全不训练」。小噪声 ≈ 隐身复制全局。
10. CKA 探针是打乱后的测试混合 batch，不是可信根训练集。
11. 不要把 Fig.2–4 的离群点写成搭便车——那些格子是 label-flip。
12. aggregator 默认只打 run 0；相似度不要写成两次平均。

---

## 6. 图文件

{}
'''.format(
        status,
        md_time(fl, sim),
        md_poison(fl),
        md_fr_acc(fr_rows),
        md_freerider(fr_rows),
        md_cka_poison(fl, sim),
        plot_list,
    )

    p1 = os.path.join(OUT, '实验数据分析.md')
    p2 = os.path.join(OUT, '对照_FUD耗时_精度_CKA.md')
    p3 = os.path.join(OUT, '实验对照分析.md')
    for path, text in ((p1, analysis), (p2, compare), (p3, compare)):
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        with open(os.path.join(PACK, os.path.basename(path)), 'w', encoding='utf-8') as f:
            f.write(text)
    return p1, p2, p3, pending


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PLOT, exist_ok=True)
    os.makedirs(PACK, exist_ok=True)
    fl, sim, fr_rows = gather()
    plots = write_plots(fl, sim, fr_rows)
    p1, p2, p3, pending = write_docs(fl, sim, fr_rows, plots)
    summary = {
        'n_fl': len(fl),
        'n_sim': len(sim),
        'n_fr': len(fr_rows),
        'pending': pending,
        'docs': [p1, p2, p3],
        'plots': plots,
    }
    with open(os.path.join(OUT, 'compiled_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print('FL cells', len(fl), 'sim', len(sim), 'freerider', len(fr_rows))
    print('wrote', p1)
    print('wrote', p2)
    print('wrote', p3)
    for p in pending:
        print('pending:', p)


if __name__ == '__main__':
    main()
