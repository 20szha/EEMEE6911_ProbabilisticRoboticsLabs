#!/usr/bin/env python3
"""Turn the per-run CSVs into metric tables and plots.

Usage:  python3 summarize.py ~/results
Reads   results/test*/<bag>_<model>_N<N>_L<landmarks>_s<seed>.csv
Writes  results/summary_runs.csv     one row per run
        results/summary_table.csv    one row per setting (median and range)
        results/plots/*.png           error vs time, trajectory maps, N trade-off,
                                      testG success vs N (+ fit), testB model comparison
        GRID_EXCLUDE="P4" python3 summarize.py ~/results   leaves start points out of the testG fit
"""
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POS_TOL = 0.3                   # m
YAW_TOL = math.radians(10.0)    # rad
HOLD = 2.0                      # s the tolerance must hold
SUCCESS_WINDOW = 60.0           # s to converge, counted from when the robot starts moving
DRIFT_POS = 1.0                 # m: after convergence the error may never exceed this
DRIFT_YAW = math.radians(20.0)  # rad: ... nor this
MOVE_TOL = 0.05                 # m / rad: robot counts as moving once GT changes this much
FINAL_WINDOW = 5.0              # s at the end of the bag that must be localized
LANDMARKS = {'cyan': (0.0, 0.0), 'red': (8.5, -5.0), 'green': (8.5, 5.0),
             'yellow': (-11.5, 5.0), 'magenta': (-11.5, -5.0)}
NAME = re.compile(r'(?P<bag>[^_]+)_(?P<model>[A-Za-z0-9-]+)_N(?P<N>\d+)_L(?P<L>[^_]+)_s(?P<seed>\d+)\.csv$')


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    col = lambda k: np.array([float(r[k]) if r.get(k) not in (None, '') else np.nan for r in rows])
    return {k: col(k) for k in ('t', 'pos_err', 'yaw_err', 'update_ms', 'n_eff',
                                'x_est', 'y_est', 'x_true', 'y_true', 'yaw_true')}


def motion_start(d):
    """Time when the true pose first leaves its starting value (the robot starts to move)."""
    dyaw = np.abs(np.angle(np.exp(1j * (d['yaw_true'] - d['yaw_true'][0]))))
    moved = (np.hypot(d['x_true'] - d['x_true'][0], d['y_true'] - d['y_true'][0]) > MOVE_TOL) \
        | (dyaw > MOVE_TOL)
    return float(d['t'][np.argmax(moved)]) if moved.any() else 0.0


def convergence_time(t, pos, yaw):
    """First time after which pos/yaw stay inside tolerance for HOLD seconds."""
    ok = (pos < POS_TOL) & (np.abs(yaw) < YAW_TOL)
    start = None
    for i in range(len(t)):
        if ok[i]:
            if start is None:
                start = i
            if t[i] - t[start] >= HOLD:
                return t[start]
        else:
            start = None
    return None


def metrics(d):
    """conv_time is counted from motion start, so idle time at the start of a bag does not count.
    Success = converged within SUCCESS_WINDOW and afterwards the error never exceeds
    DRIFT_POS / DRIFT_YAW. How often it was within tolerance shows up in localized_frac."""
    t, pos, yaw = d['t'], d['pos_err'], d['yaw_err']
    t_move = motion_start(d)
    tc_abs = convergence_time(t, pos, yaw)
    tc = None if tc_abs is None else max(0.0, tc_abs - t_move)
    m = {'t_move': t_move, 'conv_time': tc, 'conv_from_start': tc_abs, 'success': False, 'rmse_pos': None,
         'rmse_yaw_deg': None, 'max_err_after_conv': None, 'localized_frac': None,
         'final_pos_err': float(pos[-1]) if len(pos) else None}
    if tc_abs is not None:
        after = t >= tc_abs
        ok = (pos[after] < POS_TOL) & (np.abs(yaw[after]) < YAW_TOL)
        no_drift = bool(np.all(pos[after] <= DRIFT_POS) and np.all(np.abs(yaw[after]) <= DRIFT_YAW))
        m['success'] = bool(tc <= SUCCESS_WINDOW and no_drift)
        m['rmse_pos'] = float(np.sqrt(np.mean(pos[after] ** 2)))
        m['rmse_yaw_deg'] = float(np.degrees(np.sqrt(np.mean(yaw[after] ** 2))))
        m['max_err_after_conv'] = float(np.max(pos[after]))
        m['localized_frac'] = float(np.mean(ok))
    u = d['update_ms'][~np.isnan(d['update_ms'])]
    m['update_ms_mean'] = float(u.mean()) if len(u) else None
    m['update_ms_p95'] = float(np.percentile(u, 95)) if len(u) else None
    return m


def med_range(values, fmt):
    v = [x for x in values if x is not None]
    if not v:
        return '-'
    return f'{fmt.format(np.median(v))} [{fmt.format(min(v))}, {fmt.format(max(v))}]'


def main(root):
    runs = []
    for path in sorted(glob.glob(os.path.join(root, 'test*', '*.csv'))):
        match = NAME.search(os.path.basename(path))
        if not match:
            continue
        data = load(path)
        if len(data['t']) < 5:
            print(f'warning: {path} has only {len(data["t"])} rows, skipped')
            continue
        info = match.groupdict()
        info['test'] = os.path.basename(os.path.dirname(path))
        info['N'] = int(info['N'])
        info['seed'] = int(info['seed'])
        runs.append({**info, **metrics(data), 'data': data})
    if not runs:
        sys.exit(f'no CSV files found under {root}/test*/')

    fields = ['test', 'bag', 'model', 'N', 'L', 'seed', 'success', 't_move', 'conv_from_start', 'conv_time',
              'rmse_pos', 'rmse_yaw_deg', 'max_err_after_conv', 'localized_frac',
              'final_pos_err', 'update_ms_mean', 'update_ms_p95']
    with open(os.path.join(root, 'summary_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(runs)

    # One row per setting, per bag and pooled over bags
    groups = defaultdict(list)
    for r in runs:
        groups[(r['test'], r['bag'], r['model'], r['N'], r['L'])].append(r)
        groups[(r['test'], 'all', r['model'], r['N'], r['L'])].append(r)
    table = []
    for key in sorted(groups, key=lambda k: (k[0], k[1] != 'all', k[1], k[2], k[3], k[4])):
        g = groups[key]
        if key[1] == 'all' and len({r['bag'] for r in g}) == 1:
            continue  # pooled row would duplicate the single-bag row
        table.append({
            'test': key[0], 'bag': key[1], 'model': key[2], 'N': key[3], 'L': key[4],
            'runs': len(g),
            'success': f"{sum(r['success'] for r in g)}/{len(g)}",
            'conv_from_start_s': med_range([r['conv_from_start'] for r in g], '{:.1f}'),
            'conv_time_s': med_range([r['conv_time'] for r in g], '{:.1f}'),
            'rmse_pos_m': med_range([r['rmse_pos'] for r in g], '{:.3f}'),
            'rmse_yaw_deg': med_range([r['rmse_yaw_deg'] for r in g], '{:.1f}'),
            'max_err_m': med_range([r['max_err_after_conv'] for r in g], '{:.2f}'),
            'localized_frac': med_range([r['localized_frac'] for r in g], '{:.2f}'),
            'update_ms': med_range([r['update_ms_mean'] for r in g], '{:.1f}'),
        })
    with open(os.path.join(root, 'summary_table.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    header = list(table[0])
    print('| ' + ' | '.join(header) + ' |')
    print('|' + '---|' * len(header))
    for row in table:
        print('| ' + ' | '.join(str(row[h]) for h in header) + ' |')

    # Error-vs-time plot per test: one colour per setting, one line per run
    plot_dir = os.path.join(root, 'plots')
    os.makedirs(plot_dir, exist_ok=True)
    for test in sorted({r['test'] for r in runs}):
        sub = [r for r in runs if r['test'] == test]
        labels = sorted({f"{r['bag']} {r['model']} N={r['N']} L={r['L']}" for r in sub})
        colours = plt.cm.tab10(np.linspace(0, 1, 10))
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for r in sub:
            label = f"{r['bag']} {r['model']} N={r['N']} L={r['L']}"
            c = colours[labels.index(label) % 10]
            first = r['seed'] == min(x['seed'] for x in sub if f"{x['bag']} {x['model']} N={x['N']} L={x['L']}" == label)
            ax1.plot(r['data']['t'], r['data']['pos_err'], color=c, lw=1, alpha=0.8, label=label if first else None)
            ax2.plot(r['data']['t'], np.degrees(np.abs(r['data']['yaw_err'])), color=c, lw=1, alpha=0.8)
        ax1.axhline(POS_TOL, ls='--', color='grey', lw=0.8)
        ax2.axhline(math.degrees(YAW_TOL), ls='--', color='grey', lw=0.8)
        ax1.set_ylabel('position error (m)')
        ax2.set_ylabel('|heading error| (deg)')
        ax2.set_xlabel('time since bag start (s)')
        ax1.set_yscale('log')
        ax1.legend(fontsize=8)
        ax1.set_title(test)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f'{test}_error_vs_time.png'), dpi=150)
        plt.close(fig)

    # Trajectory maps: true path vs estimated path (first seed of each setting)
    for (test, bag) in sorted({(r['test'], r['bag']) for r in runs}):
        sub = [r for r in runs if r['test'] == test and r['bag'] == bag]
        shown = {}
        for r in sorted(sub, key=lambda r: r['seed']):
            shown.setdefault((r['model'], r['N'], r['L']), r)
        truth = next(iter(shown.values()))['data']
        if np.all(np.isnan(truth['x_true'])):
            continue
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for colour, (x, y) in LANDMARKS.items():
            ax.plot(x, y, 'o', ms=12, color=colour, mec='black', zorder=3)
        ax.plot(truth['x_true'], truth['y_true'], color='black', lw=2.5, label='ground truth', zorder=2)
        for i, ((model, n, l), r) in enumerate(sorted(shown.items())):
            d = r['data']
            c = plt.cm.tab10(i % 10)
            ax.plot(d['x_est'], d['y_est'], color=c, lw=1, alpha=0.8,
                    label=f'{model} N={n} L={l} (seed {r["seed"]})')
            ax.plot(d['x_est'][0], d['y_est'][0], 'x', color=c, ms=9)
            if r['conv_from_start'] is not None:   # star at the moment of convergence (time since bag start)
                k = int(np.searchsorted(d['t'], r['conv_from_start']))
                ax.plot(d['x_est'][k], d['y_est'][k], '*', color=c, ms=14, mec='black')
        ax.set_aspect('equal')
        ax.set_xlim(-13.5, 10.5)
        ax.set_ylim(-7, 7)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.set_title(f'{test}, bag {bag}: x = first estimate, star = converged')
        ax.legend(fontsize=8, loc='lower left')
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f'{test}_{bag}_trajectory.png'), dpi=150)
        plt.close(fig)

    # Particle-count trade-off, one figure per test: bag A of test1/test2, and testQ / testG / testB
    # (one line per bag piece or start point, emp-1f only)
    by_test = defaultdict(lambda: defaultdict(list))
    for r in runs:
        if r['bag'] == 'A' and r['model'].startswith('emp') and r['L'] == 'all' and r['test'] in ('test1', 'test2'):
            by_test['test12'][('A', r['N'])].append(r)
        if r['test'] in ('testQ', 'testG', 'testB') and r['model'] == 'emp-1f':
            by_test[r['test']][(r['bag'], r['N'])].append(r)
    for test, by_n in sorted(by_test.items()):
        if len({n for _, n in by_n}) < 2:
            continue
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        for i, b in enumerate(sorted({b for b, _ in by_n})):
            ns = sorted(n for bb, n in by_n if bb == b)
            succ = [np.mean([r['success'] for r in by_n[(b, n)]]) for n in ns]
            conv = []   # median over the runs that converged
            for n in ns:
                v = [r['conv_time'] for r in by_n[(b, n)] if r['conv_time'] is not None]
                conv.append(np.median(v) if v else np.nan)
            ax1.plot(ns, succ, 'o-', color=f'C{i}', label=b)
            ax2.plot(ns, conv, 'o-', color=f'C{i}', label=b)
        ns_all = sorted({n for _, n in by_n})
        ms = [np.median([r['update_ms_mean'] for k, g in by_n.items() if k[1] == n for r in g
                         if r['update_ms_mean'] is not None] or [np.nan]) for n in ns_all]
        for ax in (ax1, ax2):
            ax.set_xscale('log')
            ax.set_xlabel('particle count N')
        ax1.set_ylabel('success rate')
        ax1.set_ylim(-0.05, 1.05)
        ax1.legend(fontsize=8)
        ax1.set_title(test)
        ax2.set_ylabel('convergence time after motion start\n(s, median of converged runs)')
        ax3 = ax1.twinx()
        ax3.plot(ns_all, ms, 's--', color='gray', label='update time')
        ax3.set_ylabel('mean update time (ms, gray)')
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, f'particle_count_{test}.png'), dpi=150)
        plt.close(fig)

    # Measurement model comparison (testB): every model at the largest N that has more than one model,
    # one panel per bag piece, one line per seed, plus a paired table (same bag + seed).
    modb = [r for r in runs if r['test'] == 'testB']
    models_at = defaultdict(set)
    for r in modb:
        models_at[r['N']].add(r['model'])
    n_multi = [n for n, ms in models_at.items() if len(ms) > 1]
    if n_multi:
        n_cmp = max(n_multi)
        models = sorted(models_at[n_cmp])
        mod = [r for r in modb if r['N'] == n_cmp]
        pieces = sorted({r['bag'] for r in mod})
        fig, axes = plt.subplots(1, len(pieces), figsize=(5 * len(pieces), 4), sharey=True, squeeze=False)
        fmt = lambda v, f='{:.2f}': '-' if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)
        def med_after(r):   # median position error from 30 s after motion start to the end
            if r is None:
                return None
            sel = r['data']['t'] >= r['t_move'] + 30.0
            return float(np.median(r['data']['pos_err'][sel])) if sel.any() else None
        print(f'\nModel comparison (testB, N={n_cmp}), paired by bag and seed '
              f'(conv = s after motion start, rmse = after convergence, med30 = median error from 30 s after motion start):')
        cols = [f'{m} {k}' for m in models for k in ('conv', 'rmse', 'med30')]
        print('| bag | seed | ' + ' | '.join(cols) + ' |')
        print('|---|---|' + '---|' * len(cols))
        for ax, b in zip(axes[0], pieces):
            for i, model in enumerate(models):
                sub = sorted((r for r in mod if r['bag'] == b and r['model'] == model), key=lambda r: r['seed'])
                for j, r in enumerate(sub):
                    ax.plot(r['data']['t'], r['data']['pos_err'], color=f'C{i}', lw=1, alpha=0.7,
                            label=model if j == 0 else None)
            ax.axhline(POS_TOL, ls='--', color='grey', lw=0.8)
            ax.set_yscale('log')
            ax.set_title(f'bag {b}, N={n_cmp}')
            ax.set_xlabel('time since piece start (s)')
            for seed in sorted({r['seed'] for r in mod if r['bag'] == b}):
                pair = {r['model']: r for r in mod if r['bag'] == b and r['seed'] == seed}
                cells = []
                for m in models:
                    r = pair.get(m)
                    cells += [fmt(r and r['conv_time'], '{:.1f}'), fmt(r and r['rmse_pos']), fmt(med_after(r))]
                print(f'| {b} | {seed} | ' + ' | '.join(cells) + ' |')
        axes[0][0].set_ylabel('position error (m)')
        axes[0][0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'testB_model_compare.png'), dpi=150)
        plt.close(fig)

    # Static grid (testG): all start points pooled, one colour per model (e.g. emp-1f vs emp-1f-inj),
    # with the fit  success = 1 - exp(-N / N0)  ("is there at least one particle near the truth").
    # GRID_EXCLUDE="P4" python3 summarize.py ...  leaves start points out of this fit
    GRID_EXCLUDE = os.environ.get('GRID_EXCLUDE', '').split()
    grid = defaultdict(list)
    for r in runs:
        if r['test'] == 'testG' and r['bag'] not in GRID_EXCLUDE:
            grid[(r['model'], int(r['N']))].append(bool(r['success']))
    if grid:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, m in enumerate(sorted({m for m, _ in grid})):
            ns = sorted(n for mm, n in grid if mm == m)
            k = np.array([sum(grid[(m, n)]) for n in ns], float)
            tot = np.array([len(grid[(m, n)]) for n in ns], float)
            ax.plot(ns, k / tot, 'o', color=f'C{i}', label=m)
            for n, kk, tt in zip(ns, k, tot):
                ax.annotate(f'{int(kk)}/{int(tt)}', (n, kk / tt), textcoords='offset points',
                            xytext=(4, 4), fontsize=7, color=f'C{i}')
            nn = np.array(ns, float)
            def loglik(n0):
                p = np.clip(1 - np.exp(-nn / n0), 1e-9, 1 - 1e-9)
                return np.sum(k * np.log(p) + (tot - k) * np.log(1 - p))
            cand = np.logspace(2, 7, 500)
            n0 = cand[int(np.argmax([loglik(c) for c in cand]))]
            xs = np.logspace(np.log10(min(ns)), np.log10(max(ns)), 100)
            ax.plot(xs, 1 - np.exp(-xs / n0), '-', color=f'C{i}', alpha=0.5,
                    label=f'fit 1-exp(-N/{n0:,.0f})')
            print(f'testG {m}: fitted N0 = {n0:,.0f}   ->  90% success needs N ~ {2.3 * n0:,.0f}')
        ax.set_xscale('log')
        ax.set_xlabel('particle count N')
        ax.set_ylabel('success rate (start points pooled' + (f', without {" ".join(GRID_EXCLUDE)})' if GRID_EXCLUDE else ')'))
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, 'testG_success_vs_N.png'), dpi=150)
        plt.close(fig)

    print(f'\n{len(runs)} runs -> {root}/summary_runs.csv, summary_table.csv, plots/')


if __name__ == '__main__':
    main(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/results'))
