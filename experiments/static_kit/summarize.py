#!/usr/bin/env python3
"""Turn the per-run CSVs into metric tables and plots.

Usage:  python3 summarize.py ~/results
Reads   results/test*/<bag>_<model>_N<N>_L<landmarks>_s<seed>.csv
Writes  results/summary_runs.csv     one row per run
        results/summary_table.csv    one row per setting (median and range)
        results/plots/<test>_error_grid.png        error over time, one panel per bag x setting
        results/plots/<test>_particle_count.png    success / convergence time / update time vs N
        results/plots/<test>_model_compare.png     models side by side (bag runs)
        results/plots/<test>_<bag>_trajectory.png  estimate vs ground truth (bag runs)
        results/plots/<test>_success_vs_N.png      static runs: success vs N with a fit
Colours: viridis (dark -> light) in a fixed order: models, particle counts, grid columns.
Display names (experiment, model, trajectory, axis labels) are set in TEST_LABELS, MODEL_LABELS and the X_ / Y_ constants.
GRID_EXCLUDE="P4" python3 summarize.py ~/results   leaves start points out of the static fit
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
import matplotlib.ticker
import matplotlib.pyplot as plt

POS_TOL = 0.3                   # m
YAW_TOL = math.radians(10.0)    # rad
HOLD = 2.0                      # s the tolerance must hold
SUCCESS_WINDOW = 60.0           # s to converge, counted from when the robot starts moving
DRIFT_POS = 1.0                 # m: after convergence the error may never exceed this
DRIFT_YAW = math.radians(20.0)  # rad: ... nor this
MOVE_TOL = 0.05                 # m / rad: robot counts as moving once GT changes this much
TRAVEL_TOL = 0.5                # m: a test is 'dynamic' if the robot travels farther than this
                                #    (turning on the spot, as in test1_rotate, keeps it stationary)
FINAL_WINDOW = 5.0              # s at the end of the bag that must be localized
LANDMARKS = {'cyan': (0.0, 0.0), 'red': (8.5, -5.0), 'green': (8.5, 5.0),
             'yellow': (-11.5, 5.0), 'magenta': (-11.5, -5.0)}
MODEL_ORDER = ['emp-1f', 'lab5-1f', 'lab5-0f']   # colour order (dark -> light)
INK, INK2 = '#222222', '#666666'
NAME = re.compile(r'(?P<bag>[^_]+)_(?P<model>[A-Za-z0-9-]+)_N(?P<N>\d+)_L(?P<L>[^_]+)_s(?P<seed>\d+)\.csv$')

# ---- Names shown in the figures. CSV and folder names stay as they are; only the display changes. ----
TEST_LABELS = {   # folder name -> experiment name (folders not listed: decided by whether the robot moves)
    'test1_and_2': 'Static Global Localization', 'testG': 'Static Global Localization',
    'test1_rotate': 'Stationary Global Localization (In-Place Rotation)',
    'test3': 'Dynamic Global Localization', 'testB': 'Dynamic Global Localization',
}
MODEL_LABELS = {  # model tag -> (full name for legends, short name for grid columns)
    'emp-1f':  ('Empirical LUT (1-9 m; Gaussian + σ-floor beyond)', 'Empirical LUT'),
    'lab5-1f': ('Gaussian (Lab 5 + σ-floor)', 'Gaussian + σ-floor'),
    'lab5-0f': ('Gaussian (Raw Lab 5)', 'Gaussian (Raw)'),
}
USED_LANDMARKS = ('cyan', 'green', 'yellow', 'magenta')   # landmarks_used in static_grid.sh / bag_runs.sh
X_PARTICLES = 'Particle Count, $N$'
X_TIME_STATIC = 'Time Since Filter Start (s)'       # static runs: t = 0 when the filter starts
X_TIME_DYNAMIC = 'Time Since Playback Start (s)'    # bag runs: t = 0 at the start of the bag piece
Y_POS_ERR = 'Position Error (m)'
Y_CONV_STATIC = 'Time Since Filter Start (s)'
Y_CONV_DYNAMIC = 'Time After Motion Start (s)'


def test_label(test, moving):
    return TEST_LABELS.get(test, 'Dynamic Global Localization' if moving else 'Static Global Localization')


def model_label(m, short=False):
    return MODEL_LABELS.get(m, (m, m))[1 if short else 0]


def bag_label(b, bags):
    """A30 -> 'Trajectory A' (adds 'from 30 s' only if bag A has several pieces); P1 -> 'Pose P1'."""
    if re.fullmatch(r'P\d+', b):
        return f'Pose {b}'
    piece = re.fullmatch(r'([A-Za-z])(\d+)', b)
    if piece:
        letter, off = piece.groups()
        several = sum(1 for x in bags if re.fullmatch(letter + r'\d+', x)) > 1
        return f'Trajectory {letter}' + (f' (from {off} s)' if several else '')
    return b


def n_label(n):
    return f'$N$ = {n:,}'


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
    """Row index from which pos/yaw stay inside tolerance for HOLD seconds (None if never).
    Rows are used in file order: the first estimate (the uniform cloud) and the first filtered
    estimate can carry the same time stamp, so 'after convergence' must mean 'later rows'."""
    ok = (pos < POS_TOL) & (np.abs(yaw) < YAW_TOL)
    start = None
    for i in range(len(t)):
        if ok[i]:
            if start is None:
                start = i
            if t[i] - t[start] >= HOLD:
                return start
        else:
            start = None
    return None


def metrics(d):
    """conv_time is counted from motion start, so idle time at the start of a bag does not count.
    Success = converged within SUCCESS_WINDOW and afterwards the error never exceeds
    DRIFT_POS / DRIFT_YAW. How often it was within tolerance shows up in localized_frac."""
    t, pos, yaw = d['t'], d['pos_err'], d['yaw_err']
    t_move = motion_start(d)
    k_conv = convergence_time(t, pos, yaw)
    tc_abs = None if k_conv is None else float(t[k_conv])
    tc = None if tc_abs is None else max(0.0, tc_abs - t_move)
    m = {'t_move': t_move, 'conv_time': tc, 'conv_from_start': tc_abs, 'success': False, 'rmse_pos': None,
         'rmse_yaw_deg': None, 'max_err_after_conv': None, 'localized_frac': None,
         'final_pos_err': float(pos[-1]) if len(pos) else None,
         'travel': float(np.nanmax(np.hypot(d['x_true'] - d['x_true'][0], d['y_true'] - d['y_true'][0])))
                   if len(t) else 0.0}
    if tc_abs is not None:
        after = np.arange(len(t)) >= k_conv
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

    plot_dir = os.path.join(root, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    # Colours come from the viridis scale (dark purple -> blue -> green -> yellow). Within a test,
    # every setting (model, N) has one colour, taken in the order of the error-grid columns
    # (models in MODEL_ORDER, small N first), and keeps it in every figure of that test.
    # Seeds of one setting are replicates and share the colour.
    models_all = sorted({r['model'] for r in runs},
                        key=lambda m: (MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER), m))
    def seq(k):   # k viridis steps, dark -> light, stopping before the palest yellow
        return [matplotlib.cm.viridis(v) for v in (np.linspace(0.0, 0.88, k) if k > 1 else [0.35])]
    colour = dict(zip(models_all, seq(len(models_all))))
    model_order = lambda m: models_all.index(m)

    def tidy(ax):
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.spines['left'].set_color('#999999')
        ax.spines['bottom'].set_color('#999999')
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color='#e6e6e6', lw=0.6)
        ax.set_axisbelow(True)

    def save(fig, name):
        fig.savefig(os.path.join(plot_dir, name), dpi=150, bbox_inches='tight')
        plt.close(fig)

    def n_ticks(ax, ns):   # log x axis with one tick per particle count, written as 5k, 10k, ...
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(ns)
        ax.set_xticklabels([f'{int(n) // 1000}k' if n >= 1000 else str(int(n)) for n in ns])
        ax.set_xlabel(X_PARTICLES, fontsize=8, color=INK)

    for test in sorted({r['test'] for r in runs}):
        sub = [r for r in runs if r['test'] == test]
        bags = sorted({r['bag'] for r in sub})
        moving = any(r['travel'] > TRAVEL_TOL for r in sub)   # robot drives (bag runs)
        kind = test_label(test, moving)                 # 'Static Global Localization' / 'Dynamic ...'
        t_axis = X_TIME_DYNAMIC if moving else X_TIME_STATIC
        conv_axis = Y_CONV_DYNAMIC if moving else Y_CONV_STATIC
        unit = 'Trajectories' if moving else 'Poses'
        n_seeds = len({r['seed'] for r in sub})

        # 1. Error over time: one small panel per (bag, setting), one thin line per seed.
        settings = sorted({(r['model'], r['N']) for r in sub}, key=lambda k: (model_order(k[0]), k[1]))
        nr, nc = len(bags), len(settings)
        # one empty slot between models, so different models are far apart on the colour scale
        # while the particle counts of one model stay close (shades of the same hue)
        slots = []
        for st in settings:
            if slots and slots[-1] is not None and slots[-1][0] != st[0]:
                slots.append(None)
            slots.append(st)
        col_colour = {st: c for st, c in zip(slots, seq(len(slots))) if st is not None}
        fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc + 0.6, 1.75 * nr + 1.0),
                                 sharex=True, sharey=True, squeeze=False)
        for i, b in enumerate(bags):
            for j, (m, n) in enumerate(settings):
                ax = axes[i][j]
                tidy(ax)
                cell = [r for r in sub if r['bag'] == b and r['model'] == m and r['N'] == n]
                for r in cell:
                    ax.plot(r['data']['t'], r['data']['pos_err'], color=col_colour[(m, n)], lw=0.9, alpha=0.9)
                ax.axhline(POS_TOL, ls='--', color='#999999', lw=0.7)
                ax.set_yscale('log')
                if cell:
                    ax.text(0.97, 0.5, f"Success: {sum(r['success'] for r in cell)}/{len(cell)}",
                            transform=ax.transAxes, ha='right', va='center', fontsize=7, color=INK2,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
                if i == 0:
                    ax.set_title(f'{model_label(m, short=True)}\n{n_label(n)}', fontsize=8, color=INK)
                if j == 0:
                    ax.set_ylabel(f'{bag_label(b, bags)}\n{Y_POS_ERR}', fontsize=8, color=INK)
                if i == nr - 1:
                    ax.set_xlabel(t_axis, fontsize=8, color=INK)
        fig.suptitle(f'{kind}: Position Error Over Time\n'
                     f'one curve per random seed; dashed line: {POS_TOL} m convergence threshold',
                     fontsize=9, color=INK)
        fig.tight_layout()
        save(fig, f'{test}_error_grid.png')

        # 2. Particle count: success rate, convergence time and update time against N (pieces pooled).
        by_model_n = defaultdict(list)
        for r in sub:
            by_model_n[(r['model'], r['N'])].append(r)
        n_count = defaultdict(set)
        for m, n in by_model_n:
            n_count[m].add(n)
        m_n = max(n_count, key=lambda m: (len(n_count[m]), m == 'emp-1f'))
        if len(n_count[m_n]) > 1:
            ns = sorted(n_count[m_n])
            ncol = [col_colour[(m_n, n)] for n in ns]
            line = '#9a9a9a'
            fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12, 3.6))
            for ax in (a1, a2, a3):
                tidy(ax)
                n_ticks(ax, ns)
            succ = [np.mean([r['success'] for r in by_model_n[(m_n, n)]]) for n in ns]
            a1.plot(ns, succ, '-', color=line, lw=1.5, zorder=1)
            a1.scatter(ns, succ, c=ncol, s=60, zorder=2, edgecolors='white', linewidths=0.8)
            for n, v in zip(ns, succ):
                g = by_model_n[(m_n, n)]
                a1.annotate(f"{sum(r['success'] for r in g)}/{len(g)}", (n, v), textcoords='offset points',
                            xytext=(0, 7), ha='center', fontsize=7, color=INK2)
            a1.set_ylim(-0.05, 1.12)
            a1.set_ylabel('Success Rate', fontsize=8, color=INK)
            a1.set_title('(a) Localization Success Rate', fontsize=9, color=INK)
            # Only successful runs: a run can pass the tolerance by chance for 2 s and then drift away,
            # and that early "convergence" time would look like a fast result.
            med = []
            for n, cn in zip(ns, ncol):
                # stationary tests are timed from filter start (the robot may start turning later)
                v = [r['conv_time'] if moving else max(0.0, r['conv_from_start'])
                     for r in by_model_n[(m_n, n)] if r['success']]
                a2.plot([n] * len(v), v, 'o', color=cn, alpha=0.75, ms=6, mec='white', mew=0.6)
                med.append(np.median(v) if v else np.nan)
            a2.plot(ns, med, '-', color=line, lw=1.5, zorder=0)
            a2.set_ylabel(conv_axis, fontsize=8, color=INK)
            a2.set_title('(b) Convergence Time\nsuccessful runs only; line: median', fontsize=9, color=INK)
            ms = [np.median([r['update_ms_mean'] for r in by_model_n[(m_n, n)] if r['update_ms_mean'] is not None]
                            or [np.nan]) for n in ns]
            a3.plot(ns, ms, '-', color=line, lw=1.5, zorder=1)
            a3.scatter(ns, ms, c=ncol, s=60, zorder=2, edgecolors='white', linewidths=0.8)
            a3.set_ylabel('Mean Update Time (ms)', fontsize=8, color=INK)
            a3.set_title('(c) Computational Cost', fontsize=9, color=INK)
            a2.set_xlim(a1.get_xlim())   # same N axis even where a count had no successful run
            n_bags = len({r['bag'] for r in sub if r['model'] == m_n})
            seeds_txt = f'{n_seeds} seed' + ('s' if n_seeds > 1 else '')
            fig.suptitle(f'Effect of Particle Count: {kind}\n'
                         f'{model_label(m_n, short=True)}; {n_bags} {unit.lower()} x {seeds_txt} per $N$, pooled',
                         fontsize=10, color=INK)
            fig.tight_layout()
            save(fig, f'{test}_particle_count.png')

        # 3. Model comparison at the largest N that has more than one model.
        n_multi = [n for n in {r['N'] for r in sub} if len({r['model'] for r in sub if r['N'] == n}) > 1]
        if n_multi:
            n_cmp = max(n_multi)
            mod = [r for r in sub if r['N'] == n_cmp]
            models = sorted({r['model'] for r in mod}, key=model_order)
            def med_after(r):   # median position error from 30 s after motion start to the end
                if r is None:
                    return None
                sel = r['data']['t'] >= r['t_move'] + 30.0
                return float(np.median(r['data']['pos_err'][sel])) if sel.any() else None
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.0))
            width = 0.8 / len(models)
            ctime = (lambda r: r['conv_time']) if moving else (lambda r: max(0.0, r['conv_from_start']))
            conv_max = max([ctime(r) for r in mod if r['success']] or [60.0])
            top = conv_max * 1.15
            for gi, b in enumerate(bags):
                for mi, m in enumerate(models):
                    x = gi - 0.4 + width * (mi + 0.5)
                    g = [r for r in mod if r['bag'] == b and r['model'] == m]
                    conv = [ctime(r) for r in g if r['success']]
                    fails = len(g) - len(conv)
                    a1.plot([x] * len(conv), conv, 'o', color=col_colour[(m, n_cmp)], ms=6, mec='white', mew=0.8)
                    if fails:
                        a1.plot([x] * fails, [top] * fails, 'x', color=col_colour[(m, n_cmp)], ms=7, mew=2)
                    if conv:
                        a1.plot([x - width * 0.35, x + width * 0.35], [np.median(conv)] * 2, color=INK, lw=1.5)
                    e = [v for v in (med_after(r) for r in g) if v is not None]
                    a2.plot([x] * len(e), e, 'o', color=col_colour[(m, n_cmp)], ms=6, mec='white', mew=0.8)
                    if e:
                        a2.plot([x - width * 0.35, x + width * 0.35], [np.median(e)] * 2, color=INK, lw=1.5)
            for ax in (a1, a2):
                tidy(ax)
                ax.set_xticks(range(len(bags)))
                ax.set_xticklabels([bag_label(b, bags) for b in bags], fontsize=9)
                ax.grid(False, axis='x')
            a1.axhline(top, color='#cccccc', lw=0.6)
            a1.set_ylim(0, top * 1.08)
            a1.set_ylabel(Y_CONV_DYNAMIC if moving else Y_CONV_STATIC, fontsize=8, color=INK)
            a1.set_title('(a) Convergence Time', fontsize=9, color=INK)
            a2.set_yscale('log')
            a2.axhline(POS_TOL, ls='--', color='#999999', lw=0.7)
            a2.text(len(bags) - 0.5, POS_TOL, f' {POS_TOL} m threshold', va='bottom', ha='right',
                    fontsize=7, color=INK2)
            a2.set_ylabel(r'Median Position Error for $t \geq t_{\mathrm{move}} + 30$ s (m)', fontsize=8, color=INK)
            a2.set_title('(b) Steady-State Position Error', fontsize=9, color=INK)
            handles = [plt.Line2D([], [], marker='o', ls='none', color=col_colour[(m, n_cmp)], label=model_label(m))
                       for m in models]
            handles += [plt.Line2D([], [], color=INK, lw=1.5, label='Median over seeds'),
                        plt.Line2D([], [], marker='x', ls='none', color=INK2, mew=2,
                                   label='Failed run (drawn at top of (a))')]
            a2.legend(handles=handles, fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0))
            fig.suptitle(f'Measurement Model Comparison Across {unit} '
                         f'({n_label(n_cmp)}; one dot per random seed)', fontsize=10, color=INK)
            fig.tight_layout()
            save(fig, f'{test}_model_compare.png')

            fmt = lambda v, f='{:.2f}': '-' if v is None else f.format(v)
            print(f'\n{test}: model comparison at N={n_cmp}, paired by bag and seed '
                  '(conv = s after motion start, rmse = after convergence, med30 = median error from 30 s after motion start)')
            cols = [f'{m} {k}' for m in models for k in ('conv', 'rmse', 'med30')]
            print('| bag | seed | ' + ' | '.join(cols) + ' |')
            print('|---|---|' + '---|' * len(cols))
            for b in bags:
                for seed in sorted({r['seed'] for r in mod if r['bag'] == b}):
                    pair = {r['model']: r for r in mod if r['bag'] == b and r['seed'] == seed}
                    cells = []
                    for m in models:
                        r = pair.get(m)
                        cells += [fmt(r and r['conv_time'], '{:.1f}'), fmt(r and r['rmse_pos']), fmt(med_after(r))]
                    print(f'| {b} | {seed} | ' + ' | '.join(cells) + ' |')

        # 4. Trajectory map per bag piece (moving runs only): true path and the first seed of each
        #    model at the largest N.
        if moving:
            n_top = max(r['N'] for r in sub)
            for b in bags:
                g = sorted((r for r in sub if r['bag'] == b and r['N'] == n_top), key=lambda r: (model_order(r['model']), r['seed']))
                first = {}
                for r in g:
                    first.setdefault(r['model'], r)
                if not first:
                    continue
                one_seed = len({r['seed'] for r in first.values()}) == 1
                fig, ax = plt.subplots(figsize=(9, 6.2))
                tidy(ax)
                truth = next(iter(first.values()))['data']
                for lc, (x, y) in LANDMARKS.items():
                    ax.plot(x, y, 'o', ms=11, color=lc, mec='black', zorder=3, alpha=1 if lc in USED_LANDMARKS else 0.3)
                ax.plot(truth['x_true'], truth['y_true'], color='black', lw=2.2, label='Ground Truth', zorder=2)
                for m, r in first.items():
                    d = r['data']
                    lab = model_label(m) + ('' if one_seed else f' (seed {r["seed"]})')
                    style = ['-', '--', '-.', ':'][list(first).index(m) % 4]
                    ax.plot(d['x_est'], d['y_est'], color=col_colour[(m, n_top)], lw=1.6, ls=style, alpha=0.95, label=lab)
                    if r['conv_from_start'] is not None:
                        k = int(np.searchsorted(d['t'], r['conv_from_start']))
                        ax.plot(d['x_est'][k], d['y_est'][k], '*', color=col_colour[(m, n_top)], ms=14, mec='black', zorder=4)
                handles, _ = ax.get_legend_handles_labels()
                handles += [plt.Line2D([], [], marker='*', ls='none', ms=12, mfc='white', mec='black',
                                       label='First Convergence Point'),
                            plt.Line2D([], [], marker='o', ls='none', ms=9, mfc='#bbbbbb', mec='black',
                                       label=f'Landmark Used by Filter ({len(USED_LANDMARKS)})'),
                            plt.Line2D([], [], marker='o', ls='none', ms=9, mfc='red', mec='black', alpha=0.3,
                                       label='Landmark Not Used (red)')]
                ax.set_aspect('equal')
                ax.set_xlim(-16, 16)
                ax.set_ylim(-12, 13)
                ax.set_xlabel('Map $x$ (m)', fontsize=8, color=INK)
                ax.set_ylabel('Map $y$ (m)', fontsize=8, color=INK)
                seed_txt = f', Seed {next(iter(first.values()))["seed"]}' if one_seed else ''
                ax.set_title(f'Estimated vs. Ground-Truth Trajectory: {bag_label(b, bags)} ({n_label(n_top)}{seed_txt})',
                             fontsize=10, color=INK)
                ax.legend(handles=handles, fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.02, 1.0))
                fig.tight_layout()
                save(fig, f'{test}_{b}_trajectory.png')

        # 5. Static runs (robot never moves): success against N with the fit
        #    success = 1 - exp(-N / N0)  ("is there at least one particle near the truth").
        #    GRID_EXCLUDE="P4" python3 summarize.py ...  leaves start points out of this fit.
        if not moving:
            exclude = os.environ.get('GRID_EXCLUDE', '').split()
            grid = defaultdict(list)
            for r in sub:
                if r['bag'] not in exclude:
                    grid[(r['model'], r['N'])].append(bool(r['success']))
            pooled = [b for b in bags if b not in exclude]
            if len({n for _, n in grid}) > 1:
                fig, ax = plt.subplots(figsize=(7, 4.2))
                tidy(ax)
                fit_models = sorted({m for m, _ in grid}, key=model_order)
                all_ns = sorted({n for _, n in grid})
                xmax = max(all_ns)
                for m in fit_models:
                    ns = sorted(n for mm, n in grid if mm == m)
                    k = np.array([sum(grid[(m, n)]) for n in ns], float)
                    tot = np.array([len(grid[(m, n)]) for n in ns], float)
                    pts = f'{model_label(m, short=True)} (poses {", ".join(pooled)}; {n_seeds} seeds each)'
                    if len(fit_models) == 1:   # one model: points coloured by N like the other figures
                        ax.scatter(ns, k / tot, c=[col_colour[(m, n)] for n in ns], s=60, zorder=2, edgecolors='white',
                                   linewidths=0.8, label=pts)
                    else:
                        ax.plot(ns, k / tot, 'o', color=colour[m], ms=7, label=pts)
                    for n, kk, tt in zip(ns, k, tot):
                        ax.annotate(f'{int(kk)}/{int(tt)}', (n, kk / tt), textcoords='offset points',
                                    xytext=(5, 5), fontsize=7, color=INK2)
                    nn = np.array(ns, float)
                    def loglik(n0):
                        pr = np.clip(1 - np.exp(-nn / n0), 1e-9, 1 - 1e-9)
                        return np.sum(k * np.log(pr) + (tot - k) * np.log(1 - pr))
                    cand = np.logspace(2, 7, 500)
                    n0 = cand[int(np.argmax([loglik(v) for v in cand]))]
                    n90 = np.log(10) * n0                      # 1 - exp(-N/N0) = 0.9
                    fit_col = '#777777' if len(fit_models) == 1 else colour[m]
                    xs = np.logspace(np.log10(min(ns)), np.log10(max(ns)), 100)
                    ax.plot(xs, 1 - np.exp(-xs / n0), '-', color=fit_col, lw=1.5, alpha=0.8,
                            label=f'Poisson capture fit: $1 - e^{{-N/N_0}}$, $N_0$ = {n0:,.0f}')
                    if n90 > max(ns):                          # dashed: beyond the tested counts
                        xe = np.logspace(np.log10(max(ns)), np.log10(n90), 50)
                        ax.plot(xe, 1 - np.exp(-xe / n0), '--', color=fit_col, lw=1.2, alpha=0.8,
                                label='fit extrapolated beyond tested $N$')
                    ax.plot([n90], [0.9], 'D', color=fit_col, ms=5, zorder=3)
                    ax.annotate(f'$N_{{90\\%}}$ = $N_0 \\ln 10$ ≈ {n90 / 1000:,.0f}k', (n90, 0.9),
                                textcoords='offset points', xytext=(-6, 5), ha='right', va='bottom', fontsize=7, color=INK2)
                    xmax = max(xmax, n90)
                    print(f'{test} {m}: fitted N0 = {n0:,.0f}   ->  90% success needs N ~ {n90:,.0f}')
                ax.axhline(0.9, ls=':', color='#bbbbbb', lw=0.8, zorder=0)
                ticks = all_ns + ([int(round(xmax, -3))] if xmax > max(all_ns) * 1.05 else [])
                n_ticks(ax, ticks)
                ax.set_ylabel('Success Rate', fontsize=8, color=INK)
                ax.set_ylim(-0.05, 1.08)
                ax.set_title(f'{kind}: Success Rate vs. Particle Count'
                             + (f'\n(pose {", ".join(exclude)} excluded)' if exclude else ''), fontsize=10, color=INK)
                ax.legend(fontsize=7.5, frameon=False, loc='upper left')
                fig.tight_layout()
                save(fig, f'{test}_success_vs_N.png')

    print(f'\n{len(runs)} runs -> {root}/summary_runs.csv, summary_table.csv, plots/')


if __name__ == '__main__':
    main(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/results'))
