#!/usr/bin/env python3
"""Build a range-conditioned empirical measurement LUT from Test 0 CSVs.

Place next to analyze_measurement.py (reuses its data validation).
Only independent calibration recordings may be used for fitting.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from analyze_measurement import read_data, EDGES, LABELS, wrap


def residual_edges(values, width, sigma, periodic=False):
    """Common residual grid across all range bins; retain all samples."""
    padding = max(1, int(np.ceil(4 * sigma)))
    low = (np.floor(min(0., values.min()) / width) - padding) * width
    high = (np.ceil(max(0., values.max()) / width) + padding) * width
    # Angular errors are wrapped to [-pi, pi); never extend past that domain.
    if periodic:
        low, high = max(low, -np.pi), min(high, np.pi)
    n = max(1, int(np.ceil((high - low) / width - 1e-10)))
    if n > 20000:
        raise ValueError('Residual grid exceeds 20000 bins; inspect extreme values or increase bin width.')
    return np.linspace(low, high, n + 1)


def build_pdf(values, edges, sigma, periodic=False):
    counts, _ = np.histogram(values, bins=edges)
    if counts.sum() != len(values) or len(values) == 0:
        raise ValueError('Empty histogram or samples outside residual grid')
    if sigma > 0:
        mode = 'wrap' if periodic and np.isclose(edges[0], -np.pi) and np.isclose(edges[-1], np.pi) else 'constant'
        mass = gaussian_filter1d(counts.astype(float), sigma=sigma, mode=mode)
    else:
        mass = counts.astype(float)
    return mass / (mass.sum() * np.diff(edges)), counts


def verify_pdf(pdf, edges):
    integrals = np.sum(pdf * np.diff(edges)[None, :], axis=1)
    if not np.all(np.isfinite(pdf)) or np.any(pdf < 0) or not np.allclose(integrals, 1., atol=1e-10, rtol=0):
        raise ValueError('Invalid PDF or normalization failure')
    return integrals


def plot_comparison(data, validation, col, unit, edges, pdf, output):
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), layout='constrained')
    for i, ax in enumerate(axes.flat):
        x = data.loc[data.distance_bin == i, col].to_numpy()
        counts = np.histogram(x, bins=edges)[0]
        ax.stairs(counts / (len(x) * np.diff(edges)), edges, fill=True, alpha=.35, label='Calibration data')
        ax.stairs(pdf[i], edges, lw=1.8, label='Smoothed LUT')
        subtitle = ''
        if validation is not None:
            y = validation.loc[validation.distance_bin == i, col].to_numpy()
            if len(y):
                hc = np.histogram(y, bins=edges)[0]
                ax.stairs(hc / (len(y) * np.diff(edges)), edges, linestyle='--', label='Held-out data')
                subtitle = f'; validation n={len(y)}, outside={len(y)-hc.sum()}'
            else:
                subtitle = '; no validation samples'
        ax.set_title(f'{LABELS[i]}: n={len(x)}{subtitle}', fontsize=10)
        ax.set_xlabel(f'Residual ({unit})'); ax.set_ylabel('Density')
        ax.axvline(0, color='gray', linestyle=':', linewidth=.8)
        ax.legend(fontsize=8)
    fig.suptitle(f'{col.replace("_", " ").title()}: histogram vs empirical LUT')
    fig.savefig(output, dpi=150)
    plt.close(fig)


def plot_heatmap(edges, pdf, unit, output):
    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    mesh = ax.pcolormesh(edges, EDGES, pdf, shading='flat')
    ax.set(xlabel=f'Residual ({unit})', ylabel='True range (m)', yticks=EDGES)
    fig.colorbar(mesh, ax=ax, label=f'Probability density (1/{unit})')
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv', nargs='+', help='Independent calibration CSVs or one merged/cleaned CSV')
    p.add_argument('--validation', nargs='+', help='Optional independent held-out calibration CSVs')
    p.add_argument('--out', default='empirical_lut.npz', help='Output NPZ path')
    p.add_argument('--range-bin-width', type=float, default=.05)
    p.add_argument('--bearing-bin-width', type=float, default=.005)
    p.add_argument('--smooth-sigma', type=float, default=1.)
    p.add_argument('--min-samples', type=int, default=100)
    args = p.parse_args()
    if (not np.all(np.isfinite([args.range_bin_width, args.bearing_bin_width, args.smooth_sigma]))
            or args.range_bin_width <= 0 or args.bearing_bin_width <= 0
            or args.smooth_sigma < 0 or args.min_samples < 1):
        p.error('Bin widths and minimum samples must be positive; smoothing must be nonnegative.')
    output = Path(args.out).expanduser()
    if output.suffix != '.npz':
        p.error('--out must end in .npz')
    data = read_data(args.csv)
    data['bearing_error'] = wrap(data['bearing_error'].to_numpy())
    counts = np.bincount(data.distance_bin.to_numpy(), minlength=8)
    print('\nCalibration coverage:')
    for i, count in enumerate(counts):
        print(f'  {LABELS[i]}: {count:6d} samples')
    if np.any(counts < args.min_samples):
        missing = [LABELS[i] for i in range(8) if counts[i] < args.min_samples]
        raise SystemExit(f'Insufficient coverage for {missing}. Collect more data; no LUT written. (An existing output, if any, is unchanged.)')
    validation = None
    if args.validation:
        validation = read_data(args.validation)
        validation['bearing_error'] = wrap(validation['bearing_error'].to_numpy())
        overlap = set(data.recording_id) & set(validation.recording_id)
        if overlap:
            raise ValueError(f'Training and validation recording IDs overlap: {sorted(overlap)}')
    tables = {}
    for prefix, width in [('range', args.range_bin_width), ('bearing', args.bearing_bin_width)]:
        col = prefix + '_error'
        periodic = prefix == 'bearing'
        edges = residual_edges(data[col].to_numpy(), width, args.smooth_sigma, periodic)
        rows, raw_counts = [], []
        for i in range(8):
            pdf, hist = build_pdf(data.loc[data.distance_bin == i, col].to_numpy(), edges, args.smooth_sigma, periodic)
            rows.append(pdf); raw_counts.append(hist)
        pdf = np.stack(rows)
        integrals = verify_pdf(pdf, edges)
        tables[prefix] = (edges, pdf, np.stack(raw_counts), integrals)
        print(f'{prefix.title()} PDF shape: {pdf.shape}; actual bin width: {np.diff(edges)[0]:.8g}')
        print(f'{prefix.title()} PDF integrals: {integrals}')
    re, rp, rc, ri = tables['range']
    be, bp, bc, bi = tables['bearing']
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output,
        version=np.int64(1), conditioning='predicted_range',
        residual_convention='observed_minus_predicted',
        distance_edges=EDGES, range_error_edges=re, bearing_error_edges=be,
        range_pdf=rp, bearing_pdf=bp, sample_counts=counts,
        range_hist_counts=rc, bearing_hist_counts=bc,
        smooth_sigma=np.float64(args.smooth_sigma),
        colors=np.asarray(sorted(data.color.unique()), dtype=str),
        recording_ids=np.asarray(sorted(data.recording_id.astype(str).unique()), dtype=str))
    diag = output.parent / (output.stem + '_diagnostics')
    diag.mkdir(exist_ok=True)
    pd.DataFrame({'distance_bin': LABELS, 'n': counts, 'range_integral': ri,
                  'bearing_integral': bi}).to_csv(diag/'normalization.csv', index=False)
    for prefix, unit in [('range','m'), ('bearing','rad')]:
        edges, pdf, _, _ = tables[prefix]
        plot_comparison(data, validation, prefix+'_error', unit, edges, pdf, diag/f'{prefix}_lut_vs_data.png')
        plot_heatmap(edges, pdf, unit, diag/f'{prefix}_lut_heatmap.png')
    print(f'\nSaved {output.resolve()}')
    print(f'Diagnostics: {diag.resolve()}')
    print('All 16 PDF rows passed normalization. LUT is calibrated only for predicted ranges 1–9 m.')
    print('Runtime outlier/fallback scoring belongs in likelihood.py, not this table.')


if __name__ == '__main__':
    main()
