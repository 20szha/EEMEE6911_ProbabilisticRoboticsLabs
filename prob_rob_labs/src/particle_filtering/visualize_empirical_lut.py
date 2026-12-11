#!/usr/bin/env python3
"""Offline diagnostic for the project's MeasurementLikelihood and measurement.py.
Place next to likelihood.py and measurement.py. No ROS required.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from likelihood import MeasurementLikelihood
from measurement import predict_measurement, measurement_residual


def relative_log(a):
    a = np.asarray(a)
    finite = np.isfinite(a)
    if not finite.any():
        return np.full_like(a, -20.)
    return np.maximum(a - a[finite].max(), -20.)


def grid_plot(ax, x, y, score, title, xlabel, ylabel, reference=None):
    im = ax.pcolormesh(x, y, relative_log(score), shading='auto',
                       vmin=-20, vmax=0, cmap='viridis')
    if np.isfinite(score).any():
        iy, ix = np.unravel_index(np.nanargmax(score), score.shape)
        ax.plot(x[ix], y[iy], 'rx', ms=8, mew=2, label='Grid maximum')
    if reference is not None:
        ax.plot(*reference, 'wo', mfc='none', mew=1.5, ms=9, label='Reference')
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', fontsize=8)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lut', required=True, type=Path)
    p.add_argument('--map', required=True, type=Path)
    p.add_argument('--landmark', default='cyan')
    p.add_argument('--pose', type=float, nargs=3, default=[-4.5, 0., 0.],
                   metavar=('X', 'Y', 'YAW_DEG'))
    p.add_argument('--obs', type=float, nargs=2, metavar=('RANGE_M', 'BEARING_DEG'))
    p.add_argument('--range-floor', type=float, default=0.2)
    p.add_argument('--bearing-floor', type=float, default=0.05)
    p.add_argument('--out', type=Path, default=Path('lut_debug'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    common = dict(sigma_range_floor=args.range_floor, sigma_bearing_floor=args.bearing_floor)
    empirical = MeasurementLikelihood('empirical', args.lut, **common)
    gaussian = MeasurementLikelihood('gaussian', **common)
    models = [('Gaussian', gaussian), ('Empirical', empirical)]
    with np.load(args.lut, allow_pickle=False) as d:
        print('LUT:', args.lut.resolve())
        for k in d.files:
            print(k, d[k].shape, d[k].item() if d[k].ndim == 0 else '')
    with args.map.open() as f:
        landmark = json.load(f)['landmarks'][args.landmark]
    pose = np.array(args.pose, dtype=float)
    pose[2] = np.deg2rad(pose[2])
    truth = predict_measurement(pose[None, :], landmark)[0]
    z = truth.copy() if args.obs is None else np.array([args.obs[0], np.deg2rad(args.obs[1])])
    print('Reference predicted range/bearing (m, deg):', truth[0], np.rad2deg(truth[1]))
    print('Observation (m, deg):', z[0], np.rad2deg(z[1]), '(synthetic)' if args.obs is None else '(provided)')
    print('Reference residual (m, deg):', *(measurement_residual(z, truth)*[1, 180/np.pi]))
    if abs(truth[1]) >= np.pi/2:
        print('WARNING: reference landmark is behind the camera according to the model.')

    # 1: raw PDF rows, with density and conditional bias/width diagnostics.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    for row, (edges, pdf, factor, units) in enumerate([
        (empirical.range_error_edges, empirical.range_pdf, 1., 'm'),
        (empirical.bearing_error_edges, empirical.bearing_pdf, 180/np.pi, 'deg')]):
        centers = (edges[1:] + edges[:-1])/2
        mass = pdf * np.diff(edges)
        mean = (mass * centers).sum(axis=1)
        # Within-bin uniform second moment, not just center approximation.
        var = (mass * ((centers - mean[:, None])**2 + np.diff(edges)**2/12)).sum(axis=1)
        mode = centers[np.argmax(pdf, axis=1)]
        distance_centers = (empirical.distance_edges[1:] + empirical.distance_edges[:-1])/2
        log_density = np.log10(np.maximum(pdf/factor, (pdf/factor).max()*1e-8))
        ax = axes[row, 0]
        im = ax.pcolormesh(empirical.distance_edges, edges*factor, log_density.T, shading='flat')
        ax.plot(distance_centers, mode*factor, 'wx', label='Mode (bin center)')
        ax.axhline(0, color='white', ls='--', lw=1)
        ax.set(xlabel='Predicted range (m)', ylabel=f'Residual ({units})', title=f'Raw PDF: {units}')
        ax.legend(fontsize=8)
        fig.colorbar(im, ax=ax, label='log10 density per '+units)
        ax = axes[row, 1]
        ax.errorbar(distance_centers, mean*factor, yerr=np.sqrt(var)*factor, fmt='o-', capsize=3, label='Mean ± 1 SD')
        ax.plot(distance_centers, mode*factor, 'x--', label='Mode')
        ax.axhline(0, color='gray', ls='--')
        ax.set(xlabel='Predicted range (m)', ylabel=f'Residual ({units})', title='Conditional bias and width')
        ax.legend()
        for i in range(len(mean)):
            print(f'{units}: {i+1}-{i+2}m mass={mass[i].sum():.6f} mean={mean[i]*factor:.5f} sd={np.sqrt(var[i])*factor:.5f} mode={mode[i]*factor:.5f} zero_mass_bins={np.mean(pdf[i]==0):.1%}')
    fig.savefig(args.out/'01_raw_lut.png', dpi=150)
    plt.close(fig)

    # 2: forward score evaluated on a predicted measurement grid.
    rr = np.linspace(0.2, max(15., z[0]+2), 1000)
    bb = np.linspace(-90, 90, 1801)
    R, B = np.meshgrid(rr, np.deg2rad(bb))
    pred = np.column_stack((R.ravel(), B.ravel()))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (name, model) in zip(axes, models):
        score = model.score(z, pred).reshape(R.shape)
        im = grid_plot(ax, rr, bb, score, name, 'Predicted range (m)', 'Predicted bearing (deg)', (truth[0], np.rad2deg(truth[1])))
        for boundary in empirical.distance_edges:
            ax.axvline(boundary, color='white', alpha=.25, lw=.7)
        if np.isfinite(score).any():
            iy, ix = np.unravel_index(np.nanargmax(score), score.shape)
            print(f'{name} measurement grid maximum: r={rr[ix]:.4f}, b={bb[iy]:.3f} deg; logL={score[iy,ix]:.4f}; reference logL={model.score(z, truth[None,:])[0]:.4f}')
        fig.colorbar(im, ax=ax, label='log L - max(log L)')
    fig.savefig(args.out/'02_measurement_likelihood.png', dpi=150)
    plt.close(fig)

    # 3: map slice at known yaw, and yaw slice at known position.
    lx, ly = (landmark['position'][k] for k in ('x', 'y'))
    xx = np.linspace(min(-15, pose[0]-1, lx-1), max(15, pose[0]+1, lx+1), 501)
    yy = np.linspace(min(-15, pose[1]-1, ly-1), max(15, pose[1]+1, ly+1), 501)
    X, Y = np.meshgrid(xx, yy)
    poses = np.column_stack((X.ravel(), Y.ravel(), np.full(X.size, pose[2])))
    pred_xy = predict_measurement(poses, landmark)
    yaw_deg = np.linspace(-180, 180, 3601)
    yaw_poses = np.column_stack((np.full(yaw_deg.size, pose[0]), np.full(yaw_deg.size, pose[1]), np.deg2rad(yaw_deg)))
    pred_yaw = predict_measurement(yaw_poses, landmark)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for col, (name, model) in enumerate(models):
        ax = axes[0, col]
        score = model.score(z, pred_xy).reshape(X.shape)
        im = grid_plot(ax, xx, yy, score, f'{name}: yaw fixed', 'Map x (m)', 'Map y (m)', tuple(pose[:2]))
        ax.plot(lx, ly, marker='*', color='orange', ms=12, label='Landmark')
        ax.quiver(pose[0], pose[1], np.cos(pose[2]), np.sin(pose[2]), color='white', angles='xy', scale_units='xy', scale=0.7)
        ax.set_aspect('equal')
        ax.legend(fontsize=8)
        fig.colorbar(im, ax=ax, label='log L - max(log L)')
        ax = axes[1, col]
        yaw_score = model.score(z, pred_yaw)
        ax.plot(yaw_deg, relative_log(yaw_score))
        ax.axvline(np.rad2deg(pose[2]), color='gray', ls='--', label='Reference yaw')
        if np.isfinite(yaw_score).any():
            i = np.nanargmax(yaw_score)
            ax.axvline(yaw_deg[i], color='red', ls=':', label='Grid maximum')
            print(f'{name} yaw maximum at reference x,y: {yaw_deg[i]:.3f} deg')
        ax.set(xlabel='Robot yaw (deg)', ylabel='log L - max(log L)', title=f'{name}: x,y fixed')
        ax.legend()
    fig.savefig(args.out/'03_pose_likelihood.png', dpi=150)
    plt.close(fig)
    print('Saved figures to', args.out.resolve())


if __name__ == '__main__':
    main()
