"""Vectorized landmark likelihoods for the particle filter.

Uses measurement.py residuals and the version-1 empirical_lut.npz format.
All distances are meters and angles radians. No ROS or ground truth required.
"""
from pathlib import Path
import numpy as np

if __package__:
    from .measurement import measurement_residual
else:
    from measurement import measurement_residual


class MeasurementLikelihood:
    def __init__(self, model='gaussian', lut_path=None,
                 outlier_fraction=0.001, outlier_range_scale=10.0,
                 sigma_range_floor=0.0, sigma_bearing_floor=0.0):
        if model not in ('gaussian', 'empirical'):
            raise ValueError('model must be gaussian or empirical')
        if not (np.isfinite(sigma_range_floor) and sigma_range_floor >= 0 and
                np.isfinite(sigma_bearing_floor) and sigma_bearing_floor >= 0):
            raise ValueError('sigma floors must be finite and nonnegative')
        self.range_floor_var = float(sigma_range_floor) ** 2
        self.bearing_floor_var = float(sigma_bearing_floor) ** 2
        if not np.isfinite(outlier_fraction) or not 0 <= outlier_fraction < 1:
            raise ValueError('outlier_fraction must be in [0, 1)')
        if not np.isfinite(outlier_range_scale) or outlier_range_scale <= 0:
            raise ValueError('outlier_range_scale must be positive')
        self.model = model
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_range_scale = float(outlier_range_scale)
        self.distance_edges = None
        if lut_path is not None:
            self._load_lut(lut_path)
        elif model == 'empirical':
            raise ValueError('empirical model requires lut_path')

    def _load_lut(self, path):
        path = Path(path).expanduser()
        with np.load(path, allow_pickle=False) as lut:
            if int(lut['version'].item()) != 1:
                raise ValueError('Unsupported LUT version')
            if lut['conditioning'].item() != 'predicted_range':
                raise ValueError('Unexpected LUT conditioning')
            if lut['residual_convention'].item() != 'observed_minus_predicted':
                raise ValueError('Unexpected residual convention')
            for key in ('distance_edges', 'range_error_edges',
                        'bearing_error_edges', 'range_pdf', 'bearing_pdf'):
                setattr(self, key, np.asarray(lut[key], dtype=float).copy())
        for edges in (self.distance_edges, self.range_error_edges,
                      self.bearing_error_edges):
            if (edges.ndim != 1 or len(edges) < 2 or
                    not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0)):
                raise ValueError('LUT edges must be finite and strictly increasing')
        if not np.array_equal(self.distance_edges, np.arange(1., 10.)):
            raise ValueError('Expected Step 6 distance edges 1 through 9 m')
        if self.bearing_error_edges[0] < -np.pi or self.bearing_error_edges[-1] > np.pi:
            raise ValueError('Bearing error grid outside [-pi, pi]')
        for pdf, edges in ((self.range_pdf, self.range_error_edges),
                           (self.bearing_pdf, self.bearing_error_edges)):
            if (pdf.shape != (len(self.distance_edges)-1, len(edges)-1) or
                    not np.isfinite(pdf).all() or np.any(pdf < 0)):
                raise ValueError('Invalid LUT PDF shape or values')
            if not np.allclose(np.sum(pdf * np.diff(edges), axis=1), 1., atol=1e-8, rtol=0):
                raise ValueError('LUT PDF rows must integrate to 1')

    @staticmethod
    def gaussian_variances(measured_range):
        """Original EKF values; nearest boundary band outside 1–15 m."""
        if measured_range < 4.0:
            return 0.045547, 0.00001468
        if measured_range < 6.5:
            return 0.197681, 0.00003505
        return 0.693061, 0.00002313

    @staticmethod
    def _prepare(observation, prediction):
        z = np.asarray(observation, dtype=float)
        pred = np.asarray(prediction, dtype=float)
        if z.shape != (2,) or not np.isfinite(z).all() or z[0] <= 0:
            raise ValueError('observation must be finite [positive range, bearing]')
        if pred.ndim != 2 or pred.shape[1] != 2:
            raise ValueError('prediction must have shape (N, 2)')
        valid = np.isfinite(pred).all(axis=1) & (pred[:, 0] > 1e-9)
        errors = np.zeros_like(pred)
        errors[valid] = measurement_residual(z, pred[valid])
        # A detected landmark should be in front of the camera. The common
        # outlier component can still explain an inconsistent observation.
        front = valid & (np.abs(pred[:, 1]) < np.pi / 2)
        return z, pred, errors, valid, front

    def _gaussian_core(self, z, errors):
        vr, vb = self.gaussian_variances(z[0])
        vr += self.range_floor_var
        vb += self.bearing_floor_var
        with np.errstate(over='ignore'):
            return -0.5 * (errors[:, 0]**2 / vr + errors[:, 1]**2 / vb
                           + np.log(vr * vb) + 2*np.log(2*np.pi))

    @staticmethod
    def _bin_index(edges, values):
        """Histogram convention: [left,right), final bin includes right end."""
        inside = np.isfinite(values) & (values >= edges[0]) & (values <= edges[-1])
        idx = np.searchsorted(edges, values, side='right') - 1
        return np.clip(idx, 0, len(edges)-2), inside

    def _empirical_core(self, z, pred, errors):
        if self.distance_edges is None:
            raise ValueError('No empirical LUT loaded')
        i, in_range = self._bin_index(self.distance_edges, pred[:, 0])
        j, in_r = self._bin_index(self.range_error_edges, errors[:, 0])
        k, in_b = self._bin_index(self.bearing_error_edges, errors[:, 1])
        # Beyond the calibrated predicted range, use the same Gaussian core.
        core = self._gaussian_core(z, errors)
        # Inside the calibrated range, use only the empirical model. Zero
        # bins or residuals outside support are explained by the outlier term.
        core[in_range] = -np.inf
        supported = in_range & in_r & in_b
        with np.errstate(divide='ignore'):
            core[supported] = (np.log(self.range_pdf[i[supported], j[supported]])
                               + np.log(self.bearing_pdf[i[supported], k[supported]]))
        return core

    def _finish(self, z, core, valid, front):
        core = np.where(front, core, -np.inf)
        eps = self.outlier_fraction
        if eps:
            # Common state-independent clutter density: exponential measured
            # range on [0,infinity), uniform measured bearing on the circle.
            scale = self.outlier_range_scale
            log_clutter = -np.log(scale) - z[0]/scale - np.log(2*np.pi)
            core = np.logaddexp(np.log1p(-eps) + core, np.log(eps) + log_clutter)
        return np.where(valid, core, -np.inf)

    def gaussian_log_likelihood(self, observation, prediction):
        z, _, errors, valid, front = self._prepare(observation, prediction)
        return self._finish(z, self._gaussian_core(z, errors), valid, front)

    def empirical_log_likelihood(self, observation, prediction):
        z, pred, errors, valid, front = self._prepare(observation, prediction)
        return self._finish(z, self._empirical_core(z, pred, errors), valid, front)

    def score(self, observation, prediction):
        """Return one log-likelihood per particle, not normalized weights."""
        if self.model == 'gaussian':
            return self.gaussian_log_likelihood(observation, prediction)
        return self.empirical_log_likelihood(observation, prediction)


def update_weights(weights, log_likelihood):
    """Optional PF helper. Preserve prior when no particle has finite joint score.

    Returns (new_weights, accepted). If accepted is False, skip correction
    and resampling for this observation and diagnose the cause.
    """
    w = np.asarray(weights, dtype=float)
    ll = np.asarray(log_likelihood, dtype=float)
    if w.ndim != 1 or not len(w) or ll.shape != w.shape:
        raise ValueError('weights and log_likelihood must have matching nonempty (N,) shapes')
    if not np.isfinite(w).all() or np.any(w < 0) or w.max() <= 0:
        raise ValueError('weights must be finite, nonnegative, and not all zero')
    if np.any(np.isnan(ll) | np.isposinf(ll)):
        raise ValueError('log_likelihood contains NaN or +inf')
    prior = w / w.max()
    prior /= prior.sum()
    with np.errstate(divide='ignore'):
        joint = np.log(prior) + ll
    if not np.isfinite(joint).any():
        return prior, False
    scaled = np.exp(joint - np.max(joint))
    return scaled / scaled.sum(), True
