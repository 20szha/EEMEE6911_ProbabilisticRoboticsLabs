"""Run next to likelihood.py and measurement.py: python3 test_likelihood.py"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from likelihood import MeasurementLikelihood, update_weights


def main():
    z = np.array([4.9, 0.0])
    pred = np.array([[4.9, 0.0], [4.7, 0.02], [4.0, 0.2], [4.9, np.pi], [0., np.nan]])
    g = MeasurementLikelihood('gaussian')
    pure = MeasurementLikelihood('gaussian', outlier_fraction=0)
    raw = pure.score(z, pred)
    vr, vb = 0.197681, 0.00003505
    assert np.isclose(raw[0], -np.log(2*np.pi*np.sqrt(vr*vb)))
    assert raw[0] > raw[1] > raw[2]
    assert np.isneginf(raw[3:]).all()
    assert np.isfinite(g.score(z, pred)[:4]).all()
    assert np.isneginf(g.score(z, pred)[4])
    assert g.gaussian_variances(4.) == (vr, vb)
    assert g.gaussian_variances(6.5) == (0.693061, 0.00002313)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/'lut.npz'
        re = np.array([-1., 0., 0.5, 1.])
        be = np.array([-0.1, 0., 0.1])
        # Deliberate positive bias in row 4 (range 4–5).
        rp = np.tile([0.2, 1.2, 0.4], (8,1))
        rp[4] = [0.8, 0.2, 0.2]
        bp = np.tile([5., 5.], (8,1))
        np.savez(path, version=1, conditioning='predicted_range',
                 residual_convention='observed_minus_predicted',
                 distance_edges=np.arange(1.,10.), range_error_edges=re,
                 bearing_error_edges=be, range_pdf=rp, bearing_pdf=bp)
        e = MeasurementLikelihood('empirical', path)
        ep = MeasurementLikelihood('empirical', path, outlier_fraction=0)
        pp = np.array([[4.7, 0.01], [4.95, 0.01], [5.1, 0.01], [9., 0.], [10., 0.], [0.5, 0.], [4., 1.]])
        ll = ep.score(z, pp)
        assert np.isclose(ll[0], np.log(1.2*5))
        assert np.isclose(ll[1], np.log(0.2*5))
        assert np.isclose(ll[2], np.log(0.8*5))
        assert np.isneginf(ll[3])  # 9m is inside LUT; residual outside support
        assert np.allclose(ll[4:6], pure.score(z, pp)[4:6])
        assert np.isneginf(ll[6])
        assert np.isfinite(e.score(z, pp)).all()
        idx, inside = e._bin_index(e.distance_edges, np.array([0.9,1.,2.,9.,9.1]))
        assert np.array_equal(idx, [0,0,1,7,7])
        assert np.array_equal(inside, [False,True,True,True,False])
        assert e.score(z, np.tile(pp, (1000,1))).shape == (7000,)
        w, ok = update_weights(np.ones(7), e.score(z, pp))
        assert ok and np.isclose(w.sum(),1) and w[0] > w[1]
        w, ok = update_weights([0.8,0.2], [-np.inf,-np.inf])
        assert not ok and np.allclose(w,[.8,.2])
        w, ok = update_weights([.5,.5], [-100000.,-100001.])
        assert ok and np.isclose(w[0],1/(1+np.exp(-1)))
        w, ok = update_weights([0.,1.], [100.,-100.])
        assert ok and np.array_equal(w,[0.,1.])
        # Corrupted probability table must fail fast.
        with np.load(path) as src:
            bad = dict(src)
        bad['range_pdf'] = 2*rp
        np.savez(path, **bad)
        try:
            MeasurementLikelihood('empirical', path)
        except ValueError:
            pass
        else:
            raise AssertionError('Malformed PDF accepted')
    print('All likelihood tests passed.')

if __name__ == '__main__':
    main()
