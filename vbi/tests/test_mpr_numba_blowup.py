"""Numba MPR runs in which v spikes, see issue 92."""
import numpy as np

from vbi.models.numba.mpr import MPR_sde


def run(iapp, seed, **kwargs):
    weights = (np.ones((30, 30)) - np.eye(30)) / 29
    return MPR_sde(dict(weights=weights, iapp=iapp, seed=seed, **kwargs)).run()


def test_spike_stays_finite():
    out = run(iapp=3.0, seed=69)
    assert np.isfinite(out["rv_d"]).all()
    assert np.isfinite(out["bold_d"]).all()
