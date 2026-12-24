"""Noise size in the Numba models when dt or noise_amp is given to run()."""
import numpy as np
import pytest

from vbi.models.numba.jansen_rit import JR_sde
from vbi.models.numba.mpr import MPR_sde

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])
MPR = dict(weights=WEIGHTS, dt=0.01, noise_amp=0.037, t_end=100.0, seed=42, RECORD_BOLD=False)
JR = dict(weights=WEIGHTS, dt=0.01, noise_amp=0.05, t_end=10.0, t_cut=0.0, seed=42)


@pytest.mark.parametrize("model, base, output", [(MPR_sde, MPR, "rv_d"), (JR_sde, JR, "x")])
@pytest.mark.parametrize("change", [{"dt": 0.0025}, {"noise_amp": 0.0}, {"noise_amp": 0.2}])
def test_run_parameters_match_constructor(model, base, output, change):
    expected = model({**base, **change}).run()[output]
    actual = model(dict(base)).run(change)[output]
    np.testing.assert_allclose(actual, expected)


def test_jansen_rit_keeps_sigma_given_to_run():
    model = JR_sde(dict(JR))
    model.run({"dt": 0.0025, "sigma": 0.5})
    assert model.P.sigma == 0.5
