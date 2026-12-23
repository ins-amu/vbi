"""Running the same Numba MPR model more than once."""
import numpy as np

from vbi.models.numba.mpr import MPR_sde


def test_second_run_matches_first():
    weights = np.array([[0.0, 1.0], [1.0, 0.0]])
    model = MPR_sde(dict(weights=weights, t_end=1000.0, t_cut=100.0, tr=50.0, seed=42))
    first = model.run()
    second = model.run()
    assert model.P.t_end == 1000.0
    assert model.P.t_cut == 100.0
    for key in ("rv_t", "rv_d", "bold_t", "bold_d"):
        np.testing.assert_array_equal(second[key], first[key])
