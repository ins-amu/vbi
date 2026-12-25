import numpy as np
import pytest

from vbi.models.cupy.km import KM_sde

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])
X0 = np.array([[0.0], [1.0]])
PAR = {"weights": WEIGHTS, "omega": np.ones(2), "noise_amp": 0.0, "t_end": 2.0, "engine": "cpu", "type": np.float64}


def test_matches_exact_solution():
    # Two equal oscillators: tan(d / 2) of the phase difference d decays as exp(-2 G t)
    x = KM_sde(PAR).run(x0=X0, verbose=False)["x"]
    d = x[-1, 1, 0] - x[-1, 0, 0]
    assert np.tan(d / 2) == pytest.approx(np.tan(0.5) * np.exp(-2 * 0.01 * len(x)), rel=1e-3)


def test_run_twice_gives_the_same_result():
    model = KM_sde({**PAR, "weights": np.array([[0.0, 1.0], [0.2, 0.0]])})
    first = model.run(x0=X0, verbose=False)["x"]
    np.testing.assert_array_equal(model.run(x0=X0, verbose=False)["x"], first)


def test_initial_state():
    assert KM_sde({**PAR, "seed": 1, "num_sim": 3}).run(verbose=False)["x"].shape[1:] == (2, 3)
    from_par = KM_sde({**PAR, "initial_state": X0}).run(verbose=False)["x"]
    np.testing.assert_array_equal(from_par, KM_sde(PAR).run(x0=X0, verbose=False)["x"])
