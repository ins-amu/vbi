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


def test_same_seed_and_x0_give_same_run():
    model = MPR_sde(dict(weights=np.array([[0.0, 1.0], [1.0, 0.0]]), t_end=100.0, seed=42))
    x0 = np.array([0.1, 0.1, -2.0, -2.0])
    first = model.run(x0=x0)["rv_d"]
    np.testing.assert_array_equal(x0, [0.1, 0.1, -2.0, -2.0])
    np.testing.assert_array_equal(model.run(x0=x0)["rv_d"], first)


def test_seed_given_to_run_is_used():
    par = dict(weights=np.array([[0.0, 1.0], [1.0, 0.0]]), t_end=100.0)
    in_run = MPR_sde(dict(par)).run({"seed": 7})["rv_d"]
    np.testing.assert_array_equal(in_run, MPR_sde(dict(par, seed=7)).run()["rv_d"])
