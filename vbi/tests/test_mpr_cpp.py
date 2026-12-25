import numpy as np
import pytest

from vbi.models.numba.mpr import MPR_sde as MPR_numba

pytest.importorskip("vbi.models.cpp._src.mpr_sde", reason="C++ MPR module not compiled")
from vbi.models.cpp.mpr import BoldParams, MPR_sde

BOLD = {
    "kappa": 0.7, "gamma": 0.5, "tau": 1.0, "alpha": 0.35, "epsilon": 0.36,
    "Eo": 0.42, "TE": 0.05, "vo": 0.09, "r0": 26.0, "theta0": 41.0,
}


def test_bold_constants_follow_the_parameters():
    bp = BoldParams(BOLD).get_params()
    assert bp.K1 == pytest.approx(4.3 * 41.0 * 0.42 * 0.05)
    assert bp.K2 == pytest.approx(0.36 * 26.0 * 0.42 * 0.05)
    assert bp.K3 == pytest.approx(1 - 0.36)
    assert bp.ialpha == pytest.approx(1 / 0.35)


def test_bold_matches_numba():
    par = {
        "weights": np.array([[0.0, 1.0], [1.0, 0.0]]), "G": 0.5, "J": 14.5, "eta": np.array([-4.6, -4.6]),
        "tau": 1.0, "delta": 0.7, "iapp": 0.0, "noise_amp": 0.0, "tr": 500.0, "t_end": 20000.0,
    }
    cpp = MPR_sde({**par, "seed": 1}, parbold=BOLD)
    cpp.set_initial_state()

    numba = MPR_numba(par)
    for name, value in BOLD.items():
        setattr(numba.B, name, value)

    bold_cpp = cpp.run()["bold_d"]  # without the sample at t = 0
    bold_numba = numba.run(x0=cpp.initial_state.copy())["bold_d"][1:]
    assert len(bold_cpp) > 30
    np.testing.assert_allclose(bold_cpp, bold_numba, atol=1e-6)
