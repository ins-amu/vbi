import numpy as np
import pytest

from vbi.models.numba.wilson_cowan import WC_sde_numba

pytest.importorskip("vbi.models.cpp._src.wc_ode", reason="C++ Wilson-Cowan module not compiled")
from vbi.models.cpp.wc import WC_ode

WEIGHTS = np.array([[0.0, 1.0], [0.5, 0.0]])
X0 = np.array([0.1, 0.4, 0.2, 0.3])


def last_state(method, dt):
    model = WC_ode({"weights": WEIGHTS, "P": 1.25, "G_exc": 0.5, "method": method, "dt": dt, "t_end": 16.0})
    return model.run(x0=X0)["x"][:, -1]


def test_heun_is_second_order():
    exact = last_state("rk4", 0.125)
    error = [np.abs(last_state("heun", dt) - exact).max() for dt in (1.0, 0.5)]
    assert error[0] / error[1] > 3  # half the step: 4 times less error, only 2 times for Euler


def test_heun_matches_numba():
    par = {"weights": WEIGHTS, "P": 1.25, "dt": 0.5, "t_end": 50.0}
    cpp = WC_ode({**par, "G_exc": 0.5}).run(x0=X0)["x"][:2].T
    numba = WC_sde_numba({**par, "g_e": 0.5}).run(x0=X0.copy())["E"]
    np.testing.assert_allclose(cpp, numba, atol=1e-6)
