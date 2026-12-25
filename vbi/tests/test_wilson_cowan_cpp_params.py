import numpy as np
import pytest

from vbi.models.numba.wilson_cowan import WC_sde_numba

pytest.importorskip("vbi.models.cpp._src.wc_ode", reason="C++ Wilson-Cowan module not compiled")
from vbi.models.cpp.wc import WC_ode

PAR = {"weights": np.zeros((2, 2)), "P": 1.25, "t_end": 50.0}
X0 = np.array([0.1, 0.4, 0.2, 0.3])


@pytest.mark.parametrize("name", ["theta_e", "theta_i"])
def test_theta_matches_numba(name):
    cpp = WC_ode({**PAR, name: 1.0, "method": "rk4"}).run(x0=X0)["x"][:2, -1]
    numba = WC_sde_numba({**PAR, name: 1.0}).run(x0=X0.copy())["E"][-1]
    np.testing.assert_allclose(cpp, numba, atol=1e-4)


def test_run_accepts_parameters():
    expected = WC_ode({**PAR, "P": 0.5}).run(x0=X0)["x"]
    np.testing.assert_array_equal(WC_ode(PAR).run({"P": 0.5}, x0=X0)["x"], expected)
