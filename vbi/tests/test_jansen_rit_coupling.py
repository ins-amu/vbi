"""
Tests for the long-range coupling of the Jansen-Rit model.

Each region sends its firing rate, so the coupling is the weighted sum of
sigmoids, ``sum_j w_ij * S(y1_j - y2_j)`` (see docs/models.rst). The CuPy model
runs on NumPy with ``engine="cpu"``, so no GPU is needed.
"""

import numpy as np
import pytest

from vbi.models.cupy.jansen_rit import JR_sde as JR_cupy
from vbi.models.numba.jansen_rit import JR_sde as JR_numba
from vbi.models.numba.jansen_rit import f_jr

try:
    from vbi.models.cpp._src.jr_sde import JR_sde as _JR_sde  # noqa: F401
    from vbi.models.cpp.jansen_rit import JR_sde as JR_cpp

    CPP_AVAILABLE = True
except ImportError:
    CPP_AVAILABLE = False

BACKENDS = ["numba", "cupy"]
WEIGHTS = np.array([[0.0, 0.3, 0.1], [0.5, 0.0, 0.2], [0.4, 0.7, 0.0]])
G = 1.5


def vector_field(backend, state, weights):
    """Return dx/dt of the noise-free model for a state of shape (6 * nn,)."""
    if backend == "numba":
        model = JR_numba({"weights": weights, "G": G})
        return f_jr(state, 0.0, model.P)

    model = JR_cupy({"weights": weights, "G": G, "dtype": "float64"})
    model.prepare_input()
    return np.asarray(model.f_sys(state[:, None], 0.0))[:, 0]


def reference_coupling(state, weights):
    """Coupling term of docs/models.rst, with the default parameters."""
    y1, y2 = state.reshape(6, -1)[1:3]
    rate = 0.005 / (1.0 + np.exp(0.56 * (6.0 - (y1 - y2))))
    return 3.25 * 0.1 * G * weights @ rate


@pytest.mark.parametrize("backend", BACKENDS)
def test_coupling_is_weighted_sum_of_firing_rates(backend):
    rng = np.random.default_rng(0)
    for state in rng.uniform(-10.0, 10.0, size=(20, 18)):
        coupled = vector_field(backend, state, WEIGHTS)
        isolated = vector_field(backend, state, np.zeros_like(WEIGHTS))
        expected = np.zeros(18)
        expected[12:15] = reference_coupling(state, WEIGHTS)
        np.testing.assert_allclose(coupled - isolated, expected, atol=1e-12)


@pytest.mark.skipif(not CPP_AVAILABLE, reason="C++ Jansen-Rit module not compiled")
def test_numba_matches_cpp_trajectory(tmp_path):
    x0 = np.random.default_rng(1).uniform(0.0, 0.1, size=18)
    common = {"weights": WEIGHTS, "G": G, "noise_amp": 0.0, "dt": 0.05, "t_end": 500.0}
    x_numba = JR_numba({**common, "t_cut": 0.0}).run(x0=x0)["x"]
    cpp = JR_cpp({**common, "t_transition": 0.0, "output": str(tmp_path)})
    x_cpp = cpp.run(x0=x0)["x"].T
    # C++ records the state before each step, Numba after it
    np.testing.assert_allclose(x_numba[:-1], x_cpp[1:], rtol=0, atol=1e-5)
