"""
Tests for the Wong-Wang excitatory-inhibitory model (Numba and CuPy).

The CuPy model runs on NumPy with ``engine="cpu"``, so no GPU is needed.
"""

import numpy as np
import pytest

from vbi.models.cupy.ww import WW_sde as WW_cupy
from vbi.models.numba.ww import WW_sde as WW_numba
from vbi.models.numba.ww import f_ww

BACKENDS = ["numba", "cupy"]
WEIGHTS = np.array([[0.0, 0.3, 0.1], [0.5, 0.0, 0.2], [0.4, 0.7, 0.0]])

# Steady state of an isolated node with the parameters of Deco et al. (2014)
S_EXC_STEADY = 0.16476


def vector_field(backend, state, weights, output, **par):
    """Return dS/dt of the noise-free model for a state of shape (2 * nn,)."""
    if backend == "numba":
        model = WW_numba({"weights": weights, "output": str(output), **par})
        return f_ww(state, 0.0, model.P)

    model = WW_cupy(
        {"weights": weights, "dtype": "float64", "output": str(output), **par}
    )
    model.prepare_input()
    return model.f_ww(state[:, None])[:, 0]


def reference_vector_field(state, weights, G_exc):
    """Equations of docs/models.rst, written independently of the backends."""

    def rate(current, a, b, d):
        u = a * current - b
        return u / (1.0 - np.exp(-d * u))

    S_exc, S_inh = np.split(state, 2)
    I_exc = 0.382 + 1.4 * 0.15 * S_exc + G_exc * 0.15 * weights @ S_exc - S_inh
    I_inh = 0.7 * 0.382 + 0.15 * S_exc - S_inh
    r_exc = rate(I_exc, 310.0, 125.0, 0.16)
    r_inh = rate(I_inh, 615.0, 177.0, 0.087)
    dS_exc = -S_exc / 100.0 + (1.0 - S_exc) * 0.641e-3 * r_exc
    dS_inh = -S_inh / 10.0 + 1e-3 * r_inh
    return np.concatenate([dS_exc, dS_inh])


@pytest.mark.parametrize("backend", BACKENDS)
def test_vector_field_matches_equations(backend, tmp_path):
    rng = np.random.default_rng(0)
    for state in rng.uniform(0.0, 1.0, size=(20, 6)):
        np.testing.assert_allclose(
            vector_field(backend, state, WEIGHTS, tmp_path, G_exc=0.8),
            reference_vector_field(state, WEIGHTS, G_exc=0.8),
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_local_excitation_drives_inhibition(backend, tmp_path):
    low = np.array([0.2, 0.2, 0.2, 0.1, 0.1, 0.1])
    high = np.array([0.6, 0.6, 0.6, 0.1, 0.1, 0.1])
    dS_low = vector_field(backend, low, WEIGHTS, tmp_path)
    dS_high = vector_field(backend, high, WEIGHTS, tmp_path)
    assert np.all(dS_high[3:] > dS_low[3:])


@pytest.mark.parametrize("backend", BACKENDS)
def test_isolated_node_steady_state(backend, tmp_path):
    par = {
        "weights": np.zeros((1, 1)),
        "t_end": 3000.0,
        "dt": 0.5,
        "seed": 1,
        "RECORD_S": True,
        "output": str(tmp_path),
    }
    model = WW_numba(par) if backend == "numba" else WW_cupy(par)
    S_exc = model.run(verbose=False)["S"]
    np.testing.assert_allclose(S_exc[-1].item(), S_EXC_STEADY, atol=1e-4)
