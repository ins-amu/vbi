"""Noise of the C++ models in forked worker processes."""
import importlib
import multiprocessing

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="the fork start method is not available",
)

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])

# module, class, extension class, parameters, output
MODELS = [
    ("vep", "VEP_sde", "_VEP", dict(t_end=1.0), "x"),
    ("km", "KM_sde", "_KM_sde", dict(t_end=1.0, omega=np.ones(2)), "x"),
    ("mpr", "MPR_sde", "_MPR_sde", dict(t_end=100.0, RECORD_RV=True, RECORD_BOLD=False), "rv_d"),
    ("jansen_rit", "JR_sde", "_JR_sde", dict(t_end=20.0, t_transition=0.0), "x"),
    ("jansen_rit", "JR_sdde", "_JR_sdde", dict(t_end=20.0, t_transition=0.0, delays=WEIGHTS), "x"),
]


def simulate(module, cls, params, output):
    model = getattr(importlib.import_module(f"vbi.models.cpp.{module}"), cls)
    return np.array(model(dict(weights=WEIGHTS, seed=1, noise_seed=0, **params)).run()[output])


def simulate_in_forked_worker(*args):
    with multiprocessing.get_context("fork").Pool(1) as pool:
        return pool.apply_async(simulate, args).get(timeout=60)


@pytest.mark.parametrize("module, cls, extension, params, output", MODELS)
def test_forked_workers_draw_different_noise(module, cls, extension, params, output):
    if not hasattr(pytest.importorskip(f"vbi.models.cpp.{module}"), extension):
        pytest.skip("C++ extension is not built")
    # seed=1 fixes the initial state, so only the noise can differ
    args = (module, cls, params, output)
    simulate(*args)  # the generator now exists in the parent process
    first = simulate_in_forked_worker(*args)
    second = simulate_in_forked_worker(*args)
    parent = simulate(*args)
    assert np.isfinite(first).all()
    assert not np.array_equal(first, second)
    assert not np.array_equal(first, parent)
