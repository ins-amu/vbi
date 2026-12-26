"""Initial state of the CuPy Wong-Wang and Wilson-Cowan models, run on the CPU."""
import numpy as np
import pytest

from vbi.models.cupy.wilson_cowan import WC_sde
from vbi.models.cupy.ww import WW_sde

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])
STATE = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [0.15, 0.25, 0.35]])
# model, name of the excitatory output, parameters
MODELS = {
    "ww": (WW_sde, "S", dict(dt=0.1, t_end=2.0, tr=1.0, RECORD_S=True)),
    "wc": (WC_sde, "E", dict(dt=0.01, t_end=0.2)),
}


@pytest.fixture(params=MODELS)
def simulate(request, tmp_path):
    cls, key, defaults = MODELS[request.param]

    def build(**par):
        return cls({**defaults, "weights": WEIGHTS, "num_sim": 3, "dtype": "float64",
                    "engine": "cpu", "seed": 1, "output": str(tmp_path), **par})

    def run(model, **kwargs):
        return model.run(verbose=False, **kwargs)[key]

    return build, run


@pytest.mark.parametrize("how", ["initial_state", "x0"])
def test_starts_from_given_state(simulate, how):
    build, run = simulate
    state = STATE.copy()
    if how == "initial_state":
        out = run(build(initial_state=state))
    else:
        out = run(build(), x0=state)
    # the first recorded sample is taken after two short steps
    np.testing.assert_allclose(out[0], STATE[:2], atol=0.02)
    np.testing.assert_array_equal(state, STATE)


def test_x0_replaces_initial_state(simulate):
    build, run = simulate
    expected = run(build(initial_state=STATE))
    np.testing.assert_array_equal(run(build(initial_state=STATE[::-1]), x0=STATE), expected)


def test_vector_is_used_for_all_simulations(simulate):
    build, run = simulate
    expected = run(build(initial_state=np.tile(STATE[:, :1], 3)))
    np.testing.assert_array_equal(run(build(initial_state=STATE[:, 0])), expected)
    np.testing.assert_array_equal(run(build(), x0=STATE[:, 0]), expected)


def test_seeded_runs_are_repeatable(simulate):
    build, run = simulate
    noise = "sigma" if "sigma" in build().get_default_parameters() else "noise_amp"
    model = build(initial_state=STATE, **{noise: 0.01})
    first = run(model)
    np.testing.assert_array_equal(run(model), first)
    assert not np.array_equal(first, run(build(initial_state=STATE)))
