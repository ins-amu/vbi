import numpy as np
import pytest

pytest.importorskip("vbi.models.cpp._src.mpr_sde", reason="C++ modules not compiled")
from vbi.models.cpp.jansen_rit import JR_sdde, JR_sde
from vbi.models.cpp.km import KM_sde
from vbi.models.cpp.mpr import MPR_sde

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])
MODELS = {
    "mpr": (MPR_sde, 4, "rv_d", {"noise_amp": 0.0, "t_end": 100.0, "RECORD_RV": 1, "RECORD_BOLD": 0}),
    "km": (KM_sde, 2, "x", {"noise_amp": 0.0, "t_end": 1.0, "omega": np.ones(2)}),
    "jr_sde": (JR_sde, 12, "x", {"noise_amp": 0.0, "t_end": 10.0, "t_transition": 1.0}),
    "jr_sdde": (JR_sdde, 12, "x", {"sigma": 0.0, "t_end": 10.0, "t_transition": 1.0, "delays": np.ones((2, 2))}),
}


@pytest.mark.parametrize("name", MODELS)
def test_initial_state_in_parameters_or_in_run(name, tmp_path):
    model, size, key, par = MODELS[name]
    par = {**par, "weights": WEIGHTS, "output": str(tmp_path)}
    x0 = np.linspace(0.1, 0.5, size)
    from_par = model({**par, "initial_state": x0}).run()[key]
    from_run = model(par).run(x0=x0)[key]
    assert from_par.size > 0
    np.testing.assert_array_equal(from_par, from_run)


def test_km_run_accepts_parameters():
    par = {**MODELS["km"][3], "weights": WEIGHTS}
    x0 = np.array([0.1, 0.5])
    expected = KM_sde({**par, "G": 0.5}).run(x0=x0)["x"]
    np.testing.assert_array_equal(KM_sde(par).run({"G": 0.5}, x0=x0)["x"], expected)
