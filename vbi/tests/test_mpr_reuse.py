"""Running the same C++ or CuPy MPR model more than once."""
import numpy as np
import pytest

WEIGHTS = np.array([[0.0, 1.0], [1.0, 0.0]])
TIMES = dict(t_end=1000.0, t_cut=100.0, tr=50.0)


def test_cpp_second_run_matches_first():
    mpr = pytest.importorskip("vbi.models.cpp.mpr")
    if not hasattr(mpr, "_MPR_sde"):
        pytest.skip("C++ extension is not built")
    model = mpr.MPR_sde(dict(weights=WEIGHTS, RECORD_RV=True, RECORD_BOLD=True, noise_seed=42, **TIMES))
    first = model.run()
    second = model.run()
    assert (model.t_end, model.t_cut) == (1000.0, 100.0)
    assert len(first["rv_t"]) > 0 and len(first["bold_t"]) > 0
    for key in ("rv_t", "bold_t"):
        np.testing.assert_array_equal(second[key], first[key])
    for key in ("rv_d", "bold_d"):
        assert second[key].shape == first[key].shape


@pytest.mark.parametrize("eta", [-4.6, [-4.6, -4.5]])
def test_cupy_second_run_covers_same_times(tmp_path, eta):
    mpr = pytest.importorskip("vbi.models.cupy.mpr")
    model = mpr.MPR_sde(
        dict(weights=WEIGHTS, eta=eta, RECORD_RV=True, engine="cpu", seed=42, output=str(tmp_path), **TIMES)
    )
    first = model.run(verbose=False)
    second = model.run(verbose=False)
    assert (model.t_start, model.t_end, model.t_cut) == (0.0, 1000.0, 100.0)
    assert len(first["rv_t"]) > 0 and len(first["fmri_t"]) > 0
    for key in ("rv_t", "fmri_t"):
        np.testing.assert_array_equal(second[key], first[key])
    for key in ("rv_d", "fmri_d"):
        assert second[key].shape == first[key].shape
