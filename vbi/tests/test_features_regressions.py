"""Regression tests for bugs fixed in vbi.feature_extraction.features."""
import numpy as np
import pytest

from vbi.feature_extraction import features as F
from vbi.feature_extraction.features_utils import wavelet


@pytest.fixture
def ts():
    return np.random.default_rng(0).normal(size=(4, 256))


def test_skewness_uses_indices(ts):
    values, labels = F.calc_skewness(ts, indices=[2])
    np.testing.assert_allclose(values, F.calc_skewness(ts)[0][[2]])
    assert labels == ["skewness_0"]


@pytest.mark.parametrize("extract_phase", [False, True])
def test_kop_applies_indices_once(ts, extract_phase):
    value, _ = F.kop(ts, indices=[1, 3], extract_phase=extract_phase)
    expected, _ = F.kop(ts[[1, 3]], extract_phase=extract_phase)
    np.testing.assert_allclose(value, expected)


def test_fc_sum_masks_are_independent(ts):
    first, second = np.zeros((4, 4)), np.zeros((4, 4))
    first[:2, :2] = 1
    second[2:, 2:] = 1
    values, labels = F.fc_sum(ts, masks={"first": first, "second": second})
    fc = np.abs(np.corrcoef(ts))
    np.testing.assert_allclose(values, [2 * fc[0, 1], 2 * fc[2, 3]])
    assert labels == ["fc_sum_first", "fc_sum_second"]


def test_entropy_bin_is_computed_per_region():
    # Region 0 is constant (no entropy); region 1 has 4 equally likely values: 2 / log2(8).
    ts = np.array([[1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 0, 1, 2, 3]])
    values, _ = F.calc_entropy_bin(ts)
    np.testing.assert_allclose(values, [0, 2 / 3])


@pytest.mark.parametrize("prob", ["kde", "gauss"])
def test_entropy_bin_density_estimators(ts, prob):
    values, _ = F.calc_entropy_bin(ts, prob=prob)
    expected = [F.calc_entropy_bin(row, prob=prob)[0][0] for row in ts]
    np.testing.assert_allclose(values, expected)
    assert len(set(values)) == len(ts)


def test_spectrum_moments_avg(ts):
    values, labels = F.spectrum_moments(ts, fs=100, avg=True, moments=[2, 3])
    _, psd = F.calc_fft(ts - ts.mean(axis=1, keepdims=True), 100)
    np.testing.assert_allclose(values, [F.moment(psd.mean(axis=0), i) for i in (2, 3)])
    assert labels == ["spectrum_moment_2_0", "spectrum_moment_3_0"]


WAVELET_FEATURES = ["wavelet_abs_mean", "wavelet_std", "wavelet_energy"]


def test_wavelet_matches_old_scipy():
    # reference: scipy.signal.cwt(x, scipy.signal.ricker, [1, 3]) in SciPy 1.14.1
    x = np.array([0.0, 1.0, 3.0, 2.0, -1.0, 0.0, 4.0, 1.0])
    expected = [
        [-0.994857, -0.860649, 1.792352, 2.784917, -1.503532, -3.507507, 1.832072, 3.02767],
        [0.472682, 1.782228, 2.475247, 2.034393, 1.923477, 1.849402, 1.86207, 2.109388],
    ]
    np.testing.assert_allclose(wavelet(x, widths=[1, 3]), expected, atol=1e-6)


@pytest.mark.parametrize("name", WAVELET_FEATURES)
def test_wavelet_defaults(ts, name):
    values, labels = getattr(F, name)(ts)
    assert len(values) == len(labels) == 4 * 9
    assert np.isfinite(values).all()


@pytest.mark.parametrize("name", WAVELET_FEATURES)
def test_wavelet_has_one_label_per_value(ts, name, monkeypatch):
    # Stand-in transform: scipy.signal.cwt no longer exists in recent SciPy.
    monkeypatch.setattr(F, "wavelet", lambda x, function, widths: np.outer(widths, x))
    values, labels = getattr(F, name)(ts, function="unused", widths=np.arange(1, 4))
    assert len(values) == 4 * 3
    assert labels == [f"{name}_n{i}_w{j}" for i in range(4) for j in range(3)]


@pytest.mark.parametrize("name", WAVELET_FEATURES + ["spectrum_moments"])
def test_invalid_input_returns_nan(name):
    ts = np.array([[1.0, np.nan, 3.0], [4.0, 5.0, 6.0]])
    kwargs = {"fs": 1.0} if name == "spectrum_moments" else {"function": "unused"}
    values, labels = getattr(F, name)(ts, **kwargs)
    assert np.isnan(values).all()
    assert len(values) == len(labels) == 1
