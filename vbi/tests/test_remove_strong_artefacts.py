import numpy as np
import pytest

from vbi.feature_extraction.features_utils import remove_strong_artefacts


@pytest.mark.parametrize("dtype", [float, int])
def test_input_is_not_changed(dtype):
    ts = np.zeros((1, 100), dtype=dtype)
    ts[0, 5] = 50
    clean = remove_strong_artefacts(ts)
    assert ts[0, 5] == 50
    np.testing.assert_allclose(clean[0, 5], 3 * np.std(ts))
