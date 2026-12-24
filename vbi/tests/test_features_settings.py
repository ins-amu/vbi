import pytest

from vbi.feature_extraction.features_settings import get_features_by_tag


def test_get_features_by_tag():
    assert get_features_by_tag().keys() >= get_features_by_tag("fmri").keys() > set()
    with pytest.raises(SystemExit):
        get_features_by_tag("not-a-tag")
