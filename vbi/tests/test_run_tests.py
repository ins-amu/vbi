"""Tests for run_tests, the function behind vbi.tests()."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

SAMPLE_TESTS = '''
import unittest
import pytest


class TestUnittestStyle(unittest.TestCase):
    @pytest.mark.short
    def test_short(self):
        pass


@pytest.mark.long
def test_long():
    pass


@pytest.mark.skipif(True, reason="missing optional dependency")
def test_skipped():
    raise RuntimeError
'''


@pytest.fixture
def run_sample(tmp_path):
    """Run a copy of test_suite.py on a small test directory."""
    package = tmp_path / "sample"
    package.mkdir()
    (package / "__init__.py").touch()
    shutil.copy(Path(__file__).with_name("test_suite.py"), package)
    (package / "test_sample.py").write_text(SAMPLE_TESTS)

    def run(extra_test="", category=None):
        (package / "test_extra.py").write_text(extra_test)
        code = (
            "import sys; from sample.test_suite import run_tests; "
            f"sys.exit(run_tests({category!r}))"
        )
        return subprocess.run(
            [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True
        )

    return run


@pytest.mark.short
def test_missing_optional_package_is_skipped(run_sample):
    result = run_sample("import pytest\npytest.importorskip('package_not_installed')\n")
    assert "2 passed, 2 skipped" in result.stdout, result.stderr
    assert result.returncode == 0


@pytest.mark.short
def test_failure_is_reported(run_sample):
    result = run_sample("def test_fails():\n    assert False\n")
    assert "1 failed, 2 passed, 1 skipped" in result.stdout, result.stderr
    assert result.returncode == 1


@pytest.mark.short
@pytest.mark.parametrize("category", ["short", "long"])
def test_category_selects_tests(run_sample, category):
    result = run_sample(category=category)
    assert "1 passed, 2 deselected" in result.stdout, result.stderr
    assert result.returncode == 0
