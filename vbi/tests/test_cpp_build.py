"""Test that a regular build of the C++ models contains the files written by SWIG."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = Path("vbi", "models", "cpp", "_src")


@pytest.mark.skipif(sys.platform == "win32", reason="no C++ extensions on Windows")
@pytest.mark.skipif(
    os.environ.get("SKIP_CPP", "").lower() in ("1", "true", "yes"),
    reason="SKIP_CPP is set",
)
@pytest.mark.skipif(not (ROOT / "setup.py").exists(), reason="needs the source tree")
@pytest.mark.skipif(shutil.which("swig") is None, reason="needs SWIG")
def test_build_contains_swig_python_module(tmp_path):
    pytest.importorskip("setuptools")

    # Build the smallest model only, in a clean tree without generated files.
    source = tmp_path / "source"
    (source / SRC).mkdir(parents=True)
    shutil.copy(ROOT / "setup.py", source)
    shutil.copy(ROOT / "vbi" / "_version.py", source / "vbi")
    for package in (SRC, *SRC.parents[:-1]):
        (source / package / "__init__.py").touch()
    for name in ("do.i", "do.hpp", "utility.hpp"):
        shutil.copy(ROOT / SRC / name, source / SRC)

    build = subprocess.run(
        [sys.executable, "setup.py", "build", "--build-lib", str(tmp_path / "lib")],
        cwd=source,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, build.stdout + build.stderr

    # Import from the build directory, so that no installed vbi is used.
    result = subprocess.run(
        [sys.executable, "-c", "import do; do.DO"],
        cwd=tmp_path / "lib" / SRC,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
