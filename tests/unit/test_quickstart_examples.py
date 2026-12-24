"""Fast smoke regression tests for the quickstart scripts in examples/."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_quickstart_custom_diffusivity_smoke() -> None:
    """Custom diffusivity quickstart runs fast on base deps and prints 4-form + lint output."""
    script = EXAMPLES_DIR / "quickstart_custom_diffusivity.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "@register_correlation" in proc.stdout
    assert "Tabulated2D (bicubic)" in proc.stdout
    assert "huo2019              -> ok=True, is_smooth=True" in proc.stdout
    assert "huo2019_literal      -> ok=True, is_smooth=False" in proc.stdout
    assert elapsed < 15.0, f"Expected fast base smoke script, took {elapsed:.2f} s"


def test_quickstart_solver_and_results_smoke() -> None:
    """Solver & results quickstart runs fast with CasADi and prints conservation budgets."""
    pytest.importorskip("casadi")
    script = EXAMPLES_DIR / "quickstart_solver_and_results.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "=== ConstantCurrent (1000 A/m^2) ===" in proc.stdout
    assert "=== PiecewiseProfile ===" in proc.stdout
    assert "Total water (5 phases)" in proc.stdout
    assert "Total energy (enthalpy)" in proc.stdout
    assert elapsed < 20.0, f"Expected fast macro smoke script, took {elapsed:.2f} s"
