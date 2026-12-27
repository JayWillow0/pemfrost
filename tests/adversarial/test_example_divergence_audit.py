"""Bypass attempts against the data-derived panel c annotations of the divergence example."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples" / "plot_offline_vs_online_divergence.py"


@pytest.fixture(scope="module")
def divergence():
    """Import the example script as a module to reach its pure annotation helpers."""
    pytest.importorskip("casadi")
    spec = importlib.util.spec_from_file_location("plot_offline_vs_online_divergence", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cutoff_time_is_interpolated_between_output_times(divergence) -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    lookup = np.array([1.0, 0.5, 0.005, 0.0])
    expected = 1.0 + (0.5 - 0.01) / (0.5 - 0.005)
    assert divergence.lookup_cutoff_time_s(t, lookup) == pytest.approx(expected)


def test_cutoff_absent_from_the_run_is_not_annotated(divergence) -> None:
    # A regime in which the lookup never cuts off must not borrow a label from another run.
    t = np.array([0.0, 1.0, 2.0, 3.0])
    lookup = np.array([1.0, 0.6, 0.3, 0.27])
    assert np.isnan(divergence.lookup_cutoff_time_s(t, lookup))
    with pytest.raises(ValueError, match="cutoff"):
        divergence.cutoff_annotation(t, lookup, np.full_like(t, -5.0))


def test_cutoff_present_from_the_first_output_time(divergence) -> None:
    # An already cut-off first sample must not divide by zero.
    assert divergence.lookup_cutoff_time_s([0.0, 1.0, 2.0], [0.0, 0.0, 0.0]) == 0.0


def test_lookup_recovery_after_a_cutoff_does_not_move_the_annotation(divergence) -> None:
    # A non-monotone lookup must report its first crossing.
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    lookup = np.array([1.0, 0.2, 0.004, 0.3, 0.002])
    expected = 1.0 + (0.2 - 0.01) / (0.2 - 0.004)
    assert divergence.lookup_cutoff_time_s(t, lookup) == pytest.approx(expected)


def test_unusable_sample_before_the_cutoff_falls_back_to_the_output_time(divergence) -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    lookup = np.array([1.0, np.nan, 0.0, 0.0])
    assert divergence.lookup_cutoff_time_s(t, lookup) == 2.0


def test_cutoff_label_reports_the_interpolated_temperature(divergence) -> None:
    t = np.array([0.0, 10.0])
    temperature = np.array([-8.0, 0.0])
    time_s, label = divergence.cutoff_annotation(t, np.array([1.0, 0.0]), temperature)
    assert time_s == pytest.approx(9.9)
    assert label == "Mode A lookup\n1% cutoff (-0.1 °C)"


def test_shadowing_absent_from_the_run_is_not_annotated(divergence) -> None:
    # A slice whose network diffusivity never falls below its own lookup has no gap.
    t = np.array([0.0, 1.0, 2.0])
    ice = np.zeros(3)
    online = np.array([1.0, 0.95, 0.9])
    lookup = np.array([1.0, 0.9, 0.8])
    assert np.isnan(divergence.shadowing_time_s(t, ice, online, lookup))
    with pytest.raises(ValueError, match="shadowing"):
        divergence.shadowing_annotation(t, ice, online, lookup)


def test_shadowing_ignores_gaps_inside_a_frozen_slice(divergence) -> None:
    # Ice inside the slice itself must not be reported as upstream shadowing.
    t = np.array([0.0, 1.0, 2.0])
    ice = np.array([0.0, 0.2, 0.0])
    online = np.array([0.9, 0.1, 0.5])
    lookup = np.ones(3)
    assert divergence.shadowing_time_s(t, ice, online, lookup) == 2.0
    time_s, label, value = divergence.shadowing_annotation(t, ice, online, lookup)
    assert (time_s, label, value) == (2.0, "Dead-cluster\nshadowing\n($s_i \\approx 0.000$)", 0.5)


def test_shadowing_picks_the_largest_gap_while_ice_free(divergence) -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    ice = np.zeros(4)
    online = np.array([1.0, 0.8, 0.7, 0.95])
    lookup = np.array([1.0, 0.99, 0.99, 0.5])
    assert divergence.shadowing_time_s(t, ice, online, lookup) == 2.0


def test_write_metrics_csv_handles_reordered_uncoupled_row(divergence, tmp_path: Path) -> None:
    # Bypass 1: row carrying optional uncoupled fields is NOT row 0.
    import csv

    rows = [
        {
            "case": "const_010_z6",
            "t_offline_s": 88.6,
            "status_offline": "event:pore_blockage",
            "t_online_s": 88.87,
            "status_online": "event:pore_blockage",
            "dt_online_minus_offline_s": 0.27,
            "voltage_rmse_mv": 15.55,
            "max_voltage_diff_mv": 112.35,
            "max_ccl_ice_gradient": 0.5217,
            "mode_flip": False,
        },
        {
            "case": "step_010_030_z4",
            "t_offline_s": 50.23,
            "status_offline": "event:voltage_cutoff",
            "t_online_s": 42.0,
            "status_online": "event:voltage_cutoff",
            "dt_online_minus_offline_s": -8.23,
            "voltage_rmse_mv": 7.87,
            "max_voltage_diff_mv": 53.35,
            "max_ccl_ice_gradient": 0.1367,
            "mode_flip": False,
            "t_uncoupled_s": 49.16,
            "status_uncoupled": "event:voltage_cutoff",
        },
    ]
    out = tmp_path / "metrics.csv"
    divergence.write_metrics_csv(out, rows)
    with out.open(encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    assert parsed[0]["t_uncoupled_s"] == ""
    assert parsed[1]["t_uncoupled_s"] == "49.16"
    assert parsed[1]["status_uncoupled"] == "event:voltage_cutoff"


def test_write_metrics_csv_handles_all_rows_missing_uncoupled_fields(
    divergence, tmp_path: Path
) -> None:
    # Bypass 2: subset run where no row populates optional uncoupled fields.
    import csv

    rows = [
        {
            "case": "const_010_z6",
            "t_offline_s": 88.6,
            "status_offline": "event:pore_blockage",
            "t_online_s": 88.87,
            "status_online": "event:pore_blockage",
            "dt_online_minus_offline_s": 0.27,
            "voltage_rmse_mv": 15.55,
            "max_voltage_diff_mv": 112.35,
            "max_ccl_ice_gradient": 0.5217,
            "mode_flip": False,
        }
    ]
    out = tmp_path / "metrics_no_unc.csv"
    divergence.write_metrics_csv(out, rows)
    with out.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == list(divergence.METRICS_FIELDNAMES)
        parsed = list(reader)
    assert parsed[0]["t_uncoupled_s"] == ""


def test_write_metrics_csv_rejects_unknown_extra_fields(divergence, tmp_path: Path) -> None:
    # Bypass 3: silent dropping of unexpected schema keys must be forbidden.
    rows = [{"case": "const_010_z6", "unexpected_key": 123}]
    with pytest.raises(ValueError, match="unexpected_key"):
        divergence.write_metrics_csv(tmp_path / "bad.csv", rows)
