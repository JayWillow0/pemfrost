"""Adversarial tests for the CL snapshot audit weighting in online_coupled_cold_start.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples" / "online_coupled_cold_start.py"


@pytest.fixture(scope="module")
def online_example():
    """Import online_coupled_cold_start.py to reach its snapshot audit helper."""
    pytest.importorskip("casadi")
    spec = importlib.util.spec_from_file_location("online_coupled_cold_start", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_bimodal_coupled_result(
    *,
    d_raw_list: tuple[float, ...],
    activity_small: float = 1.0,
    activity_large: float = 0.0,
    o2_small: float = 1.0,
    o2_large: float = 0.0,
):
    """Construct a minimal synthetic coupled result with 80% small / 20% large CL pores."""
    # 10 membrane-side pores (8 small, 2 large) + 10 interface-side pores (8 small, 2 large)
    z_coords = np.array([2.0e-6] * 10 + [8.0e-6] * 10, dtype=float)
    coords = np.column_stack([np.zeros(20), np.zeros(20), z_coords])
    is_large = np.array(([False] * 8 + [True] * 2) * 2, dtype=bool)

    # Large pores carry 98% of Pt area and >99.5% of pore volume (mirroring bimodal CL)
    pt_area = np.where(is_large, 49.0, 0.25)
    pore_vol = np.where(is_large, 1000.0, 1.0)
    region_id = np.zeros(20, dtype=int)

    net = SimpleNamespace(
        region_id=region_id,
        region_names=("CL", "MPL"),
        pore_coords=coords,
        pore_volume=pore_vol,
        pore_props={"pt_area_m2": pt_area},
    )
    slice_map = SimpleNamespace(
        slice_z_edges_m=np.array([0.0, 5.0e-6, 10.0e-6, 30.0e-6]),
        slice_is_cl=np.array([True, True, False]),
    )

    activity = np.where(is_large, activity_large, activity_small)
    c_o2 = np.where(is_large, o2_large, o2_small)
    s_i = np.where(is_large, 1.0, 0.0)
    state = np.where(is_large, 1, 0)

    snapshots = {}
    for idx, d_raw in enumerate(d_raw_list):
        t_s = float(idx * 10.0)
        perc = SimpleNamespace(
            pore_state=state,
            pore_pt_activity=activity,
            percolating_gas_fraction=0.5,
            active_pt_ratio=float(np.sum(pt_area * activity) / np.sum(pt_area)),
            pt_loss_plugged=float(np.sum(pt_area * (1.0 - activity)) / np.sum(pt_area)),
            pt_loss_inaccessible=0.0,
        )
        snapshots[t_s] = SimpleNamespace(
            time_s=t_s,
            s_i_pore=s_i,
            c_o2_pore=c_o2,
            c_o2_gdl_mol_per_m3=1.0,
            transport=SimpleNamespace(percolation=perc, relative_diffusivity=d_raw),
        )
    return SimpleNamespace(network=net, slice_map=slice_map, snapshots=snapshots)


def test_half_cl_pt_activity_is_pt_area_weighted_not_pore_count_mean(online_example) -> None:
    # Bypass 1: 80% small active pores carrying only 2% of Pt area must NOT inflate activity to 0.80.
    res = _make_bimodal_coupled_result(d_raw_list=(0.02,))
    rows = online_example._snapshot_audit_rows(res)
    expected = (8 * 0.25 * 1.0 + 2 * 49.0 * 0.0) / (8 * 0.25 + 2 * 49.0)  # 0.02
    assert rows[0]["pt_activity_membrane_side"] == pytest.approx(expected, rel=1e-12)
    assert rows[0]["pt_activity_interface_side"] == pytest.approx(expected, rel=1e-12)
    assert rows[0]["pt_activity_membrane_side"] == pytest.approx(rows[0]["active_pt_ratio"])


def test_cl_mean_o2_is_pore_volume_weighted_not_pore_count_mean(online_example) -> None:
    # Bypass 2: 80% tiny O2-saturated pores must NOT inflate volume-averaged O2 to 0.80.
    res = _make_bimodal_coupled_result(d_raw_list=(0.02,), o2_small=1.0, o2_large=0.0)
    rows = online_example._snapshot_audit_rows(res)
    expected = (16 * 1.0 * 1.0 + 4 * 1000.0 * 0.0) / (16 * 1.0 + 4 * 1000.0)
    assert rows[0]["cl_mean_o2_over_gdl"] == pytest.approx(expected, rel=1e-12)
    assert rows[0]["cl_mean_o2_over_gdl"] < 0.01


def test_diffusivity_normalization_uses_first_snapshot_not_running_max(online_example) -> None:
    # Bypass 3: later thermal drift raising d_raw above t=0 must NOT silently rescale d_dry mid-loop.
    res = _make_bimodal_coupled_result(d_raw_list=(0.020, 0.021, 0.010))
    rows = online_example._snapshot_audit_rows(res)
    assert rows[0]["network_relative_diffusivity_to_dry"] == pytest.approx(1.0)
    assert rows[1]["network_relative_diffusivity_to_dry"] == pytest.approx(1.05)
    assert rows[2]["network_relative_diffusivity_to_dry"] == pytest.approx(0.50)
