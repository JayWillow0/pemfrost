"""Zero-dependency 3D VTP (VTK XML PolyData) and legacy VTK exporters for ParaView/PyVista."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pemfrost.micro.freezing import FreezingResult
from pemfrost.micro.network import PorousNetwork
from pemfrost.micro.transport import GasTransportResult


def _fmt_array(arr: np.ndarray, *, is_int: bool = False) -> str:
    flat = np.asarray(arr).ravel()
    if is_int:
        return " ".join(str(int(v)) for v in flat)
    return " ".join(f"{float(v):.6e}" for v in flat)


def export_vtp(
    network: PorousNetwork,
    path: str | Path,
    *,
    freezing: FreezingResult | None = None,
    transport: GasTransportResult | None = None,
) -> Path:
    """Write the 3D pore-throat network and physics fields to a ParaView XML ``.vtp`` file.

    Requires zero optional dependencies (pure Python + NumPy). Exports:
    - Point coordinates [m] with point arrays: ``pore_radius_m``, ``region_id``,
      ``contact_angle_deg``, ``pt_area_m2``, plus ``s_i``, ``s_l``,
      ``pore_access_state`` (0=accessible, 1=plugged, 2=inaccessible),
      ``pt_activity``, and ``c_o2`` when ``freezing``/``transport`` are supplied.
    - Line cells (throats) with cell arrays: ``throat_radius_m``, ``throat_length_m``,
      ``contact_angle_deg``, ``is_interfacial``, ``is_crack``, plus
      ``r_throat_eff_m`` and ``throat_open`` when ``transport`` is supplied.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_p = network.n_pores
    n_t = network.n_throats

    point_arrays: list[tuple[str, str, np.ndarray, bool]] = [
        ("pore_radius_m", "Float64", network.pore_radius, False),
        ("pore_volume_m3", "Float64", network.pore_volume, False),
        ("region_id", "Int32", network.region_id, True),
        (
            "contact_angle_deg",
            "Float64",
            np.degrees(network.pore_props["contact_angle_rad"]),
            False,
        ),
        ("pt_area_m2", "Float64", network.pore_props["pt_area_m2"], False),
    ]
    if freezing is not None:
        point_arrays.append(("s_i", "Float64", freezing.s_i_pore, False))
        point_arrays.append(("s_l", "Float64", freezing.s_l_pore, False))
    if transport is not None:
        point_arrays.append(("pore_access_state", "Int32", transport.percolation.pore_state, True))
        point_arrays.append(
            ("pt_activity", "Float64", transport.percolation.pore_pt_activity, False)
        )
        c_safe = np.where(np.isfinite(transport.c_o2_pore), transport.c_o2_pore, -1.0)
        point_arrays.append(("c_o2", "Float64", c_safe, False))

    cell_arrays: list[tuple[str, str, np.ndarray, bool]] = [
        ("throat_radius_m", "Float64", network.throat_radius, False),
        ("throat_length_m", "Float64", network.throat_length, False),
        (
            "contact_angle_deg",
            "Float64",
            np.degrees(network.throat_props["contact_angle_rad"]),
            False,
        ),
        ("is_interfacial", "Int32", network.throat_props["is_interfacial"].astype(np.int32), True),
        ("is_crack", "Int32", network.throat_props["is_crack"].astype(np.int32), True),
    ]
    if transport is not None:
        cell_arrays.append(("r_throat_eff_m", "Float64", transport.r_throat_eff, False))
        cell_arrays.append(("throat_open", "Int32", transport.throat_open.astype(np.int32), True))
        cell_arrays.append(("conductance_m3_per_s", "Float64", transport.throat_conductance, False))

    connectivity = network.throat_conns.ravel()
    offsets = np.arange(2, 2 * n_t + 1, 2, dtype=np.int64)

    lines: list[str] = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">',
        "  <PolyData>",
        f'    <Piece NumberOfPoints="{n_p}" NumberOfVerts="0" NumberOfLines="{n_t}" NumberOfStrips="0" NumberOfPolys="0">',
        "      <PointData>",
    ]
    for name, dtype, arr, is_int in point_arrays:
        lines.append(f'        <DataArray type="{dtype}" Name="{name}" format="ascii">')
        lines.append(f"          {_fmt_array(arr, is_int=is_int)}")
        lines.append("        </DataArray>")
    lines.append("      </PointData>")

    lines.append("      <CellData>")
    for name, dtype, arr, is_int in cell_arrays:
        lines.append(f'        <DataArray type="{dtype}" Name="{name}" format="ascii">')
        lines.append(f"          {_fmt_array(arr, is_int=is_int)}")
        lines.append("        </DataArray>")
    lines.append("      </CellData>")

    lines.extend(
        [
            "      <Points>",
            '        <DataArray type="Float64" NumberOfComponents="3" format="ascii">',
            f"          {_fmt_array(network.pore_coords, is_int=False)}",
            "        </DataArray>",
            "      </Points>",
            "      <Lines>",
            '        <DataArray type="Int64" Name="connectivity" format="ascii">',
            f"          {_fmt_array(connectivity, is_int=True)}",
            "        </DataArray>",
            '        <DataArray type="Int64" Name="offsets" format="ascii">',
            f"          {_fmt_array(offsets, is_int=True)}",
            "        </DataArray>",
            "      </Lines>",
            "    </Piece>",
            "  </PolyData>",
            "</VTKFile>",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
