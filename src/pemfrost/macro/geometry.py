"""1D through-plane MEA geometry and finite-volume mesh generation."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pemfrost.core.exceptions import ParameterError

LayerKind = Literal["EP", "BP", "GDL", "MPL", "CL", "MEM"]
LayerSide = Literal["anode", "mem", "cathode"]
GradingMode = Literal["uniform", "to_left", "to_right", "symmetric"]


@dataclass(frozen=True)
class LayerSpec:
    """Specification for one 1D layer in a PEMFC MEA stack (pure SI)."""

    name: str
    kind: LayerKind
    side: LayerSide
    thickness_m: float
    n_cells: int = 3
    grading: GradingMode = "uniform"
    grading_ratio: float = 1.0
    porosity: float = 0.0
    omega_ion: float = 0.0
    permeability_m2: float = 1.0e-13
    contact_angle_deg: float = 110.0
    sigma_s: float = 0.0  # electronic conductivity [S/m]
    k_dry: float = 1.0  # dry thermal conductivity [W/(m*K)]
    rho_cp_dry: float = 1.0e6  # volumetric dry heat capacity [J/(m^3*K)]
    r_pore_m: float = 1.0e-7  # characteristic pore radius [m] (for Knudsen)

    def __post_init__(self) -> None:
        if self.thickness_m <= 0.0:
            raise ParameterError(f"Layer '{self.name}' thickness must be > 0.")
        if self.n_cells < 1:
            raise ParameterError(f"Layer '{self.name}' n_cells must be >= 1.")
        if self.grading_ratio < 1.0:
            raise ParameterError(f"Layer '{self.name}' grading_ratio must be >= 1.0.")


def _cell_widths(thickness: float, n: int, mode: GradingMode, ratio: float) -> np.ndarray:
    """Generate ``n`` positive cell widths summing identically to ``thickness``."""
    if n == 1 or mode == "uniform" or abs(ratio - 1.0) < 1e-12:
        return np.full(n, thickness / n, dtype=float)

    if mode == "to_left":
        # Smallest cell at left interface, growing geometrically rightward
        r = ratio ** (1.0 / (n - 1))
        w = r ** np.arange(n, dtype=float)
    elif mode == "to_right":
        # Smallest cell at right interface, growing geometrically leftward
        r = ratio ** (1.0 / (n - 1))
        w = r ** np.arange(n - 1, -1, -1, dtype=float)
    elif mode == "symmetric":
        half = n // 2
        if half == 0:
            w = np.ones(n, dtype=float)
        else:
            r = ratio ** (1.0 / max(half - 1, 1)) if half > 1 else ratio
            left = r ** np.arange(half, dtype=float)
            if n % 2 == 1:
                mid = np.array([left[-1] * r], dtype=float)
                w = np.concatenate([left, mid, left[::-1]])
            else:
                w = np.concatenate([left, left[::-1]])
    else:
        raise ParameterError(f"Unknown grading mode '{mode}'.")
    return thickness * (w / np.sum(w))


class LayerStack:
    """1D finite-volume MEA discretization built from an ordered list of :class:`LayerSpec`.

    Coordinate ``x`` runs strictly from anode (``x = 0``) to cathode (``x = L``).
    """

    def __init__(self, layers: list[LayerSpec]) -> None:
        if not layers:
            raise ParameterError("LayerStack requires at least one LayerSpec.")
        self.layers: tuple[LayerSpec, ...] = tuple(layers)

        dx_parts: list[np.ndarray] = []
        kinds: list[str] = []
        sides: list[str] = []
        names: list[str] = []
        layer_idx: list[int] = []
        porosity: list[float] = []
        omega_ion: list[float] = []
        perm: list[float] = []
        theta_rad: list[float] = []
        sigma_s: list[float] = []
        k_dry: list[float] = []
        rho_cp_dry: list[float] = []
        r_pore: list[float] = []

        for idx, layer in enumerate(self.layers):
            w = _cell_widths(layer.thickness_m, layer.n_cells, layer.grading, layer.grading_ratio)
            dx_parts.append(w)
            for _ in range(layer.n_cells):
                kinds.append(layer.kind)
                sides.append(layer.side)
                names.append(layer.name)
                layer_idx.append(idx)
                porosity.append(layer.porosity)
                omega_ion.append(layer.omega_ion)
                perm.append(layer.permeability_m2)
                theta_rad.append(math.radians(layer.contact_angle_deg))
                sigma_s.append(layer.sigma_s)
                k_dry.append(layer.k_dry)
                rho_cp_dry.append(layer.rho_cp_dry)
                r_pore.append(layer.r_pore_m)

        self.dx_m: np.ndarray = np.concatenate(dx_parts)
        self.n_cells: int = int(self.dx_m.size)
        self.x_faces_m: np.ndarray = np.concatenate([[0.0], np.cumsum(self.dx_m)])
        self.x_centers_m: np.ndarray = 0.5 * (self.x_faces_m[:-1] + self.x_faces_m[1:])
        self.total_thickness_m: float = float(self.x_faces_m[-1])

        self.cell_kinds: tuple[str, ...] = tuple(kinds)
        self.cell_sides: tuple[str, ...] = tuple(sides)
        self.cell_layer_names: tuple[str, ...] = tuple(names)
        self.cell_layer_index: np.ndarray = np.asarray(layer_idx, dtype=int)

        self.porosity: np.ndarray = np.asarray(porosity, dtype=float)
        self.omega_ion: np.ndarray = np.asarray(omega_ion, dtype=float)
        self.permeability_m2: np.ndarray = np.asarray(perm, dtype=float)
        self.contact_angle_rad: np.ndarray = np.asarray(theta_rad, dtype=float)
        self.sigma_s: np.ndarray = np.asarray(sigma_s, dtype=float)
        self.k_dry: np.ndarray = np.asarray(k_dry, dtype=float)
        self.rho_cp_dry: np.ndarray = np.asarray(rho_cp_dry, dtype=float)
        self.r_pore_m: np.ndarray = np.asarray(r_pore, dtype=float)

        # Domain masks
        self.has_gas: np.ndarray = np.asarray(
            [k in ("GDL", "MPL", "CL") for k in kinds], dtype=bool
        )
        self.has_anode_gas: np.ndarray = np.asarray(
            [k in ("GDL", "MPL", "CL") and s == "anode" for k, s in zip(kinds, sides, strict=True)],
            dtype=bool,
        )
        self.has_cathode_gas: np.ndarray = np.asarray(
            [
                k in ("GDL", "MPL", "CL") and s == "cathode"
                for k, s in zip(kinds, sides, strict=True)
            ],
            dtype=bool,
        )
        self.has_ionomer: np.ndarray = np.asarray([k in ("CL", "MEM") for k in kinds], dtype=bool)
        self.has_electronic: np.ndarray = np.asarray([k != "MEM" for k in kinds], dtype=bool)
        self.has_anode_electronic: np.ndarray = np.asarray(
            [k != "MEM" and s == "anode" for k, s in zip(kinds, sides, strict=True)], dtype=bool
        )
        self.has_cathode_electronic: np.ndarray = np.asarray(
            [k != "MEM" and s == "cathode" for k, s in zip(kinds, sides, strict=True)], dtype=bool
        )
        self.is_anode_cl: np.ndarray = np.asarray(
            [k == "CL" and s == "anode" for k, s in zip(kinds, sides, strict=True)], dtype=bool
        )
        self.is_cathode_cl: np.ndarray = np.asarray(
            [k == "CL" and s == "cathode" for k, s in zip(kinds, sides, strict=True)], dtype=bool
        )
        self.is_mem: np.ndarray = np.asarray([k == "MEM" for k in kinds], dtype=bool)

        # Validate required electrochemical regions exist
        if (
            not np.any(self.is_anode_cl)
            or not np.any(self.is_cathode_cl)
            or not np.any(self.is_mem)
        ):
            raise ParameterError(
                "LayerStack must contain anode CL, membrane (MEM), and cathode CL."
            )

    def geometry_hash(self) -> str:
        """Compute a deterministic SHA-256 digest of the discretized 1D MEA geometry."""
        payload = {
            "n_cells": self.n_cells,
            "layers": [
                {
                    "name": layer.name,
                    "kind": layer.kind,
                    "side": layer.side,
                    "thickness_m": float(layer.thickness_m),
                    "n_cells": int(layer.n_cells),
                    "grading": layer.grading,
                    "grading_ratio": float(layer.grading_ratio),
                    "porosity": float(layer.porosity),
                    "omega_ion": float(layer.omega_ion),
                    "permeability_m2": float(layer.permeability_m2),
                    "contact_angle_deg": float(layer.contact_angle_deg),
                    "sigma_s": float(layer.sigma_s),
                    "k_dry": float(layer.k_dry),
                    "rho_cp_dry": float(layer.rho_cp_dry),
                    "r_pore_m": float(layer.r_pore_m),
                }
                for layer in self.layers
            ],
            "dx_m": [float(v) for v in self.dx_m],
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def default_mea(
        cls,
        *,
        n_ep: int = 1,
        n_bp: int = 1,
        n_gdl: int = 2,
        n_mpl: int = 2,
        n_cl: int = 3,
        n_mem: int = 3,
        cl_grading_ratio: float = 1.0,
    ) -> LayerStack:
        """Build the standard 11-layer Jiao & Li (2009)-lineage PEMFC MEA stack.

        Layers (anode -> cathode):
        ``a_ep | a_bp | a_gdl | a_mpl | a_cl | mem | c_cl | c_mpl | c_gdl | c_bp | c_ep``.
        """
        cl_a_grade: GradingMode = "to_right" if cl_grading_ratio > 1.0 else "uniform"
        cl_c_grade: GradingMode = "to_left" if cl_grading_ratio > 1.0 else "uniform"
        mpl_c_grade: GradingMode = "to_left" if cl_grading_ratio > 1.0 else "uniform"
        return cls(
            [
                LayerSpec(
                    name="a_ep",
                    kind="EP",
                    side="anode",
                    thickness_m=1.0e-3,
                    n_cells=n_ep,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="a_bp",
                    kind="BP",
                    side="anode",
                    thickness_m=1.0e-3,
                    n_cells=n_bp,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="a_gdl",
                    kind="GDL",
                    side="anode",
                    thickness_m=2.0e-4,
                    n_cells=n_gdl,
                    porosity=0.60,
                    permeability_m2=1.0e-12,
                    contact_angle_deg=110.0,
                    sigma_s=300.0,
                    k_dry=1.5,
                    rho_cp_dry=5.68e5,
                    r_pore_m=5.0e-6,
                ),
                LayerSpec(
                    name="a_mpl",
                    kind="MPL",
                    side="anode",
                    thickness_m=3.0e-5,
                    n_cells=n_mpl,
                    porosity=0.40,
                    permeability_m2=1.0e-13,
                    contact_angle_deg=130.0,
                    sigma_s=300.0,
                    k_dry=0.5,
                    rho_cp_dry=5.68e5,
                    r_pore_m=1.5e-7,
                ),
                LayerSpec(
                    name="a_cl",
                    kind="CL",
                    side="anode",
                    thickness_m=1.0e-5,
                    n_cells=n_cl,
                    grading=cl_a_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.30,
                    omega_ion=0.23,
                    permeability_m2=1.0e-14,
                    contact_angle_deg=100.0,
                    sigma_s=300.0,
                    k_dry=0.3,
                    rho_cp_dry=3.30e6,
                    r_pore_m=5.0e-8,
                ),
                LayerSpec(
                    name="mem",
                    kind="MEM",
                    side="mem",
                    thickness_m=2.5e-5,
                    n_cells=n_mem,
                    porosity=0.0,
                    omega_ion=1.0,
                    sigma_s=0.0,
                    k_dry=0.25,
                    rho_cp_dry=1.65e6,
                ),
                LayerSpec(
                    name="c_cl",
                    kind="CL",
                    side="cathode",
                    thickness_m=1.0e-5,
                    n_cells=n_cl,
                    grading=cl_c_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.30,
                    omega_ion=0.23,
                    permeability_m2=1.0e-14,
                    contact_angle_deg=100.0,
                    sigma_s=300.0,
                    k_dry=0.3,
                    rho_cp_dry=3.30e6,
                    r_pore_m=5.0e-8,
                ),
                LayerSpec(
                    name="c_mpl",
                    kind="MPL",
                    side="cathode",
                    thickness_m=3.0e-5,
                    n_cells=n_mpl,
                    grading=mpl_c_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.40,
                    permeability_m2=1.0e-13,
                    contact_angle_deg=130.0,
                    sigma_s=300.0,
                    k_dry=0.5,
                    rho_cp_dry=5.68e5,
                    r_pore_m=1.5e-7,
                ),
                LayerSpec(
                    name="c_gdl",
                    kind="GDL",
                    side="cathode",
                    thickness_m=2.0e-4,
                    n_cells=n_gdl,
                    porosity=0.60,
                    permeability_m2=1.0e-12,
                    contact_angle_deg=110.0,
                    sigma_s=300.0,
                    k_dry=1.5,
                    rho_cp_dry=5.68e5,
                    r_pore_m=5.0e-6,
                ),
                LayerSpec(
                    name="c_bp",
                    kind="BP",
                    side="cathode",
                    thickness_m=1.0e-3,
                    n_cells=n_bp,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="c_ep",
                    kind="EP",
                    side="cathode",
                    thickness_m=1.0e-3,
                    n_cells=n_ep,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
            ]
        )

    @classmethod
    def huo2019_mea(
        cls,
        *,
        n_ep: int = 1,
        n_bp: int = 1,
        n_gdl: int = 2,
        n_mpl: int = 2,
        n_cl: int = 3,
        n_mem: int = 3,
        cl_grading_ratio: float = 1.0,
    ) -> LayerStack:
        """Build the strict Huo, Jiao & Park (2019) Table 1 & Table 5 11-layer MEA stack.

        Parameters follow Huo, Jiao & Park (*Applied Energy* 233–234, 2019, 776–788):
        - Thicknesses (Table 1): BP 2000 um (modeled as 1000 um EP + 1000 um BP
          solid thermal mass; the 1000 um flow-channel gas domain is represented
          through channel boundary conditions), GDL 270 um, MPL 30 um, CL 10 um,
          membrane 30 um.
        - Ionomer volume fraction in CL (Table 1): ``omega_ion = 0.40``.
        - Porosities (Table 1): GDL 0.60, MPL 0.40, CL 0.30.
        - Contact angles (Table 1): GDL 120 deg, MPL 150 deg, CL 100 deg.
        - Intrinsic permeabilities (Table 1): GDL 6.2e-12, MPL 6.2e-12, CL 6.2e-13 m^2.
        - Electrical conductivities (Table 1): BP 20000, GDL/MPL/CL 300 S/m.
        - Intrinsic thermal conductivities (Table 5): MEM 0.95, CL/MPL/GDL 1.0, BP 20.0 W/(m*K).
        - Volumetric dry heat capacities (Jiao & Li 2009 Table 1, correcting the
          Huo Table 5 J/(kg*K) unit misprint): MEM 1.65e6 (1980*833), CL 3.30e6,
          MPL 2.0e6, GDL 5.68e5, BP 1.58e6 J/(m^3*K).
        - Characteristic CL pore radius: 12 nm (24 nm mean diameter, Zang et al. 2023 citing Huo 2019);
          MPL (150 nm) and GDL (5 um) pore radii are project assumptions.
        """
        cl_a_grade: GradingMode = "to_right" if cl_grading_ratio > 1.0 else "uniform"
        cl_c_grade: GradingMode = "to_left" if cl_grading_ratio > 1.0 else "uniform"
        mpl_c_grade: GradingMode = "to_left" if cl_grading_ratio > 1.0 else "uniform"
        return cls(
            [
                LayerSpec(
                    name="a_ep",
                    kind="EP",
                    side="anode",
                    thickness_m=1.0e-3,
                    n_cells=n_ep,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="a_bp",
                    kind="BP",
                    side="anode",
                    thickness_m=1.0e-3,
                    n_cells=n_bp,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="a_gdl",
                    kind="GDL",
                    side="anode",
                    thickness_m=2.7e-4,
                    n_cells=n_gdl,
                    porosity=0.60,
                    permeability_m2=6.2e-12,
                    contact_angle_deg=120.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=5.68e5,
                    r_pore_m=5.0e-6,
                ),
                LayerSpec(
                    name="a_mpl",
                    kind="MPL",
                    side="anode",
                    thickness_m=3.0e-5,
                    n_cells=n_mpl,
                    porosity=0.40,
                    permeability_m2=6.2e-12,
                    contact_angle_deg=150.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=2.0e6,
                    r_pore_m=1.5e-7,
                ),
                LayerSpec(
                    name="a_cl",
                    kind="CL",
                    side="anode",
                    thickness_m=1.0e-5,
                    n_cells=n_cl,
                    grading=cl_a_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.30,
                    omega_ion=0.40,
                    permeability_m2=6.2e-13,
                    contact_angle_deg=100.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=3.30e6,
                    r_pore_m=1.2e-8,
                ),
                LayerSpec(
                    name="mem",
                    kind="MEM",
                    side="mem",
                    thickness_m=3.0e-5,
                    n_cells=n_mem,
                    porosity=0.0,
                    omega_ion=1.0,
                    sigma_s=0.0,
                    k_dry=0.95,
                    rho_cp_dry=1.65e6,
                ),
                LayerSpec(
                    name="c_cl",
                    kind="CL",
                    side="cathode",
                    thickness_m=1.0e-5,
                    n_cells=n_cl,
                    grading=cl_c_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.30,
                    omega_ion=0.40,
                    permeability_m2=6.2e-13,
                    contact_angle_deg=100.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=3.30e6,
                    r_pore_m=1.2e-8,
                ),
                LayerSpec(
                    name="c_mpl",
                    kind="MPL",
                    side="cathode",
                    thickness_m=3.0e-5,
                    n_cells=n_mpl,
                    grading=mpl_c_grade,
                    grading_ratio=cl_grading_ratio,
                    porosity=0.40,
                    permeability_m2=6.2e-12,
                    contact_angle_deg=150.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=2.0e6,
                    r_pore_m=1.5e-7,
                ),
                LayerSpec(
                    name="c_gdl",
                    kind="GDL",
                    side="cathode",
                    thickness_m=2.7e-4,
                    n_cells=n_gdl,
                    porosity=0.60,
                    permeability_m2=6.2e-12,
                    contact_angle_deg=120.0,
                    sigma_s=300.0,
                    k_dry=1.0,
                    rho_cp_dry=5.68e5,
                    r_pore_m=5.0e-6,
                ),
                LayerSpec(
                    name="c_bp",
                    kind="BP",
                    side="cathode",
                    thickness_m=1.0e-3,
                    n_cells=n_bp,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
                LayerSpec(
                    name="c_ep",
                    kind="EP",
                    side="cathode",
                    thickness_m=1.0e-3,
                    n_cells=n_ep,
                    sigma_s=20000.0,
                    k_dry=20.0,
                    rho_cp_dry=1.58e6,
                ),
            ]
        )

    def with_refined_mesh(self, factor: int = 2, cl_grading_ratio: float = 1.0) -> LayerStack:
        """Return a new :class:`LayerStack` with every layer's cell count multiplied by ``factor``."""
        if factor < 1:
            raise ParameterError("Refinement factor must be >= 1.")
        new_layers: list[LayerSpec] = []
        for layer in self.layers:
            grading = layer.grading
            ratio = layer.grading_ratio
            if layer.kind == "CL" and cl_grading_ratio > 1.0:
                grading = "to_right" if layer.side == "anode" else "to_left"
                ratio = cl_grading_ratio
            new_layers.append(
                LayerSpec(
                    name=layer.name,
                    kind=layer.kind,
                    side=layer.side,
                    thickness_m=layer.thickness_m,
                    n_cells=layer.n_cells * factor,
                    grading=grading,
                    grading_ratio=ratio,
                    porosity=layer.porosity,
                    omega_ion=layer.omega_ion,
                    permeability_m2=layer.permeability_m2,
                    contact_angle_deg=layer.contact_angle_deg,
                    sigma_s=layer.sigma_s,
                    k_dry=layer.k_dry,
                    rho_cp_dry=layer.rho_cp_dry,
                    r_pore_m=layer.r_pore_m,
                )
            )
        return LayerStack(new_layers)
