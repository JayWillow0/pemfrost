"""Pure-SI T2 pore-throat network data model for CL, MPL, and CL+MPL composite layers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from pemfrost.core.exceptions import ParameterError


@dataclass
class PorousNetwork:
    """3D spherical-pore / cylindrical-throat T2 network in pure SI units.

    Coordinate convention:
    - ``x`` and ``y`` are in-plane coordinates [m] spanning ``[0, Lx]`` and ``[0, Ly]``.
    - ``z`` is the through-plane coordinate [m] spanning ``[0, Lz]`` from the
      membrane-facing side (``z = 0``) to the GDL-facing side (``z = Lz``).

    All radii, lengths, coordinates, areas, and volumes are strictly SI (m, m^2, m^3).
    """

    pore_coords: np.ndarray  # (Np, 3) [m]
    pore_radius: np.ndarray  # (Np,)   [m]
    pore_volume: np.ndarray  # (Np,)   [m^3]
    throat_conns: np.ndarray  # (Nt, 2) int pore indices (p0 < p1)
    throat_radius: np.ndarray  # (Nt,)   [m]
    throat_length: np.ndarray  # (Nt,)   [m]
    region_id: np.ndarray  # (Np,)   int layer index (0, 1, ...)
    region_names: tuple[str, ...]
    boundary_labels: dict[str, np.ndarray]  # face name -> bool mask (Np,)
    pore_props: dict[str, np.ndarray]  # contact_angle_rad, ionomer_thickness_m, pt_area_m2, ...
    throat_props: dict[str, np.ndarray]  # contact_angle_rad, is_interfacial, is_crack, ...
    domain_size_m: tuple[float, float, float]  # (Lx, Ly, Lz) [m]
    seed: int
    periodic_xy: bool = False
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pore_coords = np.asarray(self.pore_coords, dtype=float)
        self.pore_radius = np.asarray(self.pore_radius, dtype=float)
        self.pore_volume = np.asarray(self.pore_volume, dtype=float)
        self.throat_conns = np.asarray(self.throat_conns, dtype=np.int64)
        self.throat_radius = np.asarray(self.throat_radius, dtype=float)
        self.throat_length = np.asarray(self.throat_length, dtype=float)
        self.region_id = np.asarray(self.region_id, dtype=np.int64)

        np_count = self.n_pores
        nt_count = self.n_throats
        if self.pore_coords.ndim != 2 or self.pore_coords.shape[1] != 3:
            raise ParameterError(
                f"pore_coords must have shape (Np, 3), got {self.pore_coords.shape}."
            )
        if self.pore_radius.shape != (np_count,) or self.pore_volume.shape != (np_count,):
            raise ParameterError("pore_radius and pore_volume must have shape (Np,).")
        if self.region_id.shape != (np_count,):
            raise ParameterError("region_id must have shape (Np,).")
        if self.throat_conns.ndim != 2 or self.throat_conns.shape[1] != 2:
            raise ParameterError(
                f"throat_conns must have shape (Nt, 2), got {self.throat_conns.shape}."
            )
        if self.throat_radius.shape != (nt_count,) or self.throat_length.shape != (nt_count,):
            raise ParameterError("throat_radius and throat_length must have shape (Nt,).")
        if any(d <= 0.0 for d in self.domain_size_m):
            raise ParameterError(
                f"domain_size_m must be strictly positive, got {self.domain_size_m}."
            )

    @property
    def n_pores(self) -> int:
        """Total number of pores in the network."""
        return int(self.pore_coords.shape[0])

    @property
    def n_throats(self) -> int:
        """Total number of throats connecting pores in the network."""
        return int(self.throat_conns.shape[0])

    @property
    def bulk_volume_m3(self) -> float:
        """Total geometric slab volume ``lx * ly * lz`` [m^3]."""
        lx, ly, lz = self.domain_size_m
        return float(lx * ly * lz)

    @property
    def total_pore_volume_m3(self) -> float:
        """Sum of all individual pore void volumes [m^3]."""
        return float(np.sum(self.pore_volume))

    @property
    def porosity(self) -> float:
        """Network void volume fraction (pore volume / bulk slab volume)."""
        return self.total_pore_volume_m3 / self.bulk_volume_m3

    def region_mask(self, name: str) -> np.ndarray:
        """Return boolean pore mask for region ``name``."""
        if name not in self.region_names:
            raise ParameterError(f"Unknown region '{name}'. Available: {self.region_names}")
        rid = self.region_names.index(name)
        return self.region_id == rid

    def coordination_numbers(self) -> np.ndarray:
        """Return array of coordination numbers (degree) for every pore."""
        deg = np.zeros(self.n_pores, dtype=np.int64)
        if self.n_throats > 0:
            np.add.at(deg, self.throat_conns[:, 0], 1)
            np.add.at(deg, self.throat_conns[:, 1], 1)
        return deg

    def geometry_hash(self) -> str:
        """Deterministic SHA-256 digest of pore/throat geometry and topology."""
        h = hashlib.sha256()
        for arr in (
            self.pore_coords,
            self.pore_radius,
            self.pore_volume,
            self.throat_conns,
            self.throat_radius,
            self.throat_length,
            self.region_id,
        ):
            h.update(np.ascontiguousarray(arr).tobytes())
        return h.hexdigest()[:16]
