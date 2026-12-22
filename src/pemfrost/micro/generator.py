"""Layered T2 CL / MPL / CL+MPL pore-network generator.

Generates anisotropic thin-slab 3D networks (~10^3–10^4 pores) with:
- single-layer (CL or MPL) or stacked multi-layer (CL + MPL) geometry with
  continuous interfacial throats;
- bimodal, truncated-Gaussian, log-normal, or empirical pore-size distributions;
- strict T2 radius hierarchy ``r_throat <= min(r_i, r_j)``;
- per-pore and per-throat heterogeneous wettability (uniform, normal, mixed
  bimodal, or user callable), ionomer film thickness, and Pt surface area;
- optional periodic x/y lateral boundaries and MPL through-plane cracks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from pemfrost.core.exceptions import ParameterError
from pemfrost.micro.network import PorousNetwork

PoreDistKind = Literal["bimodal", "truncated_gaussian", "lognormal", "empirical"]
WettabilityKind = Literal["uniform", "normal", "mixed_bimodal"]
BimodalTopology = Literal["agglomerate_backbone", "random_knn"]

WettabilityCallable = Callable[
    [np.ndarray, np.ndarray, np.ndarray, np.random.Generator],
    np.ndarray,
]


@dataclass(frozen=True)
class PoreSizeDistribution:
    """Pore radius sampling specification in pure SI [m]."""

    kind: PoreDistKind = "bimodal"
    # Primary mode (e.g. intra-agglomerate 2-10 nm) or single-mode mean [m]
    mean_m: float = 4.0e-8
    std_m: float = 1.5e-8
    r_min_m: float = 2.0e-9
    r_max_m: float = 2.5e-7
    # Bimodal secondary mode (e.g. inter-agglomerate 20-100 nm)
    primary_fraction: float = 0.45
    primary_mean_m: float = 6.0e-9
    primary_std_m: float = 2.0e-9
    secondary_mean_m: float = 4.5e-8
    secondary_std_m: float = 1.5e-8
    # Empirical samples [m] (used when kind == "empirical")
    empirical_samples_m: tuple[float, ...] = ()

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` strictly positive pore radii [m] in ``[r_min_m, r_max_m]``."""
        if n <= 0:
            raise ParameterError(f"Sample size n must be positive, got {n}.")
        if self.r_min_m <= 0.0 or self.r_max_m <= self.r_min_m:
            raise ParameterError(f"Invalid radius bounds [{self.r_min_m}, {self.r_max_m}].")

        if self.kind == "truncated_gaussian":
            raw = rng.normal(self.mean_m, self.std_m, size=n)
            return np.clip(raw, self.r_min_m, self.r_max_m)

        if self.kind == "lognormal":
            # Convert arithmetic mean/std to log-space parameters
            cv2 = (self.std_m / self.mean_m) ** 2
            sigma_ln = math.sqrt(math.log(1.0 + cv2))
            mu_ln = math.log(self.mean_m) - 0.5 * sigma_ln * sigma_ln
            raw = rng.lognormal(mu_ln, sigma_ln, size=n)
            return np.clip(raw, self.r_min_m, self.r_max_m)

        if self.kind == "bimodal":
            if not (0.0 <= self.primary_fraction <= 1.0):
                raise ParameterError("primary_fraction must be in [0, 1].")
            is_prim = rng.random(size=n) < self.primary_fraction
            r_prim = rng.normal(self.primary_mean_m, self.primary_std_m, size=n)
            r_sec = rng.normal(self.secondary_mean_m, self.secondary_std_m, size=n)
            raw = np.where(is_prim, r_prim, r_sec)
            return np.clip(raw, self.r_min_m, self.r_max_m)

        if self.kind == "empirical":
            if len(self.empirical_samples_m) == 0:
                raise ParameterError("empirical_samples_m must be non-empty for kind='empirical'.")
            arr = np.asarray(self.empirical_samples_m, dtype=float)
            if np.any(arr <= 0.0) or not np.all(np.isfinite(arr)):
                raise ParameterError("empirical_samples_m must contain finite positive radii [m].")
            return rng.choice(arr, size=n, replace=True)

        raise ParameterError(f"Unknown pore-size distribution kind '{self.kind}'.")


@dataclass(frozen=True)
class WettabilitySpec:
    """Contact-angle distribution specification (degrees at input, radians internally)."""

    kind: WettabilityKind = "uniform"
    mean_deg: float = 100.0
    std_deg: float = 0.0
    min_deg: float = 20.0
    max_deg: float = 170.0
    # Mixed bimodal (hydrophilic fraction + hydrophobic fraction)
    hydrophilic_fraction: float = 0.2
    hydrophilic_deg: float = 70.0
    hydrophobic_deg: float = 125.0
    custom_fn: WettabilityCallable | None = None

    def sample_rad(
        self,
        coords: np.ndarray,
        radii: np.ndarray,
        region_id: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample per-pore contact angles in radians."""
        n = int(radii.size)
        if self.custom_fn is not None:
            out = np.asarray(self.custom_fn(coords, radii, region_id, rng), dtype=float)
            if out.shape != (n,):
                raise ParameterError(
                    f"Custom wettability callable returned shape {out.shape}, expected ({n},)."
                )
            return np.clip(out, math.radians(1.0), math.radians(179.0))

        if self.kind == "uniform":
            return np.full(n, math.radians(self.mean_deg), dtype=float)

        if self.kind == "normal":
            deg = rng.normal(self.mean_deg, self.std_deg, size=n)
            return np.radians(np.clip(deg, self.min_deg, self.max_deg))

        if self.kind == "mixed_bimodal":
            if not (0.0 <= self.hydrophilic_fraction <= 1.0):
                raise ParameterError("hydrophilic_fraction must be in [0, 1].")
            is_phil = rng.random(size=n) < self.hydrophilic_fraction
            deg = np.where(is_phil, self.hydrophilic_deg, self.hydrophobic_deg)
            if self.std_deg > 0.0:
                deg = deg + rng.normal(0.0, self.std_deg, size=n)
            return np.radians(np.clip(deg, self.min_deg, self.max_deg))

        raise ParameterError(f"Unknown wettability kind '{self.kind}'.")


@dataclass(frozen=True)
class MicroLayerSpec:
    """Specification for one layer (CL or MPL) in a microscale T2 pore network."""

    name: str
    thickness_m: float
    target_porosity: float
    n_pores: int
    pore_dist: PoreSizeDistribution = PoreSizeDistribution()
    wettability: WettabilitySpec = WettabilitySpec()
    mean_coordination: float = 6.0
    throat_aspect_range: tuple[float, float] = (0.45, 0.85)
    bimodal_topology: BimodalTopology = "agglomerate_backbone"
    # CL electrochemistry / ionomer attributes (zero in MPL)
    is_catalyst_layer: bool = True
    ionomer_thickness_m: float = 5.0e-9
    ionomer_volume_fraction: float | None = 0.23
    pt_coverage_fraction: float = 0.45
    # Optional through-plane MPL cracks
    crack_fraction: float = 0.0
    crack_radius_m: float = 4.0e-7

    def __post_init__(self) -> None:
        if self.thickness_m <= 0.0:
            raise ParameterError(f"MicroLayerSpec '{self.name}' thickness_m must be > 0.")
        if not (0.01 <= self.target_porosity <= 0.95):
            raise ParameterError(
                f"target_porosity must be in [0.01, 0.95], got {self.target_porosity}."
            )
        if self.n_pores < 8:
            raise ParameterError(f"n_pores must be >= 8, got {self.n_pores}.")
        if self.mean_coordination < 2.0:
            raise ParameterError("mean_coordination must be >= 2.0.")
        if self.ionomer_volume_fraction is not None and not (
            0.0 <= self.ionomer_volume_fraction <= min(0.85, 1.0 - self.target_porosity)
        ):
            raise ParameterError(
                "ionomer_volume_fraction must be in [0, min(0.85, 1 - target_porosity)], "
                f"got {self.ionomer_volume_fraction} with target_porosity={self.target_porosity}."
            )
        lo, hi = self.throat_aspect_range
        if not (0.05 <= lo <= hi <= 1.0):
            raise ParameterError(
                f"throat_aspect_range must satisfy 0.05 <= lo <= hi <= 1.0, got {(lo, hi)}."
            )
        if self.bimodal_topology not in ("agglomerate_backbone", "random_knn"):
            raise ParameterError(
                f"Unsupported bimodal_topology '{self.bimodal_topology}'; "
                "expected 'agglomerate_backbone' or 'random_knn'."
            )


def _build_knn_throats(
    coords: np.ndarray,
    k_neighbors: int,
    lx: float,
    ly: float,
    periodic_xy: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build undirected throat connectivity and Euclidean lengths via cKDTree.

    Supports periodic lateral boundaries in ``(x, y)`` when ``periodic_xy=True``.
    """
    n_p = int(coords.shape[0])
    k_query = min(k_neighbors + 1, n_p)

    if not periodic_xy:
        tree = cKDTree(coords)
        dists, idxs = tree.query(coords, k=k_query)
        src = np.repeat(np.arange(n_p, dtype=np.int64), k_query - 1)
        dst = idxs[:, 1:].ravel().astype(np.int64)
        length = dists[:, 1:].ravel().astype(float)
    else:
        # Tile 3x3 periodic images in x and y; map neighbor indices modulo n_p
        shifts = [(sx * lx, sy * ly, 0.0) for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 0.0, 1.0)]
        tiled = np.vstack([coords + np.asarray(sh, dtype=float) for sh in shifts])
        tree = cKDTree(tiled)
        dists, idxs = tree.query(coords, k=k_query)
        src = np.repeat(np.arange(n_p, dtype=np.int64), k_query - 1)
        dst = (idxs[:, 1:].ravel() % n_p).astype(np.int64)
        length = dists[:, 1:].ravel().astype(float)

    # Remove self-loops, canonicalize (p0 < p1), and deduplicate undirected edges
    valid = src != dst
    p0 = np.minimum(src[valid], dst[valid])
    p1 = np.maximum(src[valid], dst[valid])
    length = length[valid]

    edge_keys = p0 * np.int64(n_p) + p1
    _, unique_idx = np.unique(edge_keys, return_index=True)
    conns = np.column_stack((p0[unique_idx], p1[unique_idx]))
    lengths = np.maximum(length[unique_idx], 1.0e-12)
    return conns, lengths


def _query_nearest_between(
    src_coords: np.ndarray,
    dst_coords: np.ndarray,
    k: int,
    lx: float,
    ly: float,
    periodic_xy: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Query ``k`` nearest neighbors in ``dst_coords`` for each point in ``src_coords``."""
    n_dst = int(dst_coords.shape[0])
    k_eff = min(max(k, 1), n_dst)
    if not periodic_xy:
        tree = cKDTree(dst_coords)
        dists, idxs = tree.query(src_coords, k=k_eff)
    else:
        shifts = [(sx * lx, sy * ly, 0.0) for sx in (-1.0, 0.0, 1.0) for sy in (-1.0, 0.0, 1.0)]
        tiled = np.vstack([dst_coords + np.asarray(sh, dtype=float) for sh in shifts])
        tree = cKDTree(tiled)
        dists, idxs = tree.query(src_coords, k=k_eff)
        idxs = np.asarray(idxs, dtype=np.int64) % n_dst
    dists_2d = np.atleast_2d(dists)
    idxs_2d = np.atleast_2d(idxs)
    if dists_2d.shape[0] != src_coords.shape[0]:
        dists_2d = dists_2d.reshape(src_coords.shape[0], k_eff)
        idxs_2d = idxs_2d.reshape(src_coords.shape[0], k_eff)
    return idxs_2d.astype(np.int64), dists_2d.astype(float)


def _build_hierarchical_bimodal_throats(
    coords: np.ndarray,
    is_primary_branch: np.ndarray,
    mean_coordination: float,
    lx: float,
    ly: float,
    periodic_xy: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Build agglomerate-backbone bimodal connectivity (secondary backbone + primary branches).

    Secondary inter-agglomerate pores (and non-bimodal layers such as MPL) form
    a continuous k-NN transport backbone, while primary intra-agglomerate
    nanopores attach as local branches to their nearest backbone pores and
    intra-agglomerate primary neighbors. Backbone, attachment, and
    intra-agglomerate degrees all scale with ``mean_coordination`` so higher
    coordination increases connectivity uniformly across both pore families
    while preserving bimodal pore-size distributions and eliminating artificial
    4 nm series bottlenecks along the through-plane gas pathway.
    """
    n_p = int(coords.shape[0])
    backbone_idx = np.flatnonzero(~is_primary_branch)
    primary_idx = np.flatnonzero(is_primary_branch)
    if backbone_idx.size < 4 or primary_idx.size == 0:
        k_fallback = max(3, int(round(0.75 * mean_coordination)))
        return _build_knn_throats(coords, k_fallback, lx, ly, periodic_xy)

    k_bb = max(3, int(round(0.65 * mean_coordination)))
    k_attach = min(max(1, int(round(0.35 * mean_coordination))), int(backbone_idx.size))
    k_pp = max(1, int(round(0.35 * mean_coordination)))

    p0_parts: list[np.ndarray] = []
    p1_parts: list[np.ndarray] = []
    len_parts: list[np.ndarray] = []

    # 1. Continuous backbone k-NN among secondary CL & MPL pores
    bb_conns, bb_lens = _build_knn_throats(coords[backbone_idx], k_bb, lx, ly, periodic_xy)
    p0_parts.append(backbone_idx[bb_conns[:, 0]])
    p1_parts.append(backbone_idx[bb_conns[:, 1]])
    len_parts.append(bb_lens)

    # 2. Attach each primary intra-agglomerate pore to its nearest backbone pores
    att_local, att_dists = _query_nearest_between(
        coords[primary_idx], coords[backbone_idx], k_attach, lx, ly, periodic_xy
    )
    p0_parts.append(np.repeat(primary_idx, k_attach))
    p1_parts.append(backbone_idx[att_local.ravel()])
    len_parts.append(att_dists.ravel())

    # 3. Connect each primary pore to nearest primary neighbors (intra-agglomerate coupling)
    if primary_idx.size >= 2:
        pr_conns, pr_lens = _build_knn_throats(
            coords[primary_idx],
            min(k_pp, int(primary_idx.size) - 1),
            lx,
            ly,
            periodic_xy,
        )
        p0_parts.append(primary_idx[pr_conns[:, 0]])
        p1_parts.append(primary_idx[pr_conns[:, 1]])
        len_parts.append(pr_lens)

    src = np.concatenate(p0_parts)
    dst = np.concatenate(p1_parts)
    length = np.concatenate(len_parts)

    valid = src != dst
    p0 = np.minimum(src[valid], dst[valid])
    p1 = np.maximum(src[valid], dst[valid])
    length = length[valid]

    edge_keys = p0 * np.int64(n_p) + p1
    _, unique_idx = np.unique(edge_keys, return_index=True)
    conns = np.column_stack((p0[unique_idx], p1[unique_idx]))
    lengths = np.maximum(length[unique_idx], 1.0e-12)
    return conns, lengths


def generate_network(
    layers: list[MicroLayerSpec],
    *,
    lx_m: float = 2.0e-5,
    ly_m: float = 2.0e-5,
    seed: int = 42,
    periodic_xy: bool = False,
    boundary_band_fraction: float = 0.08,
) -> PorousNetwork:
    """Generate a layered 3D T2 pore-throat network in pure SI units.

    Parameters
    ----------
    layers : list[MicroLayerSpec]
        Ordered layers stacked along ``z`` from membrane side (``z = 0``) to
        GDL side (``z = Lz``). E.g. ``[CL]`` or ``[CL, MPL]``.
    lx_m, ly_m : float
        In-plane slab dimensions [m].
    seed : int
        Explicit RNG seed for reproducible stochastic network generation.
    periodic_xy : bool, optional
        If ``True``, wrap lateral ``x, y`` connectivity periodically.
    boundary_band_fraction : float, optional
        Fraction of first/last layer thickness used to tag ``membrane`` and
        ``gdl`` boundary pores (at least 1 pore guaranteed on each face).

    Returns
    -------
    PorousNetwork
        Validated pure-SI T2 pore network with guaranteed ``r_pore >= r_throat``.
    """
    if not layers:
        raise ParameterError("generate_network requires at least one MicroLayerSpec.")
    if lx_m <= 0.0 or ly_m <= 0.0:
        raise ParameterError(f"lx_m and ly_m must be > 0, got ({lx_m}, {ly_m}).")

    rng = np.random.default_rng(seed)

    coord_parts: list[np.ndarray] = []
    radius_parts: list[np.ndarray] = []
    volume_parts: list[np.ndarray] = []
    region_parts: list[np.ndarray] = []
    theta_parts: list[np.ndarray] = []
    ionomer_parts: list[np.ndarray] = []
    ionomer_vol_parts: list[np.ndarray] = []
    wall_area_parts: list[np.ndarray] = []
    pt_area_parts: list[np.ndarray] = []
    crack_pore_parts: list[np.ndarray] = []
    area_mult_parts: list[np.ndarray] = []
    primary_branch_parts: list[np.ndarray] = []

    z_cursor = 0.0
    z_interfaces: list[float] = [0.0]

    for rid, spec in enumerate(layers):
        n = spec.n_pores
        # Stratified jittered coordinates along z for clean slab coverage and thin-layer uniformity
        z_local = (np.arange(n, dtype=float) + rng.random(n)) / float(n)
        rng.shuffle(z_local)
        x_c = rng.uniform(0.0, lx_m, size=n)
        y_c = rng.uniform(0.0, ly_m, size=n)
        z_c = z_cursor + z_local * spec.thickness_m
        coords_l = np.column_stack((x_c, y_c, z_c))

        # Sample pore radii from configured distribution
        r_l = spec.pore_dist.sample(n, rng)
        is_crack_l = np.zeros(n, dtype=bool)
        if spec.crack_fraction > 0.0:
            # Create vertically aligned crack pores spanning the layer (characteristic MPL mud-cracks)
            n_crack = max(1, int(round(spec.crack_fraction * n)))
            crack_idx = rng.choice(n, size=n_crack, replace=False)
            is_crack_l[crack_idx] = True
            r_l[crack_idx] = np.maximum(r_l[crack_idx], spec.crack_radius_m)

        # Spherical pore volumes scaled to match layer target_porosity; when a
        # computational pore represents m = vol_scale parallel nanopores in a
        # full-thickness slab, the throat bundle cross-sectional area scales by
        # m^(2/3) so homogenized D_eff is strictly scale-invariant while keeping
        # physical nanopore radii r_p, r_t for Washburn, Gibbs-Thomson & Knudsen.
        raw_vol = (4.0 / 3.0) * math.pi * (r_l**3)
        layer_bulk_vol = lx_m * ly_m * spec.thickness_m
        target_void_vol = spec.target_porosity * layer_bulk_vol
        vol_scale = target_void_vol / float(np.sum(raw_vol))
        vol_l = raw_vol * vol_scale
        area_mult_l = np.full(n, vol_scale ** (2.0 / 3.0), dtype=float)

        reg_l = np.full(n, rid, dtype=np.int64)
        theta_l = spec.wettability.sample_rad(coords_l, r_l, reg_l, rng)

        # Physical nanopore wall surface area: each computational pore represents
        # m = vol_scale parallel spherical nanopores of radius r_l, so total
        # physical wall area is m * 4*pi*r_l^2 = 3 * vol_l / r_l. This ensures
        # Pt active area and ionomer volume are strictly invariant to pore count N.
        wall_area_l = 3.0 * vol_l / r_l

        if spec.is_catalyst_layer:
            ion_l = np.full(n, spec.ionomer_thickness_m, dtype=float)
            pt_l = spec.pt_coverage_fraction * wall_area_l
            if spec.ionomer_volume_fraction is not None and spec.ionomer_volume_fraction > 0.0:
                target_ion_vol = spec.ionomer_volume_fraction * layer_bulk_vol
                v_ion_l = target_ion_vol * (wall_area_l / float(np.sum(wall_area_l)))
            else:
                v_ion_l = wall_area_l * spec.ionomer_thickness_m
        else:
            ion_l = np.zeros(n, dtype=float)
            v_ion_l = np.zeros(n, dtype=float)
            pt_l = np.zeros(n, dtype=float)

        coord_parts.append(coords_l)
        radius_parts.append(r_l)
        volume_parts.append(vol_l)
        region_parts.append(reg_l)
        theta_parts.append(theta_l)
        ionomer_parts.append(ion_l)
        ionomer_vol_parts.append(v_ion_l)
        wall_area_parts.append(wall_area_l)
        pt_area_parts.append(pt_l)
        crack_pore_parts.append(is_crack_l)
        area_mult_parts.append(area_mult_l)
        if spec.pore_dist.kind == "bimodal" and spec.bimodal_topology == "agglomerate_backbone":
            # Separate intra-agglomerate primary peak from inter-agglomerate secondary backbone
            r_split = math.sqrt(spec.pore_dist.primary_mean_m * spec.pore_dist.secondary_mean_m)
            primary_branch_parts.append((r_l < r_split) & (~is_crack_l))
        else:
            primary_branch_parts.append(np.zeros(n, dtype=bool))

        z_cursor += spec.thickness_m
        z_interfaces.append(z_cursor)

    lz_m = z_cursor
    pore_coords = np.vstack(coord_parts)
    pore_radius = np.concatenate(radius_parts)
    pore_volume = np.concatenate(volume_parts)
    region_id = np.concatenate(region_parts)
    pore_theta = np.concatenate(theta_parts)
    pore_ionomer = np.concatenate(ionomer_parts)
    pore_ionomer_vol = np.concatenate(ionomer_vol_parts)
    pore_wall_area = np.concatenate(wall_area_parts)
    pore_pt_area = np.concatenate(pt_area_parts)
    pore_is_crack = np.concatenate(crack_pore_parts)
    pore_area_mult = np.concatenate(area_mult_parts)
    pore_is_primary = np.concatenate(primary_branch_parts)

    # Choose k-NN degree so undirected mean coordination matches requested target
    mean_z_target = float(np.mean([spec.mean_coordination for spec in layers]))
    if np.any(pore_is_primary):
        throat_conns, throat_length = _build_hierarchical_bimodal_throats(
            pore_coords,
            pore_is_primary,
            mean_coordination=mean_z_target,
            lx=lx_m,
            ly=ly_m,
            periodic_xy=periodic_xy,
        )
    else:
        k_nn = max(3, int(round(0.75 * mean_z_target)))
        throat_conns, throat_length = _build_knn_throats(
            pore_coords, k_neighbors=k_nn, lx=lx_m, ly=ly_m, periodic_xy=periodic_xy
        )

    p0 = throat_conns[:, 0]
    p1 = throat_conns[:, 1]
    r_min_pair = np.minimum(pore_radius[p0], pore_radius[p1])

    # Throat aspect ratio sampled per layer (interfacial throats use minimum aspect bounds)
    lo_arr = np.asarray([s.throat_aspect_range[0] for s in layers], dtype=float)
    hi_arr = np.asarray([s.throat_aspect_range[1] for s in layers], dtype=float)
    t_lo = np.minimum(lo_arr[region_id[p0]], lo_arr[region_id[p1]])
    t_hi = np.minimum(hi_arr[region_id[p0]], hi_arr[region_id[p1]])
    aspect = t_lo + rng.random(throat_conns.shape[0]) * (t_hi - t_lo)
    # Strictly enforce T2 hierarchy: r_throat <= min(r_i, r_j)
    throat_radius = np.minimum(aspect * r_min_pair, r_min_pair)

    is_interfacial = region_id[p0] != region_id[p1]
    is_crack_throat = pore_is_crack[p0] & pore_is_crack[p1]
    # Throat contact angle: conservative maximum (more hydrophobic) across interfacial throats,
    # mean inside a single homogeneous layer
    throat_theta = np.where(
        is_interfacial,
        np.maximum(pore_theta[p0], pore_theta[p1]),
        0.5 * (pore_theta[p0] + pore_theta[p1]),
    )

    throat_area_mult = np.sqrt(pore_area_mult[p0] * pore_area_mult[p1])

    # Named boundary face masks
    z_band_mem = max(boundary_band_fraction * layers[0].thickness_m, 1e-12)
    z_band_gdl = max(boundary_band_fraction * layers[-1].thickness_m, 1e-12)
    x_band = max(0.08 * lx_m, 1e-12)
    y_band = max(0.08 * ly_m, 1e-12)

    mem_mask = pore_coords[:, 2] <= z_band_mem
    gdl_mask = pore_coords[:, 2] >= (lz_m - z_band_gdl)
    xmin_mask = pore_coords[:, 0] <= x_band
    xmax_mask = pore_coords[:, 0] >= (lx_m - x_band)
    ymin_mask = pore_coords[:, 1] <= y_band
    ymax_mask = pore_coords[:, 1] >= (ly_m - y_band)

    # Guarantee every boundary face has at least 1 pore
    if not np.any(mem_mask):
        mem_mask[int(np.argmin(pore_coords[:, 2]))] = True
    if not np.any(gdl_mask):
        gdl_mask[int(np.argmax(pore_coords[:, 2]))] = True
    if not np.any(xmin_mask):
        xmin_mask[int(np.argmin(pore_coords[:, 0]))] = True
    if not np.any(xmax_mask):
        xmax_mask[int(np.argmax(pore_coords[:, 0]))] = True
    if not np.any(ymin_mask):
        ymin_mask[int(np.argmin(pore_coords[:, 1]))] = True
    if not np.any(ymax_mask):
        ymax_mask[int(np.argmax(pore_coords[:, 1]))] = True

    return PorousNetwork(
        pore_coords=pore_coords,
        pore_radius=pore_radius,
        pore_volume=pore_volume,
        throat_conns=throat_conns,
        throat_radius=throat_radius,
        throat_length=throat_length,
        region_id=region_id,
        region_names=tuple(s.name for s in layers),
        boundary_labels={
            "membrane": mem_mask,
            "gdl": gdl_mask,
            "x_min": xmin_mask,
            "x_max": xmax_mask,
            "y_min": ymin_mask,
            "y_max": ymax_mask,
        },
        pore_props={
            "contact_angle_rad": pore_theta,
            "ionomer_thickness_m": pore_ionomer,
            "ionomer_volume_m3": pore_ionomer_vol,
            "pore_wall_area_m2": pore_wall_area,
            "pt_area_m2": pore_pt_area,
            "is_crack": pore_is_crack,
            "is_primary_pore": pore_is_primary,
        },
        throat_props={
            "contact_angle_rad": throat_theta,
            "is_interfacial": is_interfacial,
            "is_crack": is_crack_throat,
            "area_multiplier": throat_area_mult,
        },
        domain_size_m=(lx_m, ly_m, lz_m),
        seed=seed,
        periodic_xy=periodic_xy,
        metadata={
            "z_interfaces_m": tuple(z_interfaces),
            "bimodal_topologies": tuple(s.bimodal_topology for s in layers),
        },
    )
