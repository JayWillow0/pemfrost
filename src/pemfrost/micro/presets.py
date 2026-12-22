"""Out-of-the-box microscale T2 pore-network presets: ``cl_standard`` and ``cl_mpl_composite``."""

from __future__ import annotations

from pemfrost.core.registry import register_preset
from pemfrost.micro.generator import (
    BimodalTopology,
    MicroLayerSpec,
    PoreSizeDistribution,
    WettabilitySpec,
    generate_network,
)
from pemfrost.micro.network import PorousNetwork


@register_preset("cl_standard")
def build_cl_standard(
    *,
    n_pores: int = 2000,
    lx_m: float = 2.0e-5,
    ly_m: float = 2.0e-5,
    thickness_m: float = 1.0e-5,
    porosity: float = 0.35,
    ionomer_volume_fraction: float = 0.23,
    contact_angle_deg: float = 100.0,
    contact_angle_std_deg: float = 10.0,
    mean_coordination: float = 6.0,
    bimodal_topology: BimodalTopology = "agglomerate_backbone",
    seed: int = 42,
    periodic_xy: bool = False,
) -> PorousNetwork:
    """Build the standard single-layer 10 um bimodal catalyst-layer T2 network.

    Features bimodal pore-size distribution (primary intra-agglomerate ~6 nm +
    secondary inter-agglomerate ~45 nm) and slightly hydrophobic CL wettability
    (default 100 deg +- 10 deg).
    """
    cl_layer = MicroLayerSpec(
        name="CL",
        thickness_m=thickness_m,
        target_porosity=porosity,
        n_pores=n_pores,
        pore_dist=PoreSizeDistribution(
            kind="bimodal",
            primary_fraction=0.45,
            primary_mean_m=6.0e-9,
            primary_std_m=2.0e-9,
            secondary_mean_m=4.5e-8,
            secondary_std_m=1.5e-8,
            r_min_m=2.0e-9,
            r_max_m=1.5e-7,
        ),
        wettability=WettabilitySpec(
            kind="normal" if contact_angle_std_deg > 0.0 else "uniform",
            mean_deg=contact_angle_deg,
            std_deg=contact_angle_std_deg,
            min_deg=60.0,
            max_deg=150.0,
        ),
        mean_coordination=mean_coordination,
        bimodal_topology=bimodal_topology,
        is_catalyst_layer=True,
        ionomer_thickness_m=5.0e-9,
        ionomer_volume_fraction=ionomer_volume_fraction,
        pt_coverage_fraction=0.45,
    )
    return generate_network(
        [cl_layer],
        lx_m=lx_m,
        ly_m=ly_m,
        seed=seed,
        periodic_xy=periodic_xy,
    )


@register_preset("cl_mpl_composite")
def build_cl_mpl_composite(
    *,
    n_pores_cl: int = 3500,
    n_pores_mpl: int = 6500,
    lx_m: float = 3.0e-5,
    ly_m: float = 3.0e-5,
    cl_thickness_m: float = 1.0e-5,
    mpl_thickness_m: float = 2.0e-5,
    cl_porosity: float = 0.35,
    cl_ionomer_volume_fraction: float = 0.23,
    mpl_porosity: float = 0.45,
    cl_contact_angle_deg: float = 100.0,
    mpl_contact_angle_deg: float = 150.0,
    mpl_crack_fraction: float = 0.0,
    mean_coordination: float = 6.0,
    bimodal_topology: BimodalTopology = "agglomerate_backbone",
    seed: int = 42,
    periodic_xy: bool = False,
) -> PorousNetwork:
    """Build the two-layer CL (10 um, 100 deg) + MPL (20 um, 150 deg) composite T2 network.

    Default pore count is 10,000 pores (3,500 CL + 6,500 MPL) with continuous
    interfacial throats across ``z = 10 um``.
    """
    cl_layer = MicroLayerSpec(
        name="CL",
        thickness_m=cl_thickness_m,
        target_porosity=cl_porosity,
        n_pores=n_pores_cl,
        pore_dist=PoreSizeDistribution(
            kind="bimodal",
            primary_fraction=0.45,
            primary_mean_m=6.0e-9,
            primary_std_m=2.0e-9,
            secondary_mean_m=4.5e-8,
            secondary_std_m=1.5e-8,
            r_min_m=2.0e-9,
            r_max_m=1.5e-7,
        ),
        wettability=WettabilitySpec(
            kind="normal",
            mean_deg=cl_contact_angle_deg,
            std_deg=8.0,
            min_deg=60.0,
            max_deg=145.0,
        ),
        mean_coordination=mean_coordination,
        bimodal_topology=bimodal_topology,
        is_catalyst_layer=True,
        ionomer_thickness_m=5.0e-9,
        ionomer_volume_fraction=cl_ionomer_volume_fraction,
        pt_coverage_fraction=0.45,
    )
    mpl_layer = MicroLayerSpec(
        name="MPL",
        thickness_m=mpl_thickness_m,
        target_porosity=mpl_porosity,
        n_pores=n_pores_mpl,
        pore_dist=PoreSizeDistribution(
            kind="lognormal",
            mean_m=1.2e-7,
            std_m=5.0e-8,
            r_min_m=1.5e-8,
            r_max_m=5.0e-7,
        ),
        wettability=WettabilitySpec(
            kind="normal",
            mean_deg=mpl_contact_angle_deg,
            std_deg=6.0,
            min_deg=110.0,
            max_deg=170.0,
        ),
        mean_coordination=mean_coordination,
        is_catalyst_layer=False,
        ionomer_thickness_m=0.0,
        ionomer_volume_fraction=0.0,
        pt_coverage_fraction=0.0,
        crack_fraction=mpl_crack_fraction,
        crack_radius_m=4.0e-7,
    )
    return generate_network(
        [cl_layer, mpl_layer],
        lx_m=lx_m,
        ly_m=ly_m,
        seed=seed,
        periodic_xy=periodic_xy,
    )
