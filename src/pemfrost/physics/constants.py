"""Universal physical constants in pure SI units (CODATA 2018)."""

from __future__ import annotations

# Molar gas constant [J/(mol*K)]
R_GAS: float = 8.314462618

# Faraday constant [C/mol]
FARADAY: float = 96485.33212

# Boltzmann constant [J/K]
K_BOLTZMANN: float = 1.380649e-23

# Avogadro constant [1/mol]
N_AVOGADRO: float = 6.02214076e23

# Standard reference temperature and pressure
T_MELT_WATER: float = 273.15  # [K]
T_STD: float = 298.15  # [K]
P_ATM: float = 101325.0  # [Pa]

# Species molar masses [kg/mol]
M_H2O: float = 0.01801528
M_H2: float = 0.00201588
M_O2: float = 0.0319988
M_N2: float = 0.0280134

# Standard water latent heats at T_MELT_WATER = 273.15 K [J/kg]
# Source: NIST / IAPWS-95
L_FUS_REF: float = 333550.0  # [J/kg]
L_VAP_REF: float = 2500900.0  # [J/kg]
L_SUB_REF: float = L_FUS_REF + L_VAP_REF  # 2834450.0 [J/kg]

# Reference water/ice/gas thermal conductivities [W/(m*K)]
K_ICE_REF: float = 2.22
K_LIQUID_WATER_REF: float = 0.561
K_GAS_AIR_REF: float = 0.024
