"""
Core physical constants, cosmological parameters, and Resonant Plenum Theory (RPT)
/ Harmonic Respiration Theory (HRT) foundational constants.

Author: Thomas J. Rund Jr.
"""

import numpy as np
from astropy import constants as const
from astropy import units as u

# ==============================================================================
# 1. Exact SI & Astrophysical Baseline Constants (CODATA / Astropy)
# ==============================================================================
C_LIGHT = const.c.to(u.m / u.s).value                  # 299792458.0 m/s
G_NEWTON = const.G.to(u.m**3 / (u.kg * u.s**2)).value  # 6.67430e-11 m^3 / (kg s^2)
HBAR = const.hbar.to(u.J * u.s).value                  # 1.054571817e-34 J s
K_BOLTZMANN = const.k_B.to(u.J / u.K).value            # 1.380649e-23 J/K
M_SUN = const.M_sun.to(u.kg).value                     # 1.98840987e30 kg
PC_TO_M = const.pc.to(u.m).value                       # 3.08567758e16 m
KPC_TO_M = (1.0 * u.kpc).to(u.m).value                 # 3.08567758e19 m
MPC_TO_M = (1.0 * u.Mpc).to(u.m).value                 # 3.08567758e22 m
AU_TO_M = const.au.to(u.m).value                       # 1.495978707e11 m

# ==============================================================================
# 2. Cosmological & Six-Axis Cubic Standing-Wave Equipartition Parameters
# ==============================================================================
# Local Hubble constant benchmark (SH0ES / local distance ladder)
H0_LOCAL_KMS_MPC = 73.04                               # km / s / Mpc
H0_LOCAL_SI = (H0_LOCAL_KMS_MPC * u.km / u.s / u.Mpc).to(1 / u.s).value

# Planck PR4 / CMB global benchmark
H0_CMB_KMS_MPC = 67.4                                  # km / s / Mpc
H0_CMB_SI = (H0_CMB_KMS_MPC * u.km / u.s / u.Mpc).to(1 / u.s).value

# RPT Six-Axis Cubic Standing-Wave Equipartition Acceleration Scale: a_0 = c * H_0 / 6
SIX_AXIS_DOF = 6.0
A0_RPT = (C_LIGHT * H0_LOCAL_SI) / SIX_AXIS_DOF        # ~ 1.183e-10 m/s^2
A0_RPT_CMB = (C_LIGHT * H0_CMB_SI) / SIX_AXIS_DOF      # ~ 1.092e-10 m/s^2

# CMB Monopole Temperature (FIRAS / Planck)
T_CMB_K = 2.7255                                       # Kelvin

# ==============================================================================
# 3. Observable Tubule Geometry & Covariant Plenum Bounds
# ==============================================================================
# Observable tubule inner and outer normalized minor-radius bounds
TUBULE_R_MIN_FACTOR = 0.27                             # 0.27 * R_minor
TUBULE_R_MAX_FACTOR = 0.58                             # 0.58 * R_minor

# Photonic decoherence correction factor (calibrated on Virgo cluster profile)
DECOHERENCE_C_VIRGO = 0.648

# ==============================================================================
# 4. Radiative Double-Reduction & Z_3 Hopf-Toroidal Mass Parameters
# ==============================================================================
KOIDE_Q_EXACT = 2.0 / 3.0
Z3_PHASE_ANGLES = np.array([0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0])

# ==============================================================================
# 5. Helper Functions
# ==============================================================================
def rpt_interpolating_mu(x: np.ndarray) -> np.ndarray:
    """
    Standard RPT/HRT radial acceleration interpolating function mu(x)
    where x = g_N / a_0.
    """
    x = np.asarray(x, dtype=float)
    return x / np.sqrt(1.0 + x**2)


def rpt_effective_acceleration(g_newton: np.ndarray, a0: float = A0_RPT) -> np.ndarray:
    """
    Computes total effective radial acceleration g_obs from baryonic Newtonian
    acceleration g_newton under six-axis plenum counterpressure.
    """
    g_n = np.asarray(g_newton, dtype=float)
    return g_n * np.sqrt(0.5 + 0.5 * np.sqrt(1.0 + (2.0 * a0 / np.maximum(g_n, 1e-30))**2))


if __name__ == "__main__":
    print(f"H0 (Local)        : {H0_LOCAL_KMS_MPC:.2f} km/s/Mpc ({H0_LOCAL_SI:.4e} s^-1)")
    print(f"a0_RPT (c*H0/6)   : {A0_RPT:.4e} m/s^2")
    print(f"Tubule Bounds     : [{TUBULE_R_MIN_FACTOR}, {TUBULE_R_MAX_FACTOR}] R_minor")
    print(f"Virgo C(Phi)      : {DECOHERENCE_C_VIRGO}")
