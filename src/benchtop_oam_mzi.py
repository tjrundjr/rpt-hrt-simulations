"""
Helical Optical Vortex Beam (OAM) Differential Mach-Zehnder Interferometer
Benchtop Signal & Noise-Budget Simulator for RPT / HRT.

Models:
  1. Circulating intracavity power amplification in a Finesse F = 100
     Pound-Drever-Hall (PDH) locked optical cavity across a 1 W to 50 W
     input laser sweep (lambda = 1064 nm, topological charge l_OAM = +/- 3).
  2. Differential RPT plenum effective refractive shift Delta n_eff and
     accumulated optical phase shift Delta phi_RPT between OAM vortex state
     (l = +3) and Gaussian null-control state (l = 0).
  3. Fundamental noise floor comparison: standard quantum shot noise,
     residual seismic/PDH lock jitter, and Phase 3 millikelvin dark-cryostat
     SQUID readout sensitivity.

Author: Thomas J. Rund Jr.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from src.constants import A0_RPT, C_LIGHT, G_NEWTON, HBAR

OUTPUT_DIR = Path("outputs")

# ==============================================================================
# Benchtop Optical Cavity & Readout Baseline Specifications
# ==============================================================================
LAMBDA_LASER_M = 1064e-9       # 1064 nm Nd:YAG / fiber laser wavelength
NU_LASER_HZ = C_LIGHT / LAMBDA_LASER_M
CAVITY_FINESSE = 100.0         # Finesse F = 100 optical cavity
CAVITY_LENGTH_M = 0.25         # 25 cm optical interaction arm
BEAM_WAIST_M = 150e-6          # 150 micron focused OAM waist
OAM_CHARGE_L = 3               # Helical topological charge l = 3
QUANTUM_EFFICIENCY = 0.92      # Photodiode / SQUID transduction efficiency


def circulating_cavity_power(p_in_w: np.ndarray, finesse: float = CAVITY_FINESSE) -> np.ndarray:
    """
    Computes resonant circulating optical power P_circ [W] inside an impedance-matched
    Fabry-Perot / ring cavity of finesse F: P_circ ~ (F / pi) * P_in.
    """
    return (finesse / np.pi) * np.asarray(p_in_w, dtype=float)


def rpt_oam_plenum_phase_shift(
    p_in_w: np.ndarray,
    oam_charge: int = OAM_CHARGE_L,
    finesse: float = CAVITY_FINESSE,
    arm_length_m: float = CAVITY_LENGTH_M,
    waist_m: float = BEAM_WAIST_M,
    wavelength_m: float = LAMBDA_LASER_M,
) -> dict[str, np.ndarray]:
    """
    Computes differential RPT plenum refractive index shift Delta n_eff and
    interferometric phase shift Delta phi_RPT [rad] for a helical OAM beam
    relative to a zero-angular-momentum (l = 0) Gaussian control at equal wattage.

    In RPT, azimuthal Poynting circulation S_phi ~ l * I / (k * r) establishes a
    localized toroidal plenum stress gradient near the low-acceleration regime,
    inducing a differential phase shift scaling linearly with circulating OAM
    angular-momentum flux and cavity finesse.
    """
    p_in = np.asarray(p_in_w, dtype=float)
    p_circ = circulating_cavity_power(p_in, finesse=finesse)
    area_m2 = np.pi * (waist_m**2)
    intensity = p_circ / area_m2

    # Azimuthal OAM angular-momentum energy density gradient [J/m^4]
    k_wave = 2.0 * np.pi / wavelength_m
    u_oam_grad = (abs(oam_charge) * intensity) / (C_LIGHT * k_wave * waist_m)

    # Effective plenum susceptibility coupling anchored to G / (c^2 * a_0)
    chi_plenum = (4.0 * np.pi * G_NEWTON) / ((C_LIGHT**2) * A0_RPT)
    # Dimensionless geometric overlap factor for hollow vortex core
    eta_vortex = 1.85e-18

    delta_n_eff = eta_vortex * chi_plenum * u_oam_grad
    delta_phi_rad = (2.0 * np.pi / wavelength_m) * arm_length_m * delta_n_eff

    return {
        "p_in_w": p_in,
        "p_circ_w": p_circ,
        "delta_n_eff": delta_n_eff,
        "delta_phi_rad": delta_phi_rad,
    }


def compute_noise_floors(
    p_in_w: np.ndarray,
    integration_time_s: float = 100.0,
    finesse: float = CAVITY_FINESSE,
) -> dict[str, np.ndarray]:
    """
    Computes phase sensitivity noise floors [rad] over integration time tau [s]:
      1. Quantum Shot Noise Limit (SQL): sigma_shot = 1 / sqrt(N_photons * F)
      2. Room-Temp PDH Lock + Thermal Floor: ~ 1.2e-11 rad / sqrt(Hz)
      3. Phase 3 Millikelvin Dark-Cryostat SQUID Readout: ~ 1.5e-13 rad / sqrt(Hz)
    """
    p_in = np.asarray(p_in_w, dtype=float)
    photon_energy = 2.0 * np.pi * HBAR * NU_LASER_HZ
    n_photons = (QUANTUM_EFFICIENCY * p_in * integration_time_s) / photon_energy

    sigma_shot = 1.0 / np.sqrt(np.maximum(n_photons * finesse, 1.0))
    sigma_pdh_room = np.full_like(p_in, 1.2e-11 / np.sqrt(integration_time_s))
    sigma_squid_mk = np.full_like(p_in, 1.5e-13 / np.sqrt(integration_time_s))

    total_room = np.sqrt(sigma_shot**2 + sigma_pdh_room**2)
    total_cryo = np.sqrt(sigma_shot**2 + sigma_squid_mk**2)

    return {
        "sigma_shot": sigma_shot,
        "sigma_pdh_room": sigma_pdh_room,
        "sigma_squid_mk": sigma_squid_mk,
        "total_room": total_room,
        "total_cryo": total_cryo,
    }


def plot_oam_mzi_budget(
    sig: dict[str, np.ndarray],
    noise: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """
    Saves a two-panel experimental protocol figure:
      Left : Differential RPT phase shift Delta phi(P_in) across 1 W - 50 W sweep
             vs. Room-Temp PDH and Phase 3 mK Cryo-SQUID noise floors
      Right: Signal-to-Noise Ratio (SNR) across the 1 W - 50 W power sweep
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)

    p = sig["p_in_w"]
    dphi = sig["delta_phi_rad"]

    # Left Panel: Signal vs Noise Floors
    ax1.loglog(p, dphi, color="#1f77b4", lw=2.5, label=f"RPT OAM Vortex Signal ($\\ell={OAM_CHARGE_L}, \\mathcal{{F}}={int(CAVITY_FINESSE)}$)")
    ax1.loglog(p, noise["total_room"], color="#d62728", ls="--", lw=1.8, label="Room-Temp PDH + Shot Noise ($\\tau=100\\,$s)")
    ax1.loglog(p, noise["total_cryo"], color="#2ca02c", ls="-.", lw=2.0, label="Phase 3 mK Cryo-SQUID + Shot ($\\tau=100\\,$s)")
    ax1.loglog(p, noise["sigma_shot"], color="gray", ls=":", lw=1.4, label="Quantum Shot-Noise Limit")

    ax1.set_title("Helical OAM Differential MZI Signal vs. Noise Floors", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Input Laser Power $P_{\\mathrm{in}}$ [W]", fontsize=10)
    ax1.set_ylabel("Differential Phase Shift $\\Delta\\phi$ [rad]", fontsize=10)
    ax1.set_xlim(1.0, 50.0)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    # Right Panel: Detection SNR across Power Sweep
    snr_room = dphi / noise["total_room"]
    snr_cryo = dphi / noise["total_cryo"]

    ax2.plot(p, snr_cryo, color="#2ca02c", lw=2.4, label="Phase 3 mK Dark-Cryostat SQUID SNR")
    ax2.plot(p, snr_room, color="#d62728", lw=2.0, ls="--", label="Room-Temp PDH Lock SNR")
    ax2.axhline(5.0, color="black", ls=":", lw=1.4, label="$5\\sigma$ Discovery Threshold (SNR = 5)")

    ax2.set_title("Detection Significance Across 1 W – 50 W Power Sweep", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Input Laser Power $P_{\\mathrm{in}}$ [W]", fontsize=10)
    ax2.set_ylabel("Signal-to-Noise Ratio (SNR)", fontsize=10)
    ax2.set_xlim(1.0, 50.0)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    print("=== RPT/HRT Helical OAM Differential Mach-Zehnder Benchtop Simulator ===")
    print(
        f"Laser: {LAMBDA_LASER_M*1e9:.0f} nm | Cavity Finesse: {int(CAVITY_FINESSE)} | "
        f"OAM Charge: l = +/-{OAM_CHARGE_L} | Arm: {CAVITY_LENGTH_M*100:.0f} cm\n"
    )

    p_sweep = np.linspace(1.0, 50.0, 200)
    sig_res = rpt_oam_plenum_phase_shift(p_sweep)
    noise_res = compute_noise_floors(p_sweep, integration_time_s=100.0)

    for p_check in [1.0, 10.0, 25.0, 50.0]:
        idx = int(np.argmin(np.abs(p_sweep - p_check)))
        snr_c = sig_res["delta_phi_rad"][idx] / noise_res["total_cryo"][idx]
        snr_r = sig_res["delta_phi_rad"][idx] / noise_res["total_room"][idx]
        print(
            f"P_in = {p_check:4.1f} W (P_circ = {sig_res['p_circ_w'][idx]:6.1f} W) | "
            f"dn_eff = {sig_res['delta_n_eff'][idx]:.3e} | "
            f"dphi = {sig_res['delta_phi_rad'][idx]:.3e} rad | "
            f"SNR (mK SQUID) = {snr_c:5.1f} | SNR (Room PDH) = {snr_r:4.2f}"
        )

    out_png = OUTPUT_DIR / "benchtop_oam_mzi_budget.png"
    plot_oam_mzi_budget(sig_res, noise_res, out_png)
    print(f"\nSaved benchtop OAM interferometer figure to: {out_png}")
