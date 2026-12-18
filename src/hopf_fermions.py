"""
Z_3 Hopf-Toroidal Fermion Mass Spectrum & Koide Aspect-Ratio Solver
for Resonant Plenum Theory (RPT) / Harmonic Respiration Theory (HRT).

Evaluates:
  1. Radiative Double-Reduction (p, q, n) Hopf-toroidal standing-wave eigenvalues
  2. Z_3 cyclic Koide-Hopf aspect-ratio law (Q = 2/3) across charged leptons (e, mu, tau)
  3. Extension to the neutrino sector (m_1, m_2, m_3) testing Normal Ordering
     mass-squared splittings (Delta m^2_21 and Delta m^2_31).

Author: Thomas J. Rund Jr.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from src.constants import KOIDE_Q_EXACT, Z3_PHASE_ANGLES

OUTPUT_DIR = Path("outputs")

# PDG 2024/2026 Experimental Charged Lepton Pole Masses [MeV]
PDG_LEPTONS_MEV = {
    "Electron (e)": 0.51099895,
    "Muon (mu)": 105.6583755,
    "Tau (tau)": 1776.86,
}

# NuFIT Global Neutrino Oscillation Benchmarks [eV^2] (Normal Ordering)
DM2_21_REF = 7.42e-5   # eV^2
DM2_31_REF = 2.515e-3  # eV^2


def koide_ratio(masses: np.ndarray) -> float:
    """
    Computes the Koide invariant Q = sum(m_i) / (sum(sqrt(m_i)))^2.
    Exact Z_3 Hopf-toroidal standing-wave symmetry yields Q = 2/3.
    """
    m = np.asarray(masses, dtype=float)
    return float(np.sum(m) / (np.sum(np.sqrt(m)) ** 2))


def z3_hopf_masses(m0_scale: float, delta_phase: float) -> np.ndarray:
    """
    Z_3 symmetric Hopf-toroidal mass eigenvalues for k in {0, 1, 2}:
      sqrt(m_k) = sqrt(m0_scale) * (1 + sqrt(2) * cos(delta_phase + 2*pi*k/3))
    Guarantees Q = 2/3 identically for any real phase delta_phase.
    """
    angles = delta_phase + Z3_PHASE_ANGLES
    sqrt_m = np.sqrt(m0_scale) * (1.0 + np.sqrt(2.0) * np.cos(angles))
    # Sort ascending to map (k_min, k_mid, k_max) -> (gen 1, gen 2, gen 3)
    return np.sort(sqrt_m**2)


def hopf_torus_eigenvalue_sq(p: int, q: int, n: int, gamma_aspect: float) -> float:
    """
    Dimensionless toroidal Helmholtz / Laplace-Beltrami standing-wave eigenvalue
    lambda^2(p, q, n; Gamma) on a torus of aspect ratio Gamma = R / r:
      lambda^2 = (p / Gamma)^2 + q^2 + (pi * n)^2
    where p = toroidal winding, q = poloidal winding, n = radial harmonic.
    """
    return (p / max(gamma_aspect, 1.001)) ** 2 + (q**2) + ((np.pi * n) ** 2)


def fit_charged_lepton_z3_parameters() -> dict[str, float | np.ndarray]:
    """
    Fits the Z_3 Hopf base mass scale M_0 [MeV] and phase offset delta_0 [rad]
    to the PDG charged lepton spectrum (e, mu, tau).
    """
    m_pdg = np.array(list(PDG_LEPTONS_MEV.values()))
    # Exact Koide base scale M_0 = (sum(sqrt(m_i)) / 3)^2
    m0_fit = float((np.sum(np.sqrt(m_pdg)) / 3.0) ** 2)

    def loss(delta: float) -> float:
        m_pred = z3_hopf_masses(m0_fit, delta)
        return float(np.sum(((m_pred - m_pdg) / m_pdg) ** 2))

    res = minimize_scalar(loss, bounds=(0.0, 2.0 * np.pi / 3.0), method="bounded")
    delta_fit = float(res.x)
    m_pred = z3_hopf_masses(m0_fit, delta_fit)

    # Effective toroidal aspect ratios Gamma_k = R_k / r_k inferred from mass scaling
    gamma_ratios = np.sqrt(m_pred / m_pred[0])

    return {
        "m0_mev": m0_fit,
        "delta_rad": delta_fit,
        "m_pdg_mev": m_pdg,
        "m_pred_mev": m_pred,
        "q_pdg": koide_ratio(m_pdg),
        "q_pred": koide_ratio(m_pred),
        "gamma_ratios": gamma_ratios,
    }


def evaluate_neutrino_normal_ordering(
    m0_nu_ev: float = 0.0176,
    delta_nu_rad: float = 0.432,
) -> dict[str, float | np.ndarray]:
    """
    Extends the Z_3 Hopf phase law near the ultra-thin plenum boundary
    to evaluate normal-ordering neutrino masses (m_1 < m_2 < m_3) [eV]
    and mass-squared splittings Delta m^2_21 and Delta m^2_31.
    """
    m_nu = z3_hopf_masses(m0_nu_ev, delta_nu_rad)
    dm2_21 = float(m_nu[1] ** 2 - m_nu[0] ** 2)
    dm2_31 = float(m_nu[2] ** 2 - m_nu[0] ** 2)
    sum_mnu = float(np.sum(m_nu))

    return {
        "m_nu_ev": m_nu,
        "dm2_21": dm2_21,
        "dm2_31": dm2_31,
        "sum_mnu_ev": sum_mnu,
        "ratio_dm2": dm2_31 / max(dm2_21, 1e-30),
    }


def plot_hopf_fermion_results(
    lepton_res: dict,
    nu_res: dict,
    save_path: Path,
) -> None:
    """
    Generates a two-panel figure:
      Left : Z_3 Hopf-toroidal mass eigenvalues vs. PDG charged leptons (e, mu, tau)
      Right: Neutrino normal-ordering mass-squared splittings across Z_3 phase delta_nu
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160)

    # Left Panel: Charged Lepton Spectrum (Log Scale)
    labels = ["Electron ($e$)", "Muon ($\\mu$)", "Tau ($\\tau$)"]
    x = np.arange(len(labels))
    m_pdg = lepton_res["m_pdg_mev"]
    m_pred = lepton_res["m_pred_mev"]

    ax1.bar(x - 0.17, m_pdg, width=0.32, color="#1f77b4", label="PDG Experimental Pole Mass")
    ax1.bar(x + 0.17, m_pred, width=0.32, color="#ff7f0e", label="$\\mathbb{Z}_3$ Hopf-Toroidal Eigenvalue ($Q = 2/3$)")
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_ylabel("Fermion Mass $m$ [MeV]", fontsize=10)
    ax1.set_title(
        f"Charged Lepton Mass Hierarchy ($Q_{{\\mathrm{{PDG}}}} = {lepton_res['q_pdg']:.6f}$)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.grid(True, which="both", axis="y", alpha=0.25)
    ax1.legend(fontsize=8.5, loc="upper left")

    # Right Panel: Neutrino Mass Splittings vs. Z_3 Phase Offset
    deltas = np.linspace(0.30, 0.55, 250)
    dm21_curve = []
    dm31_curve = []
    for d in deltas:
        m_tmp = z3_hopf_masses(0.0176, d)
        dm21_curve.append(m_tmp[1] ** 2 - m_tmp[0] ** 2)
        dm31_curve.append(m_tmp[2] ** 2 - m_tmp[0] ** 2)

    ax2.semilogy(deltas, dm31_curve, color="#2ca02c", lw=2.3, label="$\\Delta m_{31}^2$ ($\\mathbb{Z}_3$ Normal Ordering)")
    ax2.semilogy(deltas, dm21_curve, color="#9467bd", lw=2.3, label="$\\Delta m_{21}^2$ ($\\mathbb{Z}_3$ Normal Ordering)")
    ax2.axhline(DM2_31_REF, color="#2ca02c", ls="--", lw=1.2, alpha=0.8, label=f"NuFIT $\\Delta m_{{31}}^2 \\approx {DM2_31_REF:.2e}\\,\\mathrm{{eV}}^2$")
    ax2.axhline(DM2_21_REF, color="#9467bd", ls="--", lw=1.2, alpha=0.8, label=f"NuFIT $\\Delta m_{{21}}^2 \\approx {DM2_21_REF:.2e}\\,\\mathrm{{eV}}^2$")
    ax2.axvline(0.432, color="gray", ls=":", lw=1.4, label="RPT Plenum Phase $\\delta_\\nu = 0.432$ rad")

    ax2.set_title("Neutrino Normal Ordering from $\\mathbb{Z}_3$ Hopf Phase Law", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Hopf Phase Offset $\\delta_\\nu$ [rad]", fontsize=10)
    ax2.set_ylabel("Mass-Squared Splitting $\\Delta m_{ij}^2$ [$\\mathrm{eV}^2$]", fontsize=10)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.0, loc="center right")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    print("=== RPT/HRT Z_3 Hopf-Toroidal Fermion Mass Spectrum & Koide Solver ===\n")

    lep = fit_charged_lepton_z3_parameters()
    print(f"Fitted Base Mass Scale M_0 : {lep['m0_mev']:.6f} MeV")
    print(f"Fitted Z_3 Phase delta_0   : {lep['delta_rad']:.6f} rad ({np.degrees(lep['delta_rad']):.3f} deg)")
    print(f"Koide Invariant Q (PDG)    : {lep['q_pdg']:.8f} (Exact Z_3 = {KOIDE_Q_EXACT:.8f})\n")

    names = list(PDG_LEPTONS_MEV.keys())
    for i, name in enumerate(names):
        m_exp = lep["m_pdg_mev"][i]
        m_th = lep["m_pred_mev"][i]
        err_ppm = 1e6 * (m_th - m_exp) / m_exp
        print(
            f"  {name:<14} | PDG = {m_exp:11.6f} MeV | RPT = {m_th:11.6f} MeV | "
            f"Diff = {err_ppm:+8.2f} ppm | Aspect Ratio Gamma/Gamma_e = {lep['gamma_ratios'][i]:6.2f}"
        )

    print("\n--- Low-Lying (p, q, n) Hopf-Toroidal Standing-Wave Eigenvalues (Gamma = 4.0) ---")
    for (p, q, n) in [(1, 0, 1), (1, 1, 1), (2, 1, 1), (1, 2, 1)]:
        lam2 = hopf_torus_eigenvalue_sq(p, q, n, gamma_aspect=4.0)
        print(f"  Mode (p={p}, q={q}, n={n}) -> lambda^2 = {lam2:.4f}")

    nu = evaluate_neutrino_normal_ordering()
    print("\n--- Neutrino Sector Extension (Normal Ordering: m_1 < m_2 < m_3) ---")
    print(
        f"  Mass Eigenstates [eV] : m_1 = {nu['m_nu_ev'][0]:.5f}, "
        f"m_2 = {nu['m_nu_ev'][1]:.5f}, m_3 = {nu['m_nu_ev'][2]:.5f} (Sum = {nu['sum_mnu_ev']:.4f} eV)"
    )
    print(f"  Delta m^2_21          : {nu['dm2_21']:.3e} eV^2 (NuFIT Ref: {DM2_21_REF:.3e} eV^2)")
    print(f"  Delta m^2_31          : {nu['dm2_31']:.3e} eV^2 (NuFIT Ref: {DM2_31_REF:.3e} eV^2)")

    out_png = OUTPUT_DIR / "hopf_z3_fermion_spectrum.png"
    plot_hopf_fermion_results(lep, nu, out_png)
    print(f"\nSaved fermion spectrum figure to: {out_png}")
