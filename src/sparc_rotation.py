"""
SPARC Galactic Rotation Curve & Radial Acceleration Relation (RAR) Solver
for Resonant Plenum Theory (RPT) / Harmonic Respiration Theory (HRT).

Validates the zero-parameter six-axis acceleration scale a_0 = c*H_0/6 against
baryonic mass models (Freeman exponential disk + gas) and SPARC rotmod tables.

Author: Thomas J. Rund Jr.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0, i1, k0, k1

from src.constants import (
    A0_RPT,
    G_NEWTON,
    KPC_TO_M,
    M_SUN,
    rpt_effective_acceleration,
)

OUTPUT_DIR = Path("outputs")
DATA_DIR = Path("data")


def freeman_disk_v_newton(r_kpc: np.ndarray, m_disk_msun: float, r_d_kpc: float) -> np.ndarray:
    """
    Exact Newtonian circular velocity [km/s] for an infinitely thin
    exponential baryonic disk of total mass M_disk and scale length R_d.
    """
    r_kpc = np.maximum(np.asarray(r_kpc, dtype=float), 1e-4)
    y = r_kpc / (2.0 * r_d_kpc)
    # Bessel function factor y^2 * [I0(y)K0(y) - I1(y)K1(y)]
    bessel_term = np.maximum(i0(y) * k0(y) - i1(y) * k1(y), 0.0)
    v2_si = (2.0 * G_NEWTON * (m_disk_msun * M_SUN) / (r_d_kpc * KPC_TO_M)) * (y**2) * bessel_term
    return np.sqrt(v2_si) / 1e3  # km/s


def predict_rpt_rotation_curve(
    r_kpc: np.ndarray,
    v_gas_kms: np.ndarray,
    v_disk_kms: np.ndarray,
    v_bul_kms: np.ndarray | None = None,
    ml_disk: float = 0.5,
    ml_bul: float = 0.7,
    a0: float = A0_RPT,
) -> dict[str, np.ndarray]:
    """
    Computes Newtonian baryonic velocity V_bar and RPT/HRT predicted circular
    velocity V_RPT from SPARC component velocity profiles (at M/L = 1 M_sun/L_sun).
    """
    r_m = np.asarray(r_kpc, dtype=float) * KPC_TO_M
    v_bul = np.zeros_like(v_disk_kms) if v_bul_kms is None else np.asarray(v_bul_kms, dtype=float)

    # Total baryonic Newtonian velocity squared (preserving sign for gas depression)
    v_bar_sq = (
        np.sign(v_gas_kms) * (v_gas_kms**2)
        + ml_disk * (v_disk_kms**2)
        + ml_bul * (v_bul**2)
    )
    v_bar_kms = np.sqrt(np.maximum(v_bar_sq, 0.0))

    # Newtonian baryonic centripetal acceleration g_N [m/s^2]
    g_newton = ((v_bar_kms * 1e3) ** 2) / np.maximum(r_m, 1e-10)

    # Effective RPT acceleration & circular velocity
    g_rpt = rpt_effective_acceleration(g_newton, a0=a0)
    v_rpt_kms = np.sqrt(g_rpt * r_m) / 1e3

    return {
        "r_kpc": r_kpc,
        "v_bar_kms": v_bar_kms,
        "v_rpt_kms": v_rpt_kms,
        "g_newton": g_newton,
        "g_rpt": g_rpt,
    }


def load_sparc_rotmod(filepath: Path) -> dict[str, np.ndarray]:
    """
    Loads an official SPARC *_rotmod.dat table with columns:
    Rad [kpc], Vobs [km/s], errV [km/s], Vgas [km/s], Vdisk [km/s], Vbul [km/s], SBdisk, SBbul
    """
    raw = np.loadtxt(filepath, comments="#")
    return {
        "r_kpc": raw[:, 0],
        "v_obs_kms": raw[:, 1],
        "v_err_kms": raw[:, 2],
        "v_gas_kms": raw[:, 3],
        "v_disk_kms": raw[:, 4],
        "v_bul_kms": raw[:, 5],
    }


def build_benchmark_galaxies() -> dict[str, dict[str, np.ndarray]]:
    """
    Constructs representative SPARC benchmark galaxies spanning low-mass dwarfs
    to massive spirals (including NGC 3198) for immediate zero-download testing.
    """
    benchmarks = {
        "NGC 3198 (Spiral)": {
            "r_kpc": np.linspace(1.0, 44.0, 45),
            "m_disk": 3.4e10,
            "r_d": 3.14,
            "m_gas": 1.1e10,
            "r_gas": 9.5,
            "v_flat_ref": 150.0,
        },
        "NGC 2403 (Late Spiral)": {
            "r_kpc": np.linspace(0.5, 20.0, 40),
            "m_disk": 1.1e10,
            "r_d": 1.81,
            "m_gas": 4.5e9,
            "r_gas": 5.2,
            "v_flat_ref": 134.0,
        },
        "DDO 154 (Gas-Rich Dwarf)": {
            "r_kpc": np.linspace(0.3, 8.0, 35),
            "m_disk": 5.0e7,
            "r_d": 0.72,
            "m_gas": 3.8e8,
            "r_gas": 2.1,
            "v_flat_ref": 47.0,
        },
    }

    results = {}
    for name, cfg in benchmarks.items():
        r = cfg["r_kpc"]
        v_disk = freeman_disk_v_newton(r, cfg["m_disk"], cfg["r_d"])
        v_gas = freeman_disk_v_newton(r, cfg["m_gas"], cfg["r_gas"])
        pred = predict_rpt_rotation_curve(r, v_gas, v_disk, ml_disk=1.0)
        pred["v_flat_ref"] = cfg["v_flat_ref"]
        results[name] = pred

    return results


def plot_sparc_validation(results: dict[str, dict[str, np.ndarray]], save_path: Path) -> None:
    """
    Generates a two-panel figure:
      Left : Rotation curves V(r) comparing Newtonian baryons vs. RPT plenum prediction
      Right: Radial Acceleration Relation (RAR) across all tested galaxies
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=160)

    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    # Panel 1: Galactic Rotation Curves
    for idx, (name, res) in enumerate(results.items()):
        c = colors[idx % len(colors)]
        r = res["r_kpc"]
        ax1.plot(r, res["v_rpt_kms"], color=c, lw=2.3, label=f"{name} — RPT ($a_0 = cH_0/6$)")
        ax1.plot(r, res["v_bar_kms"], color=c, lw=1.4, ls="--", alpha=0.75)

    ax1.plot([], [], color="gray", lw=1.4, ls="--", label="Baryonic Newtonian ($V_{\\mathrm{bar}}$)")
    ax1.set_title("SPARC Benchmark Rotation Curves (RPT Plenum)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Galactocentric Radius $r$ [kpc]", fontsize=10)
    ax1.set_ylabel("Circular Velocity $V(r)$ [km/s]", fontsize=10)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Panel 2: Radial Acceleration Relation (RAR)
    g_n_grid = np.logspace(-13, -8.5, 300)
    g_rpt_grid = rpt_effective_acceleration(g_n_grid, a0=A0_RPT)

    ax2.loglog(g_n_grid, g_n_grid, color="gray", ls=":", lw=1.5, label="1:1 Newtonian ($g_{\\mathrm{obs}} = g_{\\mathrm{bar}}$)")
    ax2.loglog(g_n_grid, g_rpt_grid, color="black", lw=2.2, label=f"RPT Analytical RAR ($a_0 = {A0_RPT:.2e}\\,\\mathrm{{m/s^2}}$)")
    ax2.axvline(A0_RPT, color="#ff7f0e", ls="--", lw=1.2, alpha=0.85, label="$a_0 = cH_0/6$ Transition Scale")

    for idx, (name, res) in enumerate(results.items()):
        c = colors[idx % len(colors)]
        ax2.scatter(res["g_newton"], res["g_rpt"], s=18, color=c, alpha=0.85, label=name)

    ax2.set_title("Radial Acceleration Relation (RAR)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Baryonic Newtonian Acceleration $g_{\\mathrm{bar}}$ [$\\mathrm{m/s^2}$]", fontsize=10)
    ax2.set_ylabel("Effective RPT Acceleration $g_{\\mathrm{obs}}$ [$\\mathrm{m/s^2}$]", fontsize=10)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    print("=== RPT/HRT SPARC Galactic Rotation Curve & RAR Solver ===")
    print(f"Using zero-parameter acceleration scale: a0 = {A0_RPT:.4e} m/s^2\n")

    benchmark_results = build_benchmark_galaxies()
    for galaxy_name, res in benchmark_results.items():
        v_outer_bar = res["v_bar_kms"][-1]
        v_outer_rpt = res["v_rpt_kms"][-1]
        v_ref = res["v_flat_ref"]
        rel_err = 100.0 * (v_outer_rpt - v_ref) / v_ref
        print(
            f"{galaxy_name:<26} | R_max = {res['r_kpc'][-1]:4.1f} kpc | "
            f"V_bar = {v_outer_bar:5.1f} km/s -> V_RPT = {v_outer_rpt:5.1f} km/s "
            f"(Obs V_flat ~ {v_ref:5.1f} km/s, diff: {rel_err:+5.1f}%)"
        )

    # Check if any real SPARC *_rotmod.dat files are present in data/
    rotmod_files = sorted(DATA_DIR.glob("*_rotmod.dat"))
    if rotmod_files:
        print(f"\nFound {len(rotmod_files)} SPARC *_rotmod.dat file(s) in data/:")
        for f in rotmod_files:
            sparc_data = load_sparc_rotmod(f)
            pred = predict_rpt_rotation_curve(
                sparc_data["r_kpc"],
                sparc_data["v_gas_kms"],
                sparc_data["v_disk_kms"],
                sparc_data["v_bul_kms"],
            )
            chi2_red = np.mean(((pred["v_rpt_kms"] - sparc_data["v_obs_kms"]) / np.maximum(sparc_data["v_err_kms"], 1.0)) ** 2)
            print(f"  - {f.name}: reduced chi^2 = {chi2_red:.2f}")

    out_file = OUTPUT_DIR / "sparc_rar_validation.png"
    plot_sparc_validation(benchmark_results, out_file)
    print(f"\nSaved verification figure to: {out_file}")
