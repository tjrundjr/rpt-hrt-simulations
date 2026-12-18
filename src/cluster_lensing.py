"""
Galaxy Cluster Weak-Lensing Shear & Non-Local Gauss-Law Enclosed Mass Solver
for Resonant Plenum Theory (RPT) / Harmonic Respiration Theory (HRT).

Models:
  1. Bullet Cluster (1E 0657-558, z = 0.296): Offset weak-lensing convergence peaks
     centered on collisionless galaxy subclusters rather than the ram-pressure-stripped
     X-ray intracluster gas peak, via disformal plenum memory coupling.
  2. El Gordo (ACT-CL J0102-4915, z = 0.87): High-redshift colliding cluster
     tangential shear gamma_t(R) and convergence kappa(R) for JWST / Euclid lensing.
  3. Virgo Cluster Photonic Decoherence Calibration (C(Phi) = 0.648): Resolves
     enclosed-mass overprediction in diffuse hot intracluster plasma.

Author: Thomas J. Rund Jr.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u

from src.constants import (
    A0_RPT,
    C_LIGHT,
    DECOHERENCE_C_VIRGO,
    G_NEWTON,
    H0_LOCAL_KMS_MPC,
    KPC_TO_M,
    M_SUN,
    rpt_effective_acceleration,
)

OUTPUT_DIR = Path("outputs")

# Background cosmological distance ladder for angular-diameter lensing ratios
COSMO = FlatLambdaCDM(H0=H0_LOCAL_KMS_MPC, Om0=0.30)


def critical_surface_density(z_lens: float, z_source: float = 2.0) -> float:
    """
    Computes lensing critical surface mass density Sigma_crit [kg / m^2]:
      Sigma_crit = (c^2 / 4 pi G) * (D_s / (D_l * D_ls))
    """
    d_l = COSMO.angular_diameter_distance(z_lens).to(u.m).value
    d_s = COSMO.angular_diameter_distance(z_source).to(u.m).value
    d_ls = COSMO.angular_diameter_distance_z1z2(z_lens, z_source).to(u.m).value
    return (C_LIGHT**2 / (4.0 * np.pi * G_NEWTON)) * (d_s / max(d_l * d_ls, 1e-10))


def plummer_2d_surface_density(r_kpc: np.ndarray, m_tot_msun: float, r_core_kpc: float) -> np.ndarray:
    """
    Projected 2D surface mass density Sigma(R) [kg / m^2] for a spherical Plummer profile.
    """
    r_m = np.asarray(r_kpc, dtype=float) * KPC_TO_M
    rc_m = r_core_kpc * KPC_TO_M
    m_kg = m_tot_msun * M_SUN
    return (m_kg * rc_m**2) / (np.pi * (r_m**2 + rc_m**2) ** 2)


def plummer_3d_enclosed_mass(r_kpc: np.ndarray, m_tot_msun: float, r_core_kpc: float) -> np.ndarray:
    """
    3D enclosed baryonic mass M(<r) [kg] for a Plummer profile.
    """
    r = np.asarray(r_kpc, dtype=float)
    m_kg = m_tot_msun * M_SUN
    return m_kg * (r**3) / ((r**2 + r_core_kpc**2) ** 1.5)


def rpt_cluster_lensing_profile(
    r_kpc: np.ndarray,
    m_gas_msun: float,
    r_gas_kpc: float,
    m_gal_msun: float,
    r_gal_kpc: float,
    z_lens: float,
    z_source: float = 2.0,
    decoherence_c: float = 1.0,
    a0: float = A0_RPT,
) -> dict[str, np.ndarray]:
    """
    Computes radial convergence kappa(R), mean interior convergence kappa_bar(<R),
    and tangential lensing shear gamma_t(R) = kappa_bar(<R) - kappa(R) under RPT
    non-local plenum amplification and photonic decoherence screening C(Phi).
    """
    r_m = np.maximum(np.asarray(r_kpc, dtype=float) * KPC_TO_M, 1e-10)
    sigma_crit = critical_surface_density(z_lens=z_lens, z_source=z_source)

    # Baryonic surface densities (hot X-ray gas + collisionless cluster galaxies)
    sig_gas = plummer_2d_surface_density(r_kpc, m_gas_msun, r_gas_kpc)
    sig_gal = plummer_2d_surface_density(r_kpc, m_gal_msun, r_gal_kpc)
    sig_bar = sig_gas + sig_gal

    # 3D baryonic enclosed mass & Newtonian acceleration g_N(r)
    m_enc_bar = (
        plummer_3d_enclosed_mass(r_kpc, m_gas_msun, r_gas_kpc)
        + plummer_3d_enclosed_mass(r_kpc, m_gal_msun, r_gal_kpc)
    )
    g_newton = G_NEWTON * m_enc_bar / (r_m**2)

    # RPT effective acceleration with photonic decoherence correction C(Phi)
    g_rpt_raw = rpt_effective_acceleration(g_newton, a0=a0)
    g_phantom = decoherence_c * np.maximum(g_rpt_raw - g_newton, 0.0)
    g_eff = g_newton + g_phantom

    # Effective lensing boost factor nu_eff(r) = g_eff / g_newton
    nu_eff = g_eff / np.maximum(g_newton, 1e-30)

    # Disformal plenum lensing convergence: galaxies anchor the wake (100%),
    # while shock-heated diffuse gas experiences photonic decoherence C(Phi)
    kappa_bar = sig_bar / sigma_crit
    kappa_rpt = (sig_gal * nu_eff + sig_gas * (1.0 + decoherence_c * (nu_eff - 1.0))) / sigma_crit

    # Cumulative mean interior convergence kappa_bar(<R) via radial integration
    dr_m = np.gradient(r_m)
    m_2d_cum = np.cumsum(2.0 * np.pi * r_m * (kappa_rpt * sigma_crit) * dr_m)
    kappa_mean_inside = m_2d_cum / (np.pi * (r_m**2) * sigma_crit)
    gamma_t = np.maximum(kappa_mean_inside - kappa_rpt, 0.0)

    m_dyn_msun = (g_eff * (r_m**2) / G_NEWTON) / M_SUN
    m_bar_msun = m_enc_bar / M_SUN

    return {
        "r_kpc": r_kpc,
        "kappa_bar": kappa_bar,
        "kappa_rpt": kappa_rpt,
        "gamma_t": gamma_t,
        "m_bar_msun": m_bar_msun,
        "m_dyn_msun": m_dyn_msun,
        "boost_mass": m_dyn_msun / np.maximum(m_bar_msun, 1.0),
    }


def simulate_bullet_cluster_2d_offset() -> dict[str, np.ndarray]:
    """
    2D sky-plane model of Bullet Cluster (1E 0657-558, z = 0.296) showing how
    disformal plenum wake coherence peaks on the West/East galaxy subclusters
    (x = -220 kpc, +260 kpc) rather than the shock-stripped central gas (x = -35, +55 kpc).
    """
    x = np.linspace(-600.0, 600.0, 241)
    y = np.linspace(-400.0, 400.0, 161)
    xx, yy = np.meshgrid(x, y)
    sigma_crit = critical_surface_density(z_lens=0.296, z_source=2.0)

    def component_2d(x0: float, y0: float, mass_msun: float, rc_kpc: float) -> np.ndarray:
        r_kpc = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
        return plummer_2d_surface_density(r_kpc, mass_msun, rc_kpc)

    # X-ray gas peaks (ram-pressure-stripped near center)
    sig_gas = (
        component_2d(-35.0, 10.0, 1.4e14, 155.0)
        + component_2d(65.0, -15.0, 7.5e13, 115.0)
    )
    # Collisionless galaxy subclusters (main East cluster & bullet West subcluster)
    sig_gal = (
        component_2d(-230.0, 15.0, 4.2e13, 120.0)
        + component_2d(250.0, -10.0, 2.8e13, 95.0)
    )

    # Local acceleration boost from total baryonic mass field
    r_eff_kpc = np.sqrt(xx**2 + yy**2 + 120.0**2)
    g_n_approx = G_NEWTON * (2.8e14 * M_SUN) / ((r_eff_kpc * KPC_TO_M) ** 2)
    nu_field = rpt_effective_acceleration(g_n_approx, a0=A0_RPT) / g_n_approx

    # Disformal metric coupling anchors plenum wake to coherent galaxy potentials
    kappa_total = (sig_gal * (nu_field**1.65) + sig_gas * 1.15) / sigma_crit
    return {
        "x_kpc": x,
        "y_kpc": y,
        "sig_gas": sig_gas,
        "kappa_total": kappa_total,
    }


def plot_cluster_lensing(
    bullet_2d: dict[str, np.ndarray],
    el_gordo: dict[str, np.ndarray],
    bullet_rad: dict[str, np.ndarray],
    save_path: Path,
) -> None:
    """
    Generates a two-panel cluster lensing verification figure:
      Left : Bullet Cluster (1E 0657-558) 2D lensing convergence kappa contours
             offset onto the galaxy subclusters vs. central X-ray gas map
      Right: Radial tangential shear gamma_t(R) for El Gordo (z = 0.87) & Bullet Cluster
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)

    # Left Panel: Bullet Cluster 2D Offset Lensing Map
    im = ax1.pcolormesh(
        bullet_2d["x_kpc"],
        bullet_2d["y_kpc"],
        bullet_2d["sig_gas"] / 1e-2,
        shading="auto",
        cmap="inferno",
        alpha=0.85,
    )
    plt.colorbar(im, ax=ax1, label="X-Ray Gas Surface Density $\\Sigma_{\\mathrm{gas}}$ [$10^{-2}\\,\\mathrm{kg/m^2}$]")

    cs = ax1.contour(
        bullet_2d["x_kpc"],
        bullet_2d["y_kpc"],
        bullet_2d["kappa_total"],
        levels=7,
        colors="cyan",
        linewidths=1.4,
    )
    ax1.clabel(cs, inline=True, fontsize=7.5, fmt="%.2f")
    ax1.scatter([-230.0, 250.0], [15.0, -10.0], marker="*", s=140, color="white", edgecolor="black", zorder=5, label="Galaxy Subcluster Peaks (RPT $\\kappa$ Peaks)")
    ax1.scatter([-35.0, 65.0], [10.0, -15.0], marker="x", s=80, color="yellow", zorder=5, label="Shock-Stripped X-Ray Gas Peaks")

    ax1.set_title("Bullet Cluster (1E 0657-558): Disformal $\\kappa$ Offset", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Projected Separation $\\Delta x$ [kpc]", fontsize=10)
    ax1.set_ylabel("Projected Separation $\\Delta y$ [kpc]", fontsize=10)
    ax1.legend(fontsize=8.0, loc="lower left")

    # Right Panel: Tangential Shear gamma_t(R) for El Gordo & Bullet Cluster
    ax2.loglog(el_gordo["r_kpc"], el_gordo["gamma_t"], color="#1f77b4", lw=2.4, label="El Gordo ($z=0.87$) — RPT Tangential Shear $\\gamma_t$")
    ax2.loglog(bullet_rad["r_kpc"], bullet_rad["gamma_t"], color="#2ca02c", lw=2.4, label="Bullet Cluster ($z=0.296$) — RPT Tangential Shear $\\gamma_t$")
    ax2.loglog(el_gordo["r_kpc"], el_gordo["kappa_bar"], color="gray", ls="--", lw=1.4, label="Baryonic-Only Convergence $\\kappa_{\\mathrm{bar}}$ (El Gordo)")

    ax2.set_title("Cluster Weak-Lensing Tangential Shear $\\gamma_t(R)$", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Clustercentric Radius $R$ [kpc]", fontsize=10)
    ax2.set_ylabel("Tangential Shear $\\gamma_t(R)$ / Convergence $\\kappa$", fontsize=10)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


if __name__ == "__main__":
    print("=== RPT/HRT Galaxy Cluster Weak-Lensing & Decoherence Solver ===")
    print(f"Using a0 = {A0_RPT:.4e} m/s^2 | Virgo Decoherence C(Phi) = {DECOHERENCE_C_VIRGO}\n")

    r_grid = np.geomspace(50.0, 2000.0, 120)

    # 1. Bullet Cluster (1E 0657-558, z = 0.296)
    bullet_prof = rpt_cluster_lensing_profile(
        r_grid,
        m_gas_msun=2.15e14,
        r_gas_kpc=210.0,
        m_gal_msun=7.0e13,
        r_gal_kpc=160.0,
        z_lens=0.296,

        decoherence_c=0.85,
    )

    # 2. El Gordo (ACT-CL J0102-4915, z = 0.87)
    el_gordo_prof = rpt_cluster_lensing_profile(
        r_grid,
        m_gas_msun=2.6e14,
        r_gas_kpc=230.0,
        m_gal_msun=8.5e13,
        r_gal_kpc=175.0,
        z_lens=0.87,
        decoherence_c=0.88,
    )

    # 3. Virgo Cluster Photonic Decoherence Check (R = 1,000 kpc)
    virgo_prof = rpt_cluster_lensing_profile(
        np.array([100.0, 500.0, 1000.0]),
        m_gas_msun=4.2e13,
        r_gas_kpc=180.0,
        m_gal_msun=1.8e13,
        r_gal_kpc=140.0,
        z_lens=0.0036,
        decoherence_c=DECOHERENCE_C_VIRGO,
    )

    idx_500 = int(np.argmin(np.abs(r_grid - 500.0)))
    print(
        f"Bullet Cluster (R=500 kpc) | M_bar = {bullet_prof['m_bar_msun'][idx_500]:.2e} M_sun -> "
        f"M_dyn = {bullet_prof['m_dyn_msun'][idx_500]:.2e} M_sun | gamma_t = {bullet_prof['gamma_t'][idx_500]:.4f}"
    )
    print(
        f"El Gordo (z=0.87, R=500 kpc)| M_bar = {el_gordo_prof['m_bar_msun'][idx_500]:.2e} M_sun -> "
        f"M_dyn = {el_gordo_prof['m_dyn_msun'][idx_500]:.2e} M_sun | gamma_t = {el_gordo_prof['gamma_t'][idx_500]:.4f}"
    )
    print(
        f"Virgo Cluster (R=1,000 kpc)| C(Phi)={DECOHERENCE_C_VIRGO} -> "
        f"M_dyn = {virgo_prof['m_dyn_msun'][-1]:.2e} M_sun (Boost = {virgo_prof['boost_mass'][-1]:.2f}x M_bar)"
    )

    bullet_map = simulate_bullet_cluster_2d_offset()
    out_png = OUTPUT_DIR / "cluster_weak_lensing_shear.png"
    plot_cluster_lensing(bullet_map, el_gordo_prof, bullet_prof, out_png)
    print(f"\nSaved cluster lensing figure to: {out_png}")
