#!/usr/bin/env python3
"""
Master Execution Runner for the Resonant Plenum Theory (RPT) &
Harmonic Respiration Theory (HRT) Verification Suite.

Runs all five theoretical, astrophysical, and experimental simulation modules
sequentially, prints a consolidated numerical summary, and generates all
publication figures in outputs/.

Author: Thomas J. Rund Jr.
"""

import subprocess
import sys
import time
from pathlib import Path

MODULES = [
    ("Core RPT/HRT Constants & Scale Verification", "src.constants"),
    ("SPARC Galactic Rotation Curve & RAR Solver", "src.sparc_rotation"),
    ("Planck PR4 x Euclid DR1 Supervoid ISW Stacking", "src.supervoid_stacking"),
    ("Gaia DR3 Wide-Binary Velocity Boost & EFE Solver", "src.gaia_wide_binaries"),
    ("Z_3 Hopf-Toroidal Fermion Mass & Koide Solver", "src.hopf_fermions"),
    ("Bullet Cluster, El Gordo & Virgo Weak-Lensing Solver", "src.cluster_lensing"),
    ("Helical OAM Differential MZI Benchtop Simulator", "src.benchtop_oam_mzi"),
]

EXPECTED_FIGURES = [
    "outputs/sparc_rar_validation.png",
    "outputs/planck_euclid_supervoid_stack.png",
    "outputs/gaia_dr3_wide_binaries.png",
    "outputs/hopf_z3_fermion_spectrum.png",
    "outputs/cluster_weak_lensing_shear.png",
    "outputs/benchtop_oam_mzi_budget.png",
]


def main() -> int:
    print("=" * 74)
    print("  RESONANT PLENUM THEORY (RPT) / HARMONIC RESPIRATION THEORY (HRT)")
    print("  Multi-Scale Numerical Verification & Experimental Protocol Suite")
    print("  Author: Thomas J. Rund Jr.")
    print("=" * 74)

    Path("outputs").mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    for idx, (title, module_name) in enumerate(MODULES, start=1):
        print(f"\n[{idx}/{len(MODULES)}] Running {title} ({module_name})...")
        print("-" * 74)
        step_t0 = time.perf_counter()
        result = subprocess.run([sys.executable, "-m", module_name], check=False)
        elapsed = time.perf_counter() - step_t0

        if result.returncode != 0:
            print(f"\n[ERROR] Module {module_name} exited with code {result.returncode}.")
            return result.returncode

        print(f"[OK] Completed {module_name} in {elapsed:.2f} s")

    total_elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 74)
    print(f"  ALL {len(MODULES)} MODULES COMPLETED SUCCESSFULLY IN {total_elapsed:.2f} s")
    print("=" * 74)
    print("\nGenerated Figures:")
    for fig_path in EXPECTED_FIGURES:
        status = "READY" if Path(fig_path).exists() else "MISSING"
        print(f"  [{status}] {fig_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
