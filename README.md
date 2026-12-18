# Resonant Plenum Theory (RPT) & Harmonic Respiration Theory (HRT) — Numerical Verification Suite

**Author:** Thomas J. Rund Jr.  
**Repository:** `rpt-hrt-simulations`

> *"Time and gravity, expansion and compression."*

## Overview

This repository contains the reproducible Python simulation and observational verification codebase for **Resonant Plenum Theory (RPT)** and **Harmonic Respiration Theory (HRT)**. It tests the covariant plenum framework across 28 orders of magnitude—from \(\mathbb{Z}_3\) Hopf-toroidal fermion mass eigenvalues and benchtop helical optical vortex interferometry up to wide binaries, galactic rotation curves, galaxy cluster weak lensing, and cosmic supervoid Integrated Sachs–Wolfe (ISW) stacking.

### Key Predictions Verified in This Suite

1. **Zero-Parameter Galactic Acceleration Scale (`src/constants.py`):**  
   Derives \(a_0 = \frac{c H_0}{6} \approx 1.183 \times 10^{-10}\,\mathrm{m/s^2}\) (for local \(H_0 = 73.04\,\mathrm{km/s/Mpc}\)) from six-axis cubic standing-wave equipartition of the Covariant Plenum Field Ψ.
2. **SPARC Galactic Rotation Curves & RAR (`src/sparc_rotation.py`):**  
   Reproduces asymptotic flat rotation velocities across spiral and dwarf galaxies (including NGC 3198, NGC 2403, and DDO 154) and recovers the Radial Acceleration Relation (RAR) without cold dark matter halos.
3. **Planck PR4 × Euclid DR1 Wide Supervoid Stacking (`src/supervoid_stacking.py`):**  
   Models compensated ISW radial temperature profiles for large supervoids within the Euclid DR1 Wide footprint (\(1,975\,\mathrm{deg}^2\)), predicting -11 to \(-17\,\mu\mathrm{K}\) cold cores bordered by +1 to \(+2\,\mu\mathrm{K}\) hot compensation rings.
4. **Gaia DR3 Wide-Binary Velocity Boost (`src/gaia_wide_binaries.py`):**  
   Incorporates Milky Way solar-neighborhood external-field screening (\(g_{\mathrm{ext}} \approx 1.8\,a_0\)) to recover Keplerian orbits below \(2,000\,\mathrm{AU}\) and a ~ 16%--19% velocity boost above \(7,000\,\mathrm{AU}\).
5. **\(\mathbb{Z}_3\) Hopf-Toroidal Fermion Mass Spectrum & Koide Law (`src/hopf_fermions.py`):**  
   Evaluates (p, q, n) Hopf-toroidal standing-wave eigenvalues under the Radiative Double-Reduction Principle, recovering the charged-lepton Koide invariant (Q = 2/3) and normal-ordering neutrino mass splittings (Δ m₂₁², Δ m₃₁²).
6. **Cluster Weak Lensing & Photonic Decoherence (`src/cluster_lensing.py`):**  
   Models offset weak-lensing convergence peaks (κ) and tangential shear (\(\gamma_t\)) in the Bullet Cluster (`1E 0657-558`) and El Gordo (z = 0.87), alongside Virgo Cluster enclosed-mass calibration via photonic decoherence \(\mathcal{C}(\Phi) = 0.648\).
7. **Benchtop Helical Optical Vortex (OAM) Interferometer (`src/benchtop_oam_mzi.py`):**  
   Simulates differential phase shifts (\(\Delta\phi_{\mathrm{RPT}}\)) and signal-to-noise budgets across a \(1\,\mathrm{W}\text{--}50\,\mathrm{W}\) power sweep inside a finesse-100 (\(\mathcal{F}=100\)) Pound–Drever–Hall locked cavity with Phase 3 millikelvin dark-cryostat SQUID readout.

---

## Repository Structure

```text
rpt-hrt-simulations/
├── src/
│   ├── __init__.py
│   ├── constants.py             # Core SI constants, a0 = c*H0/6, tubule bounds, C(Phi)
│   ├── sparc_rotation.py        # SPARC rotation curves & Radial Acceleration Relation
│   ├── supervoid_stacking.py    # Planck PR4 x Euclid DR1 Wide ISW void stacking
│   ├── gaia_wide_binaries.py    # Gaia DR3 wide-binary velocity boost & MW EFE screening
│   ├── hopf_fermions.py         # Z_3 Hopf-toroidal lepton & normal-ordering neutrino solver
│   ├── cluster_lensing.py       # Bullet Cluster, El Gordo & Virgo weak-lensing shear
│   └── benchtop_oam_mzi.py      # Helical OAM differential Mach-Zehnder SNR simulator
├── data/                        # Optional local FITS/DAT catalogs (excluded from Git)
├── outputs/                     # Generated publication figures (PNG/PDF)
├── docs/                        # Manuscript TeX/BibTeX sources and release notes
├── run_all.py                   # Master single-command verification runner
├── requirements.txt             # Pinned Python dependencies
└── .gitignore
```

---

## Quickstart

### 1. Clone and Set Up the Virtual Environment
```bash
git clone https://github.com<your-username>/rpt-hrt-simulations.git
cd rpt-hrt-simulations
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Entire Simulation Suite in One Command
```bash
python run_all.py
```
This executes all modules sequentially and outputs six high-resolution verification figures to `outputs/`.

### 3. Run Individual Modules
```bash
python -m src.constants
python -m src.sparc_rotation
python -m src.supervoid_stacking
python -m src.gaia_wide_binaries
python -m src.hopf_fermions
python -m src.cluster_lensing
python -m src.benchtop_oam_mzi
```

---

## Citation

If you use this codebase or reference the numerical results in academic work, please cite:

```bibtex
@misc{Rund2026_RPT_HRT_Code,
  author       = {Rund, Thomas J., Jr.},
  title        = {Resonant Plenum Theory (RPT) and Harmonic Respiration Theory (HRT): Multi-Scale Numerical Verification Suite},
  year         = {2026},
  publisher    = {GitHub / Zenodo},
  url          = {https://github.com<your-username>/rpt-hrt-simulations}
}
```
