# Oscillator Model Verification

> Numerical experiments for *Experimentally Certifiable Quantum Advantage for Oscillator Model Verification*.

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://docs.python.org/3.12/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2612.13595-blue)](https://arxiv.org/abs/2612.13595)
[![DOI](https://img.shields.io/badge/DOI-10.48550/arXiv.2612.13595-blue)](https://doi.org/10.48550/arXiv.2612.13595)

<p align="center">
  <img src="figures/wave_evolution.png" width="1000" alt="Wave evolution snapshots and receiver pressure traces for seed 0">
</p>

> **Figure 1** (Fig. 6 in the manuscript): Wavefield evolution for model seed 0 ($`\ell = 7`$, $`512 \times 512`$) excited by the normalized exterior velocity-shell source $`\mathbf{b}_0`$, focusing simultaneously onto the four interior pressure receivers at $`t_{\mathrm{focus}} = 0.85`$.

## Overview

This repository provides the numerical implementation for our paper [Experimentally Certifiable Quantum Advantage for Oscillator Model Verification (12/2026)](https://arxiv.org/abs/2612.13595) (Section VI B 3 and Appendix G 3). It reproduces the two-dimensional heterogeneous acoustic wave-scattering benchmark on the periodic domain $`[-1, 1)^2`$:

- **Wave propagation and Gram reduction (`waves.py`):** Evolves the first-order acoustic equations using a periodic staggered Fourier pseudospectral gradient and Chebyshev matrix-exponential integration (tolerance $`2 \times 10^{-13}`$). Because the verification quantities depend on the restricted transfer operator $`\bar{\mathbf{G}}`$ only through its output-space action and Gram matrix, the code runs four adjoint propagations from unit pressure impulses at the receivers, projects onto the exterior velocity shell $`\mathbf{P}_{\mathbf{b}}`$, and forms a square factor $`\mathbf{G}_{\mathrm{iso}}`$ satisfying $`\mathbf{G}_{\mathrm{iso}}\mathbf{G}_{\mathrm{iso}}^\top = \bar{\mathbf{G}}\bar{\mathbf{G}}^\top`$.
- **Source synthesis and weighting (`acquisition.py`):** Builds each generating model's unit-norm reference source $`\mathbf{b}_0`$ by time reversal from identical simultaneous Gaussian energy-weighted pressure pulses $`\mathbf{e}_*`$ centered at $`t_{\mathrm{focus}} = 0.85`$. The peak-normalized analytic Hilbert envelope $`\bar{\mathbf{x}}_T`$ of the measured response $`\mathbf{x}_0`$ defines the weighted operator $`\tilde{\mathbf{G}} = \mathbf{R}_{\mathbf{x}}\bar{\mathbf{G}}\mathbf{R}_{\mathbf{b}}`$ with normalization $`\alpha_{\tilde{\mathbf{G}}} = \lVert\bar{\mathbf{x}}_T\rVert_2`$.
- **Certification and verification (`certification.py`, `exact_cms.py`, `spectral.py`):** Runs two-pass classical Gram–Schmidt reorthogonalized Lanczos in $`\mathrm{ran}(\mathbf{P}_{\mathbf{x}})`$ and encloses the Chebyshev–Markov–Stieltjes (CMS) endpoints in outward-rounded dyadic interval arithmetic on the Gauss–Radau tridiagonal matrix. Geometric bisection at doubling checkpoints $`k = 2, 4, 8, \dots`$ certifies $`\widehat{\lambda}_k`$ until $`\kappa\widehat{\lambda}_k`$ is rejected ($`\kappa = 1.5`$), $`\kappa\widehat{\lambda}_k \ge \alpha_{\tilde{\mathbf{G}}}`$, or near-breakdown occurs. Sharp spectral losses $`E_\lambda^\perp`$ and projector discrepancies $`\gamma(\lambda)`$ are computed from the eigendecomposition of $`\tilde{\mathbf{G}}\tilde{\mathbf{G}}^\top`$ (`dsyrk` and `eigh`).

## Installation

Dependencies are declared in [pyproject.toml](pyproject.toml) (Python 3.12 or newer). We recommend installing the package in a dedicated virtual environment:

```bash
git clone https://github.com/malteschade/Quantum-Experimental-Certificates.git
cd Quantum-Experimental-Certificates
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

> [!NOTE]
> The included figures were generated with Python 3.12, NumPy 2.4.3, SciPy 1.17.1, and Matplotlib 3.10.8.

## Usage

Recompute and save all figures (default: 4 worker processes, output directory `figures/`):

```bash
python -m wave_certificates all --workers 4
```

Generate a single figure group or write to a custom directory:

```bash
python -m wave_certificates evolution
python -m wave_certificates seeds --workers 4 --output out/
```

> [!NOTE]
> Running `all` reuses the 10 finest-grid ($`512 \times 512`$, $`\ell = 7`$) reference operators, envelopes, and certificates across `certificates`, `projectors`, `seeds`, and `traces`. Single-seed plots (`material`, `source`, `evolution`) finish in seconds; during the $`512 \times 512`$ ensemble runs, each worker holds roughly 1.6 GB of shell-projected arrays, so adjust `--workers` to available memory.

## Figures

<p align="center">
  <img src="figures/certification_scaling.png" width="1000" alt="Spectral-resolution ratios and acquisition counts under grid and material refinement">
</p>

> **Figure 2** (Fig. 7 in the manuscript): Spectral-resolution ratio $`\lVert\bar{\mathbf{x}}_T\rVert_2 / \widehat{\lambda}`$ and total forward and adjoint acquisition counts under spatial refinement ($`\ell = 7`$) and material refinement ($`512 \times 512`$) across 10 seeds (mean $`\pm`$ 1 SD).

### Manuscript figures

| Command | File | Paper | Description |
|---|---|---|---|
| `material` | [material_model.pdf](figures/material_model.pdf) | Fig. 5 | Wave speed $`c(x, y)`$ for seed 0 across $`\ell = 0, \dots, 7`$ on the $`512 \times 512`$ grid |
| `evolution` | [wave_evolution.pdf](figures/wave_evolution.pdf) | Fig. 6 | Wavefield snapshots ($`4 \times 4`$ cell averages) and receiver pressure traces for seed 0, $`\ell = 7`$ |
| `certificates` | [certification_scaling.pdf](figures/certification_scaling.pdf) | Fig. 7 | Spectral-resolution ratio $`\lVert\bar{\mathbf{x}}_T\rVert_2 / \widehat{\lambda}`$ and acquisition counts under grid and material refinement (mean $`\pm`$ 1 SD) |
| `seeds` | [seed_decisions.pdf](figures/seed_decisions.pdf) | Fig. 8 | $`10 \times 10`$ cross-seed verification decision matrices at $`c_E \in \{0.002, 0.02\}`$ and $`\Delta = c_E`$ |
| `projectors` | [projector_gamma.pdf](figures/projector_gamma.pdf) | Fig. 9 | Projector discrepancy $`\gamma(\lambda)`$ for same-seed material truncation and sorted cross-seed candidates against Eqs. (173)–(174) |

### Supplementary figures (not in the manuscript)

| Command | File | Description |
|---|---|---|
| `material` | [density_model.pdf](figures/density_model.pdf) | Density $`\rho(x, y)`$ for seed 0 across $`\ell = 0, \dots, 7`$ on the $`512 \times 512`$ grid |
| `source` | [source_b0.pdf](figures/source_b0.pdf) | Exterior velocity components $`(v_x, v_y)`$ and $`v_x^2 + v_y^2`$ of $`\mathbf{b}_0`$ for seed 0, $`\ell = 7`$ |
| `traces` | [receiver_traces_p.pdf](figures/receiver_traces_p.pdf) | Overlaid receiver pressure traces across all 10 seeds at $`512 \times 512`$, $`\ell = 7`$ |

## Parameters

All constants are defined in [study.py](src/wave_certificates/study.py), and the material generator is implemented in [waves.py](src/wave_certificates/waves.py) following Appendix G 3. Times and lengths are dimensionless.

| Quantity | Value |
|---|---|
| Domain | Periodic $`[-1, 1)^2`$ with $`\Delta x = 2 / M^{1/2}`$ and $`N = 3M`$ |
| Grid widths $`M^{1/2}`$ | 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512 |
| Model seeds $`s`$ | $`0, \dots, 9`$ (independent microstructure seeds $`2s`$ for $`m`$ and $`2s + 1`$ for $`k`$) |
| Material levels $`\ell`$ | $`0, \dots, 7`$; shared 6-mode background (seeds 9990, 9991; $`a_{\mathrm{bg}} = 0.08`$) plus $`\ell`$ layers with $`\lambda_j \in [0.05, 0.16]`$, $`\beta_m = 0.55`$, $`\beta_k = 0.45`$, $`g = 2.4`$ |
| Homogeneous regions | $`c_{\mathrm{hom}} = 1`$, $`\rho_{\mathrm{hom}} = 1`$ for $`r \ge 0.5`$ and inside receiver bubbles $`r_b = 0.05`$; smooth taper width $`w_{\mathrm{taper}} = 0.04`$ |
| Realized fields ($`512 \times 512`$, $`\ell = 7`$) | $`c \in [0.60, 2.01]`$, $`\rho \in [0.59, 1.67]`$ (plotted on shared scale $`[0.5, 2.0]`$) |
| Input subspace $`\mathbf{P}_{\mathbf{b}}`$ | Staggered velocity components $`(v_x, v_y)`$ in $`0.5 \le r \le 0.7`$ at $`t = 0`$ |
| Receivers $`\mathbf{P}_{\mathbf{x}}`$ | Scalar pressure at 4 fixed points (seed 12345, $`r \le 0.38`$, separation $`\ge 0.25`$): $`\mathbf{r}_1 \approx (-0.0738, 0.1655)`$, $`\mathbf{r}_2 \approx (-0.1517, -0.3035)`$, $`\mathbf{r}_3 \approx (0.2911, -0.1114)`$, $`\mathbf{r}_4 \approx (0.2557, 0.1759)`$ |
| Recording window | $`t \in [0, 17/15)`$ with $`T = M^{1/2}`$ samples and $`\Delta t = \tfrac{17}{30}\Delta x`$ |
| Target pulse $`\mathbf{e}_*`$ | Identical Gaussian pulses at all 4 receivers, $`t_{\mathrm{focus}} = 0.85`$ ($`i_0 = 3T/4`$), $`\sigma_t = 8\,\Delta t`$, jointly unit-norm |
| Tolerances and gap | $`c_E \in \{0.02, 0.002\}`$, $`\Delta = c_E`$ |
| Bisection and CMS enclosure | Doubling checkpoints $`k = 2, 4, 8, \dots`$; stopping factor $`\kappa = 1.5`$; relative width $`2^{-8}`$; $`\varepsilon_{\mathrm{opt}} = 10^{-6}`$ |

## Repository layout

- `src/wave_certificates/study.py` — parameters, receiver placement, target pulse, and ensemble aggregation
- `src/wave_certificates/waves.py` — material generator, staggered Fourier operators, and Chebyshev propagation
- `src/wave_certificates/acquisition.py` — dense forward/adjoint wrapper and analytic Hilbert envelope weighting
- `src/wave_certificates/certification.py` — reorthogonalized Lanczos iteration and geometric bisection
- `src/wave_certificates/exact_cms.py` — outward-rounded dyadic interval enclosures for Gauss–Radau CMS bounds
- `src/wave_certificates/spectral.py` — Gram-matrix eigendecomposition and truncated output-space projectors
- `src/wave_certificates/experiment.py` — multiprocessing driver for the certificate, projector, and cross-seed sweeps
- `src/wave_certificates/figures.py`, `*_figure.py` — figure generation scripts and CLI dispatch (`__main__.py`)
- `figures/` — pre-rendered manuscript and supplementary PDFs, plus PNG previews used in this README

## Notes on arithmetic

Wave propagation, Gram-matrix eigendecompositions, and Lanczos vector recurrences run in IEEE 754 `float64`. In [exact_cms.py](src/wave_certificates/exact_cms.py), the scalar CMS endpoints are enclosed in outward-rounded dyadic integer arithmetic using 1×1 and 2×2 Bunch–Kaufman inertia, tridiagonal solve residual bounds, and the subspace Davis–Kahan theorem; these enclosures apply to the supplied floating-point Lanczos coefficients and do not bound propagation, acquisition, or recurrence errors. On numerical near-breakdown, [certification.py](src/wave_certificates/certification.py) stops and retains the conservative pre-breakdown prefix rather than forming the closed Krylov spectrum.

## Citation

```bibtex
@misc{schade2026certifiable,
  title         = {Experimentally Certifiable Quantum Advantage for Oscillator Model Verification},
  author        = {Schade, Malte and Somma, Rolando D. and Low, Guang Hao and Babbush, Ryan and Keating, Scott and B{\"o}sch, Cyrill and Fichtner, Andreas},
  year          = {2026},
  eprint        = {2612.13595},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
}
```

## License

The code and documentation are released under the MIT License; see [LICENSE](LICENSE). The manuscript and figures retain their existing rights.
