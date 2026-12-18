# Graded-Mesh Damped Power-Law Volterra Memory Resolvent

## Problem Background

Anomalous subdiffusion, viscoelastic polymer relaxation, and electrochemical Warburg impedance are governed by weakly singular fractional/power-law Volterra memory operators `(t - s)^{-alpha} e^{-gamma (t - s)}`. Resolving the `t^{1 - alpha}` initial singularity requires **non-uniform algebraically graded time meshes** `t_i = T (i / N)^r` (`r > 1`), which destroy translation-invariant Toeplitz FFT structure:

- **Stynes, O'Riordan & Gracia (2017)**, *"Error Analysis of a Finite Difference Method on Graded Meshes for a Time-Fractional Diffusion Equation"*, *SIAM Journal on Numerical Analysis* 55(2):1057–1079 (`doi:10.1137/16M1060321`).
- **Jiang, Zhang, Zhang & Zhang (2017)**, *"Fast Evaluation of the Caputo Fractional Derivative and its Applications to Fractional Diffusion Equations"*, *Communications in Computational Physics* 21(3):650–678 (`doi:10.4208/cicp.OA-2016-0136`).

## Mathematical Certificate

`verify(inp, out, ref_out)` certifies `u` to `<= 1e-11` relative accuracy using **52-digit `Decimal` arbitrary-precision evaluation** of the exact power-law Volterra integrals across boundary-layer and terminal checkpoints (catching naive `float64` `(t_i - t_j)^{1-\alpha} - (t_i - t_{j+1})^{1-\alpha}` cancellation errors of `~5e-9`) combined with full-trajectory cancellation-free residual verification across all `N × C` entries.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already streams cache-resident block-row weight slabs (`O(B N)` footprint) without materializing an `N × N` matrix, evaluates far-field power differences via a transcendental-free degree-8 Horner binomial expansion (`dt / tau <= 1/128`) paired with exact `expm1((1-alpha) log1p(dt/tau))` near the diagonal and separable rank-1 exponential tempering, and marches forward via **BLAS-3 Block-Marching** (`scipy.linalg.solve_triangular` + `dgemm`, `O(N^2 C)`). Breaking the remaining quadratic `O(N^2)` wall requires genuine kernel compression: exploiting the **Laplace-integral Sum-of-Exponentials (SOE) representation** `(t_i - s)^{-alpha} = (1 / Gamma(alpha)) ∫_0^∞ xi^{alpha-1} e^{-xi (t_i - s)} d xi ≈ ∑_{m=1}^{M_exp} omega_m e^{-xi_m (t_i - s)}` (via adaptive log-panel Gauss–Legendre quadrature) compresses all far-field history `j < i - B` into `M_exp ≈ 36` exact exponential state recurrences, reducing complexity from `O(N^2 C)` to `O(N (B + M_exp) C)`.
