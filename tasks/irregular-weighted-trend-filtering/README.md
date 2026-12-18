# Multi-Channel Irregular Heteroscedastic L1 Trend Filtering

## Problem Background

Multi-channel irregularly-sampled heteroscedastic `ℓ_1` trend filtering recovers continuous piecewise-linear trajectories across sensor arrays, multi-band astronomical light curves, and high-frequency telemetry with adaptive knot discovery:

- **Kim, Koh, Boyd & Gorinevsky (2009)**, *"ℓ₁ Trend Filtering"*, *SIAM Review* 51(2):339–360 (`doi:10.1137/070690274`).
- **Tibshirani (2014)**, *"Adaptive Piecewise Polynomial Estimation via Trend Filtering"*, *The Annals of Statistics* 42(1):285–323 (`doi:10.1214/13-AOS1189`).

Irregular timestamps `dt_i` combined with channel-specific heteroscedastic precision weights `W_{i,c}` induce `C` distinct ill-conditioned pentadiagonal dual operators `M_c = D diag(W_{:,c})^{-1} D^T` with `O(T^4 / dt_min^2)` spectral conditioning.

## Mathematical Certificate

`verify(inp, out, ref_out)` clamps `U` onto `[-lam, lam]^{(T-2) × C}` (guaranteeing strict dual feasibility `D_c(u_c) <= P_c(x_c*)` on every channel) and certifies `0 <= P_c(X[:, c]) - D_c(U_proj[:, c]) <= 1e-9 * scale_c` simultaneously across all `C` channels in `O(T C)` operations.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already implements Kim, Koh, Boyd & Gorinevsky (2009)'s **second-order Primal-Dual Interior-Point Newton method** solving each channel's symmetric pentadiagonal barrier KKT system in `O(T)` time via `scipy.linalg.solveh_banded` (`lower=True`, zero first-order FISTA slack). Accelerating beyond per-channel `solveh_banded` barrier IPM unlocks major gains via **Mehrotra predictor-corrector centering** paired with **all-channel concatenated block-pentadiagonal `cholesky_banded` or vectorized SIMD multi-channel pentadiagonal `LDL^T` sweeps** (eliminating `C × ~24` per-channel Python/LAPACK call overhead and halving Newton step counts).
