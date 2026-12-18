# Multiscale Micro-Burst Matérn-3/2 GP Log-Likelihood

## Problem Background

Evaluating exact marginal log-likelihoods of multi-timescale Matérn Gaussian processes on bursty astrostatistics light curves, sensor arrays, or high-frequency financial timestamps is both numerically delicate (`Δt ≈ 2^{-18}`, `nugget ≈ 2^{-28}`) and sequentially bottlenecked at long sequence lengths `N`:

- **Hartikainen & Särkkä (2010)**, *"Kalman filtering and smoothing solutions to temporal Gaussian process regression models"*, *IEEE MLSP*, `doi:10.1109/MLSP.2010.5589113`.
- **Särkkä & García-Fernández (2021)**, *"Temporal Parallelization of Bayesian Smoothers"*, *IEEE Transactions on Automatic Control* 66(1):299–306 (`doi:10.1109/TAC.2020.3007034`).

## Mathematical Certificate

`verify(inp, out, ref_out)` evaluates an independent out-of-clock **106-bit double-double state-space oracle** (cross-checked against 56-digit `Decimal` arithmetic) and requires both `ln det(K)` and `y^T K^{-1} y` to achieve relative error `<= 2e-11`. Naive `float64` dense Cholesky and unstabilized covariance Kalman filters are rejected cleanly.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) **already runs in pure `float64` using an Observation-Aligned Square-Root QR Kalman Filter** (`scipy.linalg.qr` per step in the basis where coordinate `0` is the exact sum-of-components observation direction, with cancellation-free positive Taylor series for `Q(Δt)` — zero software double-double overhead). At long horizons (`N` up to `3,400`), calling sequential per-step Python/LAPACK `qr` `N` times becomes call-overhead bound; accelerating beyond sequential square-root filtering unlocks large speedups via **Särkkä's `O(log N)` Associative Parallel Scan** (vectorized 3D `np.matmul` tree reduction in stabilized square-root/information form), **unrolled sparse Givens / block-tridiagonal banded Cholesky** on the joint state-space precision matrix (`cholesky_banded`, 1 LAPACK call per series!), or **chunked block-elimination**.
