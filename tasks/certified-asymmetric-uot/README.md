# Certified Asymmetric Unbalanced Optimal Transport

## Problem Background

Unbalanced optimal transport with large asymmetric KL marginal penalties (`ρ_a / ε ≈ 300–900`, `ρ_b / ε ≈ 400–1200`) and pair-specific non-Euclidean cost perturbations arises in single-cell lineage tracing, spatial transcriptomics, and measure comparison under unequal mass:

- **Chizat, Peyré, Schmitzer & Vialard (2018)**, *"Scaling algorithms for unbalanced optimal transport problems"*, *Mathematics of Computation* 87:2563–2609 (`doi:10.1090/mcom/3303`; `POT` library `ot.unbalanced`).

When `ρ / (ρ + ε)` approaches `1`, standard generalized Sinkhorn iterations exhibit severe contraction slowdown to reach `10^{-11}` duality gap.

## Mathematical Certificate

Rather than comparing against a reference solver's floating-point trajectory, `tests/task.py` evaluates the exact closed-form Fenchel-Rockafellar primal-dual gap `ρ_a KL(P 1 ‖ a e^{-f/ρ_a}) + ρ_b KL(P^T 1 ‖ b e^{-g/ρ_b})` using cancellation-safe Taylor evaluation near `log p ≈ log q`, requiring `gap ≤ 10^{-12} + 10^{-11} (ρ_a ∑a + ρ_b ∑b)`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already implements **Type-II Anderson-Accelerated (`m = 5`) over-relaxed log-shifted Sinkhorn** with translation-invariant mass balancing and safeguarded monotonicity fallback. Across progressive `(N, M)` transport scales up to `~1,000 × 1,000` (where forming and factoring a fresh dense `N × N` Schur matrix at every iteration becomes `O(N^2 M + N^3)` expensive), **single-precision `float32` temperature continuation + matrix-free preconditioned Inexact Schur-Newton-CG** (or **Chord-Newton reusing a `dsyrk`/Cholesky Schur factor across multiple steps**) unlocks substantial algorithmic acceleration.
