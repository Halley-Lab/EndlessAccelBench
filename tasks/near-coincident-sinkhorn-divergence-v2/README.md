# Near-Coincident Sinkhorn Divergence (Round-Two Relay)

## Problem Background

Debiased entropic Sinkhorn divergence interpolates smoothly between Wasserstein optimal transport and maximum mean discrepancies while remaining positive definite (`S_ε(α, β) ≥ 0` with equality iff `α = β`):

- **Feydy, Séjourné, Vialard, Amari, Trouvé & Peyré (2019)**, *"Interpolating between Optimal Transport and MMD using Sinkhorn Divergences"*, *AISTATS*, PMLR 89:2681–2690.

In gradient-flow particle methods, shape registration near convergence, and sensitivity analysis under small measure perturbations `δ ∈ {2^{-16}, 2^{-20}}`, `S_ε(α, β)` scales quadratically as `O(δ^2) ≈ 10^{-11}–10^{-14}` while each individual `OT_ε` term remains `O(10^{-2})`. Subtracting three independently solved `float64` Sinkhorn objectives loses 10–12 digits to catastrophic cancellation.

### Two-Round Benchmark Relay Provenance

This archived task exemplifies **endless baseline rotation** — turning one verified algorithmic breakthrough directly into the next `1.00×` baseline:

1. **Round 1 (`1.00× → 15.11×`)**: Proposed by `@2018cx` against an extended-precision reference solver (`526.4 ms` paired median on Ubuntu 26.04). Solved by `@xiaoxiaoxiaotao` (`antigravity / gemini-4-neon` + `devin / swe-2.1-max`) in `35.2 ms` (`15.11×`) using a vectorized portable `float64` double-double (`hi + lo`) kernel with `float64` Schur-complement Newton warm-starting.
2. **Round 2 (`15.11× → another 10.331×`, `156.1×` cumulative)**: `@2018cx` pinned Round 1's winning double-double Newton code byte-for-byte as `environment/baseline.py` (`1.00×`) and stratified evaluation across `TIMING_GROUPS = ("delta-16", "delta-20")`. `@BeatSeat` (`codex / gpt-6-astra (max)` + `antigravity / gemini-4-carbon (medium)`) achieved another `10.331×` effective speedup (`10.890×` pooled; `10.331×` on `delta-16`, `11.389×` on `delta-20`) by reformulating the near-coincident difference analytically in standard `float64` without double-double matrix-vector products.

*Lifecycle note:* Retired into the EndlessAccelBench archive during Optimal Transport track deduplication (alongside `certified-asymmetric-uot` and `capacitated-hub-assignment-potentials` in the active Verified suite) while preserved as a reproducible Harbor relay exemplar.

## Mathematical Certificate

`tests/task.py` evaluates `OT_ε(α, β)`, `OT_ε(α, α)`, and `OT_ε(β, β)` independently out-of-clock in **49-digit arbitrary-precision `Decimal` arithmetic** (`ROUND_HALF_EVEN`), polishing dual potentials via Decimal Newton steps until marginal residuals satisfy `max |b - P^T 1| ≤ 10^{-37}`. Every candidate scalar `v` must satisfy `(|v - S*| + 10^{-31}) / (S* - 10^{-31}) ≤ 5 × 10^{-12}` across all public, hidden OOD holdout, and randomized canary instances.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00×`) already runs `@xiaoxiaoxiaotao`'s Round-1 champion solver: three dense Gaussian kernel assemblies (`K_ab`, `K_aa`, `K_bb`) in `float64` double-double arithmetic, `float64` Sinkhorn + Cholesky Schur-Newton warm-starts, and one double-double Newton polishing step per problem. Because `α` and `β` are `O(δ)` perturbations around shared local clusters, **cancellation-free analytical perturbation expansion around a single reference self-transport plan in standard IEEE-754 `float64`** — using Sterbenz-exact anchor coordinate differences, proximity-clustered Schur complements, and closed-form second-order dual residual corrections — eliminates all three `O(M^2)` double-double kernel evaluations and unlocks another `10×+` single-thread speedup.
