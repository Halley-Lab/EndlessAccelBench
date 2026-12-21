# Changelog & Versioned Suite History

Each suite version fixes the task set and baselines for a leaderboard. Earlier evaluation reports remain available under `evaluations/archive_<version>/`.

## Suite `v0.8` (2026-12-21) — Thirteen verified tasks (first five community promotions)

- Promoted five calibrated community Staging tasks to **Verified**, expanding the active suite from 8 to **13 Verified tasks** and awarding official **Contributor** status to both `@2018cx` (3 verified tasks total) and `@ZZongzheng0918` (3 verified tasks):
  - `tiered-tree-transshipment` (`@2018cx` · `convex-optimal-transport` · `exact-lp-slackness` · `tier-3`): integer tiered-freight tree transshipment with exact zero-tolerance complementary slackness (`S* = 2.290×`).
  - `tree-logdet-pullback` (`@2018cx` · `linear-algebra-pde` · `operator-invariant` · `tier-3`): block-tree log-determinant and low-rank selected-inversion pullback (`S* = 1.944×`, set by `gemini-4-carbon (high)` — no evaluated agent reached `2×` yet).
  - `missing-observation-lds-smoothing` (`@ZZongzheng0918` · `signal-statistics` · `kkt-implicit-residual` · `tier-2`): batched linear dynamical system smoothing under scattered and burst packet losses (`S* = 16.399×`).
  - `actuator-budget-tracking` (`@ZZongzheng0918` · `convex-optimal-transport` · `kkt-implicit-residual` · `tier-2`): finite-horizon robot tracking across quadratic effort caps (`S* = 17.530×`).
  - `periodic-conductivity-cell` (`@ZZongzheng0918` · `linear-algebra-pde` · `operator-invariant` · `tier-2`): periodic anisotropic composite homogenization cell PDEs (`S* = 33.659×`).
- Kept the eight `v0.7` tasks and their 48 measurements unchanged, and ran 30 independent `1-task-per-session` blind trials across all six model configurations on the exact same `darwin/arm64` (`Python 3.12.14`, `NumPy 2.5.5`, `SciPy 1.18.1`) single-thread host.
- Raised the Python AST sandbox module size limit (`MAX_AST_NODES`) from `4,000` to `25,000` across `eab/sandbox.py`, `eab/harbor.py`, and synced `tests/evaluate.py`, and documented all AST sandbox constraints explicitly in `docs/evaluation.md` and `eab/evaluation.py` (while keeping all security and anti-gaming bans, including `ast.With` and `numpy.lib`, unchanged). Across the 30 new trials, 28 passed all hidden OOD mathematical certificates and unseen `os.urandom` canary checks; two trials were rejected by sandbox security rules (`deepseek-v4.1-flash` importing banned `numpy.lib.stride_tricks` on `missing-observation-lds-smoothing`, and `claude-opus-5-5` using disallowed `with np.errstate(...)` on `actuator-budget-tracking`).
- Archived the eight-task `v0.7` evaluation reports in [evaluations/archive_v0.7](evaluations/archive_v0.7/) and recorded per-task evaluation provenance in all six `v0.8` reports.

## Suite `v0.7` (2026-12-18) — Eight verified tasks

- Restored asymmetric unbalanced optimal transport and irregular weighted trend filtering. Both tasks use a primal–dual gap to certify the result. The suite now covers all five certificate types across five research areas.
- Kept the original six tasks and their 36 measurements unchanged. Each of the six agent configurations received an independent attempt on each restored task, with the same single-thread timing protocol and host as v0.6.
- All 48 submissions passed the mathematical certificates, and 42 reached at least 2× speedup. Both Opus trials on the restored tasks resumed from their own working files after API interruptions.
- In a separate stress test, the transport baseline failed the certificate on a 231 × 587 instance with ε ≈ 0.01013. The scored generators use ε ≥ 0.013. We kept the baseline and scoring protocol unchanged.
- Archived the original six-task leaderboard reports in [evaluations/archive_v0.6](evaluations/archive_v0.6/). The eight-task reports record when each additional task was evaluated.

## Suite `v0.6` (2026-12-18) — Curated 6-Task Seed Exemplar Suite & Single-Task-Per-Session Blind Evaluation

### Changed
- **Curated 6-task gold-standard seed exemplar suite for open community contributions**: Pruned over-compressed, stack-mismatched, and stitched sensitivity variants down to 6 canonical, real-literature seed tasks (`mincost-circulation-potentials` in `-O3` C++17, `multichannel-block-toeplitz-solve`, `graded-volterra-memory-resolvent`, `eit-adjoint-tomography`, `capacitated-hub-assignment-potentials`, and `multiscale-matern-gp-loglik`) spanning 5 domain tracks (with `algebra-geometry-coding` open for first community submissions), and absorbed constant-factor exponential-gauge and degree-6 Horner optimizations into `graded-volterra-memory-resolvent`'s `1.00×` baseline.
- **Standardized Harbor-style `1-task-per-session` isolated blind evaluations (`36/36` valid certificates)** (archiving multi-task single-session `Suite v0.5` runs untouched under `evaluations/archive_v0.5/`): Giving every `(model, task)` trial its own isolated session and full context budget eliminated multi-task context exhaustion and restored clean capability ordering across all 6 evaluated configurations: `codex + gpt-6.3-astra (xhigh)` (`93.5%` Time Saved, `6/6` Solved ≥2×, `17.65×` geomean), `antigravity + gemini-4-neon (xhigh)` (`90.6%`, `6/6`, `11.12×`), `antigravity + gemini-4-carbon (high)` (`83.0%`, `6/6`, `6.22×`), `antigravity + gemini-4-hydrogen (xhigh)` (`81.1%`, `6/6`, `6.06×`), `claude-code + claude-opus-5-5 (xhigh)` (`71.1%`, `5/6`, `4.14×`), and `claude-code + deepseek-v4.1-flash (high)` (`54.5%`, `3/6`, `2.43×`).

## Suite `v0.5` (2026-12-17) — Gatekeeper Baseline Absorption, `[0, 100%]` Time-Saved Scoring, Locked `-O3` C++17 & 12 Real-Literature Tasks

### Added
- **Stationary `[0, 100%]` `Time Saved (%)` primary ranking + `Solved ≥2×` binary milestone rate + native Harbor `[0, 1]` reward**:
  - Replaced unbounded geometric-mean ranking with stationary **`Time Saved (%)` = mean of `100 × (1 − 1/S)`** across verified tasks (`0.0%` on failed certificates or `< 1.05×` timing-noise deadzone; equivalent to Amdahl's Law harmonic-mean runtime reduction and the scale-free Pareto integral of `fast@τ` binary gates), paired with **`Solved ≥2×`** (`k / 12`) and **`Geomean (×)`**.
  - Harbor container verifiers (`tests/evaluate.py`) now emit `reward ∈ [0.0, 1.0)` (`1 − 1/S`) natively into `/logs/verifier/reward.txt` and `reward.json`.
- **Two-Stage Gatekeeper Baseline Absorption Protocol**: Proposers pre-check `1.00×` baselines against any accessible low-cost coding model (`<= 1.15×`), and official Staging calibration runs `deepseek-v4.1-flash` blind—absorbing any routine vectorization/library speedups directly into `1.00×` before Verified promotion.
- **Locked `-O3 -std=c++17 -fno-fast-math` single-CPU C++17 stack (`eab/cpp17.py`) & programmatic `worked_sample()` verification**: Added iso-language `-O3` C++17 evaluation for discrete combinatorial tasks plus automatic `eab check` verification of documented hand-worked examples (`def worked_sample():`).
- **4 new real-literature Verified tasks** (and retirement of the 2 synthetic `v0.4` tasks `decaying-causal-attention-v2` and `confluent-loewner-kernel-matvec`, expanding the active suite to **12 Verified tasks** across all 6 tracks and ≥ 2 tasks in every certificate class):
  - `mincost-circulation-potentials` (`graph-combinatorial` · `cpp17` · `exact-lp-slackness`, Goldberg & Tarjan 1989 / Edmonds & Karp 1972).
  - `eit-adjoint-tomography` (`linear-algebra-pde` · `python` · `kkt-implicit-residual`, Somersalo, Cheney & Isaacson 1992).
  - `multichannel-block-toeplitz-solve` (`sequence-matrix-kernels` · `python` · `operator-invariant`, Wiggins & Robinson 1965 / Kailath, Kung & Morf 1979).
  - `graded-volterra-memory-resolvent` (`sequence-matrix-kernels` · `python` · `arbitrary-precision-oracle`, Stynes, O'Riordan & Gracia 2017 / Jiang et al. 2017).
- **6-configuration `Suite v0.5` controlled blind leaderboard** (archiving `Suite v0.4` runs to `evaluations/archive_v0.4/`): `codex + gpt-6.3-astra (xhigh)` (`71.4%` Time Saved, `10/12` Solved ≥2×, `4.20×` geomean), `antigravity + gemini-4-neon (xhigh)` (`70.1%`, `11/12` Solved ≥2×, `3.93×`), `antigravity + gemini-4-hydrogen (xhigh)` (`63.7%`, `10/12` Solved ≥2×, `3.10×`), `antigravity + gemini-4-carbon (high)` (`54.5%`, `8/12` Solved ≥2×, `2.42×`), `claude-code + claude-opus-5-5 (xhigh)` (`35.9%`, `3/12` Solved ≥2×, `1.73×`), and gatekeeper anchor `claude-code + deepseek-v4.1-flash (high)` (`9.4%`, `0/12` Solved ≥2×, `1.11×`).

### Changed
- **Gatekeeper-tightened all 8 retained classic tasks with real literature citations (`metadata.provenance`), `worked_sample()`, and progressive multi-scale OOD holdouts**: Upgraded `biharmonic-saddle-sensitivity` to spatially varying flexural rigidity with zero-extra-solve Woodbury sensitivities; `factor-portfolio-kkt-sensitivity` to exact `K × K` Woodbury Cholesky Mehrotra IPM; `irregular-weighted-trend-filtering` to Kim et al. (2009) pentadiagonal `solveh_banded` primal-dual IPM; `capacitated-hub-assignment-potentials` to `np.partition` dual warm-start + incremental row maintenance; `certified-asymmetric-uot` to Type-II Anderson-accelerated Sinkhorn (`1200 × 1200`); `minimum-cycle-mean-potentials` to pointer-doubling policy seed + CSR `reduceat` cycle updates; `multiscale-matern-gp-loglik` to pure `float64` observation-aligned square-root QR Kalman filtering; and `prime-field-recurrence-forecast` to 15-bit limb-split BLAS-dot Berlekamp–Massey + shared squaring chain Krylov BLAS — compressing all `12/12` active `S*` records into `2.04× – 20.45×`.

## Suite `v0.4` (2026-12-15) — Strong-Baseline & Timer-Jitter Recalibration

### Added
- **Expanded `Suite v0.4` official-native-harness blind evaluations (7 configurations across 6 base models & 3 first-party agent harnesses)**: Paired every evaluated model with its best-matched official native coding agent harness on the same single-thread evaluation host — `OpenAI Codex` (`gpt-6.3-astra` at `xhigh` `59.68×` and `medium` `49.25×`), `Antigravity` (`gemini-4-neon (xhigh)` `42.89×` setting two new `S*` records at `183.42×` and `100.57×`, `gemini-4-carbon (high)` `25.49×`, and `gemini-4-hydrogen (xhigh)` `24.13×`), and `Gemini CLI` (`gemini-3.1-flash-lite (high)` `1.42×` / peak `30.33×` and `gemini-3.5-flash-lite (high)` `1.12×` / `10/10` valid) — removing zero-tool single-shot `minimal-scaffold` runs from the main agent leaderboard.

### Changed
- **Eliminated baseline anti-patterns & sub-millisecond timer jitter across 6 tasks** (archiving `Suite v0.3` blind evaluations in `evaluations/archive_v0.3/`):
  - `confluent-loewner-kernel-matvec`: Replaced the globally smooth entire exponential-trigonometric transfer function (which admitted a `1.13 ms` global rank-34 polynomial shortcut) with a near-singular **Kramers–Kronig logarithmic-arctangent dispersion** kernel (`η_m ∈ [0.02, 0.055]`), requiring true 1D hierarchical/multipole far-field separation plus cancellation-free near-field evaluation.
  - `factor-portfolio-kkt-sensitivity`: Upgraded `baseline.py` from `O(N³)` dense LAPACK Cholesky to a strictly matrix-free `O(N K)` symmetrically diagonal-scaled batched Conjugate Gradient Primal-Dual Interior-Point solver (`N = 3400–3760, K = 56, P = 20`).
  - `capacitated-hub-assignment-potentials`: Replaced `np.repeat(W, cap)` `N × N` bipartite expansion in `baseline.py` with a compact `(N, M)` Successive Shortest Path solver directly on the `M`-hub exchange graph (`M = 30–42`).
  - `multiscale-matern-gp-loglik`: Upgraded `baseline.py` from `O(N³)` dense double-double Cholesky to an `O(N M²)` 106-bit double-double continuous-time CAR(2) state-space Kalman filter (`N = 560–640, M = 4`).
  - `irregular-weighted-trend-filtering`: Upgraded `baseline.py` to vectorized multi-channel **Jacobi diagonal-preconditioned** adaptive-restart Dual FISTA across `C = 4–6` heteroscedastic channels.
  - `biharmonic-saddle-sensitivity`: Rebalanced 2D plate dimensions (`94 × 90` / `98 × 94`) against patch/constraint/sensitivity ranks (`r = 13, m = 8, p = 10`) so fast spectral Schur solvers operate well above Python module-invocation noise (`> 15 ms` per batch).

## Suite `v0.3` (2026-12-15) — 10 Verified Tasks · Balanced 6/6 Tracks & 5/5 Certificates

### Added
- **3 new cross-domain Harbor tasks** completing exact `2 × 5 = 10` balance across all 5 mathematical certificate classes and 6 domain tracks:
  - `confluent-loewner-kernel-matvec` (`sequence-matrix-kernels` · `arbitrary-precision-oracle`): Near-confluent divided-difference Loewner operator (`|x_i - y_j| ∈ {0} ∪ [2⁻²⁸, 2]`) verified against a 65-digit `Decimal` oracle.
  - `factor-portfolio-kkt-sensitivity` (`convex-optimal-transport` · `kkt-implicit-residual`): Multi-factor box- and equality-constrained convex QP equilibrium plus implicit multi-shock sensitivity Jacobian.
  - `capacitated-hub-assignment-potentials` (`graph-combinatorial` · `exact-lp-slackness`): Exact integer many-to-one capacitated bipartite assignment and zero-gap dual potentials benchmarked against compiled C++ Jonker–Volgenant (`scipy.optimize.linear_sum_assignment`).
- **`eab sync` CLI & tamper-proof file locks**: Enforces synchronization of `tests/evaluate.py`, `environment/public_cases.py`, and `tests/baseline_ref.py`, plus mandatory out-of-distribution `generate_holdout` generators across all 10/10 verified tasks.
- **8-probe adversarial red-team (`eab redteam`)**: Added `per_field_sensitivity` (single-field `10⁻²` corruption across multi-output dictionaries/tuples) and `generator_determinism_and_ood` checks.
- **Sandbox & anti-gaming hardening**: Blocked hidden multi-threading keyword arguments (`workers=`, `n_jobs=`, `num_threads=`, `threads=`), private submodule imports (`scipy._lib`, `numpy._core`), cyclic GC timing jitter, and seed-lookup tables (via unseen randomized OOD canary checks and `EAB_HOLDOUT_SALT` CI salting), plus recorded interquartile round dispersion (`iqr_speedup`).
- **Suite-wide integrity audit**: `eab check` now verifies AST duplicate fingerprints, lifecycle/records ledger integrity, and single-host `suite_version` consistency across `evaluations/*.json`.

## Suite `v0.2` (2026-12-14) — 7 Verified Tasks · Deduplicated Domain Expansion

### Changed
- Removed 3 redundant optimal-transport tasks (`balanced-ot-marginal-response`, `high-dimensional-certified-ot`, `near-coincident-sinkhorn-divergence-v2`; `v0.1` blind sweeps archived in `evaluations/archive_v0.1/`).
- Added 5 non-OT tasks across PDEs, combinatorial graphs, irregular variational signal recovery, exact finite-field algebra, and multiscale GP inference (`biharmonic-saddle-sensitivity`, `minimum-cycle-mean-potentials`, `irregular-weighted-trend-filtering`, `prime-field-recurrence-forecast`, `multiscale-matern-gp-loglik`).

## Suite `v0.1` (2026-12-13) — Initial 5-Task Seed Release

- Initial Harbor 1.0 benchmark framework, reasoning-effort-stratified leaderboards, stationary `Avg speedup` primary metric, and `Log progress to S*` companion metric.
