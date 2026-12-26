# Evaluating models and agent harnesses

You can evaluate a full coding agent in Harbor (`1 CPU` Docker container) or test a model directly through the minimal scaffold. Both routes time candidate code on a single CPU thread against each task's `1.00×` baseline (`baseline.py` or `baseline.cpp`).

## 1. How scoring works

- **Raw speedup (×)** — Median runtime ratio of `baseline.{py,cpp}` to `solution.{py,cpp}` across paired, interleaved A/B trials on unseen out-of-distribution holdout inputs (with garbage collection isolated between batches and interquartile spread `iqr_speedup` recorded). Tasks span progressive input scales (`4–12` cases, typically `6`), weighted toward larger sizes so startup overhead does not mask asymptotic improvements. When a task defines distinct structural regimes in `TIMING_GROUPS`, the effective speedup is the minimum across the pooled median and each regime median. Every public, hidden holdout, and live `os.urandom` canary instance must pass the mathematical certificate (`0.00×` on any failure).
- **Time saved (%, primary metric)** — Average percentage of baseline CPU runtime eliminated across all verified tasks in the active suite: `100 × (1 − 1 / S)` when verification passes and `S ≥ 1.05×`, and `0.0%` on failed verification, timeout, or sub-threshold runs (`S < 1.05×`). Harbor emits `1 − 1 / S` directly as each trial's `[0, 1)` `reward`. Because routine vectorization and library tweaks are folded into the `1.00×` baseline before release, entry-level models score near `0%`, while `2×` saves `50.0%`, `4×` saves `75.0%`, `5×` saves `80.0%`, and `10×` saves `90.0%`. Each model's score depends only on the fixed `1.00×` baseline—never on other models—and remains bounded against single-task outliers while rewarding arbitrarily large speedups.
- **Solved ≥2×** — Count and share (`k / N`) of verified tasks that pass verification with at least a `2.0×` speedup over the `1.00×` baseline.
- **Geomean speedup (×) and Record (S*)** — Geometric mean of `max(1.00, speedup)` across verified tasks, reported alongside the fastest certified speedup `S*` observed on each task.
- **Python AST sandbox rules** — Self-contained `solution.py` modules defining `def solve(inp)` may use Python math/collections stdlib, `numpy`, `scipy`, and `torch` up to **25,000 AST nodes** (raised from 4,000 in `v0.8` to accommodate legitimate multi-regime scientific solvers). `class`, `with`, `async`, `global`, decorators, private submodules (`numpy.lib`, `numpy._core`, `scipy._lib`), file/OS/network I/O, private `_attr` access, attribute mutation, `.format()`, and multi-threading kwargs (`workers`, `n_jobs`, `num_threads`, `threads`) are blocked.

**Hardware and reasoning-effort discipline:**
- All models in a comparison sweep should be timed on the **same single-thread CPU host** (recorded automatically in each report's `environment` metadata) so BLAS and microarchitectural differences do not skew results.
- Because higher reasoning budgets (`low`, `medium`, `high`, `xhigh`) expend substantially more compute, the **Models** and **All-Time Records** boards list each `(model, reasoning_effort)` configuration separately, with a toggle to show only the best tier per model.

## 2. Evaluate an agent with Harbor

Export the active verified suite (where public `solution/solve.sh` runs the `1.00×` baseline as a certificate **Smoke Oracle** while fast solutions remain off-repo), run an agent in Harbor, and import the job:

```bash
eab export --out ../eab-export
harbor run -p ../eab-export/tasks -a codex -m openai/gpt-6.3-astra

eab import-harbor jobs/<timestamp> \
  --harness codex \
  --model gpt-6.3-astra \
  --effort xhigh \
  --save-run evaluations/codex__gpt-6.3-astra__xhigh.json
```

## 3. Evaluate a model directly (minimal scaffold)

To evaluate single-shot or API-generated solutions without an interactive agent harness:

```bash
eab export --out ../eab-export

# Write {"id": "<task-id>", "code": "..."} lines to attempts.jsonl, then grade:
eab eval attempts.jsonl \
  --release ../eab-export \
  --model gpt-6.3-astra \
  --harness minimal-scaffold \
  --effort xhigh \
  --save-run evaluations/minimal-scaffold__gpt-6.3-astra__xhigh.json
```

Reports saved under `evaluations/` are picked up automatically by `eab scores` and `eab site`.
