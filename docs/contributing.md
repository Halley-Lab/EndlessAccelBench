# Contributing tasks

EndlessAccelBench collects **real computational bottlenecks** from scientific research and open-source numerical software—problems that run cleanly on a single CPU core and reward genuine mathematical or algorithmic insight.

To prevent fast solutions from leaking into public training corpora, all model and harness evaluations (including `S*` records) are executed centrally by maintainers in blind sweeps.

## 1. Scope and baseline requirements

- **Published or upstream provenance (`metadata.provenance`)**: Every task must cite a published paper (DOI or arXiv with equation numbers) or a concrete bottleneck in an open-source scientific library (`scipy`, `POT`, `networkx`, `statsmodels`, `LEMON`, `SimPEG`, etc.). Contrived puzzle combinations are out of scope.
- **Two single-CPU execution stacks**:
  - **Vectorized Python (`stack = "python"`)**: `environment/baseline.py` is clean, idiomatic `NumPy / SciPy` code; Cython, Numba, `ctypes`, and external compilers are disallowed.
  - **Compiled `-O3` C++17 (`stack = "cpp17"`)**: For discrete graph and combinatorial tasks where Python loop overhead would dominate, `environment/baseline.cpp` is written in clean `C++17` and compiled out-of-clock with locked `-O3 -std=c++17 -fno-fast-math` flags (no OpenMP, threads, or custom pragmas).
- **Baseline screening**:
  - **Local pre-check**: Before opening a pull request, test your task blind against any accessible low-cost coding model (such as `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, or a lightweight open-weights `Qwen` / `DeepSeek` model). Ensure your `1.00×` baseline matches or outperforms that run (`<= 1.15×`), folding in any clean vectorization or library improvements it finds.
  - **Official Staging calibration**: Before promoting a task to **Verified**, maintainers run `deepseek-v4.1-flash` blind. Any routine engineering speedup (`> 1.15×`) is folded directly into the official `1.00×` baseline rather than rejecting a strong scientific problem.
- **Out of scope**: GPU kernels (`CUDA`, `Triton`) and distributed training or serving pipelines (`vLLM`, `DeepSpeed`). For open mathematical conjectures in Lean 4, finite constructions, and deterministic target-bound problems where public solver PRs close the problem, see our sister benchmark [Humanity's Endless Exam (HEE)](https://halley-lab.github.io/hee/).

## 2. Task files and test-case design

Open a **Task Proposal Issue** first to align on scope (one task per pull request; select `other` in the proposal form if your problem sits outside the existing domain tracks or explores a new exact mathematical certificate class). After scaffolding with `eab new`, complete three components:

1. **`1.00×` baseline (`environment/baseline.py` or `environment/baseline.cpp`)**
   - Clean single-thread reference implementation (`15 ms – 10 s` batch runtime) free of artificial slowdowns or unvectorized toy loops.
2. **Multi-scale generator, worked sample, and verifier (`tests/task.py`)**
   - **Auto-verified worked sample**: Implement `def worked_sample():` returning `(sample_inp, sample_expected_out)` for the small concrete example in `instruction.md`. `eab check` verifies this sample automatically against `verify()` and the baseline.
   - **Progressive scales and natural regimes**: Use `CASES = 4..12` (typically `6`) across `2..5` progressive sizes so larger inputs dominate the `0.3 s – 3.0 s` hidden `generate_holdout*` batch runtime. Public cases in `/app/public_cases.py` omit holdout generators, and evaluation adds live `os.urandom` canary checks automatically. Define `TIMING_GROUPS` (`2..4` groups) only when the problem naturally spans distinct structural regimes.
   - **Exact mathematical certificate**: Implement `verify(inp, out, ref_out) -> bool` using an exact mathematical condition (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`). Loose elementwise `np.allclose` checks are rejected.
3. **Problem specification (`instruction.md` and `README.md`)**
   - Include a clear small worked example in `instruction.md`, and document `## Problem Background` (with citation), `## Mathematical Certificate`, and `## Baseline & Algorithmic Headroom` in `README.md`.

## 3. Local verification and promotion

```bash
eab sync my-task
eab check my-task --require-science
eab redteam my-task --require-science
```

- `eab check` validates the 1-CPU container configuration, provenance, `worked_sample()`, holdout stripping, baseline runtime, and duplicate fingerprints.
- `eab redteam` runs **8 adversarial fault-injection probes** against `verify()`.
- **Promotion from `Staging` to `Verified` and Reference Oracles**:
  - Public `solution/solve.sh` runs the `1.00×` baseline as Harbor's certificate **Smoke Oracle**. To enter **Verified**, each task must also be backed by a **Reference Oracle** confirming genuine acceleration headroom above `1.00×`:
    1. **Empirical Oracle**: Captured automatically when at least one frontier agent achieves a certified speedup during Staging blind calibration (or supplied privately by the proposer), and archived off-repo to prevent solution leakage.
    2. **Theoretical Oracle**: Task authors never need to hand-code a fast solver. When a difficult task stumps every current frontier model (`0%` Time Saved in Staging), it still qualifies for **Verified** if `## Baseline & Algorithmic Headroom` in `README.md` documents a clear asymptotic or structural improvement from the literature beyond an irreducible single-call BLAS bound.
  - Tasks that arrive already saturated (`≥ 3` model families reaching `≥ 85%` Time Saved on initial blind evaluation) remain out of `Verified`.
- Every Verified task credits the proposer on the project website and in `benchmark.json`.

## Contributor recognition

Reach **5 distinct, independently confirmed input challenges** or **2 distinct tasks promoted to Verified** to earn Contributor recognition on the website. Changing the seed or agent does not make the same finding count twice. Replacement task versions count once.

You cannot challenge a task, solver or repair you helped create. Use another contributor to independently reproduce each challenge. You can join the Challenge Team or contribute a public example before reaching either threshold.
