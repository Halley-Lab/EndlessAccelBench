# Contributing to EndlessAccelBench

You can [challenge a speedup or suggest a repair](#input-challenges) on an existing task, or [propose a new scientific task](#1-proposal-first-workflow).

Maintainers run all official evaluations in controlled blind sweeps. Keep fast solvers private. External solver pull requests are closed automatically.

> **Sister benchmark ([Humanity's Endless Exam](https://halley-lab.github.io/hee/)):** Looking to propose or publicly solve open mathematical conjectures in Lean 4, finite witnesses/counterexamples, or deterministic target-bound optimizations? Contribute them to [Halley-Lab/hee](https://github.com/Halley-Lab/hee).

---

## Contributor recognition

Anyone can contribute now. We credit each accepted contribution in its own record. Your GitHub handle earns **Contributor** recognition on the [project website](https://halley-lab.github.io/EndlessAccelBench/contributors/#recognition) through either route.

- **5 distinct confirmed input challenges** on other people's work. A second person reproduces the example, then maintainers confirm a slowdown beyond timing noise or a solver error on fresh cases. The same finding counts once per task even if more agents, seeds or issues reproduce it.
- **2 distinct tasks promoted to Verified**. Proposals and Staging tasks do not count. Replacement versions count once. A previously Verified task keeps its credit after retirement.

**No self-challenges.** If you or a collaborator proposed or implemented the task, wrote the solver under test, or contributed to the repair being challenged, share your observations as a self-test in the original issue. Do not file an input challenge against that work. A different account, model or agent does not change who did the work. Reviewers must be independent of both sides.

Repairs, independent reproductions and useful negative findings get attribution in the linked discussion. They do not add to the challenge count. The [Challenge Team](https://github.com/Halley-Lab/EndlessAccelBench/issues/11) is open to volunteers at any stage. Joining the team is optional.

## Input challenges

[Try community round 01](challenges/README.md) · [Copy the agent brief](challenges/round_01.txt) · [Join the Challenge Team](https://github.com/Halley-Lab/EndlessAccelBench/issues/11)

A fast solver can give correct answers and still lose its advantage on a new input.
The [challenge pilot](https://halley-lab.github.io/EndlessAccelBench/challenges/) follows two examples. Anyone can contribute a test or a repair idea without access to the private solver.

- **[Challenge a speedup](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=input_challenge.yml)**. Name the task and the result you are testing. Give a small public example or a deterministic recipe, explain which mathematical properties it preserves, and predict a slowdown or solver error. Timings are optional.
- **[Suggest a repair](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=repair_idea.yml)**. Link the challenge issue or a pilot case such as `pilot-01/toeplitz`. Describe the idea, its cost on ordinary inputs and a fresh variation that might still break it. Keep fast code and hidden cases private.
- **[Report a verifier or baseline defect](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=certificate_challenge.yml)** if the baseline is faulty or the certificate accepts a wrong answer. Follow [SECURITY.md](SECURITY.md) for private security reports.

To try the two [input transformations](challenges/public_cases.py) locally, run these commands from the repository root.

```bash
pip install -e ".[science]"
python challenges/public_cases.py
```

This checks public inputs with each task's baseline and original certificate. It does not reproduce private solver timings.

### Review and credit

1. **Check validity.** A maintainer identifies the task revision and solver under test, recreates the recipe independently, checks the input constraints and runs the unchanged baseline and verifier. Changes to the requested output, tolerances or hardware budget are out of scope. Link duplicates to the earliest reproducible report.
2. **Reproduce the effect.** Freeze the transformation before sampling fresh cases. Pair control and changed inputs by size and regime. Retime the baseline on each set, interleave the solver on the same CPU thread and report certificate outcomes separately from speed. Repeat with fresh seeds to confirm the change exceeds run-to-run noise. Mark inconclusive reports as such in the issue. If the private solver is unavailable, record that limitation and leave the claim unconfirmed.
3. **Carry the case forward.** Keep each confirmed recipe in the task's challenge history. For a repair, freeze the implementation privately and test it on original inputs, all earlier confirmed recipes for that revision and a new variation. Report each result, including regressions. A partial recovery can lead to another challenge.
4. **Publish credit.** Post the revision, conditions, aggregate timings, certificate counts and limitations in the issue. Credit the first reproducible input and each demonstrated repair separately, including collaborators and agent attribution. Maintainers append one entry per confirmed issue to [the public record](challenges/records.json). The website publishes these entries on the next build. Unconfirmed proposals stay in the issue history.

### Recording a confirmed result

Maintainers append to [records.json](challenges/records.json) after review. Each entry has these fields.

| Field | Contents |
| --- | --- |
| `issue`, `kind` | A positive GitHub issue number and either `challenge` or `repair`. |
| `task`, `revision`, `reference` | Task ID, tested revision, and round, suite or pilot ID. For a later challenge against a recorded repair, use its exact `#123` issue reference. |
| `finding` | Stable lowercase slug for the underlying finding, reused across seeds, agents and duplicate reports on this task. |
| `authors`, `reviewer` | List of consenting contributor handles and one independent reviewer's handle, all in `@name` form. |
| `target_authors` | List of additional public handles behind the work being tested. Check all participants privately before recording the result. Use `[]` if there are no additional public handles. |
| `agents`, `result` | List of agent and model descriptions (empty for work by hand), and a one-sentence result. Keep private solvers, hidden inputs and raw logs out of the record. |

Run `eab site --out _site` to validate records and regenerate [contribution totals](https://halley-lab.github.io/EndlessAccelBench/contributors/credits.json). Maintainers check identity, undisclosed conflicts and equivalent findings. The build checks declared handles, linked records, task ownership, reviewers and duplicate finding IDs. Blind rankings stay separate under the [lifecycle policy](docs/lifecycle.md).

---

## 1. Proposal-First Workflow

1. **Open a [Task Proposal Issue](https://github.com/Halley-Lab/EndlessAccelBench/issues/new?template=task_proposal.yml) first** outlining:
   - Published scientific or upstream open-source provenance (paper DOI / arXiv with equation numbers, or library slow path);
   - Exact self-verifying mathematical certificate (`verify`);
   - Clean `1.00×` baseline plan (`python` with vectorized NumPy/SciPy or `cpp17` compiled at `-O3`) and multi-scale holdout design.
   - If your problem does not fit an existing track (or explores a new exact mathematical certificate class), choose `other` in the proposal form so maintainers can align on categorization before PR submission. Track slugs remain stable for backwards compatibility, while PR admission strictly enforces an exact self-verifying mathematical certificate passing all 8 red-team probes.
2. **One task per pull request**: Submit at most **one new Harbor task per pull request** once the proposal scope is confirmed.

---

## 2. Quality & Admission Standards

- **Authentic provenance (`metadata.provenance`)**: Tasks must capture real computational bottlenecks from published research or established open-source libraries—not contrived puzzle combinations.
- **Single-thread CPU execution (`cpus = 1`, `gpus = 0`, `allow_internet = false`)**:
  - `stack = "python"` (default): `environment/baseline.py` is clean, idiomatically vectorized NumPy/SciPy (`15 ms – 10 s` batch runtime); Cython, Numba, `ctypes`, and compilers are disallowed.
  - `stack = "cpp17"` (discrete graph and combinatorial problems): `environment/baseline.cpp` is written in `-O3` C++17 and compiled out-of-clock with locked `-O3 -std=c++17 -fno-fast-math` flags (no OpenMP, threads, or custom optimization pragmas).
- **Test-case design and verified worked sample**:
  - **Worked sample (`worked_sample()` + `instruction.md`)**: Provide a small concrete example ($N \le 10$) in `instruction.md` and return `(sample_inp, sample_expected_out)` from `def worked_sample():` in `tests/task.py`. `eab check` verifies it automatically against `verify()` and the baseline.
  - **Progressive scales and hidden OOD holdouts (`CASES = 4..12`, typically `6`)**: Span `2..5` progressive sizes so larger inputs dominate the `0.3 s – 3.0 s` hidden batch runtime. Holdout generators (`generate_holdout*`) are stripped from `/app/public_cases.py`, and unseen `os.urandom` canary inputs are tested automatically during grading.
  - **Natural structural regimes (`TIMING_GROUPS`, optional `2..4` groups)**: Group cases only when the problem naturally exhibits distinct structural topologies or conditioning (`effective_speedup` takes the minimum across pooled and per-group medians).
- **8-probe mathematical certificate**: `verify(inp, out, ref_out)` must check an exact mathematical property (`primal-dual-gap`, `exact-lp-slackness`, `kkt-implicit-residual`, `operator-invariant`, or `arbitrary-precision-oracle`) and pass all **8 automated adversarial probes** (`eab redteam --require-science`).
- **Baseline screening**:
  - **Local pre-check**: Before opening a pull request, run any accessible low-cost coding model (e.g., `deepseek-v4.1-flash`, `gemini-3.5-flash-lite`, or a lightweight open-weights `Qwen` / `DeepSeek` model) blind against your task and verify that your `1.00×` baseline matches or beats it (`<= 1.15×`), folding in any routine improvements.
  - **Staging calibration**: Prior to **Verified** promotion, maintainers run `deepseek-v4.1-flash` blind and fold any routine vectorization or library speedup (`> 1.15×`) directly into the official `1.00×` baseline.

---

## 3. Scaffolding & Local Checks

```bash
eab new <task-id> --track <track> --certificate <certificate> --stack <python|cpp17> \
  --provenance "<DOI / arXiv / upstream repo>" --proposer @<your-github-handle>

# Complete instruction.md, README.md, baseline.{py,cpp}, and tests/task.py, then run:
eab sync <task-id>
eab check <task-id> --require-science
eab redteam <task-id> --require-science
```

---

## 4. Promotion to `Verified`

- **From `Staging` to `Verified`**:
  - Merged tasks enter **Staging** (`maintainers/lifecycle.json`) for calibration.
  - Promotion to **Verified** requires passing `deepseek-v4.1-flash` baseline screening without immediate multi-family saturation (`≥ 3` model families reaching `≥ 85%` Time Saved on first blind evaluation).
  - **Reference Oracle (`Empirical Oracle` or `Theoretical Oracle`)**: Task authors are **not** required to write a fast solver. Public `solution/solve.sh` runs the `1.00×` baseline as Harbor's certificate **Smoke Oracle**, while genuine acceleration headroom above `1.00×` is established either by an **Empirical Oracle** (a certified fast solution obtained during Staging blind calibration or shared privately by the author, archived off-repo) or, when a difficult task stumps all current frontier models (`0%` Time Saved), by a **Theoretical Oracle** in `README.md` (`## Baseline & Algorithmic Headroom`) documenting published asymptotic or structural headroom beyond an irreducible BLAS bound.
- Every Verified task carries proposer credit on the website and in `benchmark.json`. See [Contributor recognition](#contributor-recognition).
