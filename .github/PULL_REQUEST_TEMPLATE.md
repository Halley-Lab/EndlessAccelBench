## New Harbor Task Submission (1 Task per PR)

- [ ] **Single New Harbor Task** (`tasks/<task-id>/`) — linked to Task Proposal Issue: `#___`

*(External `solution/solution.*` solver PRs are closed; all model and harness evaluations run centrally in blind sweeps so reference solutions never leak into public corpora.)*

## Provenance & Task Design

<!-- Cite the published paper (DOI/arXiv + equation) or upstream open-source library bottleneck in `metadata.provenance`, and summarize the 1.00x baseline (`python` or `-O3` `cpp17`), progressive input scales, worked sample, and mathematical certificate. -->

## Pre-Submission Checklist

- [ ] Published paper or upstream library citation recorded in `task.toml` (`metadata.provenance`) and `README.md`.
- [ ] Auto-verified `worked_sample()` in `tests/task.py` (matching `instruction.md`) and progressive hidden holdout scales (`generate_holdout*`, `0.3 s – 3.0 s` baseline batch; optional `TIMING_GROUPS` for natural structural regimes).
- [ ] `1.00x` baseline screened locally against an accessible low-cost coding model (`<= 1.15x`, with routine vectorization or library improvements already folded in).
- [ ] AI / human authorship disclosed accurately (`harness`, `model`, `reasoning_effort`, or `agent = "human"`).
- [ ] Single-thread CPU rules respected (no `workers=`, OpenMP, threads, GPU, Cython/Numba, file/network I/O, or seed lookup tables).
- [ ] Harbor files synchronized via `eab sync <task-id>`.
- [ ] `eab check <task-id> --require-science` passes with `0` failures.
- [ ] `eab redteam <task-id> --require-science` passes all **8/8** adversarial certificate probes.
