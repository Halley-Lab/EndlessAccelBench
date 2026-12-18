"""Automated pull-request referee review (`eab review`) enforcing Harbor format & TBS quality gates."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Set

from eab.config import is_maintainer, lifecycle_by_problem, load_config
from eab.harbor import REQUIRED_HARBOR_PATHS
from eab.problem import (
    ORACLE_SOLUTION_REL,
    TASK_TOML_FILE,
    discover_problem_dirs,
    evaluate_solution,
    fingerprint_problem,
    load_problem,
    parse_solution_meta,
    validate_problem,
)
from eab.redteam import redteam_problem

ALLOWED_TASK_RELPATHS = frozenset(
    (
        *REQUIRED_HARBOR_PATHS,
        "environment/baseline.cpp",
        "tests/baseline_ref.cpp",
        ORACLE_SOLUTION_REL,
        "solution/solution.cpp",
    )
)
SPEC_RELPATHS = frozenset(ALLOWED_TASK_RELPATHS) - {"solution/solve.sh", ORACLE_SOLUTION_REL, "solution/solution.cpp"}


def _changed_files(repo_root: Path, base_ref: str) -> List[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _file_at_ref(repo_root: Path, ref: str, rel_path: str) -> Optional[str]:
    proc = subprocess.run(
        ["git", "show", f"{ref}:{rel_path}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else None


def review_pull_request(
    repo_root: Path,
    base_ref: str,
    author: str = "",
) -> Dict[str, Any]:
    cfg = load_config(repo_root)
    adm = cfg["admission"]
    min_base_s = float(adm.get("min_baseline_batch_ms", 25.0)) / 1000.0
    min_first = float(adm.get("min_first_record_speedup", 1.2))
    min_inc = float(adm.get("min_incumbent_gain", 1.1))

    changed = _changed_files(repo_root, base_ref)
    author_clean = (author or "").strip().lstrip("@")
    maintainer_pr = is_maintainer(cfg, author_clean)

    errors: List[str] = []
    warnings: List[str] = []
    checked_problems: List[str] = []
    checked_solutions: List[Dict[str, Any]] = []

    non_task_files = [f for f in changed if not f.startswith("tasks/")]
    if non_task_files and not maintainer_pr:
        errors.append(
            f"Contributor PRs may only add or update Harbor tasks under `tasks/<id>/` "
            f"(unexpected changes: {', '.join(non_task_files)})."
        )

    touched_pids: Set[str] = set()
    for rel in changed:
        parts = Path(rel).parts
        if len(parts) >= 2 and parts[0] == "tasks":
            pid = parts[1]
            sub_rel = "/".join(parts[2:])
            if sub_rel in (ORACLE_SOLUTION_REL, "solution/solution.cpp") and not maintainer_pr:
                errors.append(
                    f"External solver PRs (`{rel}`) are closed: EndlessAccelBench runs all model and agent-harness "
                    "evaluations centrally in controlled blind sweeps so reference solutions never leak into GitHub."
                )
                continue
            if sub_rel not in ALLOWED_TASK_RELPATHS:
                errors.append(
                    f"Disallowed file `{rel}` inside Harbor task `{pid}`; allowed paths: "
                    f"{', '.join(sorted(ALLOWED_TASK_RELPATHS))}."
                )
            else:
                touched_pids.add(pid)

    if len(touched_pids) > 1 and not maintainer_pr:
        errors.append(
            f"Serial review policy: submit at most 1 new Harbor task per contributor pull request "
            f"(found {len(touched_pids)}: {', '.join(sorted(touched_pids))})."
        )

    fingerprints: Dict[str, str] = {}
    for tdir in discover_problem_dirs(repo_root):
        try:
            r = load_problem(tdir, allowed_tracks=cfg["tracks"])
            fp = fingerprint_problem(r)
            if fp in fingerprints:
                errors.append(f"`{r.id}` has the exact same AST fingerprint as `{fingerprints[fp]}`.")
            else:
                fingerprints[fp] = r.id
        except Exception as exc:  # noqa: BLE001
            if tdir.name in touched_pids:
                errors.append(str(exc))

    lifecycle = lifecycle_by_problem(repo_root)

    for pid in sorted(touched_pids):
        tdir = repo_root / "tasks" / pid
        if not tdir.is_dir():
            if not maintainer_pr:
                errors.append(f"Contributor PRs cannot delete task directory `tasks/{pid}`.")
            continue

        existed_before = _file_at_ref(repo_root, base_ref, f"tasks/{pid}/{TASK_TOML_FILE}") is not None
        spec_touched = any(f"tasks/{pid}/{rel}" in changed for rel in SPEC_RELPATHS)
        sol_touched = f"tasks/{pid}/{ORACLE_SOLUTION_REL}" in changed

        if existed_before and not maintainer_pr:
            errors.append(
                f"`{pid}` already exists on `{base_ref}`; contributor PRs cannot alter locked specification, "
                "verifier, or baseline files of an existing Harbor task."
            )
            continue

        try:
            rec = load_problem(tdir, allowed_tracks=cfg["tracks"], strict_attribution=not existed_before)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc))
            continue

        if not existed_before:
            if not maintainer_pr:
                if len(rec.provenance) < 15 or "todo" in rec.provenance.lower():
                    errors.append(
                        f"`{pid}/{TASK_TOML_FILE}`: `metadata.provenance` must cite a real published paper "
                        "(DOI/arXiv + equation) or a concrete open-source library bottleneck."
                    )
                if "def worked_sample(" not in rec.task_text:
                    errors.append(
                        f"`{pid}/tests/task.py`: new tasks must define `def worked_sample():` returning "
                        "`(sample_inp, sample_expected_out)` matching the worked sample in `instruction.md` so `eab check` verifies it."
                    )
            if author_clean and rec.proposer.lstrip("@").lower() != author_clean.lower() and not maintainer_pr:
                errors.append(
                    f"`{pid}/{TASK_TOML_FILE}`: proposer `{rec.proposer}` must match PR author `@{author_clean}`."
                )
            try:
                val = validate_problem(rec, run_bench=True, min_baseline_batch_s=min_base_s)
                rt = redteam_problem(rec)
                warnings.extend(rt.get("warnings", ()))
                if not rt["ok"]:
                    errors.append(f"`{pid}` failed adversarial certificate red-team: {'; '.join(rt['failures'])}")
                    continue
                n_rt = len(rt.get("probes_passed") or ())
                checked_problems.append(f"{pid} [{rec.stack}] ({val['baseline_ms']:.1f} ms baseline, {n_rt}/{n_rt} red-team probes passed)")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"`{pid}` failed TBS/Harbor validation: {exc}")
                continue

        if sol_touched and rec.has_solution:
            status = lifecycle.get(pid, {}).get("status", "active")
            if status != "active" and not maintainer_pr:
                errors.append(f"`{pid}` is `{status}` and no longer accepts new speedup submissions.")
                continue
            sol_src = rec.solution_path.read_text(encoding="utf-8")
            try:
                meta = parse_solution_meta(sol_src, f"{pid}/{ORACLE_SOLUTION_REL}", strict=True)
                warnings.extend(meta.get("warnings", ()))
                if author_clean and meta["solver"].lstrip("@").lower() != author_clean.lower() and not maintainer_pr:
                    errors.append(
                        f"`{pid}/{ORACLE_SOLUTION_REL}`: SOLVER `{meta['solver']}` must match PR author `@{author_clean}`."
                    )
                incumbent_src = _file_at_ref(repo_root, base_ref, f"tasks/{pid}/{ORACLE_SOLUTION_REL}")
                eval_res = evaluate_solution(
                    rec,
                    sol_src,
                    f"{pid}/{ORACLE_SOLUTION_REL}",
                    incumbent_source=incumbent_src,
                    min_step=min_first,
                    incumbent_step=min_inc,
                )
                if not eval_res.get("is_valid_record"):
                    errors.append(f"`{pid}/{ORACLE_SOLUTION_REL}` did not qualify: {eval_res.get('detail')}")
                else:
                    checked_solutions.append({
                        "id": pid,
                        "solver": meta["solver"],
                        "effective_speedup": eval_res["effective_speedup"],
                        "detail": eval_res["detail"],
                    })
            except Exception as exc:  # noqa: BLE001
                errors.append(f"`{pid}/{ORACLE_SOLUTION_REL}` error: {exc}")

    return {
        "ok": len(errors) == 0,
        "author": f"@{author_clean}" if author_clean else "",
        "maintainer_pr": maintainer_pr,
        "changed_files": changed,
        "checked_problems": checked_problems,
        "checked_solutions": checked_solutions,
        "warnings": warnings,
        "errors": errors,
    }
