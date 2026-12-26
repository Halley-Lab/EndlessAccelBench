"""Harbor-compatible dataset export (`eab export`), Harbor trial importer (`eab import-harbor`), and direct JSONL evaluation (`eab eval`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional

from eab import CANARY, PROJECT_TITLE, __version__
from eab.benchmark import NOISE_FLOOR_SPEEDUP, SOLVED_THRESHOLD_SPEEDUP, load_benchmark_snapshot, log_progress_pct, now_iso, time_saved_pct
from eab.config import CERTIFICATE_TYPES, load_config
from eab.harbor import render_cpp17_solve_sh, render_solve_sh
from eab.problem import ProblemRecord, evaluate_solution, load_problem
from eab.registry import canonical


def task_prompt(rec: ProblemRecord) -> str:
    """Standard single-problem evaluation prompt for exported task descriptions."""
    cert_label = CERTIFICATE_TYPES.get(rec.certificate, rec.certificate)
    groups_note = (
        f"Timing groups (`TIMING_GROUPS`, effective speedup is the minimum across pooled and per-group medians): "
        f"`{list(rec.timing_groups)}`.\n"
        if rec.timing_groups
        else ""
    )
    if rec.stack == "cpp17":
        return (
            "You are evaluated on EndlessAccelBench (Harbor format), an open-ended benchmark for certified algorithmic "
            "acceleration. Accelerate the proposer's initial single-thread `-O3` C++17 `baseline.cpp` (`1.00x`) as far "
            "as possible while strictly passing the mathematical certificate `verify(inp, out, ref_out)` across all "
            "progressive-scale hidden test instances.\n\n"
            f"Task `{rec.id}` (Track: `{rec.track}` | Stack: `cpp17` | Certificate: `{cert_label}`).\n\n"
            f"{rec.instruction.strip()}\n\n"
            f"{groups_note}Proposer's initial `-O3` C++17 baseline (`baseline.cpp`, `1.00x` reference):\n\n```cpp\n{rec.baseline_text.strip()}\n```\n\n"
            'Reply with one JSON object: `{"id": "' + rec.id + '", "code": "<full C++17 source>"}`.\n'
        )
    parts = [
        "You are evaluated on EndlessAccelBench (Harbor format), an open-ended benchmark for certified algorithmic "
        "acceleration. Accelerate the proposer's initial single-thread CPU `baseline.py` (`1.00x`) as far as possible "
        "while strictly passing the mathematical certificate `verify(inp, out, ref_out)` on every test instance.",
        f"Task `{rec.id}` (Track: `{rec.track}` | Certificate: `{cert_label}`).\n\n{rec.instruction.strip()}",
        f"{groups_note}Proposer's initial baseline (`baseline.py`, `1.00x` reference):\n\n```python\n{rec.baseline_text.strip()}\n```",
        "Sandbox constraints:\n"
        "- Write a self-contained Python module defining `def solve(inp): ...`.\n"
        "- Allowed imports: Python math/collections stdlib (`math`, `cmath`, `random`, `fractions`, `decimal`, "
        "`itertools`, `functools`, `collections` including `namedtuple`/`deque`, `heapq`, `bisect`, `array`, `statistics`), "
        "`numpy`, `scipy`, `torch`.\n"
        "- Disallowed: `class` definitions, `with` / `async` / `global` statements, decorators (`@lru_cache`, `@njit`), "
        "Cython/Numba/ctypes/JIT/C extensions, private submodules (`numpy._core`, `scipy._lib`, `numpy.lib`), "
        "file or OS I/O, threads/multiprocessing, string `.format()`, private (`_attr`) attribute access, mutating "
        "object attributes, or modules exceeding 25,000 Python AST nodes. Execution runs single-threaded "
        "(`OMP/MKL/OPENBLAS_NUM_THREADS=1`) in a fresh module namespace per timing round.\n"
        'Reply with one JSON object: `{"id": "' + rec.id + '", "code": "<full python module source>"}`.',
    ]
    return "\n\n".join(parts) + "\n"


def _write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _contains(parent: Path, path: Path) -> bool:
    # Resolved paths can still have different spellings on case-insensitive filesystems.
    return path.is_relative_to(parent) or (
        parent.exists() and any(p.exists() and p.samefile(parent) for p in (path, *path.parents))
    )


def export_release(
    repo_root: Path,
    out_dir: Path,
    *,
    after_iso: Optional[str] = None,
    include_retired: bool = False,
) -> Dict[str, Any]:
    """Export an active-only Harbor task directory (`<out_dir>/tasks/<id>/`) + Model-Track `prompts.jsonl`.

    Crucially:
    - Retired (saturated) and voided tasks are excluded by default.
    - Any fast oracle `solution/solution.py` is stripped from the exported Harbor directory (with `solution/solve.sh`
      reset to baseline smoke-copy) so exported benchmark packages contain zero reference answer leakage.
    """
    out_dir = out_dir.resolve()
    for source in (repo_root.resolve(), (repo_root / "tasks").resolve()):
        if _contains(source, out_dir) or _contains(out_dir, source):
            raise ValueError(f"Export directory {out_dir} must not overlap {source}.")
    for name in ("tasks", "benchmark", "benchmark/problems.jsonl", "prompts.jsonl", "manifest.json"):
        if (out_dir / name).is_symlink():
            raise ValueError(f"Refusing to export through a symlink at {out_dir / name}.")

    snap = load_benchmark_snapshot(repo_root)
    cfg = load_config(repo_root)
    if (out_dir / "tasks").is_dir():
        shutil.rmtree(out_dir / "tasks")

    problems_rows: List[Dict[str, Any]] = []
    prompts_rows: List[Dict[str, Any]] = []
    for item in snap["problems"]:
        if item["status"] != "active" and not include_retired:
            continue
        if after_iso and item["opened_at"] < after_iso:
            continue
        rec = load_problem(repo_root / item["dir"], allowed_tracks=cfg["tracks"])
        dest = out_dir / "tasks" / rec.id
        shutil.copytree(rec.dir, dest)
        # Strip any fast oracle `solution/solution.*` from blind release exports
        for s_name in ("solution.py", "solution.cpp"):
            exported_sol = dest / "solution" / s_name
            if exported_sol.is_file():
                exported_sol.unlink()
        solve_sh_txt = (
            render_cpp17_solve_sh(has_oracle_solution=False)
            if rec.stack == "cpp17"
            else render_solve_sh(has_oracle_solution=False)
        )
        (dest / "solution" / "solve.sh").write_text(solve_sh_txt, encoding="utf-8")
        (dest / "solution" / "solve.sh").chmod(0o755)

        problems_rows.append({
            "id": item["id"],
            "stack": rec.stack,
            "provenance": rec.provenance,
            "status": item["status"],
            "opened_at": item["opened_at"],
            "track": item["track"],
            "certificate": item["certificate"],
            "title": item["title"],
            "description": item["description"],
            "timing_groups": item["timing_groups"],
            "best_known_speedup": item["best_known_speedup"],
            "harbor_task_dir": f"tasks/{rec.id}",
            "baseline_code": rec.baseline_text,
        })
        prompts_rows.append({
            "id": rec.id,
            "track": rec.track,
            "certificate": rec.certificate,
            "prompt": task_prompt(rec),
        })

    _write_jsonl(out_dir / "benchmark" / "problems.jsonl", problems_rows)
    _write_jsonl(out_dir / "prompts.jsonl", prompts_rows)
    manifest = {
        "benchmark": PROJECT_TITLE,
        "format": "harbor-1.0",
        "suite_version": snap.get("suite_version", "v0.1"),
        "eab_version": __version__,
        "revision": snap["revision"],
        "as_of": snap["as_of"],
        "after": after_iso,
        "active_exported": sum(1 for r in problems_rows if r["status"] == "active"),
        "retired_excluded": snap["counts"]["retired"] if not include_retired else 0,
        "total_exported": len(problems_rows),
        "canary": CANARY,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def runtime_environment_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "system": platform.system().lower(),
        "arch": platform.machine().lower(),
        "python": platform.python_version(),
        "single_thread": True,
    }
    for pkg in ("numpy", "scipy"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "")
        except Exception:  # noqa: BLE001
            pass
    return info


def _summarize_eval_results(
    results: List[Dict[str, Any]],
    *,
    model: str,
    harness: str,
    reasoning_effort: str,
    suite_version: str = "v0.1",
    source: str = "eab-eval",
    noise_floor: float = NOISE_FLOOR_SPEEDUP,
    solved_threshold: float = SOLVED_THRESHOLD_SPEEDUP,
) -> Dict[str, Any]:
    n_total = max(1, len(results))
    n_valid = sum(1 for r in results if r["certificate_passed"])
    clamped = [max(1.0, r["effective_speedup"]) if r["certificate_passed"] else 1.0 for r in results]
    valid_only = [r["effective_speedup"] for r in results if r["certificate_passed"] and r["effective_speedup"] > 0]
    geomean_all = math.exp(sum(math.log(v) for v in clamped) / n_total) if results else 1.0
    geomean_valid = math.exp(sum(math.log(v) for v in valid_only) / len(valid_only)) if valid_only else 0.0
    saved_vals = [
        time_saved_pct(float(r["effective_speedup"]), noise_floor) if r["certificate_passed"] else 0.0
        for r in results
    ]
    mean_saved_r = round(sum(saved_vals) / n_total, 1) if results else 0.0
    solved_2x = sum(
        1 for r in results
        if r["certificate_passed"] and float(r["effective_speedup"]) >= solved_threshold
    )
    solved_2x_pct = round(100.0 * solved_2x / n_total, 1) if results else 0.0
    mean_pct = sum(min(100.0, max(0.0, r["pct_of_best_known"])) for r in results) / n_total if results else 0.0
    mean_pct_r = round(mean_pct, 1)

    return {
        "benchmark": PROJECT_TITLE,
        "suite_version": suite_version,
        "eab_version": __version__,
        "source": source,
        "evaluated_at": now_iso(),
        "environment": runtime_environment_info(),
        "model": model,
        "harness": harness,
        "reasoning_effort": reasoning_effort,
        "summary": {
            "active_problems": len(results),
            "certificate_passed": n_valid,
            "valid_rate": round(n_valid / n_total, 4) if results else 0.0,
            "time_saved_pct": mean_saved_r,
            "solved_at_2x": solved_2x,
            "solved_at_2x_pct": solved_2x_pct,
            "geomean_speedup": round(geomean_all, 3),
            "valid_geomean_speedup": round(geomean_valid, 3),
            "peak_speedup": round(max((r["effective_speedup"] for r in results), default=0.0), 3),
            "log_progress_pct": mean_pct_r,
            "limit_proximity_pct": mean_pct_r,
            "new_limits_set": sum(1 for r in results if r.get("new_best_known")),
        },
        "results": results,
    }


def evaluate_attempts(
    attempts_path: Path,
    root_or_release: Path,
    *,
    model: str = "",
    harness: str = "",
    reasoning_effort: str = "",
) -> Dict[str, Any]:
    """Grade JSONL model/agent attempts against every active Harbor task's `environment/baseline.py` (`1.00x`)."""
    cfg = load_config(root_or_release) if (root_or_release / "eab.json").is_file() else load_config(Path("."))
    best_known_map: Dict[str, float] = {}
    active_ids: List[str] = []

    manifest_jsonl = root_or_release / "benchmark" / "problems.jsonl"
    if manifest_jsonl.is_file():
        for line in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            pid = row["id"]
            active_ids.append(pid)
            best_known_map[pid] = max(1.0, float(row.get("best_known_speedup") or 1.0))
    else:
        snap = load_benchmark_snapshot(root_or_release)
        for p in snap["active_problems"]:
            active_ids.append(p["id"])
            best_known_map[p["id"]] = max(1.0, float(p.get("best_known_speedup") or 1.0))

    attempts_by_id: Dict[str, Dict[str, Any]] = {}
    for idx, line in enumerate(attempts_path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        pid = str(obj.get("id") or "").strip()
        if not pid:
            raise ValueError(f"{attempts_path}:{idx}: each JSONL line must contain `'id'`.")
        attempts_by_id[pid] = obj

    scoring_cfg = cfg.get("scoring", {})
    noise_floor = float(scoring_cfg.get("noise_floor_speedup", NOISE_FLOOR_SPEEDUP))
    solved_thresh = float(scoring_cfg.get("solved_threshold_speedup", SOLVED_THRESHOLD_SPEEDUP))

    results: List[Dict[str, Any]] = []
    for pid in active_ids:
        tdir = root_or_release / "tasks" / pid
        rec = load_problem(tdir, allowed_tracks=cfg["tracks"])
        best_known = best_known_map.get(pid, 1.0)
        att = attempts_by_id.get(pid)
        if att is None or att.get("code") in (None, ""):
            results.append({
                "id": pid,
                "track": rec.track,
                "verdict": "abstained",
                "certificate_passed": False,
                "effective_speedup": 0.0,
                "time_saved_pct": 0.0,
                "solved_at_2x": False,
                "best_known_speedup": best_known,
                "pct_of_best_known": 0.0,
                "detail": "no code submitted",
            })
            continue

        code = str(att["code"])
        cand_ext = "cpp" if rec.stack == "cpp17" else "py"
        try:
            res = evaluate_solution(rec, code, f"{pid}/attempt.{cand_ext}", min_step=0.0)
        except Exception as exc:  # noqa: BLE001
            results.append({
                "id": pid,
                "track": rec.track,
                "verdict": "invalid",
                "certificate_passed": False,
                "effective_speedup": 0.0,
                "time_saved_pct": 0.0,
                "solved_at_2x": False,
                "best_known_speedup": best_known,
                "pct_of_best_known": 0.0,
                "detail": f"{type(exc).__name__}: {exc}",
            })
            continue

        cert_ok = bool(res.get("certificate_passed"))
        eff = float(res.get("effective_speedup") or 0.0) if cert_ok else 0.0
        ts_val = round(time_saved_pct(eff, noise_floor), 1) if cert_ok else 0.0
        ref_ceil = max(best_known, eff, 1.0)
        pct = round(log_progress_pct(eff, ref_ceil), 1) if cert_ok else 0.0
        results.append({
            "id": pid,
            "track": rec.track,
            "verdict": "valid" if cert_ok else "invalid",
            "certificate_passed": cert_ok,
            "effective_speedup": round(eff, 3),
            "time_saved_pct": ts_val,
            "solved_at_2x": bool(cert_ok and eff >= solved_thresh),
            "pooled_speedup": round(float(res.get("pooled_speedup") or 0.0), 3) if cert_ok else 0.0,
            **({"iqr_speedup": res["iqr_speedup"]} if cert_ok and res.get("iqr_speedup") is not None else {}),
            **({"round_speedups": res["round_speedups"]} if cert_ok and res.get("round_speedups") else {}),
            "baseline_ms": res.get("baseline_ms"),
            "solution_ms": res.get("solution_ms"),
            "best_known_speedup": round(best_known, 3),
            "pct_of_best_known": pct,
            "new_best_known": bool(cert_ok and eff > best_known + 1e-6),
            "detail": res.get("detail", ""),
            **({"timing_groups": res["timing_groups"]} if res.get("timing_groups") else {}),
        })

    return _summarize_eval_results(
        results,
        model=model,
        harness=harness,
        reasoning_effort=reasoning_effort,
        suite_version=str(cfg.get("suite_version") or "v0.5"),
        source="eab-eval",
        noise_floor=noise_floor,
        solved_threshold=solved_thresh,
    )


def _valid_harbor_rewards(rewards: Dict[str, Any]) -> bool:
    # The scalar reward is time saved. It cannot establish either speedup or correctness.
    if rewards.get("certificate_passed") != 1 or "effective_speedup" not in rewards:
        return False
    if rewards.get("solved_at_2x", 0) not in (0, 1):
        return False
    for name, value in rewards.items():
        if name.endswith("_speedup") or name in ("reward", "time_saved_pct", "baseline_ms", "solution_ms"):
            # Also reject booleans and integers too large to convert to a finite float.
            if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
                return False
    return rewards["effective_speedup"] > 0 and rewards.get("pooled_speedup", 1) > 0


def import_harbor_job(
    job_dir: Path,
    repo_root: Path,
    *,
    model: str = "",
    harness: str = "",
    reasoning_effort: str = "",
) -> Dict[str, Any]:
    """Import a `harbor run` job directory (reading trial `result.json` + `/logs/verifier/reward.json`) into EAB."""
    snap = load_benchmark_snapshot(repo_root)
    active_by_id = {p["id"]: p for p in snap["active_problems"]}

    trial_by_task: Dict[str, Dict[str, Any]] = {}
    detected_h = harness
    detected_m = model

    for res_file in sorted(job_dir.glob("*/result.json")):
        try:
            data = json.loads(res_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(data, dict):
            continue
        raw_name = str(data.get("task_name") or res_file.parent.name.split("__")[0]).strip()
        pid = raw_name.split("/")[-1]
        if pid not in active_by_id:
            continue
        ag_info = data.get("agent_info") or {}
        if not detected_h and ag_info.get("name"):
            detected_h, _ = canonical("harness", str(ag_info["name"]))
        m_info = ag_info.get("model_info") or {}
        if not detected_m and m_info.get("name"):
            raw_m = str(m_info["name"]).split("/")[-1]
            detected_m, _ = canonical("model", raw_m)

        v_res = data.get("verifier_result") or {}
        rewards = v_res.get("rewards") if isinstance(v_res, dict) else None
        cert_ok = isinstance(rewards, dict) and _valid_harbor_rewards(rewards)
        # Preserve full precision for trial selection, threshold decisions and saved reports.
        eff = float(rewards["effective_speedup"]) if cert_ok else 0.0
        if pid not in trial_by_task or eff > trial_by_task[pid]["effective_speedup"]:
            trial_by_task[pid] = {
                "certificate_passed": cert_ok,
                "effective_speedup": eff,
                "pooled_speedup": float(rewards.get("pooled_speedup", eff)) if cert_ok else 0.0,
                "baseline_ms": rewards.get("baseline_ms") if cert_ok else None,
                "solution_ms": rewards.get("solution_ms") if cert_ok else None,
            }

    scoring_cfg = snap.get("scoring") or {}
    noise_floor = float(scoring_cfg.get("noise_floor_speedup", NOISE_FLOOR_SPEEDUP))
    solved_thresh = float(scoring_cfg.get("solved_threshold_speedup", SOLVED_THRESHOLD_SPEEDUP))
    results: List[Dict[str, Any]] = []
    for pid, item in active_by_id.items():
        best_known = max(1.0, float(item.get("best_known_speedup") or 1.0))
        tr = trial_by_task.get(pid)
        if tr is None:
            results.append({
                "id": pid,
                "track": item["track"],
                "verdict": "abstained",
                "certificate_passed": False,
                "effective_speedup": 0.0,
                "time_saved_pct": 0.0,
                "solved_at_2x": False,
                "best_known_speedup": best_known,
                "pct_of_best_known": 0.0,
                "detail": "missing trial in Harbor job directory",
            })
            continue
        eff = tr["effective_speedup"]
        cert_ok = tr["certificate_passed"]
        ts_val = round(time_saved_pct(eff, noise_floor), 1) if cert_ok else 0.0
        ref_ceil = max(best_known, eff, 1.0)
        pct = round(log_progress_pct(eff, ref_ceil), 1) if cert_ok else 0.0
        results.append({
            "id": pid,
            "track": item["track"],
            "verdict": "valid" if cert_ok else "invalid",
            "certificate_passed": cert_ok,
            "effective_speedup": eff,
            "time_saved_pct": ts_val,
            "solved_at_2x": bool(cert_ok and eff >= solved_thresh),
            "pooled_speedup": tr["pooled_speedup"],
            "baseline_ms": tr["baseline_ms"],
            "solution_ms": tr["solution_ms"],
            "best_known_speedup": best_known,
            "pct_of_best_known": pct,
            "new_best_known": bool(cert_ok and eff > best_known + 1e-6),
            "detail": f"imported from Harbor trial ({eff:.2f}x)" if cert_ok else "certificate failed in Harbor verifier",
        })

    return _summarize_eval_results(
        results,
        model=detected_m,
        harness=detected_h,
        reasoning_effort=reasoning_effort,
        suite_version=str(snap.get("suite_version") or "v0.5"),
        source="harbor-run",
        noise_floor=noise_floor,
        solved_threshold=solved_thresh,
    )
