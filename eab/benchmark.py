"""Benchmark snapshot builder and Model / Harness / Pair / Contributor leaderboards.

Scoring philosophy:
- No abstract `log2` doublings: every problem reports raw single-thread CPU speedup `S` (e.g. `18.36x`, `52.51x`)
  over the proposer's clean `1.00x` `baseline.py`, verified by a mathematical certificate.
- For each active problem `p`, `best_known_speedup` (`S*_p`) is the fastest verified speedup achieved across all
  recorded `solution.py` submissions and saved standardized evaluation sweeps (`evaluations/*.json`).
- Models and Agent Harnesses are ranked on separate leaderboards by how closely they approach the best-known limit
  across the active benchmark (`mean_limit_proximity_pct` = mean of `100 * min(1.0, S / S*_p)` over active tasks,
  plus `geomean_speedup` in raw `x`, `peak_speedup` in `x`, and `limits_held`).
- Endless rotation: once an active problem becomes saturated (approaching physical/BLAS floor across frontier agents),
  maintainers retire it (`eab retire <id>`) so it drops out of the active benchmark and `eab export`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Tuple

from eab import CANARY, PROJECT_NAME, PROJECT_SUBTITLE, PROJECT_TITLE, __version__
from eab.config import CERTIFICATE_TYPES, DIFFICULTY_TIERS, lifecycle_by_problem, load_config, load_recorded_speedups
from eab.problem import (
    ORACLE_SOLUTION_REL,
    TASK_TOML_FILE,
    discover_problem_dirs,
    fingerprint_problem,
    load_problem,
    parse_solution_meta,
)
from eab.registry import (
    ATTRIBUTION_SCHEMA,
    canonical,
    effort_rank,
    format_model_tier,
    harness_label,
    is_scored_model,
    normalize_effort,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_head(repo_root: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "working-tree"
    except Exception:  # noqa: BLE001
        return "working-tree"


def _git_added_dates(repo_root: Path) -> Dict[str, str]:
    """First-commit ISO date for tracked `tasks/<id>/task.toml` files."""
    out: Dict[str, str] = {}
    try:
        proc = subprocess.run(
            ["git", "log", "--diff-filter=A", "--follow", "--format=%cI", "--name-only", "--", "tasks"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return out
        cur_date = ""
        for raw in proc.stdout.splitlines():
            line = raw.strip()
            if not line:
                continue
            if "T" in line and (line.endswith("Z") or "+" in line or "-" in line[10:]):
                try:
                    dt = datetime.fromisoformat(line.replace("Z", "+00:00")).astimezone(timezone.utc)
                    cur_date = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    continue
                except ValueError:
                    pass
            if cur_date and line.startswith("tasks/"):
                out[line] = cur_date
    except Exception:  # noqa: BLE001
        return out
    return out


def _geomean(values: Iterable[float]) -> float:
    vals = [max(1e-6, float(v)) for v in values]
    if not vals:
        return 1.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


NOISE_FLOOR_SPEEDUP = 1.05
SOLVED_THRESHOLD_SPEEDUP = 2.0


def time_saved_pct(speedup: float, noise_floor: float = NOISE_FLOOR_SPEEDUP) -> float:
    """Stationary CPU runtime fraction eliminated over the 1.00x gatekeeper baseline: `100 * (1 - 1/S)` in `[0, 100)`.

    Any failed certificate (`speedup <= 0`) or result inside the single-CPU timing-noise deadzone (`speedup < noise_floor`)
    strictly scores `0.0%`.
    """
    if speedup < noise_floor or speedup <= 1.0:
        return 0.0
    return min(100.0, max(0.0, 100.0 * (1.0 - 1.0 / float(speedup))))


def log_progress_pct(speedup: float, limit: float) -> float:
    """Multiplicative headroom captured from 1.00x baseline to S* in log-space (0% for <= 1.00x)."""
    if speedup <= 1.0:
        return 0.0
    if limit <= 1.0 or speedup >= limit:
        return 100.0
    return min(100.0, max(0.0, 100.0 * math.log(speedup) / math.log(limit)))


def _model_family(model: str) -> str:
    m = (model or "").strip().lower()
    for prefix in ("gpt", "gemini", "claude", "qwen", "deepseek", "kimi", "grok", "swe"):
        if m.startswith(prefix):
            return prefix
    return m.split("-", 1)[0] if m else ""


def load_saved_evaluations(repo_root: Path, *, expected_suite: str = "") -> List[Dict[str, Any]]:
    """Load standardized `Model x Harness` evaluation reports stored in `evaluations/*.json`."""
    ev_dir = repo_root / "evaluations"
    if not ev_dir.is_dir():
        return []
    runs: List[Dict[str, Any]] = []
    for path in sorted(ev_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not (isinstance(data, dict) and isinstance(data.get("results"), list)):
            continue
        if expected_suite and data.get("suite_version") and str(data.get("suite_version")) != expected_suite:
            continue
        runs.append(data)
    return runs


def audit_suite_integrity(repo_root: Path) -> List[str]:
    """Audit suite-wide consistency across tasks, lifecycle/records ledgers, and active `evaluations/*.json`."""
    cfg = load_config(repo_root)
    suite_ver = str(cfg.get("suite_version") or "v0.3")
    issues: List[str] = []

    dirs = discover_problem_dirs(repo_root)
    known_ids = {d.name for d in dirs}
    fps: Dict[str, str] = {}
    for d in dirs:
        try:
            rec = load_problem(d, allowed_tracks=cfg["tracks"])
            fp = fingerprint_problem(rec)
            if fp in fps:
                issues.append(f"duplicate task AST fingerprint between `{rec.id}` and `{fps[fp]}`.")
            else:
                fps[fp] = rec.id
        except Exception as exc:  # noqa: BLE001
            issues.append(str(exc))

    lifecycle = lifecycle_by_problem(repo_root)
    for pid in lifecycle:
        if pid not in known_ids:
            issues.append(f"maintainers/lifecycle.json references non-existent task `{pid}`.")

    recorded = load_recorded_speedups(repo_root)
    for pid in recorded:
        if pid not in known_ids:
            issues.append(f"maintainers/records.json references non-existent task `{pid}`.")

    has_life_file = (repo_root / "maintainers" / "lifecycle.json").is_file()
    default_status = "staging" if has_life_file else "active"
    active_ids = {pid for pid in known_ids if lifecycle.get(pid, {}).get("status", default_status) == "active"}

    ev_dir = repo_root / "evaluations"
    if ev_dir.is_dir():
        hosts = set()
        for path in sorted(ev_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                issues.append(f"evaluations/{path.name}: invalid JSON ({exc}).")
                continue
            ev_suite = str(data.get("suite_version") or "")
            if ev_suite and ev_suite != suite_ver:
                issues.append(
                    f"evaluations/{path.name}: suite_version `{ev_suite}` mismatches active `{suite_ver}` "
                    f"(archive older suite JSONs under `evaluations/archive_{ev_suite}/`)."
                )
            res_ids = {str(r.get("id") or "") for r in data.get("results", ()) if isinstance(r, dict)}
            missing = sorted(active_ids - res_ids)
            extra = sorted(res_ids - active_ids)
            if missing:
                issues.append(f"evaluations/{path.name}: missing active task(s): {', '.join(missing)}.")
            if extra:
                issues.append(f"evaluations/{path.name}: contains retired/unknown task(s): {', '.join(extra)}.")
            env = data.get("environment") or {}
            if env.get("system") and env.get("arch"):
                hosts.add((str(env["system"]), str(env["arch"])))
        if len(hosts) > 1:
            issues.append(
                f"evaluations/*.json mixes incompatible CPU host architectures {sorted(hosts)}; "
                "all controlled blind runs in an active suite must share one timing host."
            )
    return issues


def _build_entity_boards(
    active_problems: List[Dict[str, Any]],
    eval_runs: List[Dict[str, Any]],
    *,
    include_arena_records: bool = True,
    noise_floor: float = NOISE_FLOOR_SPEEDUP,
    solved_threshold: float = SOLVED_THRESHOLD_SPEEDUP,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Build separate Models, Harnesses, Model×Harness Pairs, and Solvers leaderboards over active problems."""
    active_ids = [p["id"] for p in active_problems]
    best_by_pid: Dict[str, float] = {p["id"]: max(1.0, float(p.get("best_known_speedup") or 1.0)) for p in active_problems}
    for run in eval_runs:
        for row in run.get("results", ()):
            if row.get("certificate_passed"):
                pid = str(row.get("id") or "")
                sp = float(row.get("effective_speedup") or 0.0)
                if pid in best_by_pid and sp > best_by_pid[pid]:
                    best_by_pid[pid] = round(sp, 3)
    n_active = len(active_ids)

    model_best: Dict[Tuple[str, str], Dict[str, float]] = {}
    model_harnesses: Dict[Tuple[str, str], Dict[str, str]] = {}
    harness_best: Dict[str, Dict[str, float]] = {}
    harness_configs: Dict[str, Dict[str, str]] = {}
    pair_best: Dict[Tuple[str, str, str], Dict[str, float]] = {}
    solver_best: Dict[str, Dict[str, Any]] = {}

    def _record_attempt(
        pid: str,
        speedup: float,
        harnesses: Iterable[str],
        model_tiers: Iterable[Tuple[str, str]],
        triples: Iterable[Tuple[str, str, str]],
        solver: str = "",
        agent_badge: str = "",
    ) -> None:
        if pid not in best_by_pid or speedup <= 0.0:
            return
        for h, m, eff in triples:
            eff_norm = normalize_effort(eff)
            if is_scored_model(m):
                m_key = (m, eff_norm)
                cur = model_best.setdefault(m_key, {})
                if speedup > cur.get(pid, 0.0):
                    cur[pid] = speedup
                    if h:
                        model_harnesses.setdefault(m_key, {})[pid] = h
            if h:
                cur_h = harness_best.setdefault(h, {})
                if speedup > cur_h.get(pid, 0.0):
                    cur_h[pid] = speedup
                    if is_scored_model(m):
                        harness_configs.setdefault(h, {})[pid] = format_model_tier(m, eff_norm)
            if h and is_scored_model(m):
                p_key = (h, m, eff_norm)
                cur_p = pair_best.setdefault(p_key, {})
                if speedup > cur_p.get(pid, 0.0):
                    cur_p[pid] = speedup
        for m, eff in model_tiers:
            eff_norm = normalize_effort(eff)
            if is_scored_model(m):
                cur = model_best.setdefault((m, eff_norm), {})
                if speedup > cur.get(pid, 0.0):
                    cur[pid] = speedup
        for h in harnesses:
            if h:
                cur_h = harness_best.setdefault(h, {})
                if speedup > cur_h.get(pid, 0.0):
                    cur_h[pid] = speedup
        if solver:
            s_entry = solver_best.setdefault(solver, {"scores": {}, "agents": set()})
            if speedup > s_entry["scores"].get(pid, 0.0):
                s_entry["scores"][pid] = speedup
            if agent_badge:
                s_entry["agents"].add(agent_badge)

    # 1. Verified arena records (`solution.py` + `maintainers/records.json`)
    if include_arena_records:
        for p in active_problems:
            for rec in p.get("records", ()):
                sp = float(rec.get("effective_speedup") or 0.0)
                rec_triples = [
                    (str(t[0]), str(t[1]), normalize_effort(str(t[2]) if len(t) > 2 else ""))
                    for t in rec.get("triples", ())
                    if len(t) >= 2
                ]
                if not rec_triples:
                    rec_triples = [(str(pair[0]), str(pair[1]), "") for pair in rec.get("pairs", ()) if len(pair) == 2]
                rec_m_tiers = [
                    (str(mt[0]), normalize_effort(str(mt[1]) if len(mt) > 1 else ""))
                    for mt in rec.get("model_tiers", ())
                    if len(mt) >= 1
                ]
                if not rec_m_tiers:
                    rec_m_tiers = [(str(m), "") for m in rec.get("models", ())]
                _record_attempt(
                    p["id"],
                    sp,
                    rec.get("harnesses", ()),
                    rec_m_tiers,
                    rec_triples,
                    solver=str(rec.get("solver") or ""),
                    agent_badge=str(rec.get("badge") or ""),
                )

    # 2. Standardized evaluation runs (`evaluations/*.json`)
    for run in eval_runs:
        raw_h = str(run.get("harness") or "").strip()
        raw_m = str(run.get("model") or "").strip()
        eff_norm = normalize_effort(str(run.get("reasoning_effort") or ""))
        h_slug, _ = canonical("harness", raw_h) if raw_h else ("", False)
        m_slug, _ = canonical("model", raw_m) if raw_m else ("", False)
        for row in run.get("results", ()):
            if not row.get("certificate_passed"):
                continue
            pid = str(row.get("id") or "")
            sp = float(row.get("effective_speedup") or 0.0)
            _record_attempt(
                pid,
                sp,
                [h_slug] if h_slug else (),
                [(m_slug, eff_norm)] if is_scored_model(m_slug) else (),
                [(h_slug, m_slug, eff_norm)] if (h_slug and is_scored_model(m_slug)) else (),
            )

    def _summarize_board(
        key_map: Dict[Any, Dict[str, float]],
        kind: str,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for key, pmap in key_map.items():
            if not pmap:
                continue
            attempted_vals = [pmap[pid] for pid in active_ids if pid in pmap and pmap[pid] > 0]
            if not attempted_vals:
                continue
            # Unattempted or regressed tasks default to `1.0x` for raw geomean speedup,
            # and strictly `0.0%` in stationary `time_saved_pct` (`100 * (1 - 1/S)`, gated at `noise_floor`).
            full_speedups = [max(1.0, pmap.get(pid, 1.0)) for pid in active_ids]
            saved_per_task = [
                time_saved_pct(pmap[pid], noise_floor) if pid in pmap else 0.0
                for pid in active_ids
            ]
            attempted_saved = [
                time_saved_pct(pmap[pid], noise_floor)
                for pid in active_ids
                if pid in pmap
            ]
            solved_2x = sum(
                1 for pid in active_ids
                if pid in pmap and pmap[pid] >= solved_threshold
            )
            solved_2x_pct = round(100.0 * solved_2x / max(1, n_active), 1)
            valid_cnt = sum(1 for pid in active_ids if pid in pmap and pmap[pid] > 0.0)
            accel_cnt = sum(1 for pid in active_ids if pid in pmap and pmap[pid] >= noise_floor)
            proximities = [
                log_progress_pct(pmap[pid], best_by_pid[pid]) if pid in pmap else 0.0
                for pid in active_ids
            ]
            attempted_proximities = [
                log_progress_pct(pmap[pid], best_by_pid[pid])
                for pid in active_ids
                if pid in pmap
            ]
            limits_held = sum(
                1 for pid in active_ids
                if pid in pmap and best_by_pid[pid] > 1.0 and pmap[pid] >= best_by_pid[pid] - 1e-6
            )
            ts_pct = round(sum(saved_per_task) / max(1, n_active), 1)
            att_ts_pct = round(sum(attempted_saved) / max(1, len(attempted_saved)), 1)
            log_prog = round(sum(proximities) / max(1, n_active), 1)
            att_prog = round(sum(attempted_proximities) / max(1, len(attempted_proximities)), 1)
            entry: Dict[str, Any] = {
                "time_saved_pct": ts_pct,
                "attempted_time_saved_pct": att_ts_pct,
                "solved_at_2x": solved_2x,
                "solved_at_2x_pct": solved_2x_pct,
                "tasks_valid": valid_cnt,
                "tasks_accelerated": accel_cnt,
                "tasks_total": n_active,
                "geomean_speedup": round(_geomean(full_speedups), 3),
                "attempted_geomean_speedup": round(_geomean(attempted_vals), 3),
                "peak_speedup": round(max(attempted_vals), 3),
                "log_progress_pct": log_prog,
                "limit_proximity_pct": log_prog,
                "attempted_proximity_pct": att_prog,
                "limits_held": limits_held,
                "per_problem": {pid: round(pmap[pid], 3) for pid in active_ids if pid in pmap},
            }
            if kind == "model":
                m, eff = key
                used_h = list(dict.fromkeys(
                    model_harnesses.get(key, {})[pid]
                    for pid in active_ids
                    if pid in model_harnesses.get(key, {})
                ))
                entry["model"] = m
                entry["reasoning_effort"] = eff
                entry["effort_label"] = eff or "unreported"
                entry["effort_rank"] = effort_rank(eff)
                entry["model_tier"] = format_model_tier(m, eff)
                entry["harnesses"] = used_h
                entry["harness_labels"] = [harness_label(h) for h in used_h]
            elif kind == "harness":
                used_cfgs = list(dict.fromkeys(
                    harness_configs.get(key, {})[pid]
                    for pid in active_ids
                    if pid in harness_configs.get(key, {})
                ))
                entry["harness"] = key
                entry["label"] = harness_label(key)
                entry["configurations"] = used_cfgs
            elif kind == "pair":
                h, m, eff = key
                entry["harness"] = h
                entry["harness_label"] = harness_label(h)
                entry["model"] = m
                entry["reasoning_effort"] = eff
                entry["effort_label"] = eff or "unreported"
                entry["effort_rank"] = effort_rank(eff)
                entry["model_tier"] = format_model_tier(m, eff)
                entry["pair"] = f"{h} + {format_model_tier(m, eff)}"
            rows.append(entry)

        rows.sort(
            key=lambda r: (
                -r["time_saved_pct"],
                -r["solved_at_2x"],
                -r["geomean_speedup"],
                -r["limits_held"],
                -r["peak_speedup"],
                -r.get("effort_rank", 0),
            )
        )
        if kind == "model":
            seen_models = set()
            for r in rows:
                is_first = r["model"] not in seen_models
                r["best_for_model"] = is_first
                seen_models.add(r["model"])
        elif kind == "pair":
            seen_pairs = set()
            for r in rows:
                base_pair = (r["harness"], r["model"])
                is_first = base_pair not in seen_pairs
                r["best_for_pair"] = is_first
                seen_pairs.add(base_pair)
        return rows

    pairs_board = _summarize_board(pair_best, "pair")
    if not include_arena_records:
        # Anti-cherry-picking blind model rule: rank each `(model, effort)` by its single best complete
        # `(harness, model, effort)` sweep rather than taking a synthetic task-by-task maximum across harnesses.
        best_cfg_by_model: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for p_row in pairs_board:
            m_key = (p_row["model"], p_row["reasoning_effort"])
            if m_key not in best_cfg_by_model:
                best_cfg_by_model[m_key] = {
                    "time_saved_pct": p_row["time_saved_pct"],
                    "attempted_time_saved_pct": p_row["attempted_time_saved_pct"],
                    "solved_at_2x": p_row["solved_at_2x"],
                    "solved_at_2x_pct": p_row["solved_at_2x_pct"],
                    "tasks_valid": p_row["tasks_valid"],
                    "tasks_accelerated": p_row["tasks_accelerated"],
                    "tasks_total": p_row["tasks_total"],
                    "geomean_speedup": p_row["geomean_speedup"],
                    "attempted_geomean_speedup": p_row["attempted_geomean_speedup"],
                    "peak_speedup": p_row["peak_speedup"],
                    "log_progress_pct": p_row["log_progress_pct"],
                    "limit_proximity_pct": p_row["limit_proximity_pct"],
                    "attempted_proximity_pct": p_row["attempted_proximity_pct"],
                    "limits_held": p_row["limits_held"],
                    "per_problem": dict(p_row["per_problem"]),
                    "model": p_row["model"],
                    "reasoning_effort": p_row["reasoning_effort"],
                    "effort_label": p_row["effort_label"],
                    "effort_rank": p_row["effort_rank"],
                    "model_tier": p_row["model_tier"],
                    "harnesses": [p_row["harness"]],
                    "harness_labels": [p_row["harness_label"]],
                }
        unpaired_models = {mk: pmap for mk, pmap in model_best.items() if mk not in best_cfg_by_model}
        models_board = list(best_cfg_by_model.values()) + _summarize_board(unpaired_models, "model")
        models_board.sort(
            key=lambda r: (
                -r["time_saved_pct"],
                -r["solved_at_2x"],
                -r["geomean_speedup"],
                -r["limits_held"],
                -r["peak_speedup"],
                -r.get("effort_rank", 0),
            )
        )
        seen_blind_models = set()
        for r in models_board:
            is_first = r["model"] not in seen_blind_models
            r["best_for_model"] = is_first
            seen_blind_models.add(r["model"])
    else:
        models_board = _summarize_board(model_best, "model")

    # Anti-cherry-picking harness rule: rank each harness by its single best complete `(harness, model, effort)`
    # configuration rather than taking a synthetic task-by-task maximum across multiple runs/efforts.
    best_cfg_by_harness: Dict[str, Dict[str, Any]] = {}
    for p_row in pairs_board:
        h = p_row["harness"]
        if h not in best_cfg_by_harness:
            best_cfg_by_harness[h] = {
                "time_saved_pct": p_row["time_saved_pct"],
                "attempted_time_saved_pct": p_row["attempted_time_saved_pct"],
                "solved_at_2x": p_row["solved_at_2x"],
                "solved_at_2x_pct": p_row["solved_at_2x_pct"],
                "tasks_valid": p_row["tasks_valid"],
                "tasks_accelerated": p_row["tasks_accelerated"],
                "tasks_total": p_row["tasks_total"],
                "geomean_speedup": p_row["geomean_speedup"],
                "attempted_geomean_speedup": p_row["attempted_geomean_speedup"],
                "peak_speedup": p_row["peak_speedup"],
                "log_progress_pct": p_row["log_progress_pct"],
                "limit_proximity_pct": p_row["limit_proximity_pct"],
                "attempted_proximity_pct": p_row["attempted_proximity_pct"],
                "limits_held": p_row["limits_held"],
                "per_problem": dict(p_row["per_problem"]),
                "harness": h,
                "label": p_row["harness_label"],
                "configurations": [p_row["model_tier"]],
            }
    opaque_map = {h: pmap for h, pmap in harness_best.items() if h not in best_cfg_by_harness}
    harnesses_board = list(best_cfg_by_harness.values()) + _summarize_board(opaque_map, "harness")
    harnesses_board.sort(
        key=lambda r: (
            -r["time_saved_pct"],
            -r["solved_at_2x"],
            -r["geomean_speedup"],
            -r["limits_held"],
            -r["peak_speedup"],
        )
    )

    solvers_board: List[Dict[str, Any]] = []
    for handle, info in solver_best.items():
        pmap = info["scores"]
        vals = [v for v in pmap.values() if v > 0]
        if not vals:
            continue
        full_speedups = [max(1.0, pmap.get(pid, 1.0)) for pid in active_ids]
        proximities = [
            log_progress_pct(pmap[pid], best_by_pid[pid]) if pid in pmap else 0.0
            for pid in active_ids
        ]
        limits_held = sum(
            1 for pid in active_ids
            if pid in pmap and best_by_pid[pid] > 1.0 and pmap[pid] >= best_by_pid[pid] - 1e-6
        )
        log_prog_s = round(sum(proximities) / max(1, n_active), 1)
        solvers_board.append({
            "solver": handle,
            "tasks_accelerated": sum(1 for v in vals if v > 1.0),
            "tasks_total": n_active,
            "geomean_speedup": round(_geomean(full_speedups), 3),
            "attempted_geomean_speedup": round(_geomean(vals), 3),
            "peak_speedup": round(max(vals), 3),
            "log_progress_pct": log_prog_s,
            "limit_proximity_pct": log_prog_s,
            "limits_held": limits_held,
            "agents": sorted(info["agents"]),
            "per_problem": {pid: round(pmap[pid], 3) for pid in active_ids if pid in pmap},
        })
    solvers_board.sort(
        key=lambda r: (-r["limits_held"], -r["attempted_geomean_speedup"], -r["peak_speedup"], r["solver"].lower())
    )
    return models_board, harnesses_board, pairs_board, solvers_board


def load_benchmark_snapshot(repo_root: Path) -> Dict[str, Any]:
    cfg = load_config(repo_root)
    tracks = cfg["tracks"]
    lifecycle = lifecycle_by_problem(repo_root)
    recorded_map = load_recorded_speedups(repo_root)
    added_dates = _git_added_dates(repo_root)
    eval_runs = load_saved_evaluations(repo_root, expected_suite=str(cfg.get("suite_version") or ""))
    as_of = now_iso()

    problems: List[Dict[str, Any]] = []
    proposer_stats: Dict[str, Dict[str, Any]] = {}

    has_lifecycle_file = (repo_root / "maintainers" / "lifecycle.json").is_file()
    default_unruled_status = "staging" if has_lifecycle_file else "active"

    for pdir in discover_problem_dirs(repo_root):
        rec = load_problem(pdir, allowed_tracks=tracks)
        life = lifecycle.get(rec.id, {})
        status = life.get("status", default_unruled_status)
        if status == "void":
            continue
        pool = "verified" if status == "active" else status
        tier = str(life.get("tier") or ("tier-3" if rec.difficulty == "frontier" else "tier-2"))
        tier_label = DIFFICULTY_TIERS.get(tier, tier)

        rel_toml = f"tasks/{rec.id}/{TASK_TOML_FILE}"
        opened_at = added_dates.get(rel_toml, as_of)

        records_out: List[Dict[str, Any]] = []
        best_speedup = 1.0
        best_pooled = 1.0
        baseline_ms: Optional[float] = None
        best_solution_ms: Optional[float] = None

        saved_recs = recorded_map.get(rec.id, [])
        sol_meta: Optional[Dict[str, Any]] = None
        if rec.has_solution:
            sol_meta = parse_solution_meta(
                rec.solution_path.read_text(encoding="utf-8"),
                f"{rec.id}/{ORACLE_SOLUTION_REL}",
            )

        for r in saved_recs:
            eff = round(float(r.get("effective_speedup") or 1.0), 3)
            pooled = round(float(r.get("pooled_speedup") or eff), 3)
            if r.get("baseline_ms") is not None:
                baseline_ms = round(float(r["baseline_ms"]), 2)
            if r.get("solution_ms") is not None and eff >= best_speedup:
                best_solution_ms = round(float(r["solution_ms"]), 2)
            best_speedup = max(best_speedup, eff)
            best_pooled = max(best_pooled, pooled)

            if r.get("solver") and (r.get("harness") or r.get("agent")):
                from eab.registry import check_attribution as _chk
                r_attr, _ = _chk(
                    {
                        k: r[k]
                        for k in ("harness", "model", "agent", "reasoning_effort")
                        if r.get(k)
                    },
                    f"records.json:{rec.id}",
                )
                r_solver = str(r["solver"])
                r_method = str(r.get("method") or "")
                r_aff = str(r.get("affiliation") or "")
            elif sol_meta is not None:
                r_attr = sol_meta["attribution"]
                r_solver = sol_meta["solver"]
                r_method = str(r.get("method") or sol_meta["method"])
                r_aff = sol_meta["affiliation"]
            else:
                continue

            rec_entry: Dict[str, Any] = {
                "solver": r_solver,
                "affiliation": r_aff,
                "badge": " + ".join(r_attr.badges()),
                "models": r_attr.scored_models,
                "model_tiers": [[m, eff] for m, eff in r_attr.scored_model_tiers],
                "harnesses": r_attr.scored_harnesses,
                "pairs": [[h, m] for h, m in r_attr.scored_pairs],
                "triples": [[h, m, eff] for h, m, eff in r_attr.scored_triples],
                "effective_speedup": eff,
                "pooled_speedup": pooled,
                "date": r.get("date", opened_at),
                "method": r_method,
                "note": r.get("note", ""),
            }
            if r.get("group_speedups"):
                rec_entry["group_speedups"] = r["group_speedups"]
            if r.get("baseline_ms") is not None:
                rec_entry["baseline_ms"] = round(float(r["baseline_ms"]), 2)
            if r.get("solution_ms") is not None:
                rec_entry["solution_ms"] = round(float(r["solution_ms"]), 2)
            records_out.append(rec_entry)

        # If `solution.py` exists without an entry in `maintainers/records.json`, still surface its metadata
        if sol_meta is not None and not records_out:
            s_attr = sol_meta["attribution"]
            records_out.append({
                "solver": sol_meta["solver"],
                "affiliation": sol_meta["affiliation"],
                "badge": " + ".join(s_attr.badges()),
                "models": s_attr.scored_models,
                "model_tiers": [[m, eff] for m, eff in s_attr.scored_model_tiers],
                "harnesses": s_attr.scored_harnesses,
                "pairs": [[h, m] for h, m in s_attr.scored_pairs],
                "triples": [[h, m, eff] for h, m, eff in s_attr.scored_triples],
                "effective_speedup": 1.0,
                "pooled_speedup": 1.0,
                "date": opened_at,
                "method": sol_meta["method"],
                "note": "Pending canonical Ubuntu CI timing record.",
            })

        records_out.sort(key=lambda x: (x["effective_speedup"], x.get("date", "")))
        leader = records_out[-1] if records_out else None

        for run in eval_runs:
            for row in run.get("results", ()):
                if row.get("certificate_passed") and str(row.get("id") or "") == rec.id:
                    ev_eff = round(float(row.get("effective_speedup") or 0.0), 3)
                    ev_pool = round(float(row.get("pooled_speedup") or ev_eff), 3)
                    if ev_eff >= best_speedup and row.get("solution_ms") is not None:
                        best_solution_ms = round(float(row["solution_ms"]), 2)
                        if baseline_ms is None and row.get("baseline_ms") is not None:
                            baseline_ms = round(float(row["baseline_ms"]), 2)
                    best_speedup = max(best_speedup, ev_eff)
                    best_pooled = max(best_pooled, ev_pool)

        item: Dict[str, Any] = {
            "id": rec.id,
            "dir": f"tasks/{rec.id}",
            "harbor_format": True,
            "stack": rec.stack,
            "provenance": rec.provenance,
            "title": rec.title,
            "description": rec.description,
            "statement": rec.readme_body,
            "instruction": rec.instruction,
            "status": status,  # "active" | "staging" | "retired"
            "pool": pool,      # "verified" | "staging" | "retired"
            "tier": tier,
            "tier_label": tier_label,
            "opened_at": opened_at,
            "track": rec.track,
            "track_label": tracks.get(rec.track, rec.track),
            "certificate": rec.certificate,
            "certificate_label": CERTIFICATE_TYPES.get(rec.certificate, rec.certificate),
            "field": rec.field,
            "proposer": rec.proposer,
            "affiliation": rec.affiliation,
            "proposer_badge": " + ".join(rec.proposer_attr.badges()),
            "proposer_models": rec.proposer_attr.scored_models,
            "proposer_harnesses": rec.proposer_attr.scored_harnesses,
            "formalizer": rec.formalizer,
            "cases": rec.cases,
            "rounds": rec.rounds,
            "time_limit_s": rec.time_limit_s,
            "timing_groups": list(rec.timing_groups),
            "supersedes": rec.supersedes,
            "baseline_ms": baseline_ms,
            "best_solution_ms": best_solution_ms,
            "best_known_speedup": round(best_speedup, 3),
            "best_pooled_speedup": round(best_pooled, 3),
            "has_solution": rec.has_solution,
            "records": records_out,
            "leader": leader,
            "task_code": rec.task_text,
            "baseline_code": rec.baseline_text,
            "attribution": {
                "proposer": rec.proposer_attr.run_disclosure(),
                "formalizer": rec.formalizer_attr.run_disclosure(),
            },
        }
        if status == "retired":
            item["retired_reason"] = life.get("reason", "Saturated / retired from active benchmark.")
            item["retired_at"] = life.get("date", as_of)
            if life.get("superseded_by"):
                item["superseded_by"] = life["superseded_by"]
        problems.append(item)

        p_stat = proposer_stats.setdefault(
            rec.proposer,
            {
                "proposer": rec.proposer,
                "affiliation": rec.affiliation,
                "active_problems": 0,
                "retired_problems": 0,
                "total_problems": 0,
                "tracks": set(),
                "max_unlocked_speedup": 1.0,
                "badges": set(),
            },
        )
        p_stat["total_problems"] += 1
        if status == "active":
            p_stat["active_problems"] += 1
        else:
            p_stat["retired_problems"] += 1
        p_stat["tracks"].add(rec.track)
        p_stat["max_unlocked_speedup"] = max(p_stat["max_unlocked_speedup"], round(best_speedup, 3))
        if item["proposer_badge"]:
            p_stat["badges"].add(item["proposer_badge"])

    active_problems = [p for p in problems if p["status"] == "active"]
    staging_problems = [p for p in problems if p["status"] == "staging"]
    retired_problems = [p for p in problems if p["status"] == "retired"]

    scoring_cfg = cfg.get("scoring", {})
    noise_floor = float(scoring_cfg.get("noise_floor_speedup", NOISE_FLOOR_SPEEDUP))
    solved_thresh = float(scoring_cfg.get("solved_threshold_speedup", SOLVED_THRESHOLD_SPEEDUP))

    models_board, harnesses_board, pairs_board, solvers_board = _build_entity_boards(
        active_problems,
        eval_runs,
        include_arena_records=True,
        noise_floor=noise_floor,
        solved_threshold=solved_thresh,
    )
    blind_models, blind_harnesses, blind_pairs, _ = _build_entity_boards(
        active_problems,
        eval_runs,
        include_arena_records=False,
        noise_floor=noise_floor,
        solved_threshold=solved_thresh,
    )

    proposers_board = [
        {
            "proposer": v["proposer"],
            "affiliation": v["affiliation"],
            "active_problems": v["active_problems"],
            "retired_problems": v["retired_problems"],
            "total_problems": v["total_problems"],
            "tracks": sorted(v["tracks"]),
            "max_unlocked_speedup": v["max_unlocked_speedup"],
            "badges": sorted(v["badges"]),
        }
        for v in proposer_stats.values()
    ]
    proposers_board.sort(
        key=lambda r: (-r["active_problems"], -r["total_problems"], -r["max_unlocked_speedup"], r["proposer"].lower())
    )

    track_summary = []
    for slug, label in tracks.items():
        t_active = [p for p in active_problems if p["track"] == slug]
        t_retired = [p for p in retired_problems if p["track"] == slug]
        track_summary.append({
            "slug": slug,
            "label": label,
            "active_count": len(t_active),
            "retired_count": len(t_retired),
            "best_speedup": round(max((p["best_known_speedup"] for p in t_active), default=1.0), 3),
        })

    # Compute quantitative saturation diagnostics per active problem against `cfg["retirement_policy"]`
    ret_pol = cfg.get("retirement_policy", {})
    min_fams = int(ret_pol.get("min_model_families", 3))
    min_ts = float(ret_pol.get("min_time_saved_pct", 85.0))
    min_prog = float(ret_pol.get("min_log_progress_pct", 85.0))
    task_ceilings: Dict[str, float] = {p["id"]: max(1.0, float(p["best_known_speedup"])) for p in active_problems}
    for run in eval_runs:
        for row in run.get("results", ()):
            if row.get("certificate_passed") and row.get("id") in task_ceilings:
                task_ceilings[row["id"]] = max(task_ceilings[row["id"]], round(float(row.get("effective_speedup") or 0.0), 3))
    for p in active_problems:
        pid = p["id"]
        ceil = task_ceilings[pid]
        near_fams = {
            _model_family(r["model"])
            for r in models_board
            if pid in r["per_problem"] and (
                time_saved_pct(r["per_problem"][pid], noise_floor) >= min_ts
                or log_progress_pct(r["per_problem"][pid], ceil) >= min_prog
            )
        }
        near_fams.discard("")
        p["saturation"] = {
            "families_near_limit": sorted(near_fams),
            "families_count": len(near_fams),
            "threshold_time_saved_pct": min_ts,
            "threshold_log_progress_pct": min_prog,
            "eligible_by_family_breadth": len(near_fams) >= min_fams,
        }

    return {
        "attribution_schema": ATTRIBUTION_SCHEMA,
        "benchmark": PROJECT_NAME,
        "suite_version": cfg.get("suite_version", "v0.1"),
        "scoring": scoring_cfg,
        "retirement_policy": ret_pol,
        "subtitle": PROJECT_SUBTITLE,
        "title": PROJECT_TITLE,
        "version": __version__,
        "revision": _git_head(repo_root),
        "as_of": as_of,
        "canary": CANARY,
        "counts": {
            "active": len(active_problems),
            "staging": len(staging_problems),
            "retired": len(retired_problems),
            "total": len(problems),
            "tracks_covered": sum(1 for t in track_summary if t["active_count"] > 0),
            "tracks_total": len(track_summary),
            "models_ranked": len({r["model"] for r in models_board}),
            "model_configs_ranked": len(models_board),
            "blind_models_ranked": len({r["model"] for r in blind_models}),
            "blind_model_configs_ranked": len(blind_models),
            "harnesses_ranked": len(harnesses_board),
            "evaluation_runs": len(eval_runs),
        },
        "tracks": track_summary,
        "problems": problems,
        "active_problems": active_problems,
        "staging_problems": staging_problems,
        "retired_problems": retired_problems,
        "leaderboards": {
            "blind_models": blind_models,
            "blind_harnesses": blind_harnesses,
            "blind_pairs": blind_pairs,
            "models": models_board,
            "harnesses": harnesses_board,
            "pairs": pairs_board,
            "solvers": solvers_board,
            "proposers": proposers_board,
        },
        "evaluations": eval_runs,
    }
