"""Repository configuration, canonical tracks, certificate categories, and lifecycle decisions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Set

CONFIG_FILE = "eab.json"

DEFAULT_TRACKS: Dict[str, str] = {
    "sequence-matrix-kernels": "Sequence & Structured Matrix Kernels",
    "convex-optimal-transport": "Convex Optimization & Optimal Transport",
    "graph-combinatorial": "Graph & Combinatorial Optimization",
    "linear-algebra-pde": "Numerical Linear Algebra & PDE Simulation",
    "signal-statistics": "Signal Recovery & Statistical Inference",
    "algebra-geometry-coding": "Exact Algebra, Computational Geometry & Coding",
}

CERTIFICATE_TYPES: Dict[str, str] = {
    "primal-dual-gap": "Primal-Dual Duality Gap Certificate",
    "exact-lp-slackness": "Exact Rational Primal-Dual Complementary Slackness",
    "kkt-implicit-residual": "KKT & Implicit-Differentiation Residual Certificate",
    "arbitrary-precision-oracle": "Out-of-Clock Arbitrary-Precision (Decimal/Rational) Oracle",
    "operator-invariant": "Exact Algebraic / Conservation / Operator Residual Certificate",
}

DIFFICULTY_TIERS: Dict[str, str] = {
    "tier-1": "Tier 1 · Structural Leap (3x–10x)",
    "tier-2": "Tier 2 · Algorithmic Engineering (5x–25x)",
    "tier-3": "Tier 3 · Frontier Deep-Dive (10x–50x+)",
}

DEFAULT_CONFIG: Dict[str, Any] = {
    "suite_version": "v0.5",
    "maintainers": ["@jweihe"],
    "scoring": {
        "noise_floor_speedup": 1.05,
        "solved_threshold_speedup": 2.0,
    },
    "admission": {
        "min_baseline_batch_ms": 15.0,
        "max_baseline_batch_ms": 10000.0,
        "min_first_record_speedup": 1.2,
        "min_incumbent_gain": 1.1,
        "max_gatekeeper_speedup": 1.15,
    },
    "retirement_policy": {
        "min_model_families": 3,
        "min_time_saved_pct": 85.0,
        "min_log_progress_pct": 85.0,
        "min_plateau_days": 60,
        "min_breakthrough_gain": 1.1,
    },
    "tracks": DEFAULT_TRACKS,
    "llm_review": {"model": "gpt-6.3-astra", "max_per_pr": 3},
}


def load_config(repo_root: Path) -> Dict[str, Any]:
    path = repo_root / CONFIG_FILE
    if not path.is_file():
        return json.loads(json.dumps(DEFAULT_CONFIG))
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if isinstance(raw.get("suite_version"), str) and raw["suite_version"].strip():
        cfg["suite_version"] = raw["suite_version"].strip()
    if "maintainers" in raw:
        cfg["maintainers"] = list(raw["maintainers"])
    for key in ("scoring", "admission", "retirement_policy", "tracks", "llm_review"):
        if isinstance(raw.get(key), dict):
            cfg[key].update(raw[key])
    return cfg


def maintainer_handles(cfg: Dict[str, Any]) -> Set[str]:
    return {str(h).strip().lstrip("@").lower() for h in cfg.get("maintainers", ()) if str(h).strip()}


def is_maintainer(cfg: Dict[str, Any], handle: str) -> bool:
    clean = (handle or "").strip().lstrip("@").lower()
    return bool(clean and clean in maintainer_handles(cfg))


def load_lifecycle(repo_root: Path) -> List[Dict[str, Any]]:
    path = repo_root / "maintainers" / "lifecycle.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("decisions", []) if isinstance(data, dict) else []
    return [dict(r) for r in rows if isinstance(r, dict) and r.get("id") and r.get("action")]


def lifecycle_by_problem(repo_root: Path) -> Dict[str, Dict[str, Any]]:
    """Latest lifecycle ruling per problem id (`active`/`verified`, `staging`, `retired`, `void`).

    Two-pool governance:
    - Newly merged community PRs without a ruling in `maintainers/lifecycle.json` default to `staging`
      (Candidate Staging Pool) until calibrated and red-teamed.
    - Tasks explicitly verified (`action` in `("verify", "accept", "active")`) enter the official `active` (`verified`)
      benchmark and `eab export`.
    - Saturated tasks (`action` in `("retire", "retired")`) drop out of the active benchmark into the Retired Archive.
    """
    state: Dict[str, Dict[str, Any]] = {}
    for row in load_lifecycle(repo_root):
        pid = str(row["id"]).strip()
        action = str(row["action"]).strip().lower()
        if action in ("verify", "accept", "active"):
            state[pid] = {**row, "status": "active", "pool": "verified", "tier": row.get("tier", "tier-2")}
        elif action == "staging":
            state[pid] = {**row, "status": "staging", "pool": "staging"}
        elif action in ("retire", "retired"):
            state[pid] = {**row, "status": "retired", "pool": "retired"}
        elif action == "void":
            state[pid] = {**row, "status": "void", "pool": "void"}
    return state


def load_recorded_speedups(repo_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Canonical Ubuntu CI paired-timing records stored in `maintainers/records.json`."""
    path = repo_root / "maintainers" / "records.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in data.get("records", ()):
        if isinstance(row, dict) and row.get("id"):
            out.setdefault(str(row["id"]), []).append(dict(row))
    return out
