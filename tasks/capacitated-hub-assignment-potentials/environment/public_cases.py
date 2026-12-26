"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("clustered_metro_hubs", "congested_corridor_hubs")


def worked_sample():
    """Exact 3-item, 2-hub worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "W": np.array([[1, 5], [2, 6], [4, 5]], dtype=np.int64),
        "cap": np.array([2, 1], dtype=np.int64),
    }
    expected_out = {
        "assign": np.array([0, 0, 1], dtype=np.int64),
        "u": np.array([3, 4, 5], dtype=np.int64),
        "v": np.array([-2, 0], dtype=np.int64),
    }
    return inp, expected_out


def _make_hub_instance(seed, n_items, n_hubs, regime):
    rng = np.random.default_rng(seed)
    if regime == "congested_corridor_hubs":
        # Clients concentrated near central hubs while surplus capacity sits in outer hubs (induces multi-hop chains)
        pts = (rng.standard_normal((n_items, 3)) * 1850.0).astype(np.int64)
        n_core = max(4, n_hubs // 4)
        core_hubs = (rng.standard_normal((n_core, 3)) * 900.0).astype(np.int64)
        ring_angles = np.linspace(0.0, 2.0 * np.pi, n_hubs - n_core, endpoint=False)
        outer_hubs = np.column_stack([
            5200.0 * np.cos(ring_angles),
            5200.0 * np.sin(ring_angles),
            rng.uniform(-1600.0, 1600.0, size=n_hubs - n_core),
        ]).astype(np.int64)
        hubs = np.vstack([core_hubs, outer_hubs])
        jitter = rng.integers(0, 650, size=(n_items, n_hubs))
        W = (np.sum(np.abs(pts[:, None, :] - hubs[None, :, :]), axis=2) + jitter).astype(np.int64)
        raw = np.empty(n_hubs, dtype=np.float64)
        raw[:n_core] = rng.uniform(0.20, 0.45, size=n_core)
        raw[n_core:] = rng.uniform(1.10, 2.10, size=n_hubs - n_core)
    else:
        pts = rng.integers(-6000, 6001, size=(n_items, 3))
        hubs = rng.integers(-5000, 5001, size=(n_hubs, 3))
        jitter = rng.integers(0, 1400, size=(n_items, n_hubs))
        W = (np.sum(np.abs(pts[:, None, :] - hubs[None, :, :]), axis=2) + jitter).astype(np.int64)
        raw = rng.uniform(0.45, 1.65, size=n_hubs)

    caps = np.maximum(4, np.floor(raw / raw.sum() * n_items).astype(np.int64))
    diff = n_items - int(caps.sum())
    if diff >= 0:
        caps[-1] += diff
    else:
        for j in np.argsort(-caps):
            take = min(-diff, int(caps[j]) - 4)
            caps[j] -= take
            diff += take
            if diff == 0:
                break
    return {"W": W, "cap": caps}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (1600, 44),
        (2800, 64),
        (4400, 84),
    )
    n_items, n_hubs = specs[scale]
    return _make_hub_instance(seed + scale * 83, n_items=n_items, n_hubs=n_hubs, regime=group)




def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict) or set(out.keys()) != {"assign", "u", "v"}:
        return False
    W = inp["W"]
    cap = inp["cap"]
    ni, nh = W.shape

    assign = out.get("assign")
    u = out.get("u")
    v = out.get("v")
    if not (isinstance(assign, np.ndarray) and isinstance(u, np.ndarray) and isinstance(v, np.ndarray)):
        return False
    if assign.shape != (ni,) or u.shape != (ni,) or v.shape != (nh,):
        return False
    if not (
        np.issubdtype(assign.dtype, np.signedinteger)
        and np.issubdtype(u.dtype, np.signedinteger)
        and np.issubdtype(v.dtype, np.signedinteger)
    ):
        return False

    a64 = np.asarray(assign, dtype=np.int64)
    u64 = np.asarray(u, dtype=np.int64)
    v64 = np.asarray(v, dtype=np.int64)
    if int(np.min(a64)) < 0 or int(np.max(a64)) >= nh:
        return False
    if not bool(np.array_equal(np.bincount(a64, minlength=nh), cap)):
        return False

    max_bound = 10**15
    if any(np.any(p < -max_bound) or np.any(p > max_bound) for p in (u64, v64)):
        return False
    if bool(np.any(u64[:, None] + v64[None, :] > W)):
        return False

    primal_cost = sum(W[np.arange(ni), a64].tolist())
    dual_obj = sum(u64.tolist()) + sum(c * val for c, val in zip(cap.tolist(), v64.tolist()))
    return primal_cost == dual_obj


def _load_fn(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve


def run_public_check(candidate_path: str = '/app/solution.py', baseline_path: str = '/app/baseline.py') -> None:
    cases = int(globals().get('CASES', 6))
    groups = tuple(globals().get('TIMING_GROUPS') or ())
    seeds = [101 + i * 17 for i in range(cases)]
    if groups:
        w = len(groups)
        inputs = [generate_group(s, groups[i % w], i // w) for i, s in enumerate(seeds)]
    else:
        inputs = [generate(s) for s in seeds]
    base_fn = _load_fn(Path(baseline_path))
    cand_fn = _load_fn(Path(candidate_path))
    t0 = time.perf_counter()
    refs = [base_fn(copy.deepcopy(x)) for x in inputs]
    base_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    outs = [cand_fn(copy.deepcopy(x)) for x in inputs]
    cand_ms = (time.perf_counter() - t1) * 1000.0
    for idx, (x, out, ref) in enumerate(zip(inputs, outs, refs)):
        if not verify(copy.deepcopy(x), copy.deepcopy(out), copy.deepcopy(ref)):
            raise SystemExit(f'[FAIL] Public case {idx} failed mathematical certificate.')
    ratio = base_ms / max(cand_ms, 1e-6)
    print(f'[PASS] {len(inputs)} public cases verified | baseline={base_ms:.2f} ms, candidate={cand_ms:.2f} ms ({ratio:.2f}x)')


if __name__ == '__main__':
    _here = Path(__file__).resolve().parent
    _def_cand = str(_here / 'solution.py') if (_here / 'solution.py').is_file() else '/app/solution.py'
    _def_base = str(_here / 'baseline.py') if (_here / 'baseline.py').is_file() else '/app/baseline.py'
    cand = sys.argv[1] if len(sys.argv) > 1 else _def_cand
    base = sys.argv[2] if len(sys.argv) > 2 else _def_base
    run_public_check(cand, base)
