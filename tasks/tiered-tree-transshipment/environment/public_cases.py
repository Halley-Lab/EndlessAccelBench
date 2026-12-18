"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

"""Integral inventory rebalancing: certify each local trade and transport tier."""

import numpy as np

MODE = "speedup"
CASES = 12
ROUNDS = 5
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("spot", "contract")


def _instance(rng, n, scale, branching, price_bins):
    # Number the tree in breadth-first order. Branches can terminate early.
    parent = np.empty(n, dtype=np.int64)
    parent[0] = -1
    start, stop = 0, 1
    while stop < n:
        counts = rng.integers(0, branching + 1, size=stop - start)
        counts[0] = max(2, counts[0])
        links = np.repeat(np.arange(start, stop), counts)[:n - stop]
        parent[stop:stop + len(links)] = links
        start, stop = stop, stop + len(links)

    # Column 0: child -> parent; column 1: parent -> child.
    cap = rng.integers(scale // 2, scale + 1, size=(n, 2))
    tier = rng.integers(1, cap)
    rate = rng.integers(1, 2 * price_bins + 1, size=(n, 2))
    surcharge = rng.integers(1, 4 * price_bins + 1, size=(n, 2))
    for a in (cap, tier, rate, surcharge):
        a[0] = 0
    buy = rng.integers(3 * price_bins, 13 * price_bins + 1, size=n)
    discard = rng.integers(2 * price_bins, 9 * price_bins + 1, size=n)
    demand = rng.integers(-scale, scale + 1, size=n)
    # Regional shocks make many shipments span more than one level.
    shock = rng.integers(-scale // 2, scale // 2 + 1, size=n)
    demand[1:] += shock[parent[1:]]
    return dict(parent=parent, demand=demand, buy=buy, discard=discard,
                cap=cap, tier=tier, rate=rate, surcharge=surcharge)


def worked_sample():
    inp = dict(parent=[-1, 0], demand=[5, -7], buy=[9, 9], discard=[1, 1],
               cap=[[0, 0], [6, 4]], tier=[[0, 0], [3, 2]],
               rate=[[0, 0], [2, 3]], surcharge=[[0, 0], [4, 2]])
    return ({k: np.asarray(v, dtype=np.int64) for k, v in inp.items()},
            dict(flow=np.array([0, 5]), price=np.array([5, -1])))


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    n = (1000, 2500, 4000, 6000, 8000, 8000)[index % 6] + int(rng.integers(300))
    if group == "spot":
        return _instance(rng, n, int(rng.integers(105, 151)), 5, 2500)
    return _instance(rng, n, int(rng.integers(145, 190)), 4, 2)




def verify(inp, out, ref_out):
    # Only signed integer vectors are admissible. Range checks precede all
    # arithmetic on contestant data, including sign changes and differences.
    if not isinstance(out, dict) or set(out) != {"flow", "price"}:
        return False
    n = len(inp["parent"])
    for v in (out["flow"], out["price"]):
        if not isinstance(v, np.ndarray) or v.shape != (n,) or v.dtype.kind != "i":
            return False
    q = np.asarray(out["flow"], dtype=np.int64)
    p = np.asarray(out["price"], dtype=np.int64)
    cap, tier, rate = inp["cap"], inp["tier"], inp["rate"]
    if np.any(q < -cap[:, 1]) or np.any(q > cap[:, 0]):
        return False
    if np.any(p < -inp["discard"]) or np.any(p > inp["buy"]):
        return False

    parents = inp["parent"][1:]
    trade = inp["demand"] + q
    np.subtract.at(trade, parents, q[1:])
    if np.any((trade > 0) & (p != inp["buy"])):
        return False
    if np.any((trade < 0) & (p != -inp["discard"])):
        return False

    # For each direction, every used segment must be worth its rate;
    # every non-full segment must cost at least the price spread.
    spread = p[parents] - p[1:]
    value = np.column_stack((spread, -spread))
    shipped = np.maximum(np.column_stack((q[1:], -q[1:])), 0)
    for begin, end, price in ((np.zeros_like(tier), tier, rate), (tier, cap, rate + inp["surcharge"])):
        if np.any((shipped > begin[1:]) & (value < price[1:])):
            return False
        if np.any((shipped < end[1:]) & (value > price[1:])):
            return False
    return True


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
