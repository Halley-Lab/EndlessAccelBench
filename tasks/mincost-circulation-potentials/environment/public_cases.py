"""Public sanity-check & profiling harness for locked `-O3` C++17 task (hidden holdouts reside in `/tests`)."""

from __future__ import annotations

import copy
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time

"""Verifier & 2-regime x 3-scale network generator for `mincost-circulation-potentials` (`tests/task.py`)."""


import struct
import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("time_expanded_logistics", "congested_hub_routing")


def encode_input(inp: dict) -> bytes:
    n = int(inp["n"])
    m = int(inp["m"])
    u = np.ascontiguousarray(inp["u"], dtype="<i4")
    v = np.ascontiguousarray(inp["v"], dtype="<i4")
    lo = np.ascontiguousarray(inp["lower"], dtype="<i8")
    hi = np.ascontiguousarray(inp["upper"], dtype="<i8")
    c = np.ascontiguousarray(inp["cost"], dtype="<i8")
    b = np.ascontiguousarray(inp["supply"], dtype="<i8")
    return b"".join((struct.pack("<ii", n, m), u.tobytes(), v.tobytes(), lo.tobytes(), hi.tobytes(), c.tobytes(), b.tobytes()))


def decode_output(inp: dict, raw: bytes) -> dict:
    n = int(inp["n"])
    m = int(inp["m"])
    expected = 8 + (m + n) * 8
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes from C++ solver, got {len(raw)}")
    (opt_cost,) = struct.unpack_from("<q", raw, 0)
    flows = np.frombuffer(raw, dtype="<i8", count=m, offset=8).copy()
    potentials = np.frombuffer(raw, dtype="<i8", count=n, offset=8 + m * 8).copy()
    return {"optimal_cost": int(opt_cost), "flows": flows, "potentials": potentials}


def worked_sample() -> tuple[dict, dict]:
    """Exact 4-node, 6-arc worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "n": 4,
        "m": 6,
        "u": np.array([0, 0, 1, 1, 2, 3], dtype=np.int32),
        "v": np.array([1, 2, 2, 3, 3, 0], dtype=np.int32),
        "lower": np.array([2, 1, 0, 1, 2, 3], dtype=np.int64),
        "upper": np.array([12, 10, 9, 11, 14, 15], dtype=np.int64),
        "cost": np.array([4, 9, -6, 5, 2, -3], dtype=np.int64),
        "supply": np.array([4, -1, 2, -5], dtype=np.int64),
    }
    expected_out = {
        "optimal_cost": 4,
        "flows": np.array([11, 1, 9, 1, 12, 8], dtype=np.int64),
        "potentials": np.array([4, 0, 3, 1], dtype=np.int64),
    }
    return inp, expected_out


def _build_network(seed: int, n_periods: int, n_locs: int, cost_max: int, cap_max: int, regime: str) -> dict:
    rng = np.random.default_rng(seed)
    n = n_periods * n_locs
    idx_grid = np.arange(n, dtype=np.int32).reshape(n_periods, n_locs)
    ring_a = np.arange(n, dtype=np.int32)
    ring_b = np.roll(ring_a, -1)

    u_parts = [ring_a, ring_b]
    v_parts = [ring_b, ring_a]

    if regime == "time_expanded_logistics":
        nxt_t = np.roll(idx_grid, -1, axis=0)
        u_parts.append(idx_grid.ravel())
        v_parts.append(nxt_t.ravel())
        for shift in (1, 3, max(2, n_locs // 3)):
            u_parts.append(idx_grid.ravel())
            v_parts.append(np.roll(nxt_t, -shift, axis=1).ravel())
    else:
        n_hubs = max(6, min(32, n_locs // 2 + 4))
        hubs = rng.choice(n, size=n_hubs, replace=False).astype(np.int32)
        h1 = hubs[rng.integers(0, n_hubs, size=n)]
        h2 = hubs[rng.integers(0, n_hubs, size=n)]
        h1 = np.where(h1 == ring_a, (h1 + 1) % n, h1).astype(np.int32)
        h2 = np.where(h2 == ring_a, (h2 + 2) % n, h2).astype(np.int32)
        perm = rng.permutation(n).astype(np.int32)
        perm = np.where(perm == ring_a, (perm + 3) % n, perm).astype(np.int32)
        u_parts.extend((ring_a, h1, ring_a, h2, ring_a))
        v_parts.extend((h1, ring_a, h2, ring_a, perm))

    u = np.concatenate(u_parts).astype(np.int32, copy=False)
    v = np.concatenate(v_parts).astype(np.int32, copy=False)
    m = int(u.size)

    lower = rng.integers(-8, 15, size=m, dtype=np.int64)
    if regime == "congested_hub_routing":
        # Tighter spoke capacities paired with high-capacity backbone ring/hub trunks
        span = rng.integers(18, max(40, cap_max // 3) + 1, size=m, dtype=np.int64)
        span[: 2 * n] = rng.integers(max(90, cap_max // 2), max(150, cap_max) + 1, size=2 * n, dtype=np.int64)
    else:
        span = rng.integers(35, cap_max + 1, size=m, dtype=np.int64)
        span[: 2 * n] = rng.integers(max(80, cap_max // 2), max(120, cap_max) + 1, size=2 * n, dtype=np.int64)
    upper = lower + span

    margin = np.minimum(12, span // 3)
    w_flow = lower + margin + rng.integers(0, np.maximum(1, span - 2 * margin), size=m, dtype=np.int64)
    supply = np.zeros(n, dtype=np.int64)
    np.add.at(supply, u, w_flow)
    np.subtract.at(supply, v, w_flow)

    node_bias = rng.integers(-cost_max // 3, cost_max // 3 + 1, size=n, dtype=np.int64)
    noise_c = rng.integers(-cost_max, cost_max + 1, size=m, dtype=np.int64)
    cost = ((node_bias[u] - node_bias[v]) // 2 + noise_c).astype(np.int64)

    return {
        "n": int(n),
        "m": m,
        "u": u,
        "v": v,
        "lower": lower,
        "upper": upper,
        "cost": cost,
        "supply": supply,
    }


def generate_group(seed: int, group: str, case_idx: int) -> dict:
    """Public cases: 2 regimes x 3 progressive scales (small, medium, large)."""
    scale = min(max(int(case_idx), 0), 2)
    specs = {
        "time_expanded_logistics": (
            (16, 24, 5_000, 600),
            (24, 34, 35_000, 1_500),
            (34, 44, 250_000, 3_600),
        ),
        "congested_hub_routing": (
            (16, 24, 8_000, 900),
            (24, 34, 60_000, 2_200),
            (34, 44, 400_000, 5_200),
        ),
    }
    np_t, nl, cmax, umax = specs[group][scale]
    return _build_network(seed + scale * 97, np_t, nl, cmax, umax, regime=group)




def verify(inp: dict, out: dict, ref_out: dict) -> bool:
    """Reference-free O(N + M) exact LP complementary-slackness & flow-balance certificate."""
    _ = ref_out
    if not isinstance(out, dict):
        return False
    for key in ("flows", "potentials", "optimal_cost"):
        if key not in out:
            return False

    n = int(inp["n"])
    m = int(inp["m"])
    flows = out["flows"]
    pi = out["potentials"]
    opt_cost = out["optimal_cost"]

    if not isinstance(opt_cost, (int, np.integer)) or isinstance(opt_cost, bool):
        return False
    if not isinstance(flows, np.ndarray) or not isinstance(pi, np.ndarray):
        return False
    if flows.shape != (m,) or pi.shape != (n,):
        return False
    if not (np.issubdtype(flows.dtype, np.integer) and np.issubdtype(pi.dtype, np.integer)):
        return False

    # Python integers keep bounds, balances, reduced costs and the objective exact.
    f = np.asarray(flows, dtype=object)
    p = np.asarray(pi, dtype=object)
    if np.any(p < -(1 << 58)) or np.any(p > (1 << 58)):
        return False

    lo = inp["lower"]
    hi = inp["upper"]
    if bool(np.any(f < lo)) or bool(np.any(f > hi)):
        return False

    u = inp["u"]
    v = inp["v"]
    net_i = np.zeros(n, dtype=object)
    np.add.at(net_i, u, f)
    np.subtract.at(net_i, v, f)
    if not np.array_equal(net_i, inp["supply"]):
        return False

    cost = inp["cost"].astype(object)
    rc = cost - p[u] + p[v]
    if bool(np.any((f > lo) & (rc > 0))):
        return False
    if bool(np.any((f < hi) & (rc < 0))):
        return False

    true_cost = int(np.sum(f * cost))
    return int(opt_cost) == true_cost


def _compile(path: Path, out_bin: Path) -> Path:
    cxx = shutil.which('clang++') or shutil.which('g++') or shutil.which('c++')
    if not cxx:
        raise SystemExit('[FAIL] No C++17 compiler found in PATH.')
    p = subprocess.run([cxx, '-O3', '-std=c++17', '-fno-fast-math', str(path), '-o', str(out_bin)], capture_output=True, text=True)
    if p.returncode != 0 and sys.platform == 'darwin' and 'tapi error' in (p.stderr or ''):
        for _sdk in ('/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk', '/Library/Developer/CommandLineTools/SDKs/MacOSX15.sdk'):
            if Path(_sdk).is_dir():
                p = subprocess.run([cxx, '-isysroot', _sdk, '-O3', '-std=c++17', '-fno-fast-math', str(path), '-o', str(out_bin)], capture_output=True, text=True)
                break
    if p.returncode != 0:
        raise SystemExit(f'[FAIL] Locked -O3 C++17 compile failed for {path.name}:\n{p.stderr or p.stdout}')
    return out_bin


def _run(bin_p: Path, inputs):
    parts = [struct.pack('<I', len(inputs))]
    for x in inputs:
        b = bytes(encode_input(x))
        parts.extend((struct.pack('<Q', len(b)), b))
    t0 = time.perf_counter()
    pr = subprocess.run([str(bin_p)], input=b''.join(parts), capture_output=True)
    ms = (time.perf_counter() - t0) * 1000.0
    if pr.returncode != 0:
        raise SystemExit(f'[FAIL] {bin_p.name} crashed (rc={pr.returncode}):\n{pr.stderr.decode("utf-8", errors="ignore")}')
    mv, off, outs = memoryview(pr.stdout), 0, []
    for x in inputs:
        (n,) = struct.unpack_from('<Q', mv, off)
        off += 8
        outs.append(decode_output(x, bytes(mv[off : off + n])))
        off += n
    return ms, outs


def run_public_check(candidate_path: str = '/app/solution.cpp', baseline_path: str = '/app/baseline.cpp') -> None:
    cases = int(globals().get('CASES', 6))
    groups = tuple(globals().get('TIMING_GROUPS') or ())
    seeds = [101 + i * 17 for i in range(cases)]
    if groups:
        w = len(groups)
        inputs = [generate_group(s, groups[i % w], i // w) for i, s in enumerate(seeds)]
    else:
        inputs = [generate(s) for s in seeds]
    with tempfile.TemporaryDirectory() as tmp:
        base_bin = _compile(Path(baseline_path), Path(tmp) / 'base_bin')
        cand_bin = _compile(Path(candidate_path), Path(tmp) / 'cand_bin')
        _run(base_bin, copy.deepcopy(inputs[:1]))
        _run(cand_bin, copy.deepcopy(inputs[:1]))
        base_ms, refs = _run(base_bin, copy.deepcopy(inputs))
        cand_ms, outs = _run(cand_bin, copy.deepcopy(inputs))
    for idx, (x, out, ref) in enumerate(zip(inputs, outs, refs)):
        if not verify(copy.deepcopy(x), copy.deepcopy(out), copy.deepcopy(ref)):
            raise SystemExit(f'[FAIL] Public case {idx} failed mathematical certificate.')
    ratio = base_ms / max(cand_ms, 1e-6)
    print(f'[PASS] {len(inputs)} public cases verified | baseline={base_ms:.2f} ms, candidate={cand_ms:.2f} ms ({ratio:.2f}x)')


if __name__ == '__main__':
    _here = Path(__file__).resolve().parent
    _def_cand = str(_here / 'solution.cpp') if (_here / 'solution.cpp').is_file() else (str(_here / 'baseline.cpp') if (_here / 'baseline.cpp').is_file() else '/app/solution.cpp')
    _def_base = str(_here / 'baseline.cpp') if (_here / 'baseline.cpp').is_file() else '/app/baseline.cpp'
    cand = sys.argv[1] if len(sys.argv) > 1 else _def_cand
    base = sys.argv[2] if len(sys.argv) > 2 else _def_base
    run_public_check(cand, base)
