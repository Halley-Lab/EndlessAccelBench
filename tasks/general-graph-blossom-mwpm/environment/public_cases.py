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

"""Verifier & 2-regime x 3-scale graph generator for `general-graph-blossom-mwpm` (`tests/task.py`)."""


import struct
import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 30.0
TIMING_GROUPS = ("spacetime_lattice", "random_nonmetric_general_graph")

_DUAL_BOUND = 1 << 58
_REQUIRED_KEYS = frozenset(("optimal_cost", "mate", "y4", "blossom_parent", "z4"))


def encode_input(inp: dict) -> bytes:
    n = int(inp["n"])
    m = int(inp["m"])
    u = np.ascontiguousarray(inp["u"], dtype="<i4")
    v = np.ascontiguousarray(inp["v"], dtype="<i4")
    w = np.ascontiguousarray(inp["w"], dtype="<i8")
    return b"".join((struct.pack("<ii", n, m), u.tobytes(), v.tobytes(), w.tobytes()))


def decode_output(inp: dict, raw: bytes) -> dict:
    n = int(inp["n"])
    if len(raw) < 12:
        raise ValueError(f"truncated C++ output header: got {len(raw)} bytes")
    opt_cost, k = struct.unpack_from("<qi", raw, 0)
    if k < 0 or k > n // 2:
        raise ValueError(f"invalid blossom count k={k} for n={n}")
    expected = 12 + 16 * n + 12 * k
    if len(raw) != expected:
        raise ValueError(f"expected {expected} bytes from C++ solver, got {len(raw)}")
    off = 12
    mate = np.frombuffer(raw, dtype="<i4", count=n, offset=off).copy()
    off += 4 * n
    y4 = np.frombuffer(raw, dtype="<i8", count=n, offset=off).copy()
    off += 8 * n
    blossom_parent = np.frombuffer(raw, dtype="<i4", count=n + k, offset=off).copy()
    off += 4 * (n + k)
    z4 = np.frombuffer(raw, dtype="<i8", count=k, offset=off).copy()
    return {
        "optimal_cost": int(opt_cost),
        "mate": mate,
        "y4": y4,
        "blossom_parent": blossom_parent,
        "z4": z4,
    }


def worked_sample() -> tuple[dict, dict]:
    """Exact 6-vertex, 8-edge non-bipartite worked sample with k=1 active odd blossom."""
    inp = {
        "n": 6,
        "m": 8,
        "u": np.array([0, 1, 0, 3, 4, 3, 2, 1], dtype=np.int32),
        "v": np.array([1, 2, 2, 4, 5, 5, 3, 4], dtype=np.int32),
        "w": np.array([2, 2, 2, 4, 4, 4, 10, 13], dtype=np.int64),
    }
    expected_out = {
        "optimal_cost": 16,
        "mate": np.array([1, 0, 3, 2, 5, 4], dtype=np.int32),
        "y4": np.array([4, 4, 4, 8, 8, 8], dtype=np.int64),
        "blossom_parent": np.array([6, 6, 6, -1, -1, -1, -1], dtype=np.int32),
        "z4": np.array([28], dtype=np.int64),
    }
    return inp, expected_out


def _finalize_graph(rng: np.random.Generator, n: int, u: np.ndarray, v: np.ndarray, w: np.ndarray) -> dict:
    """Randomly permute vertex labels, shuffle edge order, and orient edges."""
    perm = rng.permutation(n).astype(np.int32)
    pu = perm[u]
    pv = perm[v]
    m = int(pu.size)
    flip = rng.integers(0, 2, size=m, dtype=np.int8).astype(bool)
    fu = np.where(flip, pv, pu).astype(np.int32, copy=False)
    fv = np.where(flip, pu, pv).astype(np.int32, copy=False)
    order = rng.permutation(m)
    return {
        "n": int(n),
        "m": m,
        "u": np.ascontiguousarray(fu[order], dtype=np.int32),
        "v": np.ascontiguousarray(fv[order], dtype=np.int32),
        "w": np.ascontiguousarray(w[order], dtype=np.int64),
    }


def _build_spacetime_lattice(seed: int, lx: int, ly: int, lt: int, weight_scale: int) -> dict:
    """Synthetic 3D lattice with diagonal edges and correlated integer log-odds costs."""
    rng = np.random.default_rng(seed)
    n = lx * ly * lt
    grid = np.arange(n, dtype=np.int32).reshape(lt, ly, lx)

    u_parts = []
    v_parts = []
    is_diag_parts = []

    def _add_offset(dt: int, dy: int, dx: int, diag: bool) -> None:
        a = grid[: lt - dt, : ly - dy, : lx - dx].ravel()
        b = grid[dt:, dy:, dx:].ravel()
        u_parts.append(a)
        v_parts.append(b)
        is_diag_parts.append(np.full(a.size, diag, dtype=bool))

    # Axial and diagonal neighbors form triangles throughout the lattice.
    _add_offset(0, 0, 1, False)
    _add_offset(0, 1, 0, False)
    _add_offset(1, 0, 0, False)
    _add_offset(1, 0, 1, True)
    _add_offset(1, 1, 0, True)
    _add_offset(0, 1, 1, True)
    _add_offset(1, 1, 1, True)

    u = np.concatenate(u_parts)
    v = np.concatenate(v_parts)
    is_diag = np.concatenate(is_diag_parts)
    m = int(u.size)

    # Smooth spatially-varying 3D error-rate field plus continuous per-edge log-odds scatter
    coords = np.stack(np.unravel_index(np.arange(n), (lt, ly, lx)), axis=1).astype(np.float64)
    field = np.zeros(n, dtype=np.float64)
    for _ in range(4):
        freq = rng.uniform(0.35, 1.35, size=3)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        field += np.sin(coords @ freq + phase)
    field = (field - field.min()) / (field.max() - field.min() + 1e-12)

    edge_field = 0.5 * (field[u] + field[v])
    # Synthetic probabilities p_e in [0.005, 0.30]
    log_p = -3.7 + 2.2 * edge_field + rng.normal(0.0, 0.28, size=m) - np.where(is_diag, 0.20, 0.0)
    p_e = np.clip(np.exp(log_p), 0.005, 0.30)
    log_odds = np.log((1.0 - p_e) / p_e)
    w = np.maximum(1, np.rint(weight_scale * log_odds / 5.5).astype(np.int64))

    return _finalize_graph(rng, n, u, v, w)


def _build_random_nonmetric_general_graph(seed: int, n: int, target_deg: int, weight_scale: int) -> dict:
    """Random simple graph with a perfect matching backbone and nonmetric integer weights."""
    rng = np.random.default_rng(seed)

    # Guaranteed spanning perfect matching backbone (same weight distribution as all other edges)
    pm_u = np.arange(0, n, 2, dtype=np.int64)
    pm_v = pm_u + 1
    pm_keys = pm_u * n + pm_v

    # Sample additional undirected edges without replacement after deduplication.
    target_m = (n * target_deg) // 2
    oversample = int(target_m * 1.45) + 64
    r_u = rng.integers(0, n, size=oversample, dtype=np.int64)
    r_v = rng.integers(0, n, size=oversample, dtype=np.int64)
    neq = r_u != r_v
    lo = np.minimum(r_u[neq], r_v[neq])
    hi = np.maximum(r_u[neq], r_v[neq])
    bg_keys = np.unique(lo * n + hi)
    bg_keys = bg_keys[~np.isin(bg_keys, pm_keys)]
    need_bg = max(0, target_m - pm_keys.size)
    if bg_keys.size > need_bg:
        chosen = rng.choice(bg_keys.size, size=need_bg, replace=False)
        bg_keys = bg_keys[chosen]

    final_keys = np.concatenate((pm_keys, bg_keys))
    u = (final_keys // n).astype(np.int32)
    v = (final_keys % n).astype(np.int32)
    m = int(final_keys.size)

    # Apply the same discrete uniform distribution to backbone and added edges.
    w = rng.integers(1, weight_scale + 1, size=m, dtype=np.int64)

    return _finalize_graph(rng, n, u, v, w)


def generate_group(seed: int, group: str, case_idx: int) -> dict:
    """Public cases: 2 regimes x 3 progressive scales (small, medium, large)."""
    scale = min(max(int(case_idx), 0), 2)
    if group == "spacetime_lattice":
        specs = (
            (8, 8, 8, 6_000),       # n = 512
            (10, 10, 10, 16_000),   # n = 1000
            (12, 12, 12, 40_000),   # n = 1728
        )
        lx, ly, lt, ws = specs[scale]
        return _build_spacetime_lattice(seed + scale * 97, lx, ly, lt, ws)
    if group != "random_nonmetric_general_graph":
        raise ValueError(f"Unknown timing group {group!r}")
    specs = (
        (600, 28, 10_000),
        (1000, 30, 30_000),
        (1600, 32, 70_000),
    )
    n, deg, ws = specs[scale]
    return _build_random_nonmetric_general_graph(seed + scale * 97, n, deg, ws)




def verify(inp: dict, out: dict, ref_out: dict) -> bool:
    """Reference-free exact 4*w_e cut-form Edmonds odd-set LP certificate."""
    _ = ref_out
    if not isinstance(out, dict) or set(out.keys()) != _REQUIRED_KEYS:
        return False

    n = int(inp["n"])
    m = int(inp["m"])
    if n < 2 or (n & 1) != 0:
        return False

    opt_cost = out["optimal_cost"]
    mate_raw = out["mate"]
    y4_raw = out["y4"]
    bp_raw = out["blossom_parent"]
    z4_raw = out["z4"]

    if not isinstance(opt_cost, (int, np.integer)) or isinstance(opt_cost, bool):
        return False
    for arr in (mate_raw, y4_raw, bp_raw, z4_raw):
        if not isinstance(arr, np.ndarray) or arr.ndim != 1 or not np.issubdtype(arr.dtype, np.signedinteger):
            return False

    if mate_raw.shape != (n,) or y4_raw.shape != (n,):
        return False
    if bp_raw.shape[0] < n:
        return False
    k = int(bp_raw.shape[0] - n)
    if k < 0 or k > n // 2 or z4_raw.shape != (k,):
        return False

    mate = mate_raw.astype(np.int64, copy=False)
    y4 = y4_raw.astype(np.int64, copy=False)
    bp = bp_raw.astype(np.int64, copy=False)
    z4 = z4_raw.astype(np.int64, copy=False)

    # 1. Overflow-safe dual bounds (never use np.abs on unchecked int64 due to INT64_MIN wrap)
    if bool(np.any((y4 < -_DUAL_BOUND) | (y4 > _DUAL_BOUND))):
        return False
    if k > 0 and bool(np.any((z4 < 1) | (z4 > _DUAL_BOUND))):
        return False

    # 2. Primal perfect matching: fixed-point-free involution using input edges exactly once
    if bool(np.any((mate < 0) | (mate >= n))):
        return False
    verts = np.arange(n, dtype=np.int64)
    if bool(np.any(mate == verts)) or not bool(np.array_equal(mate[mate], verts)):
        return False

    u = inp["u"]
    v = inp["v"]
    w = inp["w"].astype(np.int64, copy=False)

    matched_mask = mate[u] == v
    if int(matched_mask.sum()) != n // 2:
        return False
    covered = np.zeros(n, dtype=np.int32)
    np.add.at(covered, u[matched_mask], 1)
    np.add.at(covered, v[matched_mask], 1)
    if not bool(np.all(covered == 1)):
        return False

    true_cost = sum(w[matched_mask].tolist())
    if int(opt_cost) != true_cost:
        return False

    # 3. Exact strong duality in arbitrary-precision Python integer arithmetic
    sum_y4 = sum(y4.tolist())
    sum_z4 = sum(z4.tolist()) if k > 0 else 0
    if sum_y4 + sum_z4 != 4 * true_cost:
        return False

    # 4. Validate laminar odd-set forest (iterative Kahn's topological sort, zero recursion)
    total = n + k
    max_y = max(int(y4.max()), -int(y4.min()))
    max_w = int(w.max()) if m > 0 else 0
    if k == 0:
        if bool(np.any(bp != -1)):
            return False
        if 2 * max_y < (1 << 62) and 4 * max_w < (1 << 62):
            return not bool(np.any(y4[u] + y4[v] > 4 * w))
        return not bool(np.any(y4[u].astype(object) + y4[v].astype(object) > 4 * w.astype(object)))

    valid_p = (bp == -1) | ((bp >= n) & (bp < total))
    if not bool(np.all(valid_p)):
        return False
    if bool(np.any(bp == np.arange(total, dtype=np.int64))):
        return False

    child_cnt = np.zeros(total, dtype=np.int32)
    has_parent = bp >= 0
    if bool(np.any(has_parent)):
        np.add.at(child_cnt, bp[has_parent], 1)

    sz = np.zeros(total, dtype=np.int32)
    sz[:n] = 1
    queue = np.flatnonzero(child_cnt == 0).tolist()
    bp_list = bp.tolist()
    sz_list = sz.tolist()
    cc_list = child_cnt.tolist()
    topo = []
    q_head = 0
    while q_head < len(queue):
        x = queue[q_head]
        q_head += 1
        topo.append(x)
        p = bp_list[x]
        if p >= 0:
            sz_list[p] += sz_list[x]
            cc_list[p] -= 1
            if cc_list[p] == 0:
                queue.append(p)

    if len(topo) != total:
        return False
    blossom_sz = np.array(sz_list[n:], dtype=np.int32)
    if bool(np.any(blossom_sz < 3)) or bool(np.any((blossom_sz & 1) == 0)):
        return False

    # 5. Iterative top-down depth, root blossom, and prefix dual sums (virtual super-root R = n + k)
    R = total
    parent_aug = np.empty(total + 1, dtype=np.int32)
    parent_aug[:total] = np.where(bp < 0, R, bp).astype(np.int32)
    parent_aug[R] = R
    paug_list = parent_aug.tolist()
    z4_list = z4.tolist()

    depth_list = [0] * (total + 1)
    root_list = [R] * (total + 1)
    safe_i64 = (2 * max_y + 2 * sum_z4 < (1 << 62)) and (4 * max_w < (1 << 62))
    pref_list = [0] * (total + 1)
    for x in reversed(topo):
        p = paug_list[x]
        depth_list[x] = depth_list[p] + 1
        root_list[x] = (x if x >= n else R) if p == R else root_list[p]
        pref_list[x] = pref_list[p] + (z4_list[x - n] if x >= n else 0)

    depth = np.array(depth_list, dtype=np.int32)
    root_id = np.array(root_list, dtype=np.int32)
    pref = np.array(pref_list, dtype=np.int64 if safe_i64 else object)

    # 6. Exact edge dual feasibility: y4[u] + y4[v] + P[u] + P[v] - 2*P[lca] <= 4*w
    # Since all z4[b] >= 1, P[lca] >= 0 always; any edge with upper_lhs <= 4*w is automatically feasible.
    if safe_i64:
        rhs = 4 * w
        upper_lhs = y4[u] + y4[v] + pref[u] + pref[v]
    else:
        rhs = 4 * w.astype(object)
        upper_lhs = y4[u].astype(object) + y4[v].astype(object) + pref[u] + pref[v]

    need_idx = np.flatnonzero(upper_lhs > rhs)
    if need_idx.size == 0:
        return True

    un = u[need_idx]
    vn = v[need_idx]
    # If endpoints are not in the same top-level blossom, lca == R and P[lca] == 0, so upper_lhs > rhs is a violation.
    ru = root_id[un]
    rv = root_id[vn]
    if bool(np.any((ru == R) | (ru != rv))):
        return False

    pu = parent_aug[un]
    pv = parent_aug[vn]
    same_p = pu == pv
    if bool(np.any(same_p)):
        sp_idx = need_idx[same_p]
        if safe_i64:
            if bool(np.any(y4[u[sp_idx]] + y4[v[sp_idx]] > rhs[sp_idx])):
                return False
        else:
            if bool(np.any(y4[u[sp_idx]].astype(object) + y4[v[sp_idx]].astype(object) > rhs[sp_idx])):
                return False

    diff_mask = ~same_p
    if not bool(np.any(diff_mask)):
        return True

    # 7. Vectorized binary-lifting LCA strictly on nested intra-blossom edges that need -2*P[lca]
    hard_idx = need_idx[diff_mask]
    a = pu[diff_mask].copy()
    b = pv[diff_mask].copy()
    max_d = int(depth.max())
    log_d = max(1, max_d.bit_length())
    up = np.empty((log_d, total + 1), dtype=np.int32)
    up[0] = parent_aug
    for j in range(1, log_d):
        up[j] = up[j - 1][up[j - 1]]

    da = depth[a]
    db = depth[b]
    swap = da < db
    if bool(np.any(swap)):
        a[swap], b[swap] = b[swap], a[swap]
        da[swap], db[swap] = db[swap], da[swap]
    diff = da - db
    for j in range(log_d):
        mask = (diff & (1 << j)) != 0
        if bool(np.any(mask)):
            a[mask] = up[j, a[mask]]

    neq = a != b
    if bool(np.any(neq)):
        sub = np.flatnonzero(neq)
        ai = a[sub]
        bi = b[sub]
        for j in range(log_d - 1, -1, -1):
            pa = up[j, ai]
            pb = up[j, bi]
            still = pa != pb
            if bool(np.any(still)):
                ai = np.where(still, pa, ai)
                bi = np.where(still, pb, bi)
        a[sub] = up[0, ai]

    if safe_i64:
        lhs = upper_lhs[hard_idx] - (pref[a] << 1)
        return not bool(np.any(lhs > rhs[hard_idx]))
    lhs_obj = upper_lhs[hard_idx] - 2 * pref[a]
    return not bool(np.any(lhs_obj > rhs[hard_idx]))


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
