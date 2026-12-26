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

"""Rooted directed spanning trees with exact laminar cut prices."""


from math import isqrt
import struct

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("peer_overlay", "reciprocal_mesh")


def encode_input(inp: dict) -> bytes:
    header = struct.pack("<iii", inp["n"], len(inp["cost"]), inp["root"])
    return header + b"".join(inp[key].tobytes() for key in ("tail", "head", "cost"))


def decode_output(inp: dict, raw: bytes) -> dict:
    n = inp["n"]
    if len(raw) < 12:
        raise ValueError("missing objective or node count")
    total, k = struct.unpack_from("<qi", raw)
    if not n <= k <= 2 * n - 2 or len(raw) != 12 + 4 * n + 12 * k:
        raise ValueError("invalid laminar tree size or payload length")
    return {
        "total": total,
        "edge": np.frombuffer(raw, "<i4", n, 12).copy(),
        "parent": np.frombuffer(raw, "<i4", k, 12 + 4 * n).copy(),
        "price": np.frombuffer(raw, "<i8", k, 12 + 4 * (n + k)).copy(),
    }


def worked_sample() -> tuple[dict, dict]:
    inp = {
        "n": 4, "root": 0,
        "tail": np.array([2, 1, 2, 3, 0, 0, 0], dtype="<i4"),
        "head": np.array([1, 2, 3, 1, 1, 2, 3], dtype="<i4"),
        "cost": np.array([-2, 1, 2, 1, 8, 5, 7], dtype="<i4"),
    }
    out = {
        "total": 5,
        "edge": np.array([-1, 0, 5, 2], dtype="<i4"),
        "parent": np.array([6, 4, 4, 5, 5, 6], dtype="<i4"),
        "price": np.array([0, -2, 1, 2, 3, 1], dtype="<i8"),
    }
    return inp, out


def _network(seed: int, group: str, size: int, degree: int, levels: int, spread: int) -> dict:
    rng = np.random.default_rng(seed)
    count = size + int(rng.integers(-size // 40, size // 40 + 1))
    sites = np.arange(count)
    # The directed ring guarantees that any gateway can serve all sites.
    if group == "peer_overlay":
        # Independent one-way offers with irregular in- and out-degrees.
        extra = (degree - 1) * count
        u = rng.integers(count, size=extra)
        v = (u + rng.integers(1, count, size=extra)) % count
        tail = np.concatenate((sites, u))
        head = np.concatenate(((sites + 1) % count, v))
        cost = rng.integers(levels, size=len(head))
    elif group == "reciprocal_mesh":
        # Local links and long-range shortcuts. Each physical link has a
        # common charge plus independent surcharges for its two directions.
        u = np.tile(sites, degree // 2)
        v = (u + rng.integers(1, count, size=len(u))) % count
        v[:count] = (sites + 1) % count
        v[count:2 * count] = (sites + 2) % count
        tail = np.concatenate((u, v))
        head = np.concatenate((v, u))
        cost = np.tile(rng.integers(levels, size=len(u)), 2)
        cost += rng.integers(1 + levels // spread, size=len(head))
    else:
        raise ValueError("unknown timing group")

    gateways = rng.choice(count, size=isqrt(count), replace=False)
    tail = np.concatenate((tail, np.full(len(gateways), count)))
    head = np.concatenate((head, gateways))
    cost = np.concatenate((cost, rng.integers(levels, 2 * levels, size=len(gateways))))
    # Signed destination credits preserve local rankings. Relabel both sites
    # and arcs so neither the ring nor the root has a fixed input position.
    cost -= rng.integers(levels, size=count)[head]
    labels = rng.permutation(count + 1)
    order = rng.permutation(len(cost))
    return {
        "n": count + 1,
        "root": int(labels[count]),
        "tail": labels[tail[order]].astype("<i4"),
        "head": labels[head[order]].astype("<i4"),
        "cost": cost[order].astype("<i4"),
    }


def generate_group(seed: int, group: str, case_idx: int) -> dict:
    size, degree = ((6000, 6), (13500, 6), (27500, 8))[case_idx]
    return _network(seed, group, size, degree, 100_000, 4)




def _range_max(tour: list[int], left, right):
    """Inclusive range maxima in linear total time, even on a chain.

    A block stores, at each end position, a bit for every surviving suffix
    maximum. Between the two partial blocks query a sparse table on *blocks*.
    """
    width = max(1, (len(tour).bit_length() - 1) // 2)
    tour.extend([-1] * (-len(tour) % width))
    masks = []
    for start in range(0, len(tour), width):
        bits = 0
        for j in range(width):
            # Increasing positions, strictly decreasing values. Each
            # position is inserted once and popped at most once.
            while bits:
                last = bits.bit_length() - 1
                if tour[start + last] > tour[start + j]:
                    break
                bits ^= 1 << last
            bits |= 1 << j
            masks.append(bits)

    masks = np.asarray(masks, dtype=np.int64)
    low = np.array([(x & -x).bit_length() - 1 for x in range(1 << width)])
    values = np.asarray(tour, dtype=np.int32)

    def within(lo, hi):
        # Discard positions preceding lo. Bit hi always survives.
        return values[lo + low[masks[hi] >> (lo % width)]]

    a, b = left // width, right // width
    result = np.maximum(
        within(left, np.minimum(right, (a + 1) * width - 1)),
        within(np.maximum(left, b * width), right),
    )
    whole = b - a > 1
    if np.any(whole):
        blocks = len(values) // width
        table = np.empty((blocks.bit_length(), blocks), dtype=np.int32)
        table[0] = values.reshape(blocks, width).max(axis=1)
        for j in range(1, len(table)):
            half = 1 << (j - 1)
            count = blocks - 2 * half + 1
            table[j, :count] = np.maximum(table[j - 1, :count], table[j - 1, half:half + count])
        logs = np.array([x.bit_length() - 1 for x in range(blocks + 1)])
        lo, end = a[whole] + 1, b[whole]
        level = logs[end - lo]
        middle = np.maximum(table[level, lo], table[level, end - (1 << level)])
        result[whole] = np.maximum(result[whole], middle)
    return result


def _cut_loads(parent, price, tail, head):
    """Sum prices of cuts entered by each arc, without materializing any cut."""
    top = len(parent)
    children = [[] for _ in range(top + 1)]
    for node, up in enumerate(parent):
        children[up].append(node)

    # Record the parent again between consecutive subtrees. Since parent
    # labels increase strictly, the maximum on an Euler interval is the LCA.
    tour, stack = [], [top]
    first, prefix = [0] * (top + 1), [0] * (top + 1)
    while stack:
        x = stack.pop()
        if x < 0:
            tour.append(~x)
            continue
        first[x] = len(tour)
        tour.append(x)
        for child in children[x]:
            prefix[child] = prefix[x] + price[child]
            stack.extend((~x, child))
    pos = np.asarray(first)
    i, j = pos[tail], pos[head]
    lca = _range_max(tour, np.minimum(i, j), np.maximum(i, j))
    prefix = np.asarray(prefix, dtype=np.int64)
    return prefix[head] - prefix[lca]


def verify(inp: dict, out: dict, ref_out: dict) -> bool:
    """Exact primal feasibility, dual feasibility, tightness and zero gap."""
    if type(out) is not dict or set(out) != {"total", "edge", "parent", "price"}:
        return False
    if type(out["total"]) is not int:
        return False
    n, root = inp["n"], inp["root"]
    edge, parent, price = out["edge"], out["parent"], out["price"]
    for row, dtype in ((edge, "<i4"), (parent, "<i4"), (price, "<i8")):
        if type(row) is not np.ndarray or row.ndim != 1 or row.dtype != np.dtype(dtype):
            return False
    k = len(parent)
    if len(edge) != n or not n <= k <= 2 * n - 2 or len(price) != k:
        return False

    tail, head, cost = inp["tail"], inp["head"], inp["cost"]
    vertices = np.arange(n)
    vertices = vertices[vertices != root]
    chosen = edge[vertices]
    if edge[root] != -1 or np.any(chosen < 0) or np.any(chosen >= len(cost)):
        return False
    if not np.array_equal(head[chosen], vertices):
        return False
    children = [[] for _ in range(n)]
    for u, v in zip(tail[chosen].tolist(), vertices.tolist()):
        children[u].append(v)
    reachable = [root]
    for u in reachable:
        reachable.extend(children[u])
    if len(reachable) != n:
        return False

    # The implicit top has ID k. No proper set may contain the root.
    if parent[root] != k or np.any(parent < n) or np.any(parent > k) or np.any(parent <= np.arange(k)):
        return False
    if np.any(np.bincount(parent, minlength=k + 1)[n:k] < 2):
        return False
    # Bound before arithmetic, including on INT64_MIN. All sums and path
    # differences then have magnitude below 2 * 2n * 2e9 < 2^50.
    if price[root] != 0 or np.any(price[:n] < -10**9) or np.any(price[:n] > 10**9):
        return False
    if np.any(price[n:] <= 0) or np.any(price[n:] > 2 * 10**9):
        return False
    if out["total"] != int(cost[chosen].sum(dtype=np.int64)) or out["total"] != int(price.sum()):
        return False
    load = _cut_loads(parent.tolist(), price.tolist(), tail, head)
    return bool(np.all(load <= cost) and np.array_equal(load[chosen], cost[chosen]))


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
