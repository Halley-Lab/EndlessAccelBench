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

"""Exact planar Delaunay triangulation on integer sites in general position."""


import struct

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("multiscale_clusters", "boundary_arcs")


def encode_input(inp: np.ndarray) -> bytes:
    return struct.pack("<I", len(inp)) + inp.tobytes()


def decode_output(inp: np.ndarray, raw: bytes) -> np.ndarray:
    n = len(inp)
    if len(raw) % 12 or not n - 2 <= len(raw) // 12 <= 2 * n - 5:
        raise ValueError("invalid triangle payload length")
    return np.frombuffer(raw, dtype="<u4").reshape(-1, 3).copy()


def worked_sample() -> tuple[np.ndarray, np.ndarray]:
    points = np.array([[0, 0], [6, 0], [5, 4], [0, 3], [2, 1]], dtype="<i4")
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype="<u4")
    return points, faces


def _general_position(rng, targets):
    # Modulo the prime q, prescribe (a*r+b, c*r^2+d) with a*c nonzero.
    # The orientation determinant is a scaled Vandermonde. For incircle
    # there is one more factor, the sum of four parameters (in (0,q)).
    q = 262147
    r = rng.permutation(65535)[:len(targets)].astype(np.int64) + 1
    a, c = rng.integers(1, q, size=2)
    b, d = rng.integers(q, size=2)
    residues = np.column_stack((a * r + b, c * r * r + d)) % q
    points = targets + (residues - targets + q // 2) % q - q // 2
    return points.astype("<i4")


def _clusters(rng, n, centers, radii):
    # Mix locally dense patches with a diffuse background.
    which = rng.integers(len(centers), size=n)
    radius = np.asarray(radii)[which % len(radii), None]
    points = centers[which] + rng.integers(-radius, radius + 1, size=(n, 2))
    points[::10] = rng.integers(-470_000_000, 470_000_001, size=(len(points[::10]), 2))
    rng.shuffle(points)
    return points


def _arcs(rng, x, height, thickness):
    # Two slender parabolic bands with random shear and orientation.
    span = 440_000_000
    y = height - (x * x // span) * height // span
    y *= rng.choice([-1, 1], size=len(x))
    y += rng.integers(-thickness, thickness + 1, size=len(x))
    y += rng.integers(-6, 7) * x // 16
    return np.column_stack((x, y) if rng.integers(2) else (y, x))


def generate_group(seed: int, group: str, case_idx: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scale = (6300, 13500, 22500)[case_idx]
    n = scale + int(rng.integers(-scale // 40, scale // 40 + 1))
    if group == "multiscale_clusters":
        centers = rng.integers(-360_000_000, 360_000_001, size=(12, 2))
        targets = _clusters(rng, n, centers, (60_000_000, 20_000_000, 7_000_000))
    elif group == "boundary_arcs":
        x = rng.integers(-440_000_000, 440_000_001, size=n)
        targets = _arcs(rng, x, 126_000_000, 12_000_000)
    else:
        raise ValueError("unknown timing group")
    return _general_position(rng, targets)




def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _hull(points):
    def chain(ids):
        stack = []
        for i in ids:
            while len(stack) >= 2 and _orient(points[stack[-2]], points[stack[-1]], points[i]) <= 0:
                stack.pop()
            stack.append(i)
        return stack[:-1]

    order = sorted(range(len(points)), key=points.__getitem__)
    return chain(order) + chain(reversed(order))


def _incircle(a, b, c, d):
    ax, ay = a[0] - d[0], a[1] - d[1]
    bx, by = b[0] - d[0], b[1] - d[1]
    cx, cy = c[0] - d[0], c[1] - d[1]
    return ((ax * ax + ay * ay) * (bx * cy - by * cx)
            + (bx * bx + by * by) * (cx * ay - cy * ax)
            + (cx * cx + cy * cy) * (ax * by - ay * bx))


def verify(inp: np.ndarray, out: np.ndarray, ref_out) -> bool:
    """Certify the embedded disk and every interior edge, independently of ref_out."""
    n = len(inp)
    if type(out) is not np.ndarray or out.dtype != np.dtype("<u4"):
        return False
    if out.ndim != 2 or out.shape[1] != 3 or not n - 2 <= len(out) <= 2 * n - 5 or np.any(out >= n):
        return False

    # Convert to Python integers before any arithmetic, including the area sum.
    points = inp.tolist()
    hull = _hull(points)
    if len(out) != 2 * n - 2 - len(hull):
        return False
    area = 0
    stars = [{} for _ in points]
    for a, b, c in out.tolist():
        twice = _orient(points[a], points[b], points[c])
        if twice <= 0 or b in stars[a] or c in stars[b] or a in stars[c]:
            return False
        area += twice
        stars[a][b], stars[b][c], stars[c][a] = c, a, b

    # Each directed edge a->b stores the third vertex of its left face.
    # Close each boundary fan with one exterior sector, marked by its key.
    exterior = {}
    for i, a in enumerate(hull):
        prev, nxt = hull[i - 1], hull[(i + 1) % len(hull)]
        if prev in stars[a] or nxt not in stars[a]:
            return False
        exterior[a] = prev
        area -= points[a][0] * points[nxt][1] - points[a][1] * points[nxt][0]
    if area != 0:
        return False

    for a, star in enumerate(stars):
        if not star:
            return False
        for b, c in star.items():
            d = stars[b].get(a)
            if d is None:
                if exterior.get(b) != a:
                    return False
            elif a < b and _incircle(points[a], points[b], points[c], points[d]) > 0:
                return False

    # The link at each site must be one cycle (one path on the boundary).
    for i, a in enumerate(hull):
        stars[a][exterior[a]] = hull[(i + 1) % len(hull)]
    for star in stars:
        start = v = next(iter(star))
        while v in star:
            v = star.pop(v)
        if v != start or star:
            return False
    return True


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
