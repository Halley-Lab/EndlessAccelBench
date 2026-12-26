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

"""Exact polynomial identities for a monic GCD, its cofactors and a reduced Bezout pair."""


import struct

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("dense_pair", "repeated_roots")
P = 998244353


def encode_input(inp: dict) -> bytes:
    a, b = inp["a"], inp["b"]
    return struct.pack("<II", a.size - 1, b.size - 1) + a.tobytes() + b.tobytes()


def _lengths(n: int, m: int, d: int) -> dict:
    return {"g": d + 1, "u": n - d + 1, "v": m - d + 1, "s": m - d, "t": n - d}


def decode_output(inp: dict, raw: bytes) -> dict:
    n, m = inp["a"].size - 1, inp["b"].size - 1
    if len(raw) < 4:
        raise ValueError("missing GCD degree")
    (d,) = struct.unpack_from("<I", raw)
    if d > m:
        raise ValueError("GCD degree exceeds the smaller input degree")
    lengths = _lengths(n, m, d)
    if len(raw) != 4 * (1 + sum(lengths.values())):
        raise ValueError("incorrect polynomial payload length")
    out = {}
    offset = 4
    for key, count in lengths.items():
        out[key] = np.frombuffer(raw, dtype="<u4", count=count, offset=offset).copy()
        offset += 4 * count
    return out


def worked_sample() -> tuple[dict, dict]:
    inp = {"a": np.array([2, 5, 4, 3, 1], dtype="<u4"), "b": np.array([2, 3, 3, 1], dtype="<u4")}
    out = {
        "g": np.array([2, 1], dtype="<u4"),
        "u": np.array([1, 2, 1, 1], dtype="<u4"),
        "v": np.array([1, 1, 1], dtype="<u4"),
        "s": np.array([0, P - 1], dtype="<u4"),
        "t": np.array([1, 0, 1], dtype="<u4"),
    }
    return inp, out


def _transform(rows, size: int, inverse: bool = False):
    """Evaluate each row on the entire radix-two grid, in natural order."""
    # 3 generates the multiplicative group. All products and butterflies fit in int64.
    root = pow(3, (P - 1) // size, P)
    if inverse:
        root = pow(root, -1, P)
    powers = np.empty(size // 2, dtype=np.int64)
    powers[0] = 1
    rev = np.array([0], dtype=np.int64)
    half = 1
    while half < size:
        if half < size // 2:
            powers[half : 2 * half] = powers[:half] * pow(root, half, P) % P
        rev = np.concatenate((2 * rev, 2 * rev + 1))
        half *= 2

    values = np.zeros((len(rows), size), dtype=np.int64)
    for row, coeffs in zip(values, rows):
        row[rev[:len(coeffs)]] = coeffs
    half = 1
    while half < size:
        blocks = values.reshape(-1, 2 * half)
        even = blocks[:, :half]
        odd = blocks[:, half:] * powers[::size // (2 * half)]
        blocks[:, half:] = even - odd
        even += odd
        values %= P
        half *= 2
    if inverse:
        values = values * pow(size, -1, P) % P
    return values


def _dense(rng, degree: int):
    coeffs = rng.integers(0, P, size=degree + 1, dtype="<u4")
    coeffs[-1] = rng.integers(1, P)
    return coeffs


def _make_pair(seed: int, group: str, degree: int, gap: int, multiplicity: int) -> dict:
    rng = np.random.default_rng(seed)
    n = degree + int(rng.integers(-degree // 40, degree // 40 + 1))
    if group == "dense_pair":
        return {"a": _dense(rng, n), "b": _dense(rng, n - gap)}
    if group != "repeated_roots":
        raise ValueError("unknown timing group")

    # The first GCD in square-free decomposition. The generator does not assume
    # that either factor is square-free or that they are relatively prime.
    h = int(rng.integers(n // 8, n // 5 + 1))
    size = 1 << n.bit_length()
    factor, product = _transform([_dense(rng, h), _dense(rng, n - multiplicity * h)], size)
    for _ in range(multiplicity):
        product = product * factor % P
    a = _transform([product], size, inverse=True)[0, :n + 1].astype("<u4")
    b = (a[1:] * np.arange(1, n + 1, dtype=np.int64) % P).astype("<u4")
    return {"a": a, "b": b}


def generate_group(seed: int, group: str, case_idx: int) -> dict:
    degree, gap = ((6144, 1), (11264, 4), (17920, 9))[case_idx]
    return _make_pair(seed, group, degree, gap, 2)




def verify(inp: dict, out: dict, ref_out: dict) -> bool:
    """Prove three polynomial identities deterministically, independent of ref_out."""
    if type(out) is not dict or set(out) != {"g", "u", "v", "s", "t"}:
        return False
    if any(type(row) is not np.ndarray or row.dtype != np.dtype("<u4") for row in out.values()):
        return False
    n, m = inp["a"].size - 1, inp["b"].size - 1
    d = out["g"].size - 1
    if not 0 <= d <= m:
        return False
    for key, count in _lengths(n, m, d).items():
        if out[key].shape != (count,) or np.any(out[key] >= P):
            return False
    if out["g"][-1] != 1:
        return False

    # Each residual has degree <= max(n, n + m - 2*d - 1). A larger set of
    # distinct field points proves it is identically zero, with no wraparound.
    size = 1 << max(n, n + m - 2 * d - 1).bit_length()
    a, b, g, u, v, s, t = _transform(
        [inp["a"], inp["b"], out["g"], out["u"], out["v"], out["s"], out["t"]], size
    )
    return bool(np.all(g * u % P == a) and np.all(g * v % P == b) and np.all((s * u + t * v) % P == 1))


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
