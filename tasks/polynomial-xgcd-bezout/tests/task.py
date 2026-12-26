"""Exact polynomial identities for a monic GCD, its cofactors and a reduced Bezout pair."""

from __future__ import annotations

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


def generate_holdout_group(seed: int, group: str, case_idx: int) -> dict:
    degree, gap = ((10400, 3), (16600, 13), (24800, 31))[case_idx]
    return _make_pair(seed, group, degree, gap, 3)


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
