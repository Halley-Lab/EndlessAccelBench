"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
from scipy.fft import irfft, rfft

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("broadband_cross_coupled", "narrowband_resonant_array")


def worked_sample():
    """Exact 2-lag, 2-channel worked sample from `instruction.md` (verified automatically by `eab check`)."""
    R = np.zeros((2, 2, 2), dtype=np.float64)
    R[0] = np.array([[4.0, 1.0], [1.0, 4.0]], dtype=np.float64)
    R[1] = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    B = np.full((2, 2, 1), 6.0, dtype=np.float64)
    expected_out = np.ones((2, 2, 1), dtype=np.float64)
    return {"R": R, "B": B}, expected_out


def _make_block_toeplitz(seed, n, p, q, regime):
    rng = np.random.default_rng(seed)
    m_spec = 1
    while m_spec < 8 * n:
        m_spec <<= 1
    wk = 2.0 * np.pi * np.arange(m_spec // 2 + 1, dtype=np.float64) / float(m_spec)
    U1, _ = np.linalg.qr(rng.standard_normal((p, p)))

    if regime == "narrowband_resonant_array":
        nugget = 0.09
        r_lo, r_hi = 0.915, 0.968
        imag_mix = 0.36
    else:
        nugget = 0.22
        r_lo, r_hi = 0.84, 0.925
        imag_mix = 0.28

    S = np.zeros((m_spec // 2 + 1, p, p), dtype=np.complex128)
    S += nugget * np.eye(p, dtype=np.complex128)[None, :, :]
    for j in range(p):
        vj = U1[:, j][None, :] + (imag_mix * 1j) * np.sin((j + 1) * wk)[:, None] * U1[:, (j + 1) % p][None, :]
        rad = r_lo + (r_hi - r_lo) * (j / max(1, p - 1))
        th = float(rng.uniform(0.20, 2.75))
        d1 = 1.0 - rad * np.exp(1j * th) * np.exp(-1j * wk)
        d2 = 1.0 - rad * np.exp(-1j * th) * np.exp(-1j * wk)
        pole = 1.0 / (np.abs(d1 * d2) ** 2)
        S += pole[:, None, None] * (vj[:, :, None] * vj[:, None, :].conj())

    R = irfft(S, n=m_spec, axis=0)[:n].copy()
    R[0] = 0.5 * (R[0] + R[0].T)
    B = rng.standard_normal((n, p, q))
    return {"R": R, "B": B}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (240, 6, 12),
        (380, 7, 16),
        (540, 8, 20),
    )
    n, p, q = specs[scale]
    return _make_block_toeplitz(seed + scale * 83, n=n, p=p, q=q, regime=group)




def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, np.ndarray) or out.dtype != np.float64:
        return False
    R = inp["R"]
    B = inp["B"]
    if out.shape != B.shape or not bool(np.all(np.isfinite(out))):
        return False

    n, p, _ = B.shape
    if n == 1:
        res = R[0] @ out[0] - B[0]
    else:
        l_pad = 1
        while l_pad < 2 * n - 1:
            l_pad <<= 1
        c_embed = np.zeros((l_pad, p, p), dtype=np.float64)
        c_embed[:n] = R
        c_embed[l_pad - n + 1 :] = R[1:][::-1].transpose(0, 2, 1)
        f_toep = rfft(c_embed, axis=0)
        tx = irfft(f_toep @ rfft(out, n=l_pad, axis=0), n=l_pad, axis=0)[:n]
        res = tx - B

    b_scale = 1.0 + float(np.max(np.abs(B)))
    return float(np.max(np.abs(res))) <= 1e-10 * b_scale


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
