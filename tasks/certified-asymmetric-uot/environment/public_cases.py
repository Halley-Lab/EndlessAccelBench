"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("multimodal_clusters", "asymmetric_mass_mismatch")

ABS_TOL = 1e-12
REL_TOL = 1e-11


def worked_sample():
    """Exact 2x2 symmetric worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "C": np.zeros((2, 2), dtype=np.float64),
        "a": np.array([0.5, 0.5], dtype=np.float64),
        "b": np.array([0.5, 0.5], dtype=np.float64),
        "eps": 1.0,
        "rho_a": 1.0,
        "rho_b": 1.0,
    }
    alpha = -(2.0 / 3.0) * np.log(2.0)
    expected_out = {
        "f": np.array([alpha, alpha], dtype=np.float64),
        "g": np.array([alpha, alpha], dtype=np.float64),
    }
    return inp, expected_out


def _make_instance(seed, n, m, eps_lo, eps_hi, regime):
    rng = np.random.default_rng(seed)
    dims, clusters = 4, 8
    a_ids = np.arange(n) % clusters
    b_ids = np.arange(m) % clusters
    rng.shuffle(a_ids)
    rng.shuffle(b_ids)
    centers = rng.normal(0.0, 0.72, (clusters, dims))
    x = centers[a_ids] + rng.normal(0.0, 0.16, (n, dims))
    y = centers[b_ids] + rng.normal(0.0, 0.19, (m, dims))
    penalty = rng.uniform(0.01, 0.18, (n, m))
    c = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2) + penalty
    a = rng.lognormal(0.0, 0.8, n) * rng.lognormal(0.0, 0.9, clusters)[a_ids]
    b = rng.lognormal(0.0, 0.8, m) * rng.lognormal(0.0, 0.9, clusters)[b_ids]
    a /= a.sum()
    if regime == "asymmetric_mass_mismatch":
        b *= rng.uniform(1.65, 2.35) / b.sum()
        rho_a = float(rng.uniform(2.5, 5.0))
        rho_b = float(rng.uniform(10.0, 16.0))
    else:
        b *= rng.uniform(0.65, 1.35) / b.sum()
        rho_a = float(rng.uniform(3.8, 8.0))
        rho_b = float(rng.uniform(7.2, 12.0))
    return {
        "C": c,
        "a": a,
        "b": b,
        "eps": float(rng.uniform(eps_lo, eps_hi)),
        "rho_a": rho_a,
        "rho_b": rho_b,
    }


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (220, 240, 0.015, 0.022),
        (360, 400, 0.014, 0.021),
        (520, 560, 0.014, 0.020),
    )
    n, m, elo, ehi = specs[scale]
    return _make_instance(seed + scale * 67, n, m, elo, ehi, regime=group)




def kl_from_logs(logp, logq):
    z = logp - logq
    p, q = np.exp(logp), np.exp(logq)
    near = np.abs(z) < 0.1
    zn = np.clip(z, -0.1, 0.1)
    small = q * (np.exp(zn) * zn - np.expm1(zn))
    regular = p * z - p + q
    return float(np.sum(np.maximum(0.0, np.where(near, small, regular))))


def certificate(inp, out):
    a, b, c = inp["a"], inp["b"], inp["C"]
    ea, eb, eps = inp["rho_a"], inp["rho_b"], inp["eps"]
    f, g = out["f"], out["g"]
    logp = (f[:, None] + g[None, :] - c) / eps
    logra = logsumexp(logp, axis=1)
    logrbb = logsumexp(logp, axis=0)
    logqa, logqb = np.log(a) - f / ea, np.log(b) - g / eb
    return ea * kl_from_logs(logra, logqa) + eb * kl_from_logs(logrbb, logqb)


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict) or set(out) != {"f", "g"}:
        return False
    for name, key in (("f", "a"), ("g", "b")):
        v = out[name]
        if not isinstance(v, np.ndarray) or v.dtype != np.float64 or v.shape != inp[key].shape:
            return False
        if not bool(np.all(np.isfinite(v))) or np.max(np.abs(v)) > 32.0:
            return False
    logpmax = np.max((out["f"][:, None] + out["g"][None, :] - inp["C"]) / inp["eps"])
    if logpmax > 80:
        return False
    gap = certificate(inp, out)
    scale = inp["rho_a"] * inp["a"].sum() + inp["rho_b"] * inp["b"].sum()
    return bool(np.isfinite(gap) and 0 <= gap <= ABS_TOL + REL_TOL * scale)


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
