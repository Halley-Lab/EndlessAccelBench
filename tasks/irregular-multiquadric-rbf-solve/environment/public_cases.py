"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

"""Multi-output inverse multiquadric RBF solve: generators and reference-free certificate."""

import numpy as np
from scipy.spatial.distance import cdist

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("center_graded", "multicluster_irregular")


def worked_sample():
    """Exact 2x2 Pythagorean sample matching `instruction.md`."""
    inp = {
        "x": np.array([0.0, 3.0], dtype=np.float64),
        "g": np.array([2.0, 2.0], dtype=np.float64),
        "d": np.array([0.5, 0.5], dtype=np.float64),
        "h": 4.0,
        "Y": np.array([[1.4, 0.6], [1.4, -0.6]], dtype=np.float64),
    }
    expected_out = {
        "X": np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64),
    }
    return inp, expected_out


def _make_coulomb_instance(seed, n, m, regime, d_scale):
    """Build public and OOD cases with the same finite float64 inputs.

    Each site has one scalar coordinate on the real line. The vectors x, g
    and d have shape (n,), with no assumption of sorted, bounded or distinct
    coordinates. Weights g, ridge entries d and scalar h are positive.
    Each Y[i, :] holds m right-hand sides for site i. A joint permutation
    of x, g, d and Y permutes the rows of X in exactly the same way.
    """
    rng = np.random.default_rng(seed)
    if regime == "center_graded":
        u = np.linspace(-1.0, 1.0, n, dtype=np.float64)
        grade = float(rng.uniform(2.0, 2.5))
        # The grading map has zero derivative at u=0, clustering sites near x=0.5.
        s = np.sign(u) * (np.abs(u) ** grade)
        x = 0.5 * (s + 1.0) + rng.uniform(-0.15 / n, 0.15 / n, size=n)
        phase = float(rng.uniform(0.0, np.pi))
        g = (
            0.75
            + 0.55 * (np.sin(2.5 * np.pi * x + phase) ** 2)
            + 0.35 * np.exp(-7.0 * np.minimum(x, 1.0 - x))
        )
        h = float(rng.uniform(0.70, 0.95) / n)
    elif regime == "multicluster_irregular":
        n_cl = int(rng.integers(4, 7))
        centers = np.linspace(0.06, 0.94, n_cl) + rng.uniform(-0.025, 0.025, size=n_cl)
        probs = rng.dirichlet(np.full(n_cl, 2.5))
        counts = rng.multinomial(n, probs)
        widths = rng.uniform(0.015, 0.048, size=n_cl)
        xs = []
        gs = []
        for c, w, cnt in zip(centers, widths, counts):
            if cnt == 0:
                continue
            loc = c + w * rng.standard_normal(cnt)
            xs.append(loc)
            amp = float(rng.uniform(0.6, 1.9))
            gs.append(amp * (1.0 + 0.25 * np.cos(12.0 * (loc - c))))
        x = np.concatenate(xs)
        g = np.concatenate(gs)
        h = float(rng.uniform(0.65, 0.95) / n)

    else:
        raise ValueError(f"Unknown timing group {regime!r}")

    # Shuffle coordinates and weights together. Draw d and Y in this new
    # site order so that row i always belongs to the same site.
    perm = rng.permutation(n)
    x = np.ascontiguousarray(x[perm], dtype=np.float64)
    g = np.ascontiguousarray(g[perm], dtype=np.float64)
    diag_k = (g * g) / (n * h)
    d = np.ascontiguousarray(diag_k * (d_scale * rng.uniform(0.8, 1.5, size=n)), dtype=np.float64)
    Y = np.ascontiguousarray(rng.standard_normal((n, m)), dtype=np.float64)
    if x.shape != (n,) or g.shape != (n,) or d.shape != (n,) or Y.shape != (n, m):
        raise ValueError("Expected one coordinate, weight, ridge and m RHS values per site")
    if not all(np.isfinite(a).all() for a in (x, g, d, Y)) or not np.isfinite(h):
        raise ValueError("All site data must be finite")
    if not (
        1e-6 <= h <= 10
        and np.all((1e-6 <= g) & (g <= 10))
        and np.all((1e-6 <= d) & (d <= 10))
    ):
        raise ValueError("Smoothing length, weights and ridge entries must lie in [1e-6, 10]")
    return {"x": x, "g": g, "d": d, "h": h, "Y": Y}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((640, 24), (1024, 36), (1536, 48))
    n_base, m_rhs = specs[scale]
    n = n_base + int(np.random.default_rng(seed + 11 + scale * 37).integers(0, 32))
    return _make_coulomb_instance(seed + scale * 89, n=n, m=m_rhs, regime=group, d_scale=1.0e-3)




def _scaled_kernel(xi, xj, h, inv_n):
    """Evaluate 1 / (n * hypot(xi - xj, h)) without rescaling site weights."""
    exponent = np.frexp(np.maximum(np.maximum(np.abs(xi), np.abs(xj.T)), h))[1]
    delta = np.ldexp(xi, -exponent) - np.ldexp(xj.T, -exponent)
    radius = np.hypot(delta, np.ldexp(h, -exponent))
    # Coincident sites have radius h even if their coordinates dwarf h.
    hm, he = np.frexp(h)
    same = xi == xj.T
    return np.ldexp(inv_n / np.where(same, hm, radius), -np.where(same, he, exponent))


def _kernel_block(xi, xj, h, inv_n, extreme):
    if extreme:
        return _scaled_kernel(xi, xj, h, inv_n)
    blk = cdist(xi, xj, "sqeuclidean")
    blk += h * h
    np.sqrt(blk, out=blk)
    np.divide(inv_n, blk, out=blk)
    return blk


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict) or set(out.keys()) != {"X"}:
        return False
    X = out["X"]
    Y = inp["Y"]
    if (
        not isinstance(X, np.ndarray)
        # asarray preserves plain ndarrays, including views, but strips subclasses.
        or np.asarray(X) is not X
        or X.dtype != np.float64
        or X.shape != Y.shape
    ):
        return False
    if not bool(np.all(np.isfinite(X))):
        return False

    x = inp["x"]
    g = inp["g"]
    d = inp["d"]
    h = float(inp["h"])
    n = x.size
    inv_n = 1.0 / n
    # Leave a margin for squaring distances and h in float64.
    extreme = h < 1e-150 or h > 1e150 or np.max(np.abs(x)) > 1e150

    # Scale columns independently before applying A. A single large column
    # must not hide a failure in a much smaller one.
    scales = np.maximum(1.0, np.max(np.abs(Y), axis=0))
    # A >= min(d) I implies min(d) ||X_j||_2 <= ||Y_j||_2 + ||R_j||_2.
    # Leave generous slack for the tolerance and reject impossible columns
    # before multiplying a finite but enormous candidate by the weights.
    limit = (2.0 * float(np.sqrt(n))) / float(np.min(d))
    if np.any(np.max(np.abs(X), axis=0) / scales > limit):
        return False
    largest = float(np.max(scales))
    if largest > 1e150:
        X = X / scales
        Y = Y / scales

    gx = g[:, None] * X
    kx = np.zeros_like(X)
    bs = 256
    for i0 in range(0, n, bs):
        i1 = min(n, i0 + bs)
        xi = x[i0:i1, None]
        blk = _kernel_block(xi, xi, h, inv_n, extreme)
        kx[i0:i1] += blk @ gx[i0:i1]
        for j0 in range(0, i0, bs):
            j1 = j0 + bs
            blk = _kernel_block(xi, x[j0:j1, None], h, inv_n, extreme)
            kx[i0:i1] += blk @ gx[j0:j1]
            kx[j0:j1] += blk.T @ gx[i0:i1]

    if extreme:
        # A final product smaller than half the least float64 subnormal
        # rounds to zero. Avoid an underflow trap without zeroing g or gx.
        gm, ge = np.frexp(g[:, None])
        km, ke = np.frexp(kx)
        exponent = ge + ke
        kx = np.ldexp(gm * km, exponent, out=np.zeros_like(kx), where=exponent >= -1074)
    else:
        kx *= g[:, None]
    ax = d[:, None] * X + kx
    resid = ax - Y
    col_y = np.linalg.norm(Y, axis=0)
    col_r = np.linalg.norm(resid, axis=0)
    col_rel = float(np.max(col_r / np.maximum(col_y, 1e-30)))
    if largest > 1e150:
        # Restore the original relative column weights in the Frobenius norm.
        weights = scales / largest
        col_y *= weights
        col_r *= weights
    frob_rel = float(np.linalg.norm(col_r)) / max(float(np.linalg.norm(col_y)), 1e-30)
    return bool(np.isfinite(frob_rel) and np.isfinite(col_rel) and frob_rel <= 1e-10 and col_rel <= 2e-10)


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
