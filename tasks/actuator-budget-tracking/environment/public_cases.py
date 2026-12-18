"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

"""Robot tracking across a family of quadratic actuator effort limits."""

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIMING_GROUPS = ("short-sweep", "long-sweep")
TIME_LIMIT_S = 30.0


def _profile(rng, grid, basis, low, high):
    d = len(basis)
    scale = rng.uniform(low, high, d)
    frequency = rng.uniform(0.02, 0.11, d)
    phase = rng.uniform(-np.pi, np.pi, d)
    axes = np.linalg.qr(basis + 0.24 * rng.normal(size=(d, d)))[0]
    values = scale * (1 + 0.16 * np.sin(grid * frequency + phase))
    return (axes * values[:, None, :]) @ axes.T


def _effort(blocks, x):
    # x may be either a single path or a stack of paths.
    u = np.zeros_like(x)
    for lag, block in enumerate(blocks):
        past = x[..., :x.shape[-2] - lag, :]
        u[..., lag:, :] += np.einsum("tij,...tj->...ti", block[lag:], past)
    return u


def _instance(rng, t, d, count, max_mass, min_stiffness, spread, min_ratio):
    grid = np.arange(1, t + 1)[:, None]
    basis = np.linalg.qr(rng.standard_normal((d, d)))[0]
    mass = _profile(rng, grid, basis, 0.75, max_mass)
    drag = _profile(rng, grid, basis, 0.13, 0.28)
    spring = _profile(rng, grid, basis, min_stiffness, 0.20)
    blocks = np.stack((mass, -2 * mass + drag + spring, mass - drag))

    amplitude = rng.uniform(0.5, 1.7, (1, d))
    omega = rng.uniform(0.12, 0.52, (1, d))
    phase = rng.uniform(-np.pi, np.pi, (1, d))
    target = (1 - np.exp(-grid / 4)) * (
        amplitude * np.sin(grid * omega + phase)
        + 0.24 * np.cos(1.45 * grid * omega - 0.5 * phase)
    ) + 0.022 * rng.standard_normal((t, d))
    q = rng.uniform(1.0, 3.0, (t, d))
    q[-1] *= 4
    p = rng.uniform(0.045, 0.16, (t, d))
    w = np.exp(rng.uniform(-spread, spread, (t, d)))

    # Use the reference motion itself to scale budgets. No optimum is generated.
    nominal = np.sum(w * _effort(blocks, target) ** 2)
    ratios = np.geomspace(min_ratio, 1.25, count)
    budgets = nominal * ratios * rng.uniform(0.93, 1.07, count)
    rng.shuffle(budgets)
    return {"blocks": blocks, "target": target, "q": q, "p": p, "w": w, "budgets": budgets}


def worked_sample():
    blocks = np.zeros((3, 3, 1, 1))
    blocks[0] = 1.0
    inp = {
        "blocks": blocks,
        "target": np.array([[4.0], [0.0], [0.0]]),
        "q": np.ones((3, 1)),
        "p": np.ones((3, 1)),
        "w": np.ones((3, 1)),
        "budgets": np.array([1.0, 9.0]),
    }
    paths = np.array([[[1.0], [0.0], [0.0]], [[2.0], [0.0], [0.0]]])
    return inp, (paths, np.array([2.0, 0.0]))


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    if group == "short-sweep":
        dims = ((44, 3, 48), (52, 4, 64), (64, 4, 80))[index]
    else:
        dims = ((72, 4, 96), (68, 5, 112), (72, 5, 128))[index]
    return _instance(rng, *dims, 1.55, 0.055, 0.5, 0.007)




def verify(inp, out, ref_out):
    if not isinstance(out, tuple) or len(out) != 2:
        return False
    if not all(isinstance(v, np.ndarray) for v in out):
        return False
    x, lam = map(np.asarray, out)
    r, caps = inp["target"], inp["budgets"]
    if x.shape != (len(caps),) + r.shape or lam.shape != caps.shape:
        return False
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (x, lam)):
        return False
    if np.any(lam < 0):
        return False

    # Evaluate the original stencil and its transpose without forming the
    # normal equations. Check every budget separately, including slack ones.
    blocks = inp["blocks"]
    u = _effort(blocks, x)
    energy = np.sum(inp["w"] * u * u, axis=(1, 2))
    if not np.all(energy - caps <= 2e-10 * caps):
        return False
    if not np.all(np.abs(lam * (energy - caps)) <= 2e-9):
        return False
    weighted = (inp["p"] + lam[:, None, None] * inp["w"]) * u
    grad = inp["q"] * (x - r)
    for lag, block in enumerate(blocks):
        grad[:, :len(r) - lag] += np.einsum("tij,bti->btj", block[lag:], weighted[:, lag:])
    return bool(np.all(np.linalg.norm(grad, axis=(1, 2)) <= 2e-9))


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
