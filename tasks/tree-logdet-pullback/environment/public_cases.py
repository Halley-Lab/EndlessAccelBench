"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

"""Block-tree log determinant: generators and reference-independent certificate."""

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 5
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("branching", "spine")


def _instance(rng, n, rank, group, anchor):
    # Each new node joins one earlier node. Then discard the construction order.
    child = np.arange(1, n)
    parent = rng.integers(0, child)
    if group == "spine":
        length = int(rng.uniform(0.48, 0.87) * n)
        parent[:length] = child[:length] - 1
    edges = rng.permutation(n)[np.column_stack((parent, child))]
    reverse = rng.random(n - 1) < 0.5
    edges[reverse] = edges[reverse, ::-1]
    rng.shuffle(edges)
    i, j = edges.T

    # Positive anchors plus anisotropic energies (x_i - R x_j)' W (x_i - R x_j).
    F = np.clip(rng.standard_normal((n, 3, 2)), -4.0, 4.0)
    D = anchor * (np.eye(3) + 0.20 * (F @ F.swapaxes(1, 2)))
    basis = np.linalg.qr(rng.standard_normal((n - 1, 3, 3)))[0]
    weights = np.exp(rng.uniform(-2.0, 1.4, (n - 1, 1, 3)))
    W = (basis * weights) @ basis.swapaxes(1, 2)
    R = np.linalg.qr(rng.standard_normal((n - 1, 3, 3)))[0]
    B = -(W @ R)
    np.add.at(D, i, W)
    np.add.at(D, j, -(R.swapaxes(1, 2) @ B))
    D = 0.5 * (D + D.swapaxes(1, 2))

    U = rng.standard_normal((3 * n, rank))
    U *= rng.uniform(0.3, 2.7, rank) / np.linalg.norm(U, axis=0)
    return {"D": D, "B": B, "edges": edges, "U": U}


def worked_sample():
    eye = np.eye(3)
    u = np.eye(6, 1)
    inp = dict(D=np.stack((2*eye, 2*eye)), B=-eye[None],
               edges=np.array([[0, 1]]), U=u)
    out = dict(logdet=float(np.log(45)),
               diag=np.array([np.diag([2/5, 2/3, 2/3]), np.diag([3/5, 2/3, 2/3])]),
               cross=np.diag([2/5, 2/3, 2/3])[None],
               response=np.array([[4/5, 0., 0., 2/5, 0., 0.]]).T)
    return inp, out


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    size = (900, 2400, 5000)[index % 3]
    return _instance(rng, int(rng.integers(size, size + 200)), int(rng.integers(5, 11)),
                     group, rng.uniform(0.20, 0.50))




def _within(a, b):
    # The scale is fixed by the input entry, not by the candidate or a large hub.
    return np.all(np.abs(a - b) <= 1e-10 * np.maximum(1.0, np.abs(b)))


def _symmetric(a):
    return np.max(np.abs(a - a.swapaxes(-1, -2))) <= 1e-11


def _spd_logdet(a):
    # Keep certificate inversion well away from singularity.
    w = np.linalg.eigvalsh(a)
    if not (np.min(w) > 1e-6 and np.max(w) < 50.0):
        raise ValueError("invalid certificate spectrum")
    return np.log(w).sum(axis=-1)


def _certify(inp, out):
    D, B, U = inp["D"], inp["B"], inp["U"]
    n, r = len(D), U.shape[1]
    i, j = inp["edges"].T
    shapes = {"diag": (n, 3, 3), "cross": (n - 1, 3, 3), "response": U.shape}
    if not isinstance(out, dict) or set(out) != set(shapes) | {"logdet"}:
        return False
    ell = out["logdet"]
    if not isinstance(ell, (float, np.float64)) or not abs(ell) < 1e5:
        return False
    for key, shape in shapes.items():
        a = out[key]
        if not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != np.float64:
            return False
        if not np.all(np.abs(np.asarray(a)) < 1e5):
            return False

    # Q X = U (I - U' X) checks the action of the full inverse on all columns.
    X = 0.5 * np.asarray(out["response"])
    T = np.eye(r) - U.T @ X
    Z = X.reshape(n, 3, r)
    QX = D @ Z
    np.add.at(QX, i, B @ Z[j])
    np.add.at(QX, j, B.swapaxes(1, 2) @ Z[i])
    if not np.max(np.abs(QX.reshape(3 * n, r) - U @ T)) <= 1e-11:
        return False
    G = np.asarray(out["diag"])
    if not (_symmetric(T) and _symmetric(G)):
        return False
    T = 0.5 * (T + T.T)
    log_t = _spd_logdet(T)

    # Undo the dense observations only on the requested blocks. The resulting
    # node and edge marginals should be the selected blocks of Q^{-1}.
    L = np.linalg.cholesky(T)
    Y = np.linalg.solve(L, X.T).T.reshape(n, 3, r)
    S = 0.5 * (G + G.swapaxes(1, 2)) + Y @ Y.swapaxes(1, 2)
    H = 0.5 * np.asarray(out["cross"]) + Y[i] @ Y[j].swapaxes(1, 2)
    C = np.empty((n - 1, 6, 6))
    C[:, :3, :3], C[:, 3:, 3:] = S[i], S[j]
    C[:, :3, 3:], C[:, 3:, :3] = H, H.swapaxes(1, 2)

    # Reassemble the tree precision by edge cliques minus repeated separators.
    repeats = np.bincount(inp["edges"].ravel(), minlength=n) - 1
    log_s, log_c = _spd_logdet(S), _spd_logdet(C)
    expected = repeats @ log_s - log_c.sum() - log_t
    if not abs(ell - expected) <= 5e-9:
        return False
    precision = np.linalg.inv(C)
    diag = -repeats[:, None, None] * np.linalg.inv(S)
    np.add.at(diag, i, precision[:, :3, :3])
    np.add.at(diag, j, precision[:, 3:, 3:])
    return bool(_within(diag, D) and _within(precision[:, :3, 3:], B))


def verify(inp, out, ref_out):
    try:
        return _certify(inp, out)
    except (ArithmeticError, TypeError, ValueError, np.linalg.LinAlgError):
        return False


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
