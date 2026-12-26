"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

"""Verifier & 2-regime x 3-scale curvilinear EIT PDE generator (`tests/task.py`)."""

import math
import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import splu

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 25.0
TIMING_GROUPS = ("moderate_contrast", "anisotropic_high_contrast")


def worked_sample():
    """Exact 2x2-cell worked sample from `instruction.md` (verified automatically by `eab check`)."""
    fu = np.array([0, 1, 0, 2], dtype=np.int32)
    fv = np.array([2, 3, 1, 3], dtype=np.int32)
    rows = np.concatenate([np.arange(4, dtype=np.int32), np.arange(4, dtype=np.int32)])
    cols = np.concatenate([fu, fv])
    vals = np.concatenate([-np.ones(4, dtype=np.float64), np.ones(4, dtype=np.float64)])
    D = csc_matrix((vals, (rows, cols)), shape=(4, 4))
    M = csc_matrix((np.ones(2, dtype=np.float64), ([0, 1], [0, 3])), shape=(2, 4))
    B = np.array([[1.0], [0.0], [0.0], [-1.0]], dtype=np.float64)
    Y = np.array([[4.0 / 9.0], [-4.0 / 9.0]], dtype=np.float64)
    inp = {
        "nx": 2,
        "ny": 2,
        "D": D,
        "w_face": np.ones(4, dtype=np.float64),
        "g_bnd": np.full(4, 0.25, dtype=np.float64),
        "Phi": np.ones((4, 1), dtype=np.float64),
        "B": B,
        "M": M,
        "Y": Y,
        "L_reg": np.ones((1, 1), dtype=np.float64),
        "lam": 0.1,
        "W": np.ones((1, 1), dtype=np.float64),
    }
    h_scalar = 2048.0 / 6561.0 + 0.1
    expected_out = {
        "theta": np.zeros(1, dtype=np.float64),
        "Z": np.array([[1.0 / h_scalar]], dtype=np.float64),
        "pred_Y": Y.copy(),
    }
    return inp, expected_out


def build_eit_instance(seed, nx, ny, p_side, n_elec, q_probes, distortion, contrast, aniso=1.0, lam=0.08):
    rng = np.random.default_rng(seed)
    n_cells = nx * ny

    # Non-uniform curvilinear cell centers in [-1, 1]^2 (destroys constant-stencil FFT/DST separability)
    xs_1d = np.linspace(-1.0, 1.0, nx)
    ys_1d = np.linspace(-1.0, 1.0, ny)
    gx, gy = np.meshgrid(xs_1d, ys_1d, indexing="ij")
    cx = gx + distortion * np.sin(np.pi * gx) * np.cos(0.5 * np.pi * gy)
    cy = gy + distortion * np.cos(0.5 * np.pi * gx) * np.sin(np.pi * gy)

    # Horizontal and vertical interior finite-volume faces
    idx = np.arange(n_cells, dtype=np.int32).reshape(nx, ny)
    u_h = idx[:-1, :].ravel()
    v_h = idx[1:, :].ravel()
    u_v = idx[:, :-1].ravel()
    v_v = idx[:, 1:].ravel()
    n_h = int(u_h.size)
    f_u = np.concatenate([u_h, u_v])
    f_v = np.concatenate([v_h, v_v])
    n_faces = int(f_u.size)

    rows = np.concatenate([np.arange(n_faces, dtype=np.int32), np.arange(n_faces, dtype=np.int32)])
    cols = np.concatenate([f_u, f_v])
    vals = np.concatenate([-np.ones(n_faces, dtype=np.float64), np.ones(n_faces, dtype=np.float64)])
    D = csc_matrix((vals, (rows, cols)), shape=(n_faces, n_cells))

    # Anisotropic metric face weights from curvilinear coordinates + positive heterogeneity
    cx_flat = cx.ravel()
    cy_flat = cy.ravel()
    dx = cx_flat[f_v] - cx_flat[f_u]
    dy = cy_flat[f_v] - cy_flat[f_u]
    dist2 = dx * dx + dy * dy + 1e-6
    h_ref = 2.0 / max(nx, ny)
    w_face = (h_ref * h_ref / dist2) * rng.uniform(0.85, 1.15, size=n_faces)
    if aniso != 1.0:
        w_face[:n_h] *= aniso
        w_face[n_h:] /= np.sqrt(aniso)

    # Boundary cells & Robin electrode conductance
    bnd_mask = np.zeros((nx, ny), dtype=bool)
    bnd_mask[0, :] = True
    bnd_mask[-1, :] = True
    bnd_mask[:, 0] = True
    bnd_mask[:, -1] = True
    bnd_cells = np.flatnonzero(bnd_mask.ravel())
    g_bnd = np.zeros(n_cells, dtype=np.float64)
    g_bnd[bnd_cells] = rng.uniform(0.15, 0.35, size=bnd_cells.size)

    # Smooth Gaussian RBF log-conductivity basis Phi in R^{F x P}
    p_dim = p_side * p_side
    bx, by = np.meshgrid(
        np.linspace(-0.78, 0.78, p_side),
        np.linspace(-0.78, 0.78, p_side),
        indexing="ij",
    )
    fx = 0.5 * (cx_flat[f_u] + cx_flat[f_v])[:, None]
    fy = 0.5 * (cy_flat[f_u] + cy_flat[f_v])[:, None]
    width2 = (1.35 / max(2, p_side - 1)) ** 2
    Phi = np.exp(-((fx - bx.ravel()[None, :]) ** 2 + (fy - by.ravel()[None, :]) ** 2) / (2.0 * width2))
    Phi = Phi / (np.sum(Phi, axis=1, keepdims=True) + 1e-12)

    # Boundary electrodes distributed around perimeter
    elec_idx = bnd_cells[np.linspace(0, bnd_cells.size - 1, n_elec, dtype=np.int32)]
    M_rows = np.arange(n_elec, dtype=np.int32)
    M = csc_matrix((np.ones(n_elec, dtype=np.float64), (M_rows, elec_idx)), shape=(n_elec, n_cells))

    # Trigonometric & dipole current drive patterns B in R^{N x K} (K = n_elec - 2)
    k_pat = max(6, n_elec - 2)
    angles = np.linspace(0.0, 2.0 * np.pi, n_elec, endpoint=False)
    pat_e = np.zeros((n_elec, k_pat), dtype=np.float64)
    for k in range(k_pat):
        mode = (k // 2) + 1
        vec = np.cos(mode * angles) if (k % 2 == 0) else np.sin(mode * angles)
        vec = vec - np.mean(vec)
        pat_e[:, k] = vec / (np.linalg.norm(vec) + 1e-12)
    B = np.zeros((n_cells, k_pat), dtype=np.float64)
    B[elec_idx, :] = pat_e * 2.5

    # Ground-truth inclusion conductivity & synthetic low-noise measurements Y
    theta_true = rng.normal(0.0, contrast, size=p_dim)
    c_true = w_face * np.exp(Phi @ theta_true)
    A_true = (D.T @ diags(c_true, 0, format="csc") @ D + diags(g_bnd, 0, format="csc")).tocsc()
    U_true = splu(A_true).solve(B)
    Y = (M @ U_true) + rng.normal(0.0, 1e-3, size=(n_elec, k_pat))

    # SPD spatial smoothness prior L_reg on P parameters
    p_idx = np.arange(p_dim, dtype=np.int32).reshape(p_side, p_side)
    L_reg = np.eye(p_dim, dtype=np.float64) * 1.25
    for a_arr, b_arr in ((p_idx[:-1, :].ravel(), p_idx[1:, :].ravel()), (p_idx[:, :-1].ravel(), p_idx[:, 1:].ravel())):
        for ia, ib in zip(a_arr, b_arr):
            L_reg[ia, ia] += 0.5
            L_reg[ib, ib] += 0.5
            L_reg[ia, ib] -= 0.5
            L_reg[ib, ia] -= 0.5

    W = rng.standard_normal((p_dim, q_probes))
    W = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)

    return {
        "nx": int(nx),
        "ny": int(ny),
        "D": D,
        "w_face": w_face,
        "g_bnd": g_bnd,
        "Phi": Phi,
        "B": B,
        "M": M,
        "Y": Y,
        "L_reg": L_reg,
        "lam": float(lam),
        "W": W,
    }


def generate_group(seed, group, case_idx):
    """Public cases: 2 physical regimes x 3 progressive mesh & parameter scales (small, medium, large)."""
    scale = min(max(int(case_idx), 0), 2)
    specs = {
        "moderate_contrast": (
            (16, 16, 5, 10, 4, 0.08, 0.24, 1.0, 0.08),
            (22, 22, 6, 12, 5, 0.10, 0.27, 1.0, 0.08),
            (30, 28, 7, 14, 6, 0.11, 0.30, 1.0, 0.08),
        ),
        "anisotropic_high_contrast": (
            (18, 16, 5, 10, 4, 0.11, 0.32, 1.7, 0.07),
            (24, 20, 6, 12, 5, 0.13, 0.35, 1.8, 0.07),
            (32, 26, 7, 14, 6, 0.15, 0.38, 1.9, 0.06),
        ),
    }
    nx, ny, ps, ne, qp, dist, ctr, aniso, lam = specs[group][scale]
    return build_eit_instance(seed + scale * 83, nx, ny, ps, ne, qp, dist, ctr, aniso=aniso, lam=lam)




def _within(residual, tolerance):
    return math.isfinite(residual) and math.isfinite(tolerance) and residual <= tolerance


def _within_fro(diff, limit):
    if not (math.isfinite(limit) and limit >= 0.0 and np.all(np.isfinite(diff))):
        return False
    scale = float(np.max(np.abs(diff))) if diff.size else 0.0
    if not _within(scale, limit):
        return False
    if scale == 0.0:
        return True
    rel_norm = float(np.linalg.norm(diff / scale))
    return math.isfinite(rel_norm) and rel_norm > 0.0 and _within(scale, limit / rel_norm)


def verify(inp, out, ref_out):
    """Reference-free nonlinear PDE-adjoint KKT stationarity & exact second-order Hessian probe certificate."""
    _ = ref_out
    if not isinstance(out, dict):
        return False
    for key in ("theta", "Z", "pred_Y"):
        arr = out.get(key)
        if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or np.ma.isMaskedArray(arr):
            return False

    D = inp["D"]
    w_face = inp["w_face"]
    g_bnd = inp["g_bnd"]
    Phi = inp["Phi"]
    B = inp["B"]
    M = inp["M"]
    Y = inp["Y"]
    lam_L = float(inp["lam"]) * inp["L_reg"]
    W = inp["W"]

    p_dim = Phi.shape[1]
    q_cols = W.shape[1]
    theta = np.asarray(out["theta"])
    Z = np.asarray(out["Z"])
    pred_Y = np.asarray(out["pred_Y"])

    if theta.shape != (p_dim,) or Z.shape != (p_dim, q_cols) or pred_Y.shape != Y.shape:
        return False
    if not (np.all(np.isfinite(theta)) and np.all(np.isfinite(Z)) and np.all(np.isfinite(pred_Y))):
        return False
    if float(np.max(np.abs(theta))) > 25.0 or float(np.max(np.abs(Z))) > 1e100 or float(np.max(np.abs(pred_Y))) > 1e100:
        return False

    # 1. Exact forward & adjoint PDE solve at candidate theta* (single sparse LU factorization!)
    c_face = w_face * np.exp(Phi @ theta)
    A = (D.T @ diags(c_face, 0, format="csc") @ D + diags(g_bnd, 0, format="csc")).tocsc()
    lu = splu(A)
    U = lu.solve(B)
    MU = M @ U

    # Electrode forward prediction consistency
    y_scale = float(np.linalg.norm(MU)) + 1e-12
    if not _within_fro(pred_Y - MU, 1e-9 * y_scale):
        return False

    R = MU - Y
    Lam = lu.solve(M.T @ R)
    GU = D @ U
    GL = D @ Lam
    s1 = np.sum(GU * GL, axis=1)
    grad = -(Phi.T @ (c_face * s1)) + (lam_L @ theta)

    # Reference gradient scale at theta = 0
    A0 = (D.T @ diags(w_face, 0, format="csc") @ D + diags(g_bnd, 0, format="csc")).tocsc()
    lu0 = splu(A0)
    U0 = lu0.solve(B)
    R0 = (M @ U0) - Y
    Lam0 = lu0.solve(M.T @ R0)
    grad0 = -(Phi.T @ (w_face * np.sum((D @ U0) * (D @ Lam0), axis=1)))
    g_scale = float(np.max(np.abs(grad0))) + 1.0

    # 2. First-order nonlinear PDE-constrained KKT stationarity
    if not _within(np.max(np.abs(grad)), 1e-8 * g_scale):
        return False

    # Objective descent sanity: J(theta*) must not exceed J(0)
    obj_star = 0.5 * float(np.sum(R * R)) + 0.5 * float(theta @ (lam_L @ theta))
    obj_zero = 0.5 * float(np.sum(R0 * R0))
    if not _within(obj_star, obj_zero + 1e-10):
        return False

    # 3. Exact second-order PDE-adjoint Hessian residual ||nabla^2 J(theta*) Z - W||_F <= 1e-7 ||W||_F
    HZ = np.empty(Z.shape, dtype=np.float64)
    for j in range(q_cols):
        vj = Z[:, j]
        xi = Phi @ vj
        c_xi = c_face * xi
        dU = lu.solve(-(D.T @ (c_xi[:, None] * GU)))
        GdU = D @ dU
        dL = lu.solve((M.T @ (M @ dU)) - (D.T @ (c_xi[:, None] * GL)))
        GdL = D @ dL
        ds1 = np.sum(GdU * GL + GU * GdL, axis=1)
        HZ[:, j] = -(Phi.T @ (c_face * (xi * s1 + ds1))) + (lam_L @ vj)

    if not np.all(np.isfinite(HZ)):
        return False
    w_scale = float(np.linalg.norm(W)) + 1e-12
    if not _within_fro(HZ - W, 1e-7 * w_scale):
        return False

    # Positive curvature check along probe columns Z^T H Z > 0 (overflow-safe sign via column scaling)
    z_scale = np.maximum(np.max(np.abs(Z), axis=0), 1.0)
    hz_scale = np.maximum(np.max(np.abs(HZ), axis=0), 1.0)
    quad = np.sum((Z / z_scale) * (HZ / hz_scale), axis=0)
    return bool(np.all(np.isfinite(quad)) and np.all(quad > 0.0))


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
