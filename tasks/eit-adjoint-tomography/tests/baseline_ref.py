"""Proposer's clean 1.00x baseline for 2D Nonlinear PDE-Constrained EIT Inversion (`environment/baseline.py`).

Solves the nonlinear MAP conductivity inversion J(theta) = 0.5 ||M U(theta) - Y||_F^2 + 0.5 * lam * theta^T L_reg theta
subject to the curvilinear finite-volume elliptic PDE A(theta) U(theta) = B via exact PDE-adjoint Eisenstat-Walker Newton-CG
with precomputed static CSC sparsity assembly (reusing one sparse LU factorization of A(theta) per outer step across all K
injection patterns), followed by exact multi-RHS sparse-LU sensitivity assembly of nabla^2 J(theta*) for Z* = H^{-1} W.
"""

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu


def build_csc_template(D, g_bnd):
    n_cells = int(g_bnd.size)
    coo = D.tocoo()
    order = np.lexsort((coo.col, coo.row))
    cols_2 = coo.col[order]
    fu = cols_2[0::2].astype(np.int64)
    fv = cols_2[1::2].astype(np.int64)
    n_faces = int(fu.size)
    diag_idx = np.arange(n_cells, dtype=np.int64)

    rows = np.concatenate([fu, fv, fu, fv, diag_idx])
    cols = np.concatenate([fu, fv, fv, fu, diag_idx])
    uk, inv = np.unique(rows * n_cells + cols, return_inverse=True)
    n_nnz = int(uk.size)

    indptr = np.zeros(n_cells + 1, dtype=np.int32)
    np.add.at(indptr, (uk // n_cells) + 1, 1)
    indptr = np.cumsum(indptr, dtype=np.int32)
    indices = (uk % n_cells).astype(np.int32)

    face_idx = np.tile(np.arange(n_faces, dtype=np.int64), 4)
    signs = np.concatenate([
        np.ones(2 * n_faces, dtype=np.float64),
        -np.ones(2 * n_faces, dtype=np.float64),
    ])
    inv_faces = inv[: 4 * n_faces]
    g_base = np.zeros(n_nnz, dtype=np.float64)
    g_base[inv[4 * n_faces :]] = g_bnd
    return n_cells, n_nnz, indices, indptr, inv_faces, face_idx, signs, g_base


def eval_state_and_grad(tpl, Dc, Mc, Mt, Phi, Pt, w_face, B, Y, lam_L, theta):
    n_cells, n_nnz, indices, indptr, inv_faces, face_idx, signs, g_base = tpl
    c_face = w_face * np.exp(Phi @ theta)
    vals = np.bincount(inv_faces, weights=c_face[face_idx] * signs, minlength=n_nnz) + g_base
    lu = splu(csc_matrix((vals, indices, indptr), shape=(n_cells, n_cells), copy=False))
    U = lu.solve(B)
    MU = Mc @ U
    R = MU - Y
    Lam = lu.solve(Mt @ R)
    GU = Dc @ U
    GL = Dc @ Lam
    s1 = np.einsum("fk,fk->f", GU, GL)
    obj = 0.5 * float(np.sum(R * R)) + 0.5 * float(theta @ (lam_L @ theta))
    grad = -(Pt @ (c_face * s1)) + (lam_L @ theta)
    return obj, grad, lu, c_face, MU, GU, GL, s1


def newton_cg_step(Dc, Dt, Mc, Mt, Phi, Pt, lam_L, lu, c_face, GU, GL, s1, grad, eta):
    p_dim = grad.size
    x = np.zeros(p_dim, dtype=np.float64)
    r = -grad
    p = r.copy()
    rs = float(r @ r)
    tgt2 = (eta * eta) * (rs + 1e-60)
    for _ in range(p_dim + 2):
        xi = Phi @ p
        cx = c_face * xi
        dU = lu.solve(np.asfortranarray(-(Dt @ (cx[:, None] * GU))))
        GdU = Dc @ dU
        dL = lu.solve(np.asfortranarray((Mt @ (Mc @ dU)) - (Dt @ (cx[:, None] * GL))))
        GdL = Dc @ dL
        ds1 = np.einsum("fk,fk->f", GdU, GL) + np.einsum("fk,fk->f", GU, GdL)
        Ap = -(Pt @ (c_face * (xi * s1 + ds1))) + (lam_L @ p)
        pAp = float(p @ Ap)
        if pAp <= 1e-30:
            break
        alpha = rs / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = float(r @ r)
        if rs_new <= tgt2:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    return x


def solve(inp):
    D = inp["D"]
    w_face = np.asarray(inp["w_face"], dtype=np.float64)
    g_bnd = np.asarray(inp["g_bnd"], dtype=np.float64)
    Phi = np.asarray(inp["Phi"], dtype=np.float64)
    B = np.asfortranarray(inp["B"], dtype=np.float64)
    M = inp["M"]
    Y = np.asarray(inp["Y"], dtype=np.float64)
    lam_L = float(inp["lam"]) * np.asarray(inp["L_reg"], dtype=np.float64)
    W = np.asarray(inp["W"], dtype=np.float64)

    Dc = D.tocsr()
    Dt = D.T.tocsr()
    Mc = M.tocsr()
    Mt = M.T.tocsr()
    Pt = np.ascontiguousarray(Phi.T)
    tpl = build_csc_template(D, g_bnd)

    n_faces, p_dim = Phi.shape
    n_cells, k_pat = B.shape
    n_elec = M.shape[0]
    theta = np.zeros(p_dim, dtype=np.float64)

    obj, grad, lu, c_face, MU, GU, GL, s1 = eval_state_and_grad(
        tpl, Dc, Mc, Mt, Phi, Pt, w_face, B, Y, lam_L, theta
    )
    g0_inf = float(np.max(np.abs(grad))) + 1.0
    g_prev = g0_inf

    for it in range(30):
        gnorm = float(np.max(np.abs(grad)))
        if gnorm <= 1e-10 * g0_inf:
            break
        eta = 0.1 if it == 0 else min(0.1, max(1e-12, 0.1 * (gnorm / g_prev)))
        step = newton_cg_step(Dc, Dt, Mc, Mt, Phi, Pt, lam_L, lu, c_face, GU, GL, s1, grad, eta)
        slope = float(grad @ step)
        if not np.isfinite(slope) or slope >= 0.0:
            step = -grad
            slope = -float(grad @ grad)

        alpha = 1.0
        accepted = False
        for _ in range(18):
            cand = theta + alpha * step
            c_obj, c_grad, c_lu, c_cf, c_MU, c_GU, c_GL, c_s1 = eval_state_and_grad(
                tpl, Dc, Mc, Mt, Phi, Pt, w_face, B, Y, lam_L, cand
            )
            if np.isfinite(c_obj) and c_obj <= obj + 1e-4 * alpha * slope:
                theta = cand
                obj, grad, lu, c_face, MU, GU, GL, s1 = c_obj, c_grad, c_lu, c_cf, c_MU, c_GU, c_GL, c_s1
                accepted = True
                break
            alpha *= 0.5
        g_prev = gnorm
        if not accepted:
            break

    # Assemble exact P x P second-order PDE-constrained Hessian via one multi-RHS sparse-LU solve across P * K columns
    c_Phi = c_face[:, None] * Phi
    Y1 = (Dt @ (c_Phi[:, :, None] * GL[:, None, :]).reshape(n_faces, p_dim * k_pat)).reshape(n_cells, p_dim, k_pat)
    Y2 = (Dt @ (c_Phi[:, :, None] * GU[:, None, :]).reshape(n_faces, p_dim * k_pat)).reshape(n_cells, p_dim, k_pat)
    Z2 = lu.solve(np.asfortranarray(Y2.reshape(n_cells, p_dim * k_pat))).reshape(n_cells, p_dim, k_pat)
    cross_term = np.einsum("npk,nqk->pq", Y1, Z2, optimize=True)
    MZ2 = (Mc @ Z2.reshape(n_cells, p_dim * k_pat)).reshape(n_elec, p_dim, k_pat)
    gn_term = np.einsum("epk,eqk->pq", MZ2, MZ2, optimize=True)
    H = lam_L - (Pt @ ((c_face * s1)[:, None] * Phi)) + cross_term + cross_term.T + gn_term
    H = 0.5 * (H + H.T)
    Z = np.linalg.solve(H, W)

    return {
        "theta": theta,
        "Z": Z,
        "pred_Y": MU,
    }
