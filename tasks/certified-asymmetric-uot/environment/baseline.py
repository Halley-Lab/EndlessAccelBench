"""Clean 1.00x baseline for Certified Asymmetric Unbalanced Optimal Transport.

Implements Type-II Anderson-Accelerated (`m = 5`) over-relaxed generalized Sinkhorn with
translation-invariant mass-balance projection and safeguarded monotonicity fallback.
"""

import numpy as np
from scipy.special import logsumexp

FORMALIZER = "@2018cx"
HARNESS = "dot"
MODEL = "undisclosed"


def _logmv(kernel, neg_c, u):
    mx = float(np.max(u))
    val = kernel @ np.exp(u - mx)
    if float(np.min(val)) < 1e-250:
        return logsumexp(neg_c + u[None, :], axis=1)
    return np.log(val) + mx


def _sinkhorn_map(kernel, kernel_t, ln_k, ln_kt, la, lb, ra, rb, eps, om, x, n):
    f = x[:n]
    g = x[n:]
    fn = (ra / (ra + eps)) * eps * (la - _logmv(kernel, ln_k, g / eps))
    f1 = f + om * (fn - f)
    gn = (rb / (rb + eps)) * eps * (lb - _logmv(kernel_t, ln_kt, f1 / eps))
    g1 = g + om * (gn - g)
    aa = float(np.exp(la - f1 / ra).sum())
    bb = float(np.exp(lb - g1 / rb).sum())
    h = (np.log(aa) - np.log(bb)) / (1.0 / ra + 1.0 / rb)
    return np.concatenate((f1 + h, g1 - h))


def solve(inp):
    c = np.asarray(inp["C"], dtype=np.float64)
    a = np.asarray(inp["a"], dtype=np.float64)
    b = np.asarray(inp["b"], dtype=np.float64)
    ra = float(inp["rho_a"])
    rb = float(inp["rho_b"])
    eps = float(inp["eps"])

    n, m = c.shape
    la = np.log(a)
    lb = np.log(b)
    ln_k = -c / eps
    ln_kt = np.ascontiguousarray(ln_k.T)
    kernel = np.exp(ln_k)
    kernel_t = np.ascontiguousarray(kernel.T)

    mh = 5
    dim = n + m
    x = np.zeros(dim, dtype=np.float64)
    best_x = x.copy()
    best_err = np.inf
    Xh = np.empty((mh, dim), dtype=np.float64)
    Rh = np.empty((mh, dim), dtype=np.float64)
    ones = np.ones(mh, dtype=np.float64)
    fill = 0
    om = 1.65

    for it in range(1800):
        tx = _sinkhorn_map(kernel, kernel_t, ln_k, ln_kt, la, lb, ra, rb, eps, om, x, n)
        if not bool(np.all(np.isfinite(tx))):
            x = best_x.copy()
            fill = 0
            om = 1.0 + 0.5 * (om - 1.0)
            continue

        rv = tx - x
        if fill < mh:
            Xh[fill] = x
            Rh[fill] = rv
            fill += 1
        else:
            Xh[:-1] = Xh[1:]
            Rh[:-1] = Rh[1:]
            Xh[-1] = x
            Rh[-1] = rv

        if fill >= 2:
            R_sub = Rh[:fill]
            gram = R_sub @ R_sub.T
            gram.flat[:: fill + 1] += 1e-10 * (float(np.trace(gram)) / fill + 1e-300)
            w = np.linalg.solve(gram, ones[:fill])
            w_sum = float(np.sum(w))
            if abs(w_sum) > 1e-14:
                w /= w_sum
                xn = ((Xh[:fill] + R_sub).T @ w)
                if bool(np.all(np.isfinite(xn))) and float(np.max(np.abs(xn))) < 30.0:
                    x = xn
                else:
                    x = tx
                    fill = 0
            else:
                x = tx
                fill = 0
        else:
            x = tx

        if it % 5 == 4:
            f_cur = x[:n]
            g_cur = x[n:]
            da = _logmv(kernel, ln_k, g_cur / eps) + f_cur / eps - (la - f_cur / ra)
            db = _logmv(kernel_t, ln_kt, f_cur / eps) + g_cur / eps - (lb - g_cur / rb)
            err = max(float(np.max(np.abs(da))), float(np.max(np.abs(db))))
            if np.isfinite(err) and err < best_err:
                best_err = err
                best_x = x.copy()
                if err < 2.2e-6:
                    break
            elif (not np.isfinite(err)) or err > 8.0 * best_err:
                x = best_x.copy()
                fill = 0
                om = 1.0 + 0.6 * (om - 1.0)

    return {"f": best_x[:n].copy(), "g": best_x[n:].copy()}
