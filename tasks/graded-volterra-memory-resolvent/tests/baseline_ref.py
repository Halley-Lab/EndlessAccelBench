"""Clean 1.00x baseline for Graded-Mesh Damped Power-Law Volterra Memory Resolvent.

Applies exact exponential similarity gauge `D = diag(exp(-gamma * t[1:]))` once in O(N C),
streams cache-resident block-row product-integration weight slabs (`O(B N)` footprint) with
cancellation-free degree-6 Horner binomial evaluation for far-field ratios `dt / tau <= 1/128`,
exact `expm1((1-alpha)*log1p(dt/tau))` near the diagonal, and BLAS-3 Block-Marching
(`scipy.linalg.lapack.dtrtrs` + `dgemm`).
"""

import numpy as np
from scipy.linalg.lapack import dtrtrs


def solve(inp):
    t = np.asarray(inp["t"], dtype=np.float64)
    alpha = float(inp["alpha"])
    gamma = float(inp["gamma"])
    lam = np.asarray(inp["lam"], dtype=np.float64)
    f = np.asarray(inp["f"], dtype=np.float64)

    n, c_ch = f.shape
    U = np.empty_like(f)
    U[0] = f[0]
    if n <= 1:
        return U

    m = n - 1
    om = 1.0 - alpha
    inv_om = 1.0 / om
    dt = np.diff(t)
    diag_w = (dt**om) * inv_om
    Y = f[1:].copy()

    temper = gamma != 0.0
    if temper:
        Y *= np.exp(gamma * t[1:])[:, None]

    thr = 0.0078125
    deg = 6
    coef = [0.0] * (deg + 1)
    cc = om
    coef[1] = cc
    for k in range(2, deg + 1):
        cc = cc * (om - (k - 1)) / float(k)
        coef[k] = cc

    blk = 96
    sb = np.empty(blk * m, dtype=np.float64)
    rb = np.empty(blk * m, dtype=np.float64)
    gb = np.empty(blk * m, dtype=np.float64)
    wb = np.empty(blk * m, dtype=np.float64)

    for s in range(0, m, blk):
        e = min(m, s + blk)
        nb = e - s
        st = sb[: nb * e].reshape(nb, e)
        np.subtract(t[s + 1 : e + 1, None], t[None, 1 : e + 1], out=st)
        st_diag = st[:, s:e]
        strict_d = st_diag > 0.0
        st_diag[~strict_d] = 1.0

        r = rb[: nb * e].reshape(nb, e)
        np.divide(dt[:e], st, out=r)
        G = gb[: nb * e].reshape(nb, e)
        G.fill(coef[deg])
        for k in range(deg - 1, 1, -1):
            G *= r
            G += coef[k]
        G *= r
        G += om
        G *= r
        big = r > thr
        if bool(np.any(big)):
            G[big] = np.expm1(om * np.log1p(r[big]))

        W = wb[: nb * e].reshape(nb, e)
        np.power(st, om, out=W)
        W *= G
        W *= inv_om

        if s > 0:
            Y[s:e] -= (W[:, :s] @ Y[:s]) * lam[None, :]

        w_diag = W[:, s:e]
        w_diag[~strict_d] = 0.0
        di = np.arange(nb)
        w_diag[di, di] = diag_w[s:e]
        ac = np.empty((nb, nb), dtype=np.float64, order="F")
        for c in range(c_ch):
            np.multiply(w_diag, float(lam[c]), out=ac)
            ac[di, di] += 1.0
            sol, _ = dtrtrs(ac, Y[s:e, c], lower=1, trans=0, unitdiag=0)
            Y[s:e, c] = sol

    if temper:
        Y *= np.exp(-gamma * t[1:])[:, None]
    U[1:] = Y
    return U
