"""Clean 1.00x baseline for Multi-Channel Irregular Heteroscedastic L1 Trend Filtering.

Implements Kim, Koh, Boyd & Gorinevsky (2009) SIAM Review's O(T) Pentadiagonal Dual Primal-Dual
Interior-Point Newton method using `scipy.linalg.solveh_banded` (`lower=True`, bandwidth 2) per channel.
"""

import numpy as np
from scipy.linalg import solveh_banded


def _solve_channel_ipm(d0, d1, d2, y_c, w_c, iw_c, lam, tol_gap):
    n = y_c.size
    m = n - 2
    if m <= 0:
        return y_c.copy(), np.zeros(0, dtype=np.float64)

    m0 = d0 * d0 * iw_c[:-2] + d1 * d1 * iw_c[1:-1] + d2 * d2 * iw_c[2:]
    m1 = d1[:-1] * d0[1:] * iw_c[1:-2] + d2[:-1] * d1[1:] * iw_c[2:-1] if m >= 2 else np.zeros(0)
    m2 = d2[:-2] * d0[2:] * iw_c[2:-2] if m >= 3 else np.zeros(0)
    dy = d0 * y_c[:-2] + d1 * y_c[1:-1] + d2 * y_c[2:]

    u = np.zeros(m, dtype=np.float64)
    mu_p = np.ones(m, dtype=np.float64)
    mu_m = np.ones(m, dtype=np.float64)
    ab = np.zeros((3, m), dtype=np.float64)
    dtu = np.zeros(n, dtype=np.float64)

    for _ in range(40):
        s_p = lam - u
        s_m = lam + u

        dtu.fill(0.0)
        dtu[:-2] += d0 * u
        dtu[1:-1] += d1 * u
        dtu[2:] += d2 * u
        x_c = y_c - dtu * iw_c
        dx = d0 * x_c[:-2] + d1 * x_c[1:-1] + d2 * x_c[2:]

        gap = float(lam * np.sum(np.abs(dx)) - np.dot(dx, u))
        if gap <= tol_gap:
            return x_c, u

        eta = (float(np.dot(s_p, mu_p)) + float(np.dot(s_m, mu_m))) / (2.0 * m)
        tau = 0.1 * eta

        # Dual stationarity residual: M u - D y + mu_p - mu_m = -dx + mu_p - mu_m = 0
        q = mu_p / s_p + mu_m / s_m
        rhs = dx - (tau / s_p - tau / s_m)

        ab[0] = m0 + q
        if m >= 2:
            ab[1, :-1] = m1
            ab[1, -1] = 0.0
        if m >= 3:
            ab[2, :-2] = m2
            ab[2, -2:] = 0.0

        du = solveh_banded(ab, rhs, lower=True, overwrite_ab=True, overwrite_b=True, check_finite=False)
        dmu_p = (tau - s_p * mu_p + mu_p * du) / s_p
        dmu_m = (tau - s_m * mu_m - mu_m * du) / s_m

        alpha_p = 1.0
        mp = du > 0.0
        if bool(np.any(mp)):
            alpha_p = min(alpha_p, float(np.min(s_p[mp] / du[mp])))
        mm = du < 0.0
        if bool(np.any(mm)):
            alpha_p = min(alpha_p, float(np.min(s_m[mm] / (-du[mm]))))

        alpha_d = 1.0
        dmp = dmu_p < 0.0
        if bool(np.any(dmp)):
            alpha_d = min(alpha_d, float(np.min(mu_p[dmp] / (-dmu_p[dmp]))))
        dmm = dmu_m < 0.0
        if bool(np.any(dmm)):
            alpha_d = min(alpha_d, float(np.min(mu_m[dmm] / (-dmu_m[dmm]))))

        ap = 0.99 * alpha_p
        ad = 0.99 * alpha_d
        u = np.clip(u + ap * du, -lam * (1.0 - 1e-15), lam * (1.0 - 1e-15))
        mu_p = np.maximum(1e-18, mu_p + ad * dmu_p)
        mu_m = np.maximum(1e-18, mu_m + ad * dmu_m)

    dtu.fill(0.0)
    dtu[:-2] += d0 * u
    dtu[1:-1] += d1 * u
    dtu[2:] += d2 * u
    return y_c - dtu * iw_c, u


def solve(inp):
    t = np.asarray(inp["t"], dtype=np.float64)
    Y = np.asarray(inp["Y"], dtype=np.float64)
    W = np.asarray(inp["W"], dtype=np.float64)
    lam = float(inp["lam"])
    n, c_ch = Y.shape
    dt = np.diff(t)
    d0 = 1.0 / dt[:-1]
    d2 = 1.0 / dt[1:]
    d1 = -(d0 + d2)
    inv_W = 1.0 / W

    X = np.empty((n, c_ch), dtype=np.float64)
    U = np.empty((max(n - 2, 0), c_ch), dtype=np.float64)
    scales = 0.5 * np.sum(W * Y * Y, axis=0) + 1.0

    for c in range(c_ch):
        xc, uc = _solve_channel_ipm(d0, d1, d2, Y[:, c], W[:, c], inv_W[:, c], lam, 4e-10 * float(scales[c]))
        X[:, c] = xc
        U[:, c] = uc

    return {"X": X, "U": U}
