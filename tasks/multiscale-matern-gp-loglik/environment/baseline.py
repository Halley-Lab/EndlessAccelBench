"""Clean 1.00x baseline for Multiscale Micro-Burst Matern-3/2 GP Log-Likelihood.

Implements a pure float64 Observation-Aligned Square-Root QR Kalman Filter (`scipy.linalg.qr` per step
with cancellation-free positive Taylor series for the continuous-time CAR(2) process noise Q(dt)).
"""

import math
import numpy as np
import scipy.linalg as sla


def _pos_series_exp3(t):
    """Cancellation-free positive series sum_{k>=3} t^k / k! for 0 <= t < 1."""
    p = t * t * t * (1.0 / 6.0)
    s = p.copy()
    for k in range(4, 26):
        p = p * t * (1.0 / k)
        s = s + p
    return s


def _precompute_ss(inp):
    dts = np.diff(np.asarray(inp["t"], dtype=np.float64))
    ells = np.asarray(inp["ells"], dtype=np.float64)
    sigs2 = np.asarray(inp["sigs2"], dtype=np.float64)
    mc = ells.shape[0]
    dim = 2 * mc
    nsteps = dts.shape[0]

    lam = 1.0 / ells
    lam2 = lam * lam
    x = dts[:, None] * lam[None, :]
    em = np.exp(-x)
    a00 = em * (1.0 + x)
    a01 = em * dts[:, None]
    a10 = -(em * lam2[None, :]) * dts[:, None]
    a11 = em * (1.0 - x)

    tt = 2.0 * x
    tt2 = tt * tt
    em2 = em * em
    ser = tt < 1.0
    p3 = _pos_series_exp3(np.where(ser, tt, 0.0))
    q00 = np.where(
        ser,
        sigs2[None, :] * (em2 * p3),
        sigs2[None, :] * (1.0 - em2 * (1.0 + tt + 0.5 * tt2)),
    )
    q11 = np.where(
        ser,
        (sigs2 * lam2)[None, :] * (em2 * (2.0 * tt + p3)),
        (sigs2 * lam2)[None, :] * (1.0 - em2 * (1.0 - tt + 0.5 * tt2)),
    )
    q01 = (sigs2 * lam)[None, :] * (0.5 * tt2 * em2)

    ev = np.arange(0, dim, 2)
    od = ev + 1
    A = np.zeros((nsteps, dim, dim), dtype=np.float64)
    A[:, ev, ev] = a00
    A[:, ev, od] = a01
    A[:, od, ev] = a10
    A[:, od, od] = a11

    Lq = np.zeros((nsteps, dim, dim), dtype=np.float64)
    sa = np.sqrt(q00)
    pos = q00 > 0.0
    saf = np.where(pos, sa, 1.0)
    Lq[:, ev, ev] = sa
    Lq[:, od, ev] = np.where(pos, q01 / saf, 0.0)
    Lq[:, od, od] = np.sqrt(np.maximum(0.0, np.where(pos, q11 - q01 * q01 / np.where(pos, q00, 1.0), q11)))

    # Observation-aligned basis V whose row 0 is h = [1, 0, 1, 0, ...]
    V = np.eye(dim, dtype=np.float64)
    V[0, ev] = 1.0
    Vi = np.eye(dim, dtype=np.float64)
    Vi[0, ev[1:]] = -1.0
    At = V @ A @ Vi
    Lq_v = V @ Lq
    AtT = np.ascontiguousarray(np.swapaxes(At, -1, -2))
    LqT = np.ascontiguousarray(np.swapaxes(Lq_v, -1, -2))

    d0 = np.empty(dim, dtype=np.float64)
    d0[ev] = sigs2
    d0[od] = sigs2 * lam2
    return At, AtT, LqT, d0, V, dim


def solve(inp):
    At, AtT, LqT, d0, V, dim = _precompute_ss(inp)
    y = np.asarray(inp["y"], dtype=np.float64)
    nug = np.asarray(inp["nugget"], dtype=np.float64)
    n = y.shape[0]

    L0 = V * np.sqrt(d0)[None, :]
    R = sla.qr(L0.T, mode="r", check_finite=False)[0][:dim, :].copy()
    m = np.zeros(dim, dtype=np.float64)
    buf = np.empty((2 * dim, dim), dtype=np.float64)
    ld = 0.0
    qf = 0.0

    for i in range(n):
        if i > 0:
            np.matmul(R, AtT[i - 1], out=buf[:dim])
            buf[dim:] = LqT[i - 1]
            R = sla.qr(buf, mode="r", check_finite=False)[0][:dim, :].copy()
            m = At[i - 1] @ m
        r0 = R[0]
        r00 = float(r0[0])
        rg = float(nug[i])
        s = r00 * r00 + rg
        v = float(y[i]) - float(m[0])
        ld += math.log(s)
        qf += (v * v) / s
        m = m + ((r00 * v) / s) * r0
        r0 *= math.sqrt(rg / s)

    return (float(ld), float(qf))
