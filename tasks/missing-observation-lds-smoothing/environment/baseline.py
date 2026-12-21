"""Direct information-form smoother using compact symmetric band storage."""

import numpy as np
from scipy.linalg import solveh_banded


def solve(inp):
    A, C, p, r = inp["A"], inp["C"], inp["p"], inp["r"]
    mu, y, seen = inp["mu"], inp["y"], inp["seen"]
    T, d = p.shape
    B = len(mu)

    # Time-major Hessian. The lower off-diagonal blocks are -P[t+1] A[t].
    PA = p[1:, :, None] * A
    common = seen.all(axis=0)
    diag = C.T @ ((r * common)[:, :, None] * C)
    diag[:-1] += A.transpose(0, 2, 1) @ PA
    k = np.arange(d)
    diag[:, k, k] += p

    # band[t,j,h] holds the entry h rows below column t*d+j.
    band = np.zeros((T, d, 2 * d))
    i, j = np.tril_indices(d)
    band[:, j, i - j] = diag[:, i, j]
    row, col = np.indices((d, d))
    band[:-1, col, d + row - col] = -PA

    # Only recompute diagonal-block contributions at times with differing masks.
    extra = seen & ~common
    times = np.flatnonzero(extra.any(axis=(0, 2)))
    updates = (extra[:, times] * r[times]) @ (C[:, i] * C[:, j])
    rhs = (np.where(seen, y, 0.0) * r) @ C
    rhs[:, 0] += mu * p[0]

    # Each trajectory has its own SPD system. LAPACK overwrites the work arrays.
    out = np.empty_like(rhs)
    for b in range(B):
        ab = band.copy()
        ab[times[:, None], j, i - j] += updates[b]
        x = solveh_banded(ab.reshape(T * d, 2 * d).T, rhs[b].ravel(),
                          lower=True, overwrite_ab=True, overwrite_b=True,
                          check_finite=False)
        out[b] = x.reshape(T, d)
    return out
