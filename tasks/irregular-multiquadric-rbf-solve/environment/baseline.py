"""Dense symmetric positive-definite Cholesky baseline for the inverse multiquadric RBF system."""

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.spatial.distance import cdist


def solve(inp):
    x = np.asarray(inp["x"], dtype=np.float64)
    g = np.asarray(inp["g"], dtype=np.float64)
    d = np.asarray(inp["d"], dtype=np.float64)
    h = float(inp["h"])
    Y = np.asarray(inp["Y"], dtype=np.float64)
    n = x.size

    A = cdist(x[:, None], x[:, None], "sqeuclidean")
    A += h * h
    np.sqrt(A, out=A)
    np.divide(1.0 / n, A, out=A)
    A.flat[:: n + 1] += d / (g * g)

    # cdist returns a C-contiguous symmetric matrix. Its transpose gives LAPACK
    # a Fortran-contiguous view for the in-place factorization.
    L, _ = cho_factor(A.T, lower=True, overwrite_a=True, check_finite=False)
    Z = solve_triangular(L, Y / g[:, None], lower=True, overwrite_b=True, check_finite=False)
    X = solve_triangular(L, Z, lower=True, trans="T", overwrite_b=True, check_finite=False)
    X /= g[:, None]
    return {"X": X}
