"""Dense symmetric positive-definite Cholesky baseline for the inverse multiquadric RBF system."""

import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.spatial.distance import cdist


def _scaled_kernel(xi, xj, h, inv_n):
    """Compute h / (n * hypot(xi - xj, h)) for extreme coordinate scales."""
    # A common power of two per pair keeps subtraction and hypot in range.
    exponent = np.frexp(np.maximum(np.maximum(np.abs(xi), np.abs(xj.T)), h))[1]
    delta = np.ldexp(xi, -exponent) - np.ldexp(xj.T, -exponent)
    hs = np.ldexp(h, -exponent)
    radius = np.hypot(delta, hs)
    # If hs underflows at a coincident pair, its correlation is still one.
    return inv_n * np.divide(hs, radius, out=np.ones_like(radius), where=radius > 0)


def solve(inp):
    x = np.asarray(inp["x"], dtype=np.float64)
    g = np.asarray(inp["g"], dtype=np.float64)
    d = np.asarray(inp["d"], dtype=np.float64)
    h = float(inp["h"])
    Y = np.asarray(inp["Y"], dtype=np.float64)
    n = x.size

    # Leave a margin for squaring distances and h in float64.
    extreme = h < 1e-150 or h > 1e150 or np.max(np.abs(x)) > 1e150
    if extreme:
        # Absorb the factor 1/h into the two weights.
        g = g / np.sqrt(h)
        A = _scaled_kernel(x[:, None], x[:, None], h, 1.0 / n)
    else:
        A = cdist(x[:, None], x[:, None], "sqeuclidean")
        A += h * h
        np.sqrt(A, out=A)
        np.divide(1.0 / n, A, out=A)
    A.flat[:: n + 1] += (d / g) / g if extreme else d / (g * g)

    # Keep large right-hand sides in range during both triangular solves.
    rhs_scale = np.maximum(1.0, np.max(np.abs(Y), axis=0))
    scale_rhs = np.max(rhs_scale) > 1e150
    if scale_rhs:
        Y = Y / rhs_scale
    # The transpose gives LAPACK a Fortran-contiguous view for factorization.
    L, _ = cho_factor(A.T, lower=True, overwrite_a=True, check_finite=False)
    Z = solve_triangular(L, Y / g[:, None], lower=True, overwrite_b=True, check_finite=False)
    X = solve_triangular(L, Z, lower=True, trans="T", overwrite_b=True, check_finite=False)
    X /= g[:, None]
    if scale_rhs:
        X *= rhs_scale
    return {"X": X}
