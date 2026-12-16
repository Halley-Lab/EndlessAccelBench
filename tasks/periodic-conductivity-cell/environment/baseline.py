"""Matrix-free PCG on the zero-mean periodic subspace."""

import numpy as np
from scipy.fft import irfft2, rfft2


def solve(inp):
    a, b = inp["kx"], inp["ky"]
    h, w = a.shape
    symbol = (4 * a.mean() * np.sin(np.pi * np.fft.rfftfreq(w)) ** 2
              + 4 * b.mean() * np.sin(np.pi * np.fft.fftfreq(h))[:, None] ** 2)
    symbol[0, 0] = np.inf
    green = 1 / symbol

    def precondition(r):
        return irfft2(rfft2(r, axes=(1, 2)) * green, s=(h, w), axes=(1, 2))

    def product(x, y):
        return np.sum(x * y, axis=(1, 2), keepdims=True)

    # The two coordinate loads have independent CG scalars and share FFTs.
    rhs = np.stack((a - np.roll(a, 1, axis=1), b - np.roll(b, 1, axis=0)))
    u = np.zeros_like(rhs)
    r = rhs.copy()
    z = precondition(r)
    d = z.copy()
    rz = product(r, z)
    # An absolute preconditioned norm controls both loads, even when the
    # imposed field is transverse to the strongly conducting direction.
    target = 1e-22 * h * w
    for _ in range(250):
        active = rz > target
        if not np.any(active):
            break
        fx = a * (np.roll(d, -1, axis=2) - d)
        fy = b * (np.roll(d, -1, axis=1) - d)
        ad = (np.roll(fx, 1, axis=2) - fx) + (np.roll(fy, 1, axis=1) - fy)
        alpha = np.divide(rz, product(d, ad), out=np.zeros_like(rz), where=active)
        u += alpha * d
        r -= alpha * ad
        z = precondition(r)
        new_rz = product(r, z)
        beta = np.divide(new_rz, rz, out=np.zeros_like(rz), where=active)
        d = z + beta * d
        rz = new_rz
    if np.any(rz > target):
        raise ArithmeticError("Periodic corrector solve did not converge")
    u -= u.mean(axis=(1, 2), keepdims=True)
    dx = np.roll(u, -1, axis=2) - u
    dy = np.roll(u, -1, axis=1) - u
    dx[0] += 1
    dy[1] += 1
    k = np.stack(((a * dx).mean(axis=(1, 2)), (b * dy).mean(axis=(1, 2))))
    return u, k
