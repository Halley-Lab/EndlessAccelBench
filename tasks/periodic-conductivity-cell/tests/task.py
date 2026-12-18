"""Periodic cell problems with strongly anisotropic, nonseparable conductances."""

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIMING_GROUPS = ("horizontal", "vertical")
TIME_LIMIT_S = 45.0


def _cell(rng, group, rows, cols, ratio, contrast, islands):
    y, x = np.ogrid[:rows, :cols]
    x = 2 * np.pi * x / cols
    y = 2 * np.pi * y / rows
    sign = rng.choice([-1, 1])
    phase = rng.uniform(-np.pi, np.pi, 4)
    z = np.sin(2 * x + sign * 3 * y + phase[0])
    z += 0.56 * np.cos(3 * x - 2 * sign * y + phase[1])
    z += 0.22 * np.sin(x + 5 * y + phase[2])
    pattern = np.tanh(1.8 * z)
    for _ in range(islands):
        cx, cy = rng.uniform(0, 2 * np.pi, 2)
        dx = np.sin((x - cx) / 2) / rng.uniform(0.12, 0.45)
        dy = np.sin((y - cy) / 2) / rng.uniform(0.08, 0.32)
        pattern = np.where(dx * dx + dy * dy < 1, rng.choice([-1, 1]), pattern)
    jitter = rng.uniform(-1, 1, (2, rows, cols))
    along = np.exp(contrast * (0.85 * pattern + 0.15 * jitter[0]))
    across = np.exp(contrast * (
        0.60 * pattern + 0.25 * np.sin(x + y + phase[3]) + 0.15 * jitter[1]
    ))
    # Harmonic face conductances of orthotropic cells on a unit lattice.
    a = ratio * 2 / (1 / along + 1 / np.roll(along, -1, axis=1))
    b = 2 / (1 / across + 1 / np.roll(across, -1, axis=0))
    if group == "vertical":
        return {"kx": b.T.copy(), "ky": a.T.copy()}
    return {"kx": a, "ky": b}


def worked_sample():
    inp = {
        "kx": np.array([[1.0, 3.0], [1.0, 3.0]]),
        "ky": np.full((2, 2), 2.0),
    }
    u = np.zeros((2, 2, 2))
    u[0] = np.array([[-0.25, 0.25], [-0.25, 0.25]])
    return inp, (u, np.diag([1.5, 2.0]))


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    rows, cols = ((96, 48), (120, 56), (144, 64))[index]
    return _cell(rng, group, rows, cols, rng.uniform(9000, 16000), 0.85, 3 + index)


def generate_holdout_group(seed, group, index):
    rng = np.random.default_rng(seed)
    rows = 154 + 24 * index + int(rng.integers(15))
    cols = 71 + 10 * index + int(rng.integers(9))
    return _cell(rng, group, rows, cols, rng.uniform(33000, 52000), 1.35, 11 + index)


def _metrics(inp, u):
    a, b = inp["kx"], inp["ky"]
    h, w = a.shape
    fx = a * (np.roll(u, -1, axis=2) - u + np.array([1., 0.])[:, None, None])
    fy = b * (np.roll(u, -1, axis=1) - u + np.array([0., 1.])[:, None, None])
    tensor = np.stack((fx.mean(axis=(1, 2)), fy.mean(axis=(1, 2))))
    residual = (np.roll(fx, 1, axis=2) - fx) + (np.roll(fy, 1, axis=1) - fy)
    local = np.max(np.abs(residual)) / np.sqrt(max(a.max(), b.max()))
    # The constant lower conductances bound the variable operator from below
    # on the mean-zero subspace. The inverse quadratic form bounds the
    # corrector error in the physical energy norm, including slow modes.
    symbol = (4 * a.min() * np.sin(np.pi * np.fft.fftfreq(w)) ** 2
              + 4 * b.min() * np.sin(np.pi * np.fft.fftfreq(h))[:, None] ** 2)
    symbol[0, 0] = np.inf
    power = np.abs(np.fft.fft2(residual, axes=(1, 2))) ** 2
    bound = np.sqrt(np.max(np.sum(power / symbol, axis=(1, 2)))) / (h * w)
    return tensor, local, bound


def verify(inp, out, ref_out):
    if not isinstance(out, tuple) or len(out) != 2:
        return False
    if not all(isinstance(v, np.ndarray) for v in out):
        return False
    u, k = map(np.asarray, out)
    if u.shape != (2,) + inp["kx"].shape or k.shape != (2, 2):
        return False
    if any(v.dtype != np.float64 or not np.isfinite(v).all() for v in (u, k)):
        return False
    if not np.all(np.abs(np.mean(u, axis=(1, 2))) <= 2e-11):
        return False
    tensor, local, bound = _metrics(inp, u)
    if not np.isfinite(tensor).all() or not (local <= 2e-9 and bound <= 2e-9):
        return False
    return bool(np.all(np.abs(k - tensor) <= 2e-10 * np.maximum(1., np.abs(tensor))))
