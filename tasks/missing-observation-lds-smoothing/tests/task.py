"""Two packet-loss regimes for fixed-interval Gaussian smoothing."""

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIMING_GROUPS = ("scattered", "bursts")
TIME_LIMIT_S = 30.0
TOL = 2e-10


def _transitions(rng, T, d):
    # Damped, coupled oscillators in a common rotated coordinate frame.
    basis, _ = np.linalg.qr(rng.standard_normal((d, d)))
    w = rng.uniform(0.04, 0.42, d // 2)
    angle = rng.uniform(0.8, 1.2, (T - 1, 1)) * w
    decay = rng.uniform(0.88, 0.955, d // 2)
    a = decay * np.cos(angle)
    b = decay * np.sin(angle)
    k = np.arange(0, d, 2)
    F = np.zeros((T - 1, d, d))
    F[:, k, k] = a
    F[:, k, k + 1] = -b
    F[:, k + 1, k] = b
    F[:, k + 1, k + 1] = a
    return basis @ F @ basis.T


def _schedule(rng, B, T, m, width, count, gaps):
    # Shared asynchronous sampling with intervals of complete telemetry loss.
    periods = rng.integers(1, 5, size=m)
    periods[0] = 1
    phase = rng.integers(periods)
    grid = np.arange(T)[:, None]
    base = ((grid + phase) % periods == 0) & (rng.random((T, m)) > 0.12)
    slots = np.arange(width, T - 2 * width + 1, width)
    for lo, hi, shortest, longest in gaps:
        gap = int(rng.integers(lo, hi))
        end = gap + int(rng.integers(shortest, longest + 1))
        base[gap:end] = False
        slots = slots[(slots + width <= gap) | (slots >= end)]
    seen = np.broadcast_to(base, (B, T, m)).copy()

    # A packet contains one channel at either one instant or adjacent instants.
    # Distinct packet receipt patterns give each run a different information matrix.
    starts = np.r_[0, rng.choice(slots, count - 2, replace=False), T - width]
    channels = rng.integers(m, size=count)
    code = rng.choice(1 << count, B, replace=False)
    received = ((code[:, None] >> np.arange(count)) & 1).astype(bool)
    for offset in range(width):
        seen[:, starts + offset, channels] = received
    return seen


def _instance(rng, B, T, d, m, width, count, gaps):
    A = _transitions(rng, T, d)
    C = rng.standard_normal((m, d))
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    p = rng.uniform(4.0, 24.0, (T, d))
    r = rng.uniform(2.0, 32.0, (T, m))
    mu = rng.standard_normal((B, d))
    seen = _schedule(rng, B, T, m, width, count, gaps)

    # Draw consistent trajectories and noisy readings. Missing payloads are
    # unrelated finite numbers so a solver must respect the mask.
    state = rng.standard_normal((B, T, d)) / np.sqrt(p)
    state[:, 0] += mu
    for t in range(1, T):
        state[:, t] += state[:, t - 1] @ A[t - 1].T
    y = state @ C.T + rng.standard_normal((B, T, m)) / np.sqrt(r)
    y[~seen] = rng.standard_normal(np.count_nonzero(~seen))
    return {"A": A, "C": C, "p": p, "r": r, "mu": mu, "y": y, "seen": seen}


def worked_sample():
    inp = {
        "A": np.array([[[0.5]]]),
        "C": np.ones((1, 1)),
        "mu": np.zeros((1, 1)),
        "p": np.full((2, 1), 4.0),
        "r": np.full((2, 1), 4.0),
        "y": np.array([[[99.0], [4.0]]]),
        "seen": np.array([[[False], [True]]]),
    }
    return inp, np.array([[[8 / 9], [20 / 9]]])


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    B, T, d, m = ((48, 224, 16, 8), (56, 160, 20, 9), (40, 192, 24, 12))[index]
    width, count = (1, 16 + 2 * index) if group == "scattered" else (2 + index, 10 + index)
    gaps = [(T // 3, T // 2, 10, 22)]
    return _instance(rng, B, T, d, m, width, count, gaps)


def generate_holdout_group(seed, group, index):
    # Larger, variable horizons and unseen state and sensor dimensions. The
    # disjoint gaps lie strictly inside the horizon, away from both end packets.
    rng = np.random.default_rng(seed)
    B = int(rng.integers(40, 53))
    T = 251 + 32 * index + int(rng.integers(23))
    d, m = 26 + 2 * index, 13 + index
    width, count = (1, 23 + index) if group == "scattered" else (5 + index, 13 + index)
    gaps = [(T // 6, T // 4, 24, 36), (3 * T // 5, 7 * T // 10, 13, 21)]
    return _instance(rng, B, T, d, m, width, count, gaps)


def stationarity(inp, x):
    # Differentiate the original residuals, independent of any matrix packing.
    A, C = inp["A"], inp["C"]
    e = x.copy()
    e[:, 0] -= inp["mu"]
    e[:, 1:] -= (A @ x[:, :-1].transpose(1, 2, 0)).transpose(2, 0, 1)
    e *= inp["p"]
    g = e.copy()
    g[:, :-1] -= (e[:, 1:].transpose(1, 0, 2) @ A).transpose(1, 0, 2)
    obs = np.where(inp["seen"], x @ C.T - inp["y"], 0.0)
    g += (obs * inp["r"]) @ C
    return np.linalg.norm(g.reshape(len(x), -1), axis=1)


def verify(inp, out, ref_out):
    if not isinstance(out, np.ndarray):
        return False
    x = np.asarray(out)
    shape = (len(inp["mu"]),) + inp["p"].shape
    if x.shape != shape or x.dtype != np.float64 or not np.isfinite(x).all():
        return False
    # The unconstrained quadratic has only a stationarity KKT condition.
    residuals = stationarity(inp, x)
    return bool(np.all(residuals <= TOL))
