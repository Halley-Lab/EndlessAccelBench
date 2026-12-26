import numpy as np

FORMALIZER = "@jweihe"
AFFILIATION = "Halley-Lab"
HARNESS = "antigravity"
MODEL = "gemini-4-carbon"
REASONING_EFFORT = "high"
MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 35.0
TIMING_GROUPS = ("jittered_sampling", "multirate_burst_sampling")


def worked_sample():
    """Exact 3-timestamp, 1-channel worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "t": np.array([0.0, 1.0, 2.0], dtype=np.float64),
        "Y": np.array([[0.0], [3.0], [0.0]], dtype=np.float64),
        "W": np.array([[1.0], [1.0], [1.0]], dtype=np.float64),
        "lam": 1.0,
    }
    expected_out = {
        "X": np.array([[1.0], [1.0], [1.0]], dtype=np.float64),
        "U": np.array([[-1.0]], dtype=np.float64),
    }
    return inp, expected_out


def _make_signals(seed, n, c_ch, lam, regime):
    rng = np.random.default_rng(seed)
    if regime == "multirate_burst_sampling":
        # Bursts of dense high-rate telemetry interleaved with normal cadence intervals
        modes = rng.choice([0, 1, 2], size=n - 1, p=[0.28, 0.52, 0.20])
        dt = np.where(
            modes == 0,
            rng.uniform(0.04, 0.14, size=n - 1),
            np.where(modes == 1, rng.uniform(0.45, 1.25, size=n - 1), rng.uniform(1.5, 2.8, size=n - 1)),
        )
        W = np.exp(rng.uniform(np.log(0.30), np.log(4.5), size=(n, c_ch)))
    else:
        dt = rng.uniform(0.55, 2.1, size=n - 1)
        W = rng.uniform(0.50, 3.2, size=(n, c_ch))

    t = np.concatenate([[0.0], np.cumsum(dt)])
    Y = np.zeros((n, c_ch), dtype=np.float64)
    n_knots = min(9, max(3, n // 90))
    for ch in range(c_ch):
        knots = [0] + sorted(rng.choice(np.arange(20, n - 20), size=n_knots, replace=False).tolist()) + [n - 1]
        x0 = np.zeros(n, dtype=np.float64)
        val = float(rng.standard_normal())
        for a, b in zip(knots[:-1], knots[1:]):
            slope = float(rng.uniform(-1.7, 1.7))
            x0[a : b + 1] = val + slope * (t[a : b + 1] - t[a])
            val = float(x0[b])
        Y[:, ch] = x0 + rng.standard_normal(n) * (0.28 / np.sqrt(W[:, ch]))
    return {"t": t, "Y": Y, "W": W, "lam": float(lam)}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (520, 12, 4.8),
        (860, 18, 5.4),
        (1280, 26, 6.0),
    )
    n, c_ch, lam = specs[scale]
    return _make_signals(seed + scale * 79, n=n, c_ch=c_ch, lam=lam, regime=group)


def generate_holdout_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = (
        (760, 18, 5.2),
        (1360, 30, 5.8),
        (2100, 42, 6.5),
    )
    n, c_ch, lam = specs[scale]
    return _make_signals(seed + 420_023 + scale * 139, n=n, c_ch=c_ch, lam=lam, regime=group)


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, dict) or set(out.keys()) != {"X", "U"}:
        return False
    t, Y, W, lam = inp["t"], inp["Y"], inp["W"], float(inp["lam"])
    n, c_ch = Y.shape
    X = out.get("X")
    U = out.get("U")
    if not isinstance(X, np.ndarray) or not isinstance(U, np.ndarray):
        return False
    if X.shape != (n, c_ch) or U.shape != (n - 2, c_ch):
        return False
    if not np.issubdtype(X.dtype, np.floating) or not np.issubdtype(U.dtype, np.floating):
        return False
    Xf = np.asarray(X, dtype=np.float64)
    Uf = np.asarray(U, dtype=np.float64)
    if not (np.all(np.isfinite(Xf)) and np.all(np.isfinite(Uf))):
        return False
    Uf = np.clip(Uf, -lam, lam)
    dt = np.diff(t)
    d0 = (1.0 / dt[:-1])[:, None]
    d2 = (1.0 / dt[1:])[:, None]
    d1 = -(d0 + d2)
    dx = d0 * Xf[:-2] + d1 * Xf[1:-1] + d2 * Xf[2:]

    dtu = np.zeros((n, c_ch), dtype=np.float64)
    dtu[:-2] += d0 * Uf
    dtu[1:-1] += d1 * Uf
    dtu[2:] += d2 * Uf

    primal = 0.5 * np.sum(W * (Xf - Y) ** 2, axis=0) + lam * np.sum(np.abs(dx), axis=0)
    dual = np.sum(Y * dtu, axis=0) - 0.5 * np.sum((dtu * dtu) / W, axis=0)
    scale = 0.5 * np.sum(W * Y * Y, axis=0) + 1.0
    gap = primal - dual
    return bool(np.all(gap >= -1e-11 * scale) and np.all(gap <= 1e-9 * scale))
