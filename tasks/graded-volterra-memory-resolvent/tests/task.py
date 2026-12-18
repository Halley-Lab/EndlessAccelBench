from decimal import Context, Decimal, ROUND_HALF_EVEN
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
TIMING_GROUPS = ("boundary_layer_graded", "multiscale_tempered_memory")


def worked_sample():
    """Exact 2-step, 1-channel worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "t": np.array([0.0, 1.0], dtype=np.float64),
        "alpha": 0.5,
        "gamma": 0.0,
        "lam": np.array([2.0], dtype=np.float64),
        "f": np.array([[1.0], [5.0]], dtype=np.float64),
    }
    expected_out = np.array([[1.0], [1.0]], dtype=np.float64)
    return inp, expected_out


def _make_volterra_instance(seed, n, c_ch, regime):
    rng = np.random.default_rng(seed)
    if regime == "boundary_layer_graded":
        grade_r = 2.85
        alpha = float(rng.choice([0.375, 0.5, 0.625, 0.75]))
        gamma = float(rng.choice([0.0, 0.125, 0.25]))
        t_horizon = 6.0
    else:
        grade_r = 2.35
        alpha = float(rng.choice([0.25, 0.5, 0.6875, 0.8125]))
        gamma = float(rng.choice([0.375, 0.625, 0.875]))
        t_horizon = 8.0

    s_grid = np.arange(n, dtype=np.float64) / float(max(1, n - 1))
    jitter = np.concatenate([[0.0], rng.uniform(0.82, 1.18, size=n - 1)])
    raw_t = t_horizon * (s_grid**grade_r)
    dt_raw = np.maximum(2.0**-24, np.diff(raw_t) * jitter[1:])
    steps = np.maximum(1, np.rint(dt_raw * (2.0**24)).astype(np.int64))
    t = np.concatenate([[0.0], np.cumsum(steps, dtype=np.float64)]) * (2.0**-24)

    lam = np.linspace(0.35, 1.65, c_ch, dtype=np.float64) * rng.uniform(0.9, 1.1, size=c_ch)
    freqs = np.linspace(0.8, 3.4, c_ch, dtype=np.float64)
    f = (
        np.cos(t[:, None] * freqs[None, :])
        + 0.45 * (t[:, None] ** (1.0 - alpha))
        + 0.08 * rng.standard_normal((n, c_ch))
    )
    return {"t": t, "alpha": alpha, "gamma": gamma, "lam": lam, "f": f}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((950, 6), (1550, 8), (2250, 10))
    n, c_ch = specs[scale]
    return _make_volterra_instance(seed + scale * 89, n=n, c_ch=c_ch, regime=group)


def generate_holdout_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((1400, 8), (2350, 10), (3450, 12))
    n, c_ch = specs[scale]
    return _make_volterra_instance(seed + 490_073 + scale * 197, n=n, c_ch=c_ch, regime=group)


_DEC_WEIGHT_CACHE = {}


def _decimal_row_weights(t, alpha, gamma, row_i):
    """52-digit arbitrary-precision Decimal row weights w[row_i, 0 .. row_i - 1]."""
    key = (t.tobytes(), alpha, gamma, int(row_i))
    if key in _DEC_WEIGHT_CACHE:
        return _DEC_WEIGHT_CACHE[key]
    ctx = Context(prec=52, rounding=ROUND_HALF_EVEN)
    d_om = ctx.subtract(Decimal(1), Decimal(alpha))
    d_gam = Decimal(gamma)
    d_ti = Decimal(float(t[row_i]))
    w_row = np.empty(row_i, dtype=np.float64)
    for k in range(row_i):
        tau0 = ctx.subtract(d_ti, Decimal(float(t[k])))
        tau1 = ctx.subtract(d_ti, Decimal(float(t[k + 1])))
        p0 = ctx.power(tau0, d_om)
        p1 = Decimal(0) if tau1 == 0 else ctx.power(tau1, d_om)
        diff = ctx.divide(ctx.subtract(p0, p1), d_om)
        if gamma != 0.0 and tau1 != 0:
            diff = ctx.multiply(diff, ctx.exp(ctx.minus(ctx.multiply(d_gam, tau1))))
        w_row[k] = float(diff)
    _DEC_WEIGHT_CACHE[key] = w_row
    return w_row


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, np.ndarray) or out.dtype != np.float64:
        return False
    t = inp["t"]
    alpha = float(inp["alpha"])
    gamma = float(inp["gamma"])
    lam = inp["lam"]
    f = inp["f"]
    if out.shape != f.shape or not bool(np.all(np.isfinite(out))):
        return False

    n = t.size
    f_scale = 1.0 + float(np.max(np.abs(f)))
    if float(np.max(np.abs(out[0] - f[0]))) > 1e-12 * f_scale:
        return False
    if n == 1:
        return True

    u_pos = out[1:]
    # 1. 52-digit Decimal arbitrary-precision oracle check on boundary-layer & long-memory rows
    check_rows = sorted({1, min(n - 1, max(1, n // 4)), min(n - 1, max(1, (2 * n) // 3)), n - 1})
    for ri in check_rows:
        w_dec = _decimal_row_weights(t, alpha, gamma, ri)
        conv = w_dec @ u_pos[:ri]
        if float(np.max(np.abs(out[ri] + lam * conv - f[ri]))) > 1e-11 * f_scale:
            return False

    # 2. Full (N - 1) x C cancellation-free implicit Volterra operator residual check
    m = n - 1
    om = 1.0 - alpha
    dt = np.diff(t)
    tau = t[1:, None] - t[None, 1:]
    strict = tau > 0.0
    stau = np.where(strict, tau, 1.0)
    M = np.where(
        strict,
        np.exp(-gamma * stau) * (stau**om) * np.expm1(om * np.log1p(dt[None, :] / stau)) / om,
        0.0,
    )
    idx = np.arange(m)
    M[idx, idx] = (dt**om) / om

    res = u_pos + (M @ u_pos) * lam[None, :] - f[1:]
    return float(np.max(np.abs(res))) <= 1e-11 * f_scale
