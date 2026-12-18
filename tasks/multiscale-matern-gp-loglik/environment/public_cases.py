"""Public sanity-check & profiling harness inside `/app` (hidden holdout seeds reside only in `/tests`)."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import time

import math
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
TIMING_GROUPS = ("bursty_microclusters", "multiscale_wide_dynamic")


def worked_sample():
    """Exact 2-timestamp, 1-component worked sample from `instruction.md` (verified automatically by `eab check`)."""
    inp = {
        "t": np.array([0.0, 1.0], dtype=np.float64),
        "y": np.array([1.0, 1.0], dtype=np.float64),
        "ells": np.array([1.0], dtype=np.float64),
        "sigs2": np.array([1.0], dtype=np.float64),
        "nugget": np.array([0.5, 0.5], dtype=np.float64),
    }
    e1 = math.exp(-1.0)
    expected_out = (math.log(2.25 - 4.0 * e1 * e1), 2.0 / (1.5 + 2.0 * e1))
    return inp, expected_out


def _make_gp(seed, n, m_comp, regime):
    rng = np.random.default_rng(seed)
    rem = np.arange(n - 1) % 4
    if regime == "multiscale_wide_dynamic":
        s0 = rng.integers(1, 5, size=n - 1, dtype=np.int64)
        s1 = rng.integers(8, 64, size=n - 1, dtype=np.int64)
        s2 = rng.integers(512, 4096, size=n - 1, dtype=np.int64)
        s3 = rng.integers(16384, 131072, size=n - 1, dtype=np.int64)
    else:
        s0 = rng.integers(1, 9, size=n - 1, dtype=np.int64)
        s1 = rng.integers(1, 17, size=n - 1, dtype=np.int64)
        s2 = rng.integers(32, 256, size=n - 1, dtype=np.int64)
        s3 = rng.integers(8192, 65536, size=n - 1, dtype=np.int64)
    steps = np.where(rem == 0, s0, np.where(rem == 1, s1, np.where(rem == 2, s2, s3)))
    t = np.concatenate([[0.0], np.cumsum(steps, dtype=np.float64)]) * (2.0**-18)

    if m_comp == 3:
        ells = np.array([0.22, 0.85, 2.40], dtype=np.float64)
        sigs2 = np.array([0.65, 0.50, 0.35], dtype=np.float64)
    elif m_comp == 4:
        ells = np.array([0.16, 0.55, 1.45, 3.60], dtype=np.float64)
        sigs2 = np.array([0.60, 0.48, 0.36, 0.26], dtype=np.float64)
    else:
        ells = np.array([0.12, 0.42, 1.15, 2.70, 5.80], dtype=np.float64)
        sigs2 = np.array([0.55, 0.45, 0.36, 0.28, 0.20], dtype=np.float64)

    nug_exp = rng.choice([-28, -27, -26], size=n)
    nugget = np.exp2(nug_exp.astype(np.float64))
    y = np.sin(2.3 * t) + 0.4 * np.cos(7.1 * t) + rng.standard_normal(n) * 1e-4
    return {"t": t, "y": y, "ells": ells, "sigs2": sigs2, "nugget": nugget}


def generate_group(seed, group, case_idx):
    scale = min(max(int(case_idx), 0), 2)
    specs = ((1200, 3), (2200, 4), (3400, 4))
    n, mc = specs[scale]
    return _make_gp(seed + scale * 61, n=n, m_comp=mc, regime=group)




def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _split_dd(a):
    c = 134217729.0 * a
    hi = c - (c - a)
    return hi, a - hi


def _two_prod(a, b):
    p = a * b
    ah, al = _split_dd(a)
    bh, bl = _split_dd(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_add(ah, al, bh, bl):
    sh, sl = _two_sum(ah, bh)
    return _two_sum(sh, sl + al + bl)


def _dd_sub(ah, al, bh, bl):
    return _dd_add(ah, al, -bh, -bl)


def _dd_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    return _two_sum(ph, pl + ah * bl + al * bh)


def _dd_div(ah, al, bh, bl):
    q1 = ah / bh
    ph, pl = _two_prod(q1, bh)
    rh, rl = _dd_sub(ah, al, ph, pl)
    rh, rl = _dd_sub(rh, rl, 0.0, q1 * bl)
    return _two_sum(q1, (rh + rl) / bh)


def _dd_exp_neg(xh, xl):
    ln2_hi = 0.6931471805599453
    ln2_lo = 2.3190468138462996e-17
    k = np.rint(xh / ln2_hi)
    ph, pl = _two_prod(k, ln2_hi)
    rh, rl = _dd_sub(xh, xl, ph, pl)
    rh, rl = _dd_sub(rh, rl, 0.0, k * ln2_lo)
    sh = np.ones_like(rh)
    sl = np.zeros_like(rh)
    for deg in range(18, 0, -1):
        sh, sl = _dd_mul(sh, sl, -rh / deg, -rl / deg)
        sh, sl = _dd_add(sh, sl, 1.0, 0.0)
    sc = np.exp2(-k)
    return sh * sc, sl * sc


def _oracle_dd106(inp):
    """Independent 106-bit (~31 decimal digits) double-double state-space oracle."""
    t = inp["t"]
    y = inp["y"]
    ells = inp["ells"]
    sigs2 = inp["sigs2"]
    nug = inp["nugget"]
    n = len(y)
    mc = len(ells)
    dim = 2 * mc
    dts = np.diff(t)

    xh, xl = _dd_div(dts[:, None], np.zeros((n - 1, 1)), ells[None, :], np.zeros((1, mc)))
    eh, el = _dd_exp_neg(xh, xl)
    eh2, el2 = _dd_mul(eh, el, eh, el)

    o_px_h, o_px_l = _dd_add(1.0, 0.0, xh, xl)
    o_mx_h, o_mx_l = _dd_sub(1.0, 0.0, xh, xl)
    a00_h, a00_l = _dd_mul(eh, el, o_px_h, o_px_l)
    a01_h, a01_l = _dd_mul(eh, el, dts[:, None], 0.0)
    lh, ll = _dd_div(1.0, 0.0, ells[None, :], 0.0)
    l2h, l2l = _dd_mul(lh, ll, lh, ll)
    l2dt_h, l2dt_l = _dd_mul(l2h, l2l, dts[:, None], 0.0)
    a10_h, a10_l = _dd_mul(-eh, -el, l2dt_h, l2dt_l)
    a11_h, a11_l = _dd_mul(eh, el, o_mx_h, o_mx_l)

    x2h, x2l = _dd_mul(xh, xl, xh, xl)
    tx_h, tx_l = 2.0 * xh, 2.0 * xl
    tx2_h, tx2_l = 2.0 * x2h, 2.0 * x2l
    p_pos_h, p_pos_l = _dd_add(1.0, 0.0, tx_h, tx_l)
    p_pos_h, p_pos_l = _dd_add(p_pos_h, p_pos_l, tx2_h, tx2_l)
    ep_h, ep_l = _dd_mul(eh2, el2, p_pos_h, p_pos_l)
    q00_h, q00_l = _dd_mul(sigs2[None, :], 0.0, *_dd_sub(1.0, 0.0, ep_h, ep_l))

    p_neg_h, p_neg_l = _dd_add(*_dd_sub(1.0, 0.0, tx_h, tx_l), tx2_h, tx2_l)
    en_h, en_l = _dd_mul(eh2, el2, p_neg_h, p_neg_l)
    s2l2_h, s2l2_l = _dd_mul(sigs2[None, :], 0.0, l2h, l2l)
    q11_h, q11_l = _dd_mul(s2l2_h, s2l2_l, *_dd_sub(1.0, 0.0, en_h, en_l))

    s2l_h, s2l_l = _dd_mul(sigs2[None, :], 0.0, lh, ll)
    q01_h, q01_l = _dd_mul(s2l_h, s2l_l, *_dd_mul(tx2_h, tx2_l, eh2, el2))

    mh = np.zeros(dim, dtype=np.float64)
    ml = np.zeros(dim, dtype=np.float64)
    Ph = np.zeros((dim, dim), dtype=np.float64)
    Pl = np.zeros((dim, dim), dtype=np.float64)
    ev = np.arange(0, dim, 2)
    od = ev + 1
    Ph[ev, ev] = sigs2
    Ph[od, od], Pl[od, od] = s2l2_h[0], s2l2_l[0]

    ld_h, ld_l = 0.0, 0.0
    qf_h, qf_l = 0.0, 0.0
    for i in range(n):
        if i > 0:
            k = i - 1
            m_ev_h, m_ev_l = mh[ev], ml[ev]
            m_od_h, m_od_l = mh[od], ml[od]
            mh[ev], ml[ev] = _dd_add(
                *_dd_mul(a00_h[k], a00_l[k], m_ev_h, m_ev_l),
                *_dd_mul(a01_h[k], a01_l[k], m_od_h, m_od_l),
            )
            mh[od], ml[od] = _dd_add(
                *_dd_mul(a10_h[k], a10_l[k], m_ev_h, m_ev_l),
                *_dd_mul(a11_h[k], a11_l[k], m_od_h, m_od_l),
            )

            P_ev_h, P_ev_l = Ph[ev, :].copy(), Pl[ev, :].copy()
            P_od_h, P_od_l = Ph[od, :].copy(), Pl[od, :].copy()
            Ph[ev, :], Pl[ev, :] = _dd_add(
                *_dd_mul(a00_h[k][:, None], a00_l[k][:, None], P_ev_h, P_ev_l),
                *_dd_mul(a01_h[k][:, None], a01_l[k][:, None], P_od_h, P_od_l),
            )
            Ph[od, :], Pl[od, :] = _dd_add(
                *_dd_mul(a10_h[k][:, None], a10_l[k][:, None], P_ev_h, P_ev_l),
                *_dd_mul(a11_h[k][:, None], a11_l[k][:, None], P_od_h, P_od_l),
            )

            C_ev_h, C_ev_l = Ph[:, ev].copy(), Pl[:, ev].copy()
            C_od_h, C_od_l = Ph[:, od].copy(), Pl[:, od].copy()
            Ph[:, ev], Pl[:, ev] = _dd_add(
                *_dd_mul(C_ev_h, C_ev_l, a00_h[k][None, :], a00_l[k][None, :]),
                *_dd_mul(C_od_h, C_od_l, a01_h[k][None, :], a01_l[k][None, :]),
            )
            Ph[:, od], Pl[:, od] = _dd_add(
                *_dd_mul(C_ev_h, C_ev_l, a10_h[k][None, :], a10_l[k][None, :]),
                *_dd_mul(C_od_h, C_od_l, a11_h[k][None, :], a11_l[k][None, :]),
            )

            Ph[ev, ev], Pl[ev, ev] = _dd_add(Ph[ev, ev], Pl[ev, ev], q00_h[k], q00_l[k])
            Ph[od, od], Pl[od, od] = _dd_add(Ph[od, od], Pl[od, od], q11_h[k], q11_l[k])
            Ph[ev, od], Pl[ev, od] = _dd_add(Ph[ev, od], Pl[ev, od], q01_h[k], q01_l[k])
            Ph[od, ev], Pl[od, ev] = _dd_add(Ph[od, ev], Pl[od, ev], q01_h[k], q01_l[k])

        ph_h = np.zeros(dim, dtype=np.float64)
        ph_l = np.zeros(dim, dtype=np.float64)
        hm_h, hm_l = 0.0, 0.0
        for c in range(mc):
            ph_h, ph_l = _dd_add(ph_h, ph_l, Ph[:, 2 * c], Pl[:, 2 * c])
            hm_h, hm_l = _dd_add(hm_h, hm_l, float(mh[2 * c]), float(ml[2 * c]))
        sh, sl = float(nug[i]), 0.0
        for c in range(mc):
            sh, sl = _dd_add(sh, sl, float(ph_h[2 * c]), float(ph_l[2 * c]))
        vh, vl = _dd_sub(float(y[i]), 0.0, hm_h, hm_l)
        ld_h, ld_l = _dd_add(ld_h, ld_l, math.log(sh) + sl / sh, 0.0)
        qf_h, qf_l = _dd_add(qf_h, qf_l, *_dd_div(*_dd_mul(vh, vl, vh, vl), sh, sl))
        kh, kl = _dd_div(ph_h, ph_l, sh, sl)
        mh, ml = _dd_add(mh, ml, *_dd_mul(kh, kl, vh, vl))
        Ph, Pl = _dd_sub(Ph, Pl, *_dd_mul(kh[:, None], kl[:, None], ph_h[None, :], ph_l[None, :]))

    return (ld_h, ld_l), (qf_h, qf_l)


_ORACLE_CACHE = {}


def verify(inp, out, ref_out):
    _ = ref_out
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False
    try:
        ld = float(out[0])
        qf = float(out[1])
    except (TypeError, ValueError, OverflowError):
        return False
    if not (math.isfinite(ld) and math.isfinite(qf)) or qf <= 0.0:
        return False

    key = (
        inp["t"].tobytes(),
        inp["y"].tobytes(),
        inp["ells"].tobytes(),
        inp["sigs2"].tobytes(),
        inp["nugget"].tobytes(),
    )
    if key not in _ORACLE_CACHE:
        _ORACLE_CACHE[key] = _oracle_dd106(inp)
    (rld_h, rld_l), (rqf_h, rqf_l) = _ORACLE_CACHE[key]

    d_ld_h, d_ld_l = _dd_sub(ld, 0.0, rld_h, rld_l)
    d_qf_h, d_qf_l = _dd_sub(qf, 0.0, rqf_h, rqf_l)
    err_ld = abs(d_ld_h + d_ld_l) / (abs(rld_h) + 1.0)
    err_qf = abs(d_qf_h + d_qf_l) / (abs(rqf_h) + 1.0)
    return err_ld <= 2e-11 and err_qf <= 2e-11


def _load_fn(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solve


def run_public_check(candidate_path: str = '/app/solution.py', baseline_path: str = '/app/baseline.py') -> None:
    cases = int(globals().get('CASES', 6))
    groups = tuple(globals().get('TIMING_GROUPS') or ())
    seeds = [101 + i * 17 for i in range(cases)]
    if groups:
        w = len(groups)
        inputs = [generate_group(s, groups[i % w], i // w) for i, s in enumerate(seeds)]
    else:
        inputs = [generate(s) for s in seeds]
    base_fn = _load_fn(Path(baseline_path))
    cand_fn = _load_fn(Path(candidate_path))
    t0 = time.perf_counter()
    refs = [base_fn(copy.deepcopy(x)) for x in inputs]
    base_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    outs = [cand_fn(copy.deepcopy(x)) for x in inputs]
    cand_ms = (time.perf_counter() - t1) * 1000.0
    for idx, (x, out, ref) in enumerate(zip(inputs, outs, refs)):
        if not verify(copy.deepcopy(x), copy.deepcopy(out), copy.deepcopy(ref)):
            raise SystemExit(f'[FAIL] Public case {idx} failed mathematical certificate.')
    ratio = base_ms / max(cand_ms, 1e-6)
    print(f'[PASS] {len(inputs)} public cases verified | baseline={base_ms:.2f} ms, candidate={cand_ms:.2f} ms ({ratio:.2f}x)')


if __name__ == '__main__':
    _here = Path(__file__).resolve().parent
    _def_cand = str(_here / 'solution.py') if (_here / 'solution.py').is_file() else '/app/solution.py'
    _def_base = str(_here / 'baseline.py') if (_here / 'baseline.py').is_file() else '/app/baseline.py'
    cand = sys.argv[1] if len(sys.argv) > 1 else _def_cand
    base = sys.argv[2] if len(sys.argv) > 2 else _def_base
    run_public_check(cand, base)
