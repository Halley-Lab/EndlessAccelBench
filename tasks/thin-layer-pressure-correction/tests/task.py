"""Cell-centred pressure correction on a thin three-dimensional domain."""

import numpy as np

MODE = "speedup"
CASES = 6
ROUNDS = 7
TIME_LIMIT_S = 30.0
TIMING_GROUPS = ("multiscale_fronts", "stratified_jets")


def worked_sample():
    shape = (2, 2, 2)
    inp = {
        "ah": np.broadcast_to([1., 3.], shape).copy(),
        "az": np.broadcast_to(np.array([1., 3.])[:, None, None], shape).copy(),
        "c": np.ones(shape),
        "f": np.array([[[-4.5, 15.5], [9.5, 53.5]], [[27.5, 79.5], [41.5, 117.5]]]),
    }
    return inp, np.arange(1., 9.).reshape(shape)


def _layer(rng, group, shape, strength, contrast, waves):
    z, y, x = np.ogrid[tuple(slice(n) for n in shape)]
    z, y, x = [(a + 0.5) * (2 * np.pi / n) for a, n in zip((z, y, x), shape)]
    p = rng.uniform(-np.pi, np.pi, 8)
    flow = np.sin(x + p[0] + 0.5 * np.cos(y - z)) * np.cos(y - 0.3 * z + p[1])
    shear = np.sin(2 * y + p[2] + np.cos(x + z + p[3]))
    if group == "multiscale_fronts":
        # Broad oblique transitions with fine structure on both sides.
        fine = np.sin(waves * x + 2 * y - z + p[4]) * np.cos(waves * y + z + p[5])
        medium = np.tanh(1.6 * flow + 0.7 * shear + 0.45 * fine)
        vertical = 0.6 * medium + 0.4 * np.cos(z + 2 * x - y + p[6])
    elif group == "stratified_jets":
        # Discontinuous strata with narrow meandering high-mobility bands.
        strata = np.sign(np.cos(waves * z + 0.6 * flow + p[4]))
        jet = np.cos(2 * y + 0.9 * np.sin(2 * x + z + p[5]) + p[6])
        medium = 0.55 * strata + 0.45 * np.tanh(4 * (jet - 0.5))
        vertical = -0.6 * strata + 0.4 * shear
    else:
        raise ValueError("unknown timing group")

    ah = np.exp(contrast * medium)
    az = strength * np.exp(0.7 * contrast * vertical)
    c = rng.uniform(0.015, 0.035) * np.exp(0.45 * flow - 0.25 * shear)
    # Excite column means and vertical fluctuations independently of the solver.
    f = flow + 0.6 * np.cos(x - 2 * y + p[7]) + 0.4 * np.sin(2 * z + y + p[4])
    f += rng.normal(0., 0.22, shape)
    return {"ah": ah, "az": az, "c": c, "f": f}


def generate_group(seed, group, index):
    rng = np.random.default_rng(seed)
    shape = ((8, 27, 32), (10, 34, 40), (12, 40, 48))[index]
    return _layer(rng, group, shape, rng.uniform(30, 55), 1.05, 2 + index)


def generate_holdout_group(seed, group, index):
    rng = np.random.default_rng(seed)
    nz, ny, nx = ((12, 39, 48), (14, 50, 64), (16, 64, 80))[index]
    shape = (nz, ny + int(rng.integers(4)), nx + int(rng.integers(4)))
    return _layer(rng, group, shape, rng.uniform(150, 220), 1.9, 4 + index)


def encode_input(inp):
    dims = np.asarray(inp["f"].shape[::-1], dtype="<u4")
    return dims.tobytes() + b"".join(
        np.asarray(inp[key], dtype="<f8").tobytes() for key in ("ah", "az", "c", "f")
    )


def decode_output(inp, raw):
    f = inp["f"]
    if len(raw) != 8 * f.size:
        raise ValueError("expected one binary64 pressure per cell")
    return np.frombuffer(raw, dtype="<f8").reshape(f.shape).astype(np.float64, copy=True)


def _residual(inp, u, rhs):
    r = inp["c"] * u - rhs
    for axis, a in enumerate((inp["az"], inp["ah"], inp["ah"])):
        v = np.moveaxis(u, axis, 0)
        k = np.moveaxis(a, axis, 0)
        d = np.moveaxis(r, axis, 0)
        # Count each interior face once with opposite signs in adjacent cells.
        flux = (v[:-1] - v[1:]) * (2.0 / (1.0 / k[:-1] + 1.0 / k[1:]))
        d[:-1] += flux
        d[1:] -= flux
        if axis != 0:
            # Half a cell to the lateral Dirichlet wall. Both lids are sealed.
            d[0] += 2.0 * k[0] * v[0]
            d[-1] += 2.0 * k[-1] * v[-1]
    return r


def verify(inp, out, ref_out):
    if not isinstance(out, np.ndarray) or np.ma.isMaskedArray(out):
        return False
    f = inp["f"]
    u = np.asarray(out)
    if u.shape != f.shape or u.dtype != np.float64 or not np.isfinite(u).all():
        return False
    scale = float(np.max(np.abs(f)))
    peak = float(np.max(np.abs(u)))
    if not np.isfinite(scale):
        return False
    if scale == 0.0:
        return peak == 0.0

    # At a maximum of |u|, signed outward fluxes are nonnegative. Any
    # admissible u therefore satisfies c_min * peak <= (1 + tol) * scale.
    # Multiply by a factor <= 1 before dividing, even for tiny forcing.
    if peak * (0.5 * min(1.0, float(inp["c"].min()))) > scale:
        return False
    rhs = f / scale
    r = _residual(inp, u / scale, rhs)
    return bool(np.max(np.abs(r)) <= 1e-8 and np.sum(r * r) <= 1e-18 * np.sum(rhs * rhs))
