"""Banded continuation for quadratic effort-constrained trajectory tracking."""

import numpy as np
from scipy import linalg, sparse


def _lower_band(matrix, width):
    lower = sparse.tril(matrix, format="coo")
    band = np.zeros((width, matrix.shape[0]), order="F")
    band[lower.row - lower.col, lower.col] = lower.data
    return band


def _system(inp):
    t, d = inp["target"].shape
    n = t * d
    # Assemble the three block diagonals directly in block sparse row format.
    dynamics = sum(
        sparse.bsr_matrix(
            (blocks[k:], np.arange(t - k), np.maximum(np.arange(t + 1) - k, 0)),
            shape=(n, n),
        )
        for k, blocks in enumerate(inp["blocks"])
    ).tocsr()
    weights = inp["w"].ravel()
    h = dynamics.T @ dynamics.multiply(inp["p"].reshape(-1, 1))
    h = h + sparse.diags(inp["q"].ravel())
    g = dynamics.T @ dynamics.multiply(weights[:, None])
    rhs = (inp["q"] * inp["target"]).ravel()
    return dynamics, weights, _lower_band(h, 3 * d), _lower_band(g, 3 * d), rhs


def solve(inp):
    dynamics, weights, h, g, rhs = _system(inp)
    adjoint = dynamics.T
    caps = inp["budgets"]
    paths = np.empty((len(caps), len(rhs)))
    prices = np.empty_like(caps)

    def evaluate(price):
        factor = linalg.cholesky_banded(
            h + price * g, lower=True, overwrite_ab=True, check_finite=False
        )
        x = linalg.cho_solve_banded((factor, True), rhs, check_finite=False)
        u = dynamics @ x
        weighted = weights * u
        return x, u @ weighted, adjoint @ weighted, factor

    # Decreasing budgets give increasing multipliers. Reuse the previous
    # optimum, including its factorization, to start the next Newton solve.
    price = 0.0
    x, energy, gx, factor = evaluate(price)
    for i in np.argsort(-caps):
        cap = caps[i]
        for _ in range(30):
            if (price == 0 and energy <= cap) or abs(energy - cap) <= 5e-13 * cap:
                break
            # Newton on 1/sqrt(energy). Its derivative uses one more solve
            # with the same Cholesky factor since x' = -(H + price G)^-1 Gx.
            step = linalg.cho_solve_banded((factor, True), gx, check_finite=False)
            price = max(0.0, price + energy * (np.sqrt(energy / cap) - 1) / (gx @ step))
            x, energy, gx, factor = evaluate(price)
        else:
            raise ArithmeticError("Effort constraint did not converge")
        paths[i] = x
        prices[i] = price
    return paths.reshape(len(caps), *inp["target"].shape), prices
