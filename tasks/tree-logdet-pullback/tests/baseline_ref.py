"""Batched tree contraction, selected inversion and a dense low-rank update."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order


def tr(a):
    return a.swapaxes(-1, -2)


def solve(inp):
    D = inp["D"].copy()
    n = len(D)
    U = inp["U"]
    r = U.shape[1]
    rhs = U.reshape(n, 3, r).copy()
    i, j = inp["edges"].T
    graph = csr_matrix((np.ones(n-1), (i, j)), shape=(n, n))
    _, parent = breadth_first_order(graph, 0, directed=False)
    forward = parent[i] == j
    child = np.where(forward, i, j)
    link = np.empty_like(D)
    link[child] = np.where(forward[:, None, None], inp["B"], tr(inp["B"]))

    # Rake leaves and compress non-adjacent unary vertices in the same round.
    # Local minima of a deterministic permutation break ties along spines.
    active = np.arange(1, n)
    priority = (np.arange(n, dtype=np.int64) * 2654435761) % 4294967296
    rounds = []
    logdet = 0.0
    while active.size:
        parents = parent[active]
        degree = np.bincount(parents, minlength=n)
        only = np.zeros(n, dtype=int)
        only[parents] = active
        unary = active[degree[active] == 1]
        v = unary[(degree[only[unary]] > 0) &
                  (priority[unary] < priority[only[unary]]) &
                  (priority[unary] < priority[parent[unary]])]
        c = only[v]
        k = len(c)
        nodes = np.concatenate((v, active[degree[active] == 0]))
        p = parent[nodes]
        pivot = D[nodes]
        inv = np.linalg.inv(pivot)
        logdet += np.linalg.slogdet(pivot)[1].sum()
        up = inv @ link[nodes]
        down = inv[:k] @ tr(link[c])
        z = inv @ rhs[nodes]
        np.subtract.at(D, p, tr(link[nodes]) @ up)
        np.subtract.at(rhs, p, tr(link[nodes]) @ z)
        D[c] -= link[c] @ down
        rhs[c] -= link[c] @ z[:k]
        link[c] = -link[c] @ up[:k]
        parent[c] = p[:k]
        rounds.append((nodes, p, c, inv, up, down, z))
        degree[v] = 0
        active = active[degree[active] != 0]

    cov = np.empty_like(D)
    edge = np.empty_like(D)
    cov[0] = np.linalg.inv(D[0])
    logdet += np.linalg.slogdet(D[0])[1]
    rhs[0] = cov[0] @ rhs[0]
    for nodes, p, c, inv, up, down, z in reversed(rounds):
        k = len(c)
        z -= up @ rhs[p]
        z[:k] -= down @ rhs[c]
        rhs[nodes] = z
        # edge[c] still holds the child-parent shortcut covariance here.
        vp = -up @ cov[p]
        vp[:k] -= down @ edge[c]
        vc = -up[:k] @ tr(edge[c]) - down @ cov[c]
        inv -= vp @ tr(up)
        inv[:k] -= vc @ tr(down)
        cov[nodes] = inv
        edge[nodes] = vp
        edge[c] = tr(vc)

    X = rhs.reshape(3*n, r)
    L = np.linalg.cholesky(np.eye(r) + U.T @ X)
    Y = solve_triangular(L, X.T, lower=True, check_finite=False)
    response = solve_triangular(L, Y, lower=True, trans="T", check_finite=False).T
    response *= 2
    Y = Y.T.reshape(n, 3, r)
    cross = np.where(forward[:, None, None], edge[child], tr(edge[child]))
    return {"logdet": float(logdet + 2*np.log(L.diagonal()).sum()),
            "diag": cov - Y @ tr(Y),
            "cross": 2 * (cross - Y[i] @ tr(Y[j])),
            "response": response}
