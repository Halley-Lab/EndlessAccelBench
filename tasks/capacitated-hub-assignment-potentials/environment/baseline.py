"""Clean 1.00x baseline for Capacitated Hub Assignment & Complementary-Slackness Potentials.

Combines quantile coordinate-ascent dual warm-starting (`np.partition`) with incremental touched-hub
row maintenance and bulk multi-source Dijkstra on the compact M-hub exchange graph.
"""

import numpy as np


def solve(inp):
    W = np.asarray(inp["W"], dtype=np.int64)
    cap = np.asarray(inp["cap"], dtype=np.int64)
    ni, nh = W.shape
    inf_cost = np.int64(1 << 60)
    idx_n = np.arange(ni)
    idx_h = np.arange(nh)

    if nh == 1:
        v = np.zeros(1, dtype=np.int64)
        return {"assign": np.zeros(ni, dtype=np.int64), "u": W[:, 0].copy(), "v": v}

    v = np.zeros(nh, dtype=np.int64)
    assign = np.argmin(W, axis=1).astype(np.int64)

    # Coordinate-ascent dual warm-start via parallel column order statistics
    big = np.int64(1 << 50)
    k_max = int(cap.max()) - 1
    best_v = v
    best_assign = assign
    best_sur = ni + 1
    for _ in range(10):
        D = W - v[None, :]
        am = D.argmin(axis=1)
        sur = int(np.maximum(0, np.bincount(am, minlength=nh) - cap).sum())
        if sur < best_sur:
            best_sur = sur
            best_v = v.copy()
            best_assign = am
            if sur == 0:
                break
        m1 = D[idx_n, am]
        D[idx_n, am] = big
        m2 = D.min(axis=1)
        B = W - m1[:, None]
        B[idx_n, am] = W[idx_n, am] - m2
        if k_max < ni - 1:
            part = np.partition(B, k_max, axis=0)[: k_max + 1]
        else:
            part = B
        part = np.sort(part, axis=0)
        v = part[cap - 1, idx_h].copy()

    v = best_v
    assign = np.asarray(best_assign, dtype=np.int64)
    if best_sur == 0:
        u = W[idx_n, assign] - v[assign]
        return {"assign": assign, "u": u, "v": v}

    counts = np.bincount(assign, minlength=nh).astype(np.int64)
    order = np.argsort(assign, kind="stable")
    bounds = np.searchsorted(assign[order], np.arange(nh + 1))
    groups = [order[bounds[a] : bounds[a + 1]].copy() for a in range(nh)]

    exch = np.empty((nh, nh), dtype=np.int64)
    wit = np.empty((nh, nh), dtype=np.int64)
    for a in range(nh):
        g = groups[a]
        if g.size:
            diff = W[g] - W[g, a][:, None]
            pos = diff.argmin(axis=0)
            exch[a] = diff[pos, idx_h]
            wit[a] = g[pos]
        else:
            exch[a] = inf_cost
            wit[a] = -1

    while True:
        surplus = np.flatnonzero(counts > cap)
        if surplus.size == 0:
            break

        rs = exch[surplus] + v[surplus][:, None] - v[None, :]
        dist = rs.min(axis=0)
        par = surplus[rs.argmin(axis=0)]
        used = np.zeros(nh, dtype=bool)
        used[surplus] = True
        dist[surplus] = 0
        par[surplus] = surplus
        sink = -1

        for _ in range(nh):
            cand = np.where(used, inf_cost, dist)
            uh = int(cand.argmin())
            du = int(cand[uh])
            if du >= inf_cost:
                break
            used[uh] = True
            if counts[uh] < cap[uh]:
                sink = uh
                break
            nd = du + exch[uh] + int(v[uh]) - v
            imp = (~used) & (exch[uh] < inf_cost) & (nd < dist)
            if bool(np.any(imp)):
                dist[imp] = nd[imp]
                par[imp] = uh

        v[used] -= int(dist[sink]) - dist[used]

        path = [sink]
        cur = sink
        while int(par[cur]) != cur:
            cur = int(par[cur])
            path.append(cur)

        for step_i in range(len(path) - 1):
            b0 = path[step_i]
            a0 = path[step_i + 1]
            item = int(wit[a0, b0])
            ga = groups[a0]
            groups[a0] = ga[ga != item]
            groups[b0] = np.append(groups[b0], item)
            assign[item] = b0

        counts[path[-1]] -= 1
        counts[sink] += 1

        for a in set(path):
            g = groups[a]
            if g.size:
                diff = W[g] - W[g, a][:, None]
                pos = diff.argmin(axis=0)
                exch[a] = diff[pos, idx_h]
                wit[a] = g[pos]
            else:
                exch[a] = inf_cost
                wit[a] = -1

    u = W[idx_n, assign] - v[assign]
    return {"assign": assign, "u": u, "v": v}
