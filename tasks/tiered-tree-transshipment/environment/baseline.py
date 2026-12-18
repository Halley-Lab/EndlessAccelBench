"""Level-batched convolution of compressed marginal costs on a tree."""
import numpy as np


def solve(inp):
    parent = inp["parent"]
    n = len(parent)
    first = np.r_[1, 1 + np.bincount(parent[1:], minlength=n).cumsum()]
    levels = [(0, 1)]
    while levels[-1][1] < n:
        lo = levels[-1][1]
        levels.append((lo, first[lo]))

    # Coordinates, cumulative volumes and slopes fit in signed 32 bits.
    # Sorting keys combine parent and slope, so they need 64 bits.
    up, down = inp["cap"].T.astype(np.int32, order="C")
    tu, td = inp["tier"].T.astype(np.int32, order="C")
    ru, rd = inp["rate"].T.astype(np.int32, order="C")
    su, sd = inp["surcharge"].T.astype(np.int32, order="C")
    shift = inp["demand"].astype(np.int32)
    np.add.at(shift, parent[1:], down[1:])
    floor, ceiling = -inp["discard"].astype(np.int32), inp["buy"].astype(np.int32)
    messages = []
    for lo, hi in reversed(levels):
        sl = slice(lo, hi)
        width = down[sl] + up[sl]
        origin = down[sl] - shift[sl]
        cut = np.clip(origin, 0, width)
        d = down[sl]
        if hi == n:
            # Leaves have one trade breakpoint and three toll changes.
            points = np.column_stack((d - td[sl], d, d + tu[sl], width, cut))
            points.sort(axis=1)
            delta = np.diff(points, axis=1, prepend=np.zeros((hi-lo, 1), np.int32))
            rows, cols = np.nonzero(delta)
            ids = rows + lo
            pos = points[rows, cols]
            length = delta[rows, cols]
            base = np.where(pos <= cut[rows], floor[ids], ceiling[ids])
        else:
            # Signed slopes need 20 bits. Each length is in [1,1024].
            key = (parent[ids] << 31) + (price << 11) + length
            key.sort()
            p = (key + (1 << 30)) >> 31
            slope = ((key - (p << 31)) >> 11).astype(np.int32)
            ends = (key & 2047).cumsum(dtype=np.int32)
            if lo == 0:
                rank = shift[0]
                if rank < 0:
                    root = floor[0]
                elif rank >= ends[-1]:
                    root = ceiling[0]
                else:
                    root = np.clip(slope[np.searchsorted(ends, rank+1)], floor[0], ceiling[0])
                break

            # Each node owns a disjoint interval [2048*i, 2048*i + width].
            # Insert disposal and purchase as the outside marginal runs.
            start = np.arange(lo, hi, dtype=np.int32) << 11
            finish = start + width
            index = p - lo
            k = np.bincount(index, minlength=hi-lo)
            prefix = k.cumsum()
            offset = np.r_[np.int32(0), ends][prefix-k]
            ends += (start + origin - offset)[index]
            np.clip(ends, start[index], finish[index], out=ends)
            np.clip(slope, floor[p], ceiling[p], out=slope)
            last = prefix + 2*np.arange(hi-lo) + 1
            head = last - k - 1
            bounds = np.empty(last[-1]+1, dtype=np.int32)
            costs = np.empty_like(bounds)
            mid = np.arange(len(p)) + 2*index + 1
            bounds[mid], costs[mid] = ends, slope
            bounds[head], costs[head] = start + cut, floor[sl]
            bounds[last], costs[last] = finish, ceiling[sl]
            keep = (bounds & 2047) != 0
            keep[1:] &= bounds[1:] != bounds[:-1]
            bounds, costs = bounds[keep], costs[keep]
            keep = np.ones(len(bounds), bool)
            keep[:-1] = (costs[1:] != costs[:-1]) | ((bounds[1:] ^ bounds[:-1]) >= 2048)
            bounds, costs = bounds[keep], costs[keep]

            # Merge the three ordered tariff cuts into each slope sequence.
            zero = start + d
            cuts = np.column_stack((zero-td[sl], zero, zero+tu[sl])).ravel()
            at = np.searchsorted(bounds, cuts)
            missing = bounds[at] != cuts
            cuts, at = cuts[missing], at[missing]
            insert = at + np.arange(len(at))
            original = np.ones(len(bounds)+len(at), bool)
            original[insert] = False
            end = np.empty(len(original), np.int32)
            base = np.empty_like(end)
            end[original], base[original] = bounds, costs
            end[insert], base[insert] = cuts, costs[at]
            ids, pos = end >> 11, end & 2047
            length = np.diff(pos, prepend=np.int32(0))
            reset = np.zeros(len(ids), bool)
            reset[1:] = ids[1:] != ids[:-1]
            length[reset] = pos[reset]

        q = pos - down[ids]
        toll = np.where(q > 0, ru[ids] + su[ids]*(q > tu[ids]),
                        -rd[ids] - sd[ids]*(q <= -td[ids]))
        price = base + toll
        starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1]
        messages.append((sl, ids, starts, pos, price, base))

    flow = np.zeros(n, dtype=np.int32)
    prices = np.empty(n, dtype=np.int32)
    prices[0] = root
    for sl, ids, starts, pos, price, base in reversed(messages):
        par = parent[sl]
        z = prices[par]
        # Coalescing leaves at most one tied run per child.
        split = starts + np.add.reduceat(price < prices[parent[ids]], starts, dtype=np.int32)
        last = np.r_[starts[1:], len(pos)] - 1
        nxt = np.minimum(split, last)
        less = np.where(split > starts, pos[split-1], 0)
        ties = np.where(price[nxt] == z, pos[nxt]-less, 0)
        prefix = np.r_[0, less.cumsum()]
        start = first[par] - sl.start
        count = prefix[first[par+1] - sl.start] - prefix[start]
        before = ties.cumsum() - ties
        need = flow[par] + shift[par] - count - (before - before[start])
        take = np.clip(need, 0, ties)
        flow[sl] = less + take - down[sl]
        left = np.maximum(split - 1 + (take > 0), starts)
        right = np.minimum(split + ((ties > 0) & (take == ties)), last)
        prices[sl] = np.clip(z - price[left] + base[left], base[left], base[right])
    return {"flow": flow, "price": prices}
