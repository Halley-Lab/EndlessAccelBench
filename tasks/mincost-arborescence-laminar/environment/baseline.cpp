// Chu-Liu/Edmonds with flat incoming lists and iterative cycle expansion.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {
using Index = int32_t;
using Cost = int64_t;
using Indices = std::vector<Index>;

struct Graph {
    Index n, m, root;
    Indices tail, head, cost;
};

struct Answer {
    Cost total;
    Indices edge, parent;
    std::vector<Cost> price;
};

// Visit enclosing cycles first. An arc entering x at v supersedes precisely
// the choices on the chain from v up to (but excluding) x. Each is erased once.
void expand(const Graph& g, Answer& ans, Indices& choice) {
    const Index n = g.n, k = Index(ans.parent.size());
    for (Index x = k - 1; x >= 0; --x) {
        if (ans.parent[x] == -1) ans.parent[x] = k;
        const Index e = choice[x];
        if (e == -1) continue;
        const Index v = g.head[e];
        ans.edge[v] = e;
        ans.total += g.cost[e];
        for (Index u = v; u != x; u = ans.parent[u]) choice[u] = -1;
    }

    // Zero-price contractions aid reconstruction but contribute to no cut
    // charge. Lift their children to the nearest retained ancestor.
    Indices label(k + 1);
    Index count = n;
    for (Index x = n; x < k; ++x)
        if (ans.price[x] > 0) label[x] = count++;
    label[k] = count;
    for (Index x = k - 1; x >= n; --x)
        if (ans.price[x] == 0) label[x] = label[ans.parent[x]];
    for (Index x = 0; x < k; ++x) {
        if (x >= n && ans.price[x] == 0) continue;
        const Index dest = x < n ? x : label[x];
        ans.parent[dest] = label[ans.parent[x]];
        ans.price[dest] = ans.price[x];
    }
    ans.parent.resize(count);
    ans.price.resize(count);
}

struct Arc {
    Index tail, id;
    int32_t cost;
};

bool solve(const Graph& g, Answer& ans) {
    const Index n = g.n;
    Indices offset(n + 1, 0);
    for (Index v : g.head) ++offset[v + 1];
    for (Index v = 1; v <= n; ++v) offset[v] += offset[v - 1];
    Indices cursor = offset;
    std::vector<Arc> incoming(g.m), active(g.m);
    for (Index e = 0; e < g.m; ++e)
        incoming[cursor[g.head[e]]++] = {g.tail[e], e, g.cost[e]};

    ans = {0, Indices(n, -1), Indices(2 * n, -1), std::vector<Cost>(2 * n)};
    Indices choice(2 * n, -1), stamp(2 * n), begin(2 * n), path;
    path.reserve(n);
    stamp[g.root] = -1;
    Index k = n, clock = 0;
    for (Index start = 0; start < n; ++start) {
        if (stamp[start]) continue;
        // Follow minimum incoming arcs backwards until this path reaches
        // the root or a finished path. Its components partition a contiguous
        // interval of discovery times, even after nested contractions.
        const Index first = clock + 1;
        path.clear();
        Index v = start, end = 0;
        while (stamp[v] == 0 || stamp[v] >= first) {
            Index x;
            Arc best{0, -1, std::numeric_limits<int32_t>::max()};
            if (stamp[v] == 0) {
                x = v;
                stamp[x] = ++clock;
                begin[x] = end;
                for (Index j = offset[v]; j < offset[v + 1]; ++j) {
                    const Arc a = incoming[j];
                    active[end++] = a;
                    if (a.cost < best.cost) best = a;
                }
            } else {
                // The new cycle is a suffix. Merge its lists in place,
                // discarding internal arcs and keeping original edge IDs.
                Index left = Index(path.size()) - 1;
                while (stamp[path[left]] > stamp[v]) --left;
                x = k++;
                const Index cut = stamp[path[left]];
                stamp[x] = cut;
                begin[x] = begin[path[left]];
                Index write = begin[x];
                for (Index i = left; i < Index(path.size()); ++i) {
                    const Index child = path[i];
                    ans.parent[child] = x;
                    const Index stop = i + 1 < Index(path.size()) ? begin[path[i + 1]] : end;
                    const int32_t shift = int32_t(ans.price[child]);
                    // The first reduction is a difference of input costs.
                    // Later reductions only decrease nonnegative costs.
                    for (Index j = begin[child]; j < stop; ++j) {
                        Arc a = active[j];
                        if (stamp[a.tail] >= cut) continue;
                        a.cost -= shift;
                        active[write++] = a;
                        if (a.cost < best.cost) best = a;
                    }
                }
                end = write;
                path.resize(left);
            }
            if (best.id == -1) return false;
            ans.price[x] = best.cost;
            choice[x] = best.id;
            path.push_back(x);
            v = best.tail;
        }
    }
    ans.parent.resize(k);
    ans.price.resize(k);
    expand(g, ans, choice);
    return true;
}

template <typename T>
bool read(std::vector<T>& a) {
    return std::fread(a.data(), sizeof(T), a.size(), stdin) == a.size();
}

template <typename T>
bool write(const std::vector<T>& a) {
    return std::fwrite(a.data(), sizeof(T), a.size(), stdout) == a.size();
}
}  // namespace

// Little-endian Harbor batch protocol.
int main() {
    uint32_t count;
    if (std::fread(&count, 4, 1, stdin) != 1) return 1;
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t bytes;
        Graph g{};
        if (std::fread(&bytes, 8, 1, stdin) != 1 || std::fread(&g.n, 4, 1, stdin) != 1 ||
            std::fread(&g.m, 4, 1, stdin) != 1 || std::fread(&g.root, 4, 1, stdin) != 1 ||
            g.n < 2 || g.n > 65536 || g.m < g.n - 1 || g.m > 1000000 ||
            g.root < 0 || g.root >= g.n || bytes != 12 + 12 * uint64_t(g.m)) return 1;
        g.tail.resize(g.m);
        g.head.resize(g.m);
        g.cost.resize(g.m);
        if (!read(g.tail) || !read(g.head) || !read(g.cost)) return 1;
        for (Index e = 0; e < g.m; ++e) {
            if (g.tail[e] < 0 || g.tail[e] >= g.n || g.head[e] < 0 || g.head[e] >= g.n ||
                g.tail[e] == g.head[e] || g.head[e] == g.root ||
                g.cost[e] < -1000000000 || g.cost[e] > 1000000000) return 1;
        }
        Answer ans;
        if (!solve(g, ans)) return 2;
        const Index k = Index(ans.parent.size());
        const uint64_t length = 12 + 4 * uint64_t(g.n) + 12 * uint64_t(k);
        if (std::fwrite(&length, 8, 1, stdout) != 1 || std::fwrite(&ans.total, 8, 1, stdout) != 1 ||
            std::fwrite(&k, 4, 1, stdout) != 1 || !write(ans.edge) ||
            !write(ans.parent) || !write(ans.price)) return 2;
    }
    return std::fflush(stdout) == 0 ? 0 : 2;
}
