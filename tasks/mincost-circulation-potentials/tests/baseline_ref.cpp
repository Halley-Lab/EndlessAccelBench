// Proposer's clean 1.00x single-CPU -O3 C++17 baseline (`environment/baseline.cpp`).
// Compiled out-of-clock with locked verifier flags: `-O3 -std=c++17 -fno-fast-math` (1 CPU, zero OpenMP/pthreads).
//
// Algorithm: Capacity-Scaling Minimum-Cost Flow with Johnson Reduced-Cost Node Potentials,
// flat CSR residual arrays, 4-ary min-heap Dijkstra with generation-stamped distances,
// and bottleneck path augmentation (Ahuja, Magnanti & Orlin 1993, Section 10.2).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

struct Instance {
    int32_t n = 0;
    int32_t m = 0;
    std::vector<int32_t> u;
    std::vector<int32_t> v;
    std::vector<int64_t> lower;
    std::vector<int64_t> upper;
    std::vector<int64_t> cost;
    std::vector<int64_t> supply;
};

struct Solution {
    int64_t optimal_cost = 0;
    std::vector<int64_t> flows;
    std::vector<int64_t> potentials;
};

struct MinHeap4 {
    std::vector<int64_t> key;
    std::vector<int32_t> node;

    void clear() {
        key.clear();
        node.clear();
    }
    bool empty() const { return key.empty(); }
    int64_t top_key() const { return key[0]; }
    int32_t top_node() const { return node[0]; }

    void push(int64_t k, int32_t v) {
        key.push_back(k);
        node.push_back(v);
        size_t i = key.size() - 1;
        while (i > 0) {
            const size_t p = (i - 1) >> 2;
            if (key[p] <= k) break;
            key[i] = key[p];
            node[i] = node[p];
            i = p;
        }
        key[i] = k;
        node[i] = v;
    }

    void pop() {
        const int64_t lk = key.back();
        const int32_t lv = node.back();
        key.pop_back();
        node.pop_back();
        if (key.empty()) return;
        const size_t sz = key.size();
        size_t i = 0;
        while (true) {
            size_t c = (i << 2) + 1;
            if (c >= sz) break;
            size_t best = c;
            const size_t end = c + 4 < sz ? c + 4 : sz;
            for (++c; c < end; ++c) {
                if (key[c] < key[best]) best = c;
            }
            if (key[best] >= lk) break;
            key[i] = key[best];
            node[i] = node[best];
            i = best;
        }
        key[i] = lk;
        node[i] = lv;
    }
};

Solution solve_instance(const Instance& inst) {
    const int32_t n = inst.n;
    const int32_t m = inst.m;

    std::vector<int64_t> excess = inst.supply;
    std::vector<int64_t> span(m);
    std::vector<int32_t> row_ptr(n + 1, 0);

    int64_t max_cap = 1;
    for (int32_t e = 0; e < m; ++e) {
        const int64_t sp = inst.upper[e] - inst.lower[e];
        span[e] = sp;
        if (sp > max_cap) max_cap = sp;
        const int32_t u = inst.u[e];
        const int32_t v = inst.v[e];
        if (u == v) continue;
        row_ptr[u + 1] += 1;
        row_ptr[v + 1] += 1;
        excess[u] -= inst.lower[e];
        excess[v] += inst.lower[e];
    }
    for (int32_t i = 0; i < n; ++i) {
        row_ptr[i + 1] += row_ptr[i];
        const int64_t a = excess[i] >= 0 ? excess[i] : -excess[i];
        if (a > max_cap) max_cap = a;
    }

    const int32_t num_arcs = row_ptr[n];
    std::vector<int32_t> cursor(row_ptr.begin(), row_ptr.end() - 1);
    std::vector<int32_t> head(num_arcs);
    std::vector<int32_t> rev(num_arcs);
    std::vector<int64_t> cap(num_arcs);
    std::vector<int64_t> cost(num_arcs);
    std::vector<int32_t> fwd_idx(m, -1);

    for (int32_t e = 0; e < m; ++e) {
        const int32_t u = inst.u[e];
        const int32_t v = inst.v[e];
        if (u == v) continue;
        const int32_t pf = cursor[u]++;
        const int32_t pr = cursor[v]++;
        head[pf] = v;
        rev[pf] = pr;
        cap[pf] = span[e];
        cost[pf] = inst.cost[e];
        head[pr] = u;
        rev[pr] = pf;
        cap[pr] = 0;
        cost[pr] = -inst.cost[e];
        fwd_idx[e] = pf;
    }

    int64_t delta = 1;
    while (delta <= max_cap / 2) delta <<= 1;

    std::vector<int64_t> pi(n, 0);
    std::vector<int64_t> dist(n, 0);
    std::vector<int32_t> dist_gen(n, 0);
    std::vector<int32_t> par_arc(n, -1);
    std::vector<int32_t> settled;
    settled.reserve(n);
    MinHeap4 pq;
    int32_t gen = 0;

    for (; delta >= 1; delta >>= 1) {
        for (int32_t x = 0; x < n; ++x) {
            const int64_t px = pi[x];
            for (int32_t a = row_ptr[x]; a < row_ptr[x + 1]; ++a) {
                if (cap[a] >= delta && cost[a] - px + pi[head[a]] < 0) {
                    const int64_t push = cap[a];
                    cap[a] = 0;
                    cap[rev[a]] += push;
                    excess[x] -= push;
                    excess[head[a]] += push;
                }
            }
        }

        int32_t src_hint = 0;
        int32_t def_hint = 0;
        while (true) {
            int32_t src = -1;
            for (int32_t k = 0; k < n; ++k) {
                const int32_t i = (src_hint + k < n) ? (src_hint + k) : (src_hint + k - n);
                if (excess[i] >= delta) {
                    src = i;
                    src_hint = i;
                    break;
                }
            }
            if (src < 0) break;

            bool has_def = false;
            for (int32_t k = 0; k < n; ++k) {
                const int32_t i = (def_hint + k < n) ? (def_hint + k) : (def_hint + k - n);
                if (excess[i] <= -delta) {
                    has_def = true;
                    def_hint = i;
                    break;
                }
            }
            if (!has_def) break;

            ++gen;
            pq.clear();
            settled.clear();
            dist[src] = 0;
            dist_gen[src] = gen;
            par_arc[src] = -1;
            pq.push(0, src);
            int32_t sink = -1;

            while (!pq.empty()) {
                const int64_t d = pq.top_key();
                const int32_t x = pq.top_node();
                pq.pop();
                if (dist_gen[x] != gen || d != dist[x]) continue;
                if (excess[x] <= -delta) {
                    sink = x;
                    break;
                }
                settled.push_back(x);
                const int64_t px = pi[x];
                for (int32_t a = row_ptr[x]; a < row_ptr[x + 1]; ++a) {
                    if (cap[a] < delta) continue;
                    const int32_t y = head[a];
                    const int64_t nd = d + (cost[a] - px + pi[y]);
                    if (dist_gen[y] != gen || nd < dist[y]) {
                        dist[y] = nd;
                        dist_gen[y] = gen;
                        par_arc[y] = a;
                        pq.push(nd, y);
                    }
                }
            }

            if (sink < 0) break;

            const int64_t dt = dist[sink];
            for (int32_t x : settled) {
                pi[x] += (dt - dist[x]);
            }

            int64_t push = excess[src] < -excess[sink] ? excess[src] : -excess[sink];
            for (int32_t cur = sink; cur != src;) {
                const int32_t a = par_arc[cur];
                if (cap[a] < push) push = cap[a];
                cur = head[rev[a]];
            }
            for (int32_t cur = sink; cur != src;) {
                const int32_t a = par_arc[cur];
                cap[a] -= push;
                cap[rev[a]] += push;
                cur = head[rev[a]];
            }
            excess[src] -= push;
            excess[sink] += push;
        }
    }

    Solution sol;
    sol.flows.resize(m);
    sol.potentials = std::move(pi);
    int64_t total_cost = 0;
    for (int32_t e = 0; e < m; ++e) {
        int64_t used = 0;
        if (fwd_idx[e] < 0) {
            used = inst.cost[e] >= 0 ? 0 : span[e];
        } else {
            used = span[e] - cap[fwd_idx[e]];
        }
        const int64_t fe = inst.lower[e] + used;
        sol.flows[e] = fe;
        total_cost += fe * inst.cost[e];
    }
    sol.optimal_cost = total_cost;
    return sol;
}

bool read_exact(void* dst, size_t nbytes) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t rem = nbytes;
    while (rem > 0) {
        const size_t got = std::fread(ptr, 1, rem, stdin);
        if (got == 0) return false;
        ptr += got;
        rem -= got;
    }
    return true;
}

void write_exact(const void* src, size_t nbytes) {
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    size_t rem = nbytes;
    while (rem > 0) {
        const size_t put = std::fwrite(ptr, 1, rem, stdout);
        if (put == 0) std::exit(2);
        ptr += put;
        rem -= put;
    }
}

Instance parse_case_payload(const std::vector<uint8_t>& buf) {
    if (buf.size() < 8) std::exit(3);
    Instance inst;
    std::memcpy(&inst.n, buf.data(), 4);
    std::memcpy(&inst.m, buf.data() + 4, 4);
    const size_t n = static_cast<size_t>(inst.n);
    const size_t m = static_cast<size_t>(inst.m);
    const size_t expected = 8 + 2 * m * 4 + 3 * m * 8 + n * 8;
    if (buf.size() != expected) std::exit(4);

    size_t off = 8;
    inst.u.resize(m);
    inst.v.resize(m);
    inst.lower.resize(m);
    inst.upper.resize(m);
    inst.cost.resize(m);
    inst.supply.resize(n);

    std::memcpy(inst.u.data(), buf.data() + off, m * 4); off += m * 4;
    std::memcpy(inst.v.data(), buf.data() + off, m * 4); off += m * 4;
    std::memcpy(inst.lower.data(), buf.data() + off, m * 8); off += m * 8;
    std::memcpy(inst.upper.data(), buf.data() + off, m * 8); off += m * 8;
    std::memcpy(inst.cost.data(), buf.data() + off, m * 8); off += m * 8;
    std::memcpy(inst.supply.data(), buf.data() + off, n * 8);
    return inst;
}

}  // namespace

int main() {
    uint32_t num_cases = 0;
    if (!read_exact(&num_cases, sizeof(num_cases))) return 1;

    std::vector<uint8_t> in_buf;
    std::vector<uint8_t> out_buf;
    for (uint32_t c = 0; c < num_cases; ++c) {
        uint64_t in_len = 0;
        if (!read_exact(&in_len, sizeof(in_len))) return 1;
        in_buf.resize(static_cast<size_t>(in_len));
        if (!read_exact(in_buf.data(), in_buf.size())) return 1;

        Instance inst = parse_case_payload(in_buf);
        Solution sol = solve_instance(inst);

        const uint64_t out_len = 8 + static_cast<uint64_t>(inst.m) * 8 + static_cast<uint64_t>(inst.n) * 8;
        out_buf.resize(static_cast<size_t>(out_len));
        std::memcpy(out_buf.data(), &sol.optimal_cost, 8);
        std::memcpy(out_buf.data() + 8, sol.flows.data(), static_cast<size_t>(inst.m) * 8);
        std::memcpy(out_buf.data() + 8 + static_cast<size_t>(inst.m) * 8, sol.potentials.data(), static_cast<size_t>(inst.n) * 8);

        write_exact(&out_len, sizeof(out_len));
        write_exact(out_buf.data(), out_buf.size());
    }
    std::fflush(stdout);
    return 0;
}
