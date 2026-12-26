// Proposer's clean 1.00x single-CPU -O3 C++17 baseline (`environment/baseline.cpp`).
// Compiled out-of-clock with locked verifier flags: `-O3 -std=c++17 -fno-fast-math` (1 CPU, zero OpenMP/pthreads).
//
// Algorithm: Exact Single-Tree Edmonds Blossom Minimum-Weight Perfect Matching with
// 3-pass + length-3 augmenting-path greedy dual initialization, flat CSR adjacency,
// intrusive O(1)-splice leaf lists, stage-scoped heavy-child blossom DSU, lazy stage
// dual clock, deduplicated 4-ary min-heap queues, and O(n+k) 4*w_e certificate export.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

constexpr int64_t INF64 = std::numeric_limits<int64_t>::max() / 4;

struct Instance {
    int32_t n = 0;
    int32_t m = 0;
    std::vector<int32_t> u, v;
    std::vector<int64_t> w;
};

struct Solution {
    int64_t optimal_cost = 0;
    std::vector<int32_t> mate, blossom_parent;
    std::vector<int64_t> y4, z4;
};

struct MinHeap4 {
    std::vector<int64_t> key;
    std::vector<int32_t> val;
    void clear() { key.clear(); val.clear(); }
    bool empty() const { return key.empty(); }
    int64_t top_key() const { return key[0]; }
    int32_t top_val() const { return val[0]; }

    void push(int64_t k, int32_t v) {
        key.push_back(k);
        val.push_back(v);
        size_t i = key.size() - 1;
        while (i > 0) {
            const size_t p = (i - 1) >> 2;
            if (key[p] <= k) break;
            key[i] = key[p]; val[i] = val[p]; i = p;
        }
        key[i] = k; val[i] = v;
    }

    void pop() {
        const int64_t lk = key.back();
        const int32_t lv = val.back();
        key.pop_back(); val.pop_back();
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
            key[i] = key[best]; val[i] = val[best]; i = best;
        }
        key[i] = lk; val[i] = lv;
    }
};

struct BlossomSolver {
    int32_t n = 0, m = 0, gen = 0, lca_gen = 0;
    int64_t stage_delta = 0;

    std::vector<int32_t> row_ptr, head, tail, rev;
    std::vector<int64_t> w2;

    std::vector<int32_t> mate, in_blossom, blossom_base, blossom_parent, free_ids, deferred_free;
    std::vector<int32_t> leaf_head, leaf_tail, next_leaf, blos_sz, dsu_par, dsu_gen;
    std::vector<int64_t> y2, v_enter, z2, b_enter;
    std::vector<std::vector<int32_t>> blossom_childs;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> blossom_endps;

    std::vector<uint8_t> label_val, child_nlb;
    std::vector<int32_t> label_gen, label_u, label_v;
    std::vector<int32_t> touched_verts, vert_touch_gen, touched_blossoms, blos_touch_gen;
    std::vector<int64_t> best_su_key;
    std::vector<int32_t> best_su_gen;
    std::vector<int32_t> s_queue, lca_mark, path_u, path_v;
    std::vector<int32_t> exp_childs, child_eu, child_ev, end_stack;
    std::vector<std::pair<int32_t, int32_t>> exp_endps;
    MinHeap4 pq_su, pq_ss, pq_tb;

    inline int32_t get_blos(int32_t v) {
        const int32_t b = in_blossom[v];
        if (dsu_gen[b] != gen) return b;
        int32_t r = b;
        while (dsu_gen[r] == gen && dsu_par[r] != r) r = dsu_par[r];
        for (int32_t x = b; x != r;) {
            const int32_t nxt = dsu_par[x];
            dsu_par[x] = r;
            x = nxt;
        }
        in_blossom[v] = r;
        return r;
    }

    inline uint8_t get_label(int32_t b) const { return label_gen[b] == gen ? label_val[b] : 0; }
    inline int64_t cur_y(int32_t v) {
        const uint8_t lb = get_label(get_blos(v));
        return lb == 1 ? y2[v] + (stage_delta - v_enter[v])
                       : (lb == 2 ? y2[v] - (stage_delta - v_enter[v]) : y2[v]);
    }
    inline int64_t cur_z(int32_t b) const {
        const uint8_t lb = get_label(b);
        return lb == 1 ? z2[b] + ((stage_delta - b_enter[b]) << 1)
                       : (lb == 2 ? z2[b] - ((stage_delta - b_enter[b]) << 1) : z2[b]);
    }

    inline void push_su_dedup(int32_t v, int64_t k, int32_t e) {
        if (best_su_gen[v] != gen || k < best_su_key[v]) {
            best_su_gen[v] = gen;
            best_su_key[v] = k;
            pq_su.push(k, e);
        }
    }

    void assign_label(int32_t b, uint8_t lb, int32_t eu, int32_t ev) {
        label_val[b] = lb; label_gen[b] = gen; label_u[b] = eu; label_v[b] = ev;
        if (b >= n) {
            b_enter[b] = stage_delta;
            if (blos_touch_gen[b] != gen) { blos_touch_gen[b] = gen; touched_blossoms.push_back(b); }
            if (lb == 2) pq_tb.push(stage_delta + (z2[b] >> 1), b);
        }
        for (int32_t x = leaf_head[b]; x >= 0; x = next_leaf[x]) {
            v_enter[x] = stage_delta;
            if (vert_touch_gen[x] != gen) { vert_touch_gen[x] = gen; touched_verts.push_back(x); }
            if (lb == 1) s_queue.push_back(x);
        }
    }

    void add_blossom(int32_t u, int32_t v) {
        ++lca_gen;
        path_u.clear(); path_v.clear();
        int32_t x = get_blos(u);
        while (true) {
            path_u.push_back(x); lca_mark[x] = lca_gen;
            if (label_u[x] < 0) break;
            x = get_blos(label_u[x]);
        }
        x = get_blos(v);
        while (lca_mark[x] != lca_gen) { path_v.push_back(x); x = get_blos(label_u[x]); }
        const int32_t base_b = x;
        while (path_u.back() != base_b) path_u.pop_back();

        const int32_t nb = free_ids.back(); free_ids.pop_back();
        auto& childs = blossom_childs[nb]; auto& endps = blossom_endps[nb];
        childs.clear(); endps.clear();
        for (int32_t i = static_cast<int32_t>(path_u.size()) - 1; i >= 0; --i) {
            childs.push_back(path_u[i]);
            if (i > 0) { const int32_t nxt = path_u[i - 1]; endps.push_back({label_u[nxt], label_v[nxt]}); }
        }
        endps.push_back({u, v});
        for (int32_t cur : path_v) { childs.push_back(cur); endps.push_back({label_v[cur], label_u[cur]}); }

        blossom_base[nb] = blossom_base[base_b]; blossom_parent[nb] = -1;
        z2[nb] = 0; b_enter[nb] = stage_delta;
        label_val[nb] = 1; label_gen[nb] = gen; label_u[nb] = label_u[base_b]; label_v[nb] = label_v[base_b];
        if (blos_touch_gen[nb] != gen) { blos_touch_gen[nb] = gen; touched_blossoms.push_back(nb); }

        int32_t splice_h = -1, splice_t = -1, tot_sz = 0;
        for (int32_t c : childs) {
            const uint8_t old_lb = get_label(c);
            tot_sz += blos_sz[c];
            if (c >= n) {
                if (old_lb == 1) z2[c] += (stage_delta - b_enter[c]) << 1;
                else if (old_lb == 2) z2[c] -= (stage_delta - b_enter[c]) << 1;
                b_enter[c] = stage_delta;
            }
            blossom_parent[c] = nb;
            dsu_par[c] = nb;
            dsu_gen[c] = gen;
            if (old_lb == 2) {
                for (int32_t lf = leaf_head[c]; lf >= 0; lf = next_leaf[lf]) {
                    y2[lf] -= stage_delta - v_enter[lf];
                    v_enter[lf] = stage_delta;
                    in_blossom[lf] = nb;
                    s_queue.push_back(lf);
                }
            }
            if (splice_h < 0) splice_h = leaf_head[c];
            else next_leaf[splice_t] = leaf_head[c];
            splice_t = leaf_tail[c];
        }
        next_leaf[splice_t] = -1;
        leaf_head[nb] = splice_h;
        leaf_tail[nb] = splice_t;
        blos_sz[nb] = tot_sz;
    }

    void expand_zero_end_stage(int32_t root_b) {
        end_stack.clear();
        end_stack.push_back(root_b);
        while (!end_stack.empty()) {
            const int32_t b = end_stack.back(); end_stack.pop_back();
            z2[b] = 0; label_gen[b] = 0; free_ids.push_back(b);
            for (int32_t c : blossom_childs[b]) {
                next_leaf[leaf_tail[c]] = -1;
                blossom_parent[c] = -1; label_gen[c] = 0;
                if (c < n) in_blossom[c] = c;
                else if (z2[c] == 0) end_stack.push_back(c);
                else {
                    for (int32_t lf = leaf_head[c]; lf >= 0; lf = next_leaf[lf]) in_blossom[lf] = c;
                }
            }
            blossom_childs[b].clear(); blossom_endps[b].clear();
        }
    }

    void expand_t_blossom(int32_t b) {
        const int32_t eu = label_u[b], ev = label_v[b];
        exp_childs.swap(blossom_childs[b]); blossom_childs[b].clear();
        exp_endps.swap(blossom_endps[b]); blossom_endps[b].clear();
        const int32_t L = static_cast<int32_t>(exp_childs.size());
        z2[b] = 0; label_gen[b] = 0;

        for (int32_t c : exp_childs) {
            next_leaf[leaf_tail[c]] = -1;
            blossom_parent[c] = -1;
        }
        int32_t entry_c = ev;
        while (blossom_parent[entry_c] >= 0) entry_c = blossom_parent[entry_c];
        int32_t j = 0;
        while (j < L && exp_childs[j] != entry_c) ++j;

        child_nlb.assign(L, 0);
        child_eu.resize(L);
        child_ev.resize(L);
        child_nlb[j] = 2; child_eu[j] = eu; child_ev[j] = ev;
        if (j != 0) {
            if (j & 1) {
                for (int32_t i = j; i < L; i += 2) {
                    const int32_t nt = (i + 2) % L;
                    child_nlb[i + 1] = 1; child_eu[i + 1] = exp_endps[i].first; child_ev[i + 1] = exp_endps[i].second;
                    child_nlb[nt] = 2; child_eu[nt] = exp_endps[i + 1].first; child_ev[nt] = exp_endps[i + 1].second;
                }
            } else {
                for (int32_t i = j; i > 0; i -= 2) {
                    child_nlb[i - 1] = 1; child_eu[i - 1] = exp_endps[i - 1].second; child_ev[i - 1] = exp_endps[i - 1].first;
                    child_nlb[i - 2] = 2; child_eu[i - 2] = exp_endps[i - 2].second; child_ev[i - 2] = exp_endps[i - 2].first;
                }
            }
        }

        // Redirect old blossom ID b to the heaviest T child via DSU (skipping its leaf walk)
        int32_t hc_idx = j, hc_sz = blos_sz[exp_childs[j]];
        for (int32_t i = 0; i < L; ++i) {
            if (child_nlb[i] == 2 && blos_sz[exp_childs[i]] > hc_sz) {
                hc_sz = blos_sz[exp_childs[i]];
                hc_idx = i;
            }
        }
        dsu_par[b] = exp_childs[hc_idx];
        dsu_gen[b] = gen;
        deferred_free.push_back(b);

        // Single pass over all children: skip leaf walk on hc_idx, keep lb==2 leaves lazy
        for (int32_t i = 0; i < L; ++i) {
            const int32_t c = exp_childs[i];
            const uint8_t nlb = child_nlb[i];
            if (nlb == 2) {
                label_val[c] = 2; label_gen[c] = gen; label_u[c] = child_eu[i]; label_v[c] = child_ev[i];
                if (c >= n) {
                    b_enter[c] = stage_delta;
                    if (blos_touch_gen[c] != gen) { blos_touch_gen[c] = gen; touched_blossoms.push_back(c); }
                    pq_tb.push(stage_delta + (z2[c] >> 1), c);
                }
                if (i != hc_idx) {
                    for (int32_t lf = leaf_head[c]; lf >= 0; lf = next_leaf[lf]) in_blossom[lf] = c;
                }
            } else if (nlb == 1) {
                label_val[c] = 1; label_gen[c] = gen; label_u[c] = child_eu[i]; label_v[c] = child_ev[i];
                if (c >= n) {
                    b_enter[c] = stage_delta;
                    if (blos_touch_gen[c] != gen) { blos_touch_gen[c] = gen; touched_blossoms.push_back(c); }
                }
                for (int32_t lf = leaf_head[c]; lf >= 0; lf = next_leaf[lf]) {
                    y2[lf] -= stage_delta - v_enter[lf];
                    v_enter[lf] = stage_delta;
                    in_blossom[lf] = c;
                    s_queue.push_back(lf);
                }
            } else {
                label_gen[c] = 0;
                for (int32_t lf = leaf_head[c]; lf >= 0; lf = next_leaf[lf]) {
                    y2[lf] -= stage_delta - v_enter[lf];
                    v_enter[lf] = stage_delta;
                    in_blossom[lf] = c;
                    best_su_gen[lf] = 0;
                }
            }
        }

        // Rescan newly unlabeled vertices once after all sibling labels are settled
        for (int32_t i = 0; i < L; ++i) {
            if (child_nlb[i] != 0) continue;
            for (int32_t x = leaf_head[exp_childs[i]]; x >= 0; x = next_leaf[x]) {
                const int64_t yx = y2[x];
                int64_t best_k = INF64;
                int32_t best_e = -1;
                for (int32_t e = row_ptr[x]; e < row_ptr[x + 1]; ++e) {
                    const int32_t nb = head[e];
                    if (get_label(get_blos(nb)) == 1) {
                        const int64_t k = stage_delta + (w2[e] - cur_y(nb) - yx);
                        if (k < best_k) { best_k = k; best_e = rev[e]; }
                    }
                }
                if (best_e >= 0) push_su_dedup(x, best_k, best_e);
            }
        }
    }

    void augment_blossom(int32_t b, int32_t v) {
        int32_t cur = v;
        while (blossom_parent[cur] != b) cur = blossom_parent[cur];
        auto& childs = blossom_childs[b]; auto& endps = blossom_endps[b];
        const int32_t L = static_cast<int32_t>(childs.size());
        int32_t j = 0;
        while (j < L && childs[j] != cur) ++j;
        if (j != 0) {
            const int32_t start = (j & 1) ? (j + 1) : 0;
            const int32_t stop = (j & 1) ? L : j;
            for (int32_t i = start; i < stop; i += 2) {
                const int32_t p = endps[i].first, q = endps[i].second;
                const int32_t nxt = (i + 1) % L;
                if (childs[i] >= n) augment_blossom(childs[i], p);
                if (childs[nxt] >= n) augment_blossom(childs[nxt], q);
                mate[p] = q; mate[q] = p;
            }
        }
        if (cur >= n) augment_blossom(cur, v);
        if (j != 0) {
            std::rotate(childs.begin(), childs.begin() + j, childs.end());
            std::rotate(endps.begin(), endps.begin() + j, endps.end());
        }
        blossom_base[b] = v;
    }

    void finish_augmentation(int32_t u, int32_t v) {
        for (int32_t x : touched_verts) {
            const int32_t bx = get_blos(x);
            const uint8_t lb = get_label(bx);
            if (lb == 1) y2[x] += stage_delta - v_enter[x];
            else if (lb == 2) y2[x] -= stage_delta - v_enter[x];
            v_enter[x] = stage_delta;
        }
        for (int32_t b : touched_blossoms) {
            if (blossom_parent[b] == -1 && label_gen[b] == gen) {
                if (label_val[b] == 1) z2[b] += (stage_delta - b_enter[b]) << 1;
                else if (label_val[b] == 2) z2[b] -= (stage_delta - b_enter[b]) << 1;
                b_enter[b] = stage_delta;
            }
        }
        int32_t au = u, av = v;
        while (true) {
            const int32_t bu = in_blossom[au];
            if (bu >= n) augment_blossom(bu, au);
            mate[au] = av;
            const int32_t pu = label_u[bu];
            if (pu < 0) break;
            const int32_t bt = in_blossom[pu];
            const int32_t nv = label_u[bt], nu = label_v[bt];
            if (bt >= n) augment_blossom(bt, nu);
            mate[nu] = nv; mate[nv] = nu;
            au = nv; av = nu;
        }
        const int32_t bv = in_blossom[v];
        if (bv >= n) augment_blossom(bv, v);
        mate[v] = u;
        for (int32_t b : touched_blossoms) {
            if (blossom_parent[b] == -1 && !blossom_childs[b].empty() && z2[b] == 0) expand_zero_end_stage(b);
        }
        for (int32_t b : deferred_free) free_ids.push_back(b);
        deferred_free.clear();
    }

    void greedy_init() {
        for (int32_t i = 0; i < n; ++i) {
            int64_t mn = INF64;
            for (int32_t e = row_ptr[i]; e < row_ptr[i + 1]; ++e) {
                const int64_t hw = w2[e] >> 1;
                if (hw < mn) mn = hw;
            }
            y2[i] = mn;
        }
        for (int32_t u = 0; u < n; ++u) {
            if (mate[u] >= 0) continue;
            const int64_t yu = y2[u];
            for (int32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                const int32_t v = head[e];
                if (mate[v] < 0 && w2[e] == yu + y2[v]) { mate[u] = v; mate[v] = u; break; }
            }
        }
        for (int32_t u = 0; u < n; ++u) {
            if (mate[u] >= 0) continue;
            int64_t min_sl = INF64;
            int32_t best_v = -1;
            const int64_t yu = y2[u];
            for (int32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                const int32_t v = head[e];
                const int64_t sl = w2[e] - yu - y2[v];
                if (sl < min_sl || (sl == min_sl && best_v >= 0 && mate[best_v] >= 0 && mate[v] < 0)) {
                    min_sl = sl; best_v = v;
                }
            }
            if (min_sl > 0) y2[u] += min_sl;
            if (best_v >= 0 && mate[best_v] < 0) { mate[u] = best_v; mate[best_v] = u; continue; }
            const int64_t yu2 = y2[u];
            bool found = false;
            for (int32_t e1 = row_ptr[u]; e1 < row_ptr[u + 1] && !found; ++e1) {
                const int32_t v = head[e1];
                if (w2[e1] != yu2 + y2[v]) continue;
                const int32_t w = mate[v];
                if (w < 0) { mate[u] = v; mate[v] = u; break; }
                const int64_t yw = y2[w];
                for (int32_t e2 = row_ptr[w]; e2 < row_ptr[w + 1]; ++e2) {
                    const int32_t x = head[e2];
                    if (x != u && mate[x] < 0 && w2[e2] == yw + y2[x]) {
                        mate[u] = v; mate[v] = u; mate[w] = x; mate[x] = w; found = true; break;
                    }
                }
            }
        }
    }

    bool handle_tight_edge(int32_t u, int32_t v) {
        const int32_t bu = get_blos(u), bv = get_blos(v);
        if (bu == bv) return false;
        const uint8_t lbv = get_label(bv);
        if (lbv == 0) {
            const int32_t base_v = blossom_base[bv], mv = mate[base_v];
            if (mv < 0) { finish_augmentation(u, v); return true; }
            assign_label(bv, 2, u, v);
            assign_label(get_blos(mv), 1, base_v, mv);
        } else if (lbv == 1) {
            add_blossom(u, v);
        }
        return false;
    }

    void run_stage(int32_t root) {
        ++gen; stage_delta = 0;
        touched_verts.clear(); touched_blossoms.clear(); deferred_free.clear(); s_queue.clear();
        pq_su.clear(); pq_ss.clear(); pq_tb.clear();
        assign_label(get_blos(root), 1, -1, -1);

        size_t q_head = 0;
        while (true) {
            while (q_head < s_queue.size()) {
                const int32_t u = s_queue[q_head++];
                const int64_t yu = cur_y(u);
                for (int32_t e = row_ptr[u]; e < row_ptr[u + 1]; ++e) {
                    const int32_t v = head[e], bu = get_blos(u), bv = get_blos(v);
                    if (bu == bv) continue;
                    const uint8_t lbv = get_label(bv);
                    if (lbv == 2) continue;
                    const int64_t sl = w2[e] - yu - cur_y(v);
                    if (sl == 0) { if (handle_tight_edge(u, v)) return; }
                    else if (lbv == 0) push_su_dedup(v, stage_delta + sl, e);
                    else pq_ss.push((stage_delta << 1) + sl, e);
                }
            }

            int64_t d_su = INF64, d_ss = INF64, d_tb = INF64;
            int32_t e_su = -1, e_ss = -1, b_tb = -1;
            while (!pq_su.empty()) {
                const int64_t k = pq_su.top_key(); const int32_t e = pq_su.top_val();
                const int32_t u = tail[e], v = head[e];
                if (best_su_gen[v] == gen && best_su_key[v] == k &&
                    get_label(get_blos(u)) == 1 && get_label(get_blos(v)) == 0 &&
                    stage_delta + (w2[e] - cur_y(u) - cur_y(v)) == k) {
                    d_su = k - stage_delta; e_su = e; break;
                }
                pq_su.pop();
            }
            while (!pq_ss.empty()) {
                const int64_t k = pq_ss.top_key(); const int32_t e = pq_ss.top_val();
                const int32_t u = tail[e], v = head[e], bu = get_blos(u), bv = get_blos(v);
                if (bu != bv && get_label(bu) == 1 && get_label(bv) == 1 &&
                    (stage_delta << 1) + (w2[e] - cur_y(u) - cur_y(v)) == k) {
                    d_ss = (k >> 1) - stage_delta; e_ss = e; break;
                }
                pq_ss.pop();
            }
            while (!pq_tb.empty()) {
                const int64_t k = pq_tb.top_key(); const int32_t b = pq_tb.top_val();
                if (blossom_parent[b] == -1 && get_label(b) == 2 &&
                    stage_delta + (cur_z(b) >> 1) == k) {
                    d_tb = k - stage_delta; b_tb = b; break;
                }
                pq_tb.pop();
            }

            const int64_t delta = std::min(d_su, std::min(d_ss, d_tb));
            if (delta >= INF64 / 2) std::exit(5);
            stage_delta += delta;
            if (delta == d_su && e_su >= 0) { pq_su.pop(); if (handle_tight_edge(tail[e_su], head[e_su])) return; }
            else if (delta == d_ss && e_ss >= 0) { pq_ss.pop(); if (handle_tight_edge(tail[e_ss], head[e_ss])) return; }
            else { pq_tb.pop(); expand_t_blossom(b_tb); }
        }
    }

    Solution solve(const Instance& inst) {
        n = inst.n; m = inst.m;
        const int32_t max_b = 3 * n;
        row_ptr.assign(n + 1, 0);
        for (int32_t e = 0; e < m; ++e) { row_ptr[inst.u[e] + 1] += 1; row_ptr[inst.v[e] + 1] += 1; }
        for (int32_t i = 0; i < n; ++i) row_ptr[i + 1] += row_ptr[i];

        const int32_t num_dir = row_ptr[n];
        std::vector<int32_t> cur(row_ptr.begin(), row_ptr.end() - 1);
        head.resize(num_dir); tail.resize(num_dir); rev.resize(num_dir); w2.resize(num_dir);
        for (int32_t e = 0; e < m; ++e) {
            const int32_t u = inst.u[e], v = inst.v[e];
            const int64_t ww = inst.w[e] << 1;
            const int32_t pu = cur[u]++, pv = cur[v]++;
            tail[pu] = u; head[pu] = v; w2[pu] = ww; rev[pu] = pv;
            tail[pv] = v; head[pv] = u; w2[pv] = ww; rev[pv] = pu;
        }

        mate.assign(n, -1); y2.assign(n, 0); v_enter.assign(n, 0);
        in_blossom.resize(n); blossom_base.assign(max_b, 0);
        leaf_head.assign(max_b, -1); leaf_tail.assign(max_b, -1); next_leaf.assign(n, -1);
        blos_sz.assign(max_b, 1); dsu_par.assign(max_b, 0); dsu_gen.assign(max_b, 0);
        for (int32_t i = 0; i < n; ++i) {
            in_blossom[i] = i; blossom_base[i] = i;
            leaf_head[i] = i; leaf_tail[i] = i;
        }
        blossom_parent.assign(max_b, -1); z2.assign(max_b, 0); b_enter.assign(max_b, 0);
        blossom_childs.assign(max_b, {}); blossom_endps.assign(max_b, {});
        free_ids.clear(); free_ids.reserve(2 * n);
        for (int32_t b = max_b - 1; b >= n; --b) free_ids.push_back(b);
        label_val.assign(max_b, 0); label_gen.assign(max_b, 0);
        label_u.assign(max_b, -1); label_v.assign(max_b, -1);
        vert_touch_gen.assign(n, 0); blos_touch_gen.assign(max_b, 0);
        best_su_key.assign(n, INF64); best_su_gen.assign(n, 0);
        lca_mark.assign(max_b, 0);
        gen = 0; lca_gen = 0;

        greedy_init();
        for (int32_t r = 0; r < n; ++r) { if (mate[r] < 0) run_stage(r); }

        std::vector<int32_t> out_id(max_b, -1), kept;
        for (int32_t b = n; b < max_b; ++b) {
            if (!blossom_childs[b].empty() && z2[b] > 0) { out_id[b] = static_cast<int32_t>(kept.size()); kept.push_back(b); }
        }
        const int32_t k = static_cast<int32_t>(kept.size());
        Solution sol;
        sol.mate = mate; sol.y4.resize(n); sol.blossom_parent.assign(n + k, -1); sol.z4.resize(k);
        for (int32_t idx = 0; idx < k; ++idx) {
            const int32_t b = kept[idx];
            sol.z4[idx] = z2[b];
            int32_t p = blossom_parent[b];
            while (p >= 0 && out_id[p] < 0) p = blossom_parent[p];
            sol.blossom_parent[n + idx] = (p < 0) ? -1 : (n + out_id[p]);
        }
        std::vector<int64_t> z_pref(k, 0);
        std::vector<uint8_t> z_done(k, 0);
        std::vector<int32_t> chain;
        for (int32_t idx = 0; idx < k; ++idx) {
            if (z_done[idx]) continue;
            chain.clear();
            int32_t cur_b = idx;
            while (cur_b >= 0 && !z_done[cur_b]) {
                chain.push_back(cur_b);
                const int32_t p = sol.blossom_parent[n + cur_b];
                cur_b = (p < 0) ? -1 : (p - n);
            }
            int64_t acc = (cur_b < 0) ? 0 : z_pref[cur_b];
            for (int32_t i = static_cast<int32_t>(chain.size()) - 1; i >= 0; --i) {
                const int32_t ci = chain[i];
                acc += sol.z4[ci];
                z_pref[ci] = acc;
                z_done[ci] = 1;
            }
        }
        for (int32_t v = 0; v < n; ++v) {
            int32_t p = blossom_parent[v];
            while (p >= 0 && out_id[p] < 0) p = blossom_parent[p];
            sol.blossom_parent[v] = (p < 0) ? -1 : (n + out_id[p]);
            const int64_t zs = (p < 0) ? 0 : z_pref[out_id[p]];
            sol.y4[v] = (y2[v] << 1) - zs;
        }
        int64_t total_cost = 0;
        for (int32_t e = 0; e < m; ++e) if (mate[inst.u[e]] == inst.v[e]) total_cost += inst.w[e];
        sol.optimal_cost = total_cost;
        return sol;
    }
};

bool read_exact(void* dst, size_t nbytes) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    for (size_t rem = nbytes; rem > 0;) {
        const size_t got = std::fread(ptr, 1, rem, stdin);
        if (got == 0) return false;
        ptr += got; rem -= got;
    }
    return true;
}

void write_exact(const void* src, size_t nbytes) {
    const uint8_t* ptr = static_cast<const uint8_t*>(src);
    for (size_t rem = nbytes; rem > 0;) {
        const size_t put = std::fwrite(ptr, 1, rem, stdout);
        if (put == 0) std::exit(2);
        ptr += put; rem -= put;
    }
}

Instance parse_case_payload(const std::vector<uint8_t>& buf) {
    if (buf.size() < 8) std::exit(3);
    Instance inst;
    std::memcpy(&inst.n, buf.data(), 4);
    std::memcpy(&inst.m, buf.data() + 4, 4);
    const size_t m = static_cast<size_t>(inst.m);
    if (buf.size() != 8 + m * 16) std::exit(4);
    inst.u.resize(m); inst.v.resize(m); inst.w.resize(m);
    std::memcpy(inst.u.data(), buf.data() + 8, m * 4);
    std::memcpy(inst.v.data(), buf.data() + 8 + m * 4, m * 4);
    std::memcpy(inst.w.data(), buf.data() + 8 + m * 8, m * 8);
    return inst;
}

}  // namespace

int main() {
    uint32_t num_cases = 0;
    if (!read_exact(&num_cases, sizeof(num_cases))) return 1;
    std::vector<uint8_t> in_buf, out_buf;
    BlossomSolver solver;
    for (uint32_t c = 0; c < num_cases; ++c) {
        uint64_t in_len = 0;
        if (!read_exact(&in_len, sizeof(in_len))) return 1;
        in_buf.resize(static_cast<size_t>(in_len));
        if (!read_exact(in_buf.data(), in_buf.size())) return 1;
        Instance inst = parse_case_payload(in_buf);
        Solution sol = solver.solve(inst);
        const int32_t n = inst.n, k = static_cast<int32_t>(sol.z4.size());
        const uint64_t out_len = 12 + static_cast<uint64_t>(n) * 16 + static_cast<uint64_t>(k) * 12;
        out_buf.resize(static_cast<size_t>(out_len));
        size_t off = 0;
        std::memcpy(out_buf.data() + off, &sol.optimal_cost, 8); off += 8;
        std::memcpy(out_buf.data() + off, &k, 4); off += 4;
        std::memcpy(out_buf.data() + off, sol.mate.data(), static_cast<size_t>(n) * 4); off += static_cast<size_t>(n) * 4;
        std::memcpy(out_buf.data() + off, sol.y4.data(), static_cast<size_t>(n) * 8); off += static_cast<size_t>(n) * 8;
        std::memcpy(out_buf.data() + off, sol.blossom_parent.data(), static_cast<size_t>(n + k) * 4); off += static_cast<size_t>(n + k) * 4;
        if (k > 0) std::memcpy(out_buf.data() + off, sol.z4.data(), static_cast<size_t>(k) * 8);
        write_exact(&out_len, sizeof(out_len));
        write_exact(out_buf.data(), out_buf.size());
    }
    std::fflush(stdout);
    return 0;
}
