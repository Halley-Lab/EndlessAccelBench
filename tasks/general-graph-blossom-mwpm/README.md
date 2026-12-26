# Exact general-graph minimum-weight perfect matching with odd-set duals

## Problem Background

Pair all vertices of a weighted undirected graph at minimum cost. General-graph matching arises, for example, when pairing odd-degree vertices in route inspection. A vertex-only relaxation can assign half of each edge of an odd cycle. [Edmonds (1965), inequalities (1)–(3)](https://nvlpubs.nist.gov/nistpubs/jres/69B/jresv69Bn1-2p125_A1b.pdf#page=2) describes the matching polytope. For a perfect matching, the degree equations turn the internal-edge bound $x(E(S))\le (|S|-1)/2$ into $x(\delta(S))\ge 1$ for every odd set $S$.

Both input families have three public scales. Vertex labels, edge order and orientations are randomized.

- `spacetime_lattice` uses synthetic 3D lattices with axial and diagonal edges, a smooth random field and rounded log-odds costs. The geometry is inspired by quantum error correction. The task pairs **every** vertex along an input edge. In [Sparse Blossom, Fig. 1](https://arxiv.org/pdf/2303.15933#page=5), decoding instead imposes parity constraints at detection events. This benchmark makes no decoder throughput claim.
- `random_nonmetric_general_graph` adds random edges to a perfect matching, then draws all costs independently from the same discrete uniform distribution. The backbone guarantees feasibility without marking its edges through cheaper weights.

For a reproducible diagnostic, use public scale index `i = 0,1,2`, group index `j = 0,1`, and seed `101 + 17*(2*i+j) + 1000*k` for `k = 0,...,9`. Compare the certified cost with half the minimum assignment cost on the symmetric bipartite double cover (both directions of each edge, no self-loops). A strict gap proves that the degree equations and nonnegativity alone cannot certify the answer. Gaps occurred on **30/30** lattice cases and **21/30** random cases. The certificate passed on all 60. A zero gap is allowed. As an independent correctness check, the baseline also matched subset dynamic programming on 250 small graphs with ties, zero costs and weights as large as one million.

## Mathematical Certificate

The verifier `verify(inp, out, ref_out)` ignores `ref_out` and checks a cut-form odd-set certificate scaled by four. All comparisons use integers. The worst-case cost is $O((N+M)\log N)$ with binary lifting for nested sets.

1. `mate` is a fixed-point-free involution of length $N$, every matched pair `(i, mate[i])` matches an input edge exactly once, and `optimal_cost` equals the exact integer sum of matched edge weights.
2. `blossom_parent` has length $N + K$ with $0 \le K \le N/2$, points every node either to `-1` or to a blossom index in `[N, N + K)`, is acyclic by iterative topological sort, and assigns every blossom $b$ an odd leaf count $|B_b| \ge 3$.
3. Vertex duals satisfy $|y_4[i]| \le 2^{58}$ and odd-set cut duals satisfy $1 \le z_4[b] \le 2^{58}$.
4. With prefix dual sum $P[x] = \sum_{B \supseteq x} z_4[B]$ and virtual super-root $P[\text{super}] = 0$, every edge $e = (u, v)$ satisfies $y_4[u] + y_4[v] + P[u] + P[v] - 2 P[\operatorname{lca}(u, v)] \le 4 w_e$.
5. In exact Python arbitrary-precision integer arithmetic, $\sum_{i=0}^{N-1} y_4[i] + \sum_{b=0}^{K-1} z_4[b] = 4 \cdot \text{optimal\_cost}$.

Because every perfect matching crosses every odd set $B_b$ at least once and every $z_4[b]$ is positive, weak duality proves that any passing output is globally optimal.

## Baseline & Algorithmic Headroom

The single-thread C++17 baseline builds one alternating tree at a time. It implements greedy dual initialization with short augmenting paths, flat CSR adjacency, intrusive leaf lists, path-compressed membership queries, a lazy dual clock and deduplicated four-way heaps. It exports the matching and its duals in the timed region. Additional greedy passes and inlining alone yielded little improvement in local tests.

After an augmentation the baseline discards its search state. A persistent forest can retain unaffected trees and their event queues, reducing repeated scans across augmentations. [Kolmogorov, Blossom V (2009)](https://doi.org/10.1007/s12532-009-0002-8) describes priority queues and variable dual updates for general-graph matching. A candidate must still produce a valid certificate and speed up both graph families.
