# Exact Minimum-Cost Circulation & Dual Potentials

## Problem Background

Minimum-cost circulation and transshipment ($Bf = b$, $l \le f \le u$, $\min c^\top f$) is a core discrete optimization primitive in multi-period supply-chain logistics, network routing, and VLSI physical design:

- **Goldberg (1997)**, *"An Efficient Implementation of a Scaling Minimum-Cost Flow Algorithm (`CS2`)"*, *Journal of Algorithms* 22(1):1–29 (`doi:10.1006/jagm.1995.0805`).
- **Király & Kovács (2012)**, *"Efficient implementations of minimum-cost flow algorithms"*, *Acta Univ. Sapientiae, Informatica* 4(1):67–98 (COIN-OR `LEMON`).

## Mathematical Certificate

`verify(inp, out, ref_out)` is 100% reference-free and checks in exact integer arithmetic ($O(N + M)$):
1. Box bounds $l_e \le f_e \le u_e$ for all $e$;
2. Exact integer flow balance $\sum_{u_e = i} f_e - \sum_{v_e = i} f_e == b_i$ for all $i$;
3. Zero LP complementary-slackness gap for $r_e(\pi) = c_e - \pi_{u_e} + \pi_{v_e}$ ($f_e > l_e \implies r_e \le 0$ and $f_e < u_e \implies r_e \ge 0$, with $|\pi_i| \le 2^{58}$);
4. Exact objective consistency $\text{optimal\_cost} == \sum_e c_e f_e$.

## Baseline & Algorithmic Headroom

`environment/baseline.cpp` (`1.00x`) is **already compiled `-O3` C++17** implementing cache-friendly flat-CSR Capacity-Scaling with Johnson potentials, a 4-ary monotone min-heap, generation-stamped distance arrays, wraparound excess cursors, and bottleneck path augmentation (Ahuja, Magnanti & Orlin 1993, Section 10.2) — leaving zero Python-to-C translation shortcut, pointer-indirection slack, or compiler-flag arbitrage. Across two distinct network regimes (`time_expanded_logistics` and `congested_hub_routing`, each spanning 3 progressive scales), Capacity-Scaling still executes hundreds of global shortest-path searches, whereas Spanning-Tree Primal Network Simplex (with dual warm-starting, flat `parent/thread/depth` tree arrays, and candidate-block pricing) or tuned Cost-Scaling Push-Relabel (`CS2` with price refinement) achieves genuine algorithmic acceleration.
