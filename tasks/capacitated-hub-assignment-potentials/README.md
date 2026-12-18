# Exact Capacitated Hub Assignment & Complementary-Slackness Potentials

## Problem Background

Many-to-one capacitated assignment (semi-assignment / `b`-transportation between `N` clients and `M ≪ N` capacitated servers, warehouses, or centroids) is a core combinatorial optimization primitive in balanced clustering, shard routing, and logistics:

- **Kennington & Helgason (1980)**, *Algorithms for Network Programming*, Wiley (capacitated transportation and semi-assignment).
- **Bertsekas (1998)**, *Network Optimization: Continuous and Discrete Models*, Athena Scientific (auction and dual coordinate ascent for assignment).

## Mathematical Certificate

`tests/task.py` verifies exact primal capacity satisfaction (`bincount(assign) == cap`), global dual feasibility (`u_i + v_j ≤ W_{i,j}` across all `N × M` pairs), and exact zero duality gap (`∑_i W_{i, assign[i]} == ∑_i u_i + ∑_j cap_j v_j`) in exact arbitrary-precision integers.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already operates in compact `(N, M)` space with **quantile coordinate-ascent dual initialization (`np.partition`)**, **per-hub bucketed item lists with incremental touched-hub row updates** (zero `O(N^2 M)` full-table rescans), and **bulk multi-source reduced-cost Dijkstra** on the `M`-hub exchange graph. On `congested_corridor_hubs` (where central hubs are heavily oversubscribed and multi-hop dual ridges stall 1D coordinate-ascent updates), substantial algorithmic headroom remains via **smooth `M`-dimensional Entropic-Newton / L-BFGS dual continuation** (driving residual capacity imbalance below a handful of units in BLAS3 `float32`/`float64` matmuls before exact integer polish), **witness-only lazy column invalidation**, and **multi-unit bottleneck path augmentation**.
