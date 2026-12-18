# Tiered tree transshipment with exact shadow prices

## Problem Background

Sato, Yamada and Kashima, [Fast Unbalanced Optimal Transport on a
Tree](https://arxiv.org/abs/2006.02703) (NeurIPS 2020), Section 5,
Eqs. (1)-(3), describe local creation and destruction, adding a linear
edge toll, and merging convex subtree costs by min-sum convolution.
This task adapts that recurrence to synthetic inventory networks with
trades at every vertex, directional capacities and two freight tiers.
It also asks for an integral plan and supporting prices.

A warehouse with excess stock can pay to discard it, send it to its parent,
or send it to a descendant facing a shortage. Freight rates are directional,
and using space beyond a reserved allotment incurs a premium. A single
shipment can displace trades and change prices across several branches.
Unlike balanced tree transport, subtree demand does not determine edge flow:
local purchases and disposal compete with both tiers of every route.

The output includes economically meaningful marginal prices, not just an
optimal cost. The spot and contract regimes differ in price granularity.
Equal-cost alternatives are especially common under contract rates, so
independently choosing an arbitrary minimizer for each edge can fail to
balance the trades. The benchmark scores the slower group speedup.

## Mathematical Certificate

Write $q_i$ for exports to the parent, $b_i$ for signed demand and
$s_i=b_i+q_i-\sum_{j:\pi(j)=i}q_j$ for local net purchases.
Let $H_i(s)=A_i(s)_+ + D_i(-s)_+$ be the purchase/disposal cost and
$E_i(q)$ the directional two-tier freight cost, infinite outside capacity.
For every price vector $-D_i\le p_i\le A_i$ the dual bound is

$$
\sum_i H_i(s_i)+\sum_{i>0} E_i(q_i)
\;\ge\; \sum_i b_i p_i -
\sum_{i>0} E_i^*(p_{\pi(i)}-p_i).
$$

Indeed $H_i(s_i)\ge p_i s_i$, and the coefficient of $q_i$ in
$\sum_i p_i s_i$ is $p_i-p_{\pi(i)}$. For a tier of capacity $m$,
unit cost $c$ and directed destination-minus-origin spread $z$, its
contribution to the edge conjugate is $m(z-c)_+$. Positive rates prevent
strictly profitable simultaneous opposing flows, and higher tiers cost more.

The verifier checks the conditions for equality term by term. A nonzero
local trade fixes its price to the corresponding bound. Each freight
tier must be full if $z>c$ and empty if $z<c$; either is allowed at equality.
This certifies a global optimum even for the continuous relaxation. Only
signed integer vectors within the declared capacity and price bounds enter
the balance and spread calculations. Those use 64-bit integers, with no
objective summation, floating-point comparison, or dependence on the
baseline output. Verification takes linear time in the number of nodes.

## Baseline & Algorithmic Headroom

Let $V_i(x)$ be the optimal subtree cost for export $x$, **excluding** the
parent toll. Its discrete marginal is $V_i(x)-V_i(x-1)$. Each child sends
the sorted unit marginals of $V_j+E_j$ over its feasible export interval.
Starting each child at its lower bound $-L_j$, the required number of
increments is $r=x+b_i+\sum_j L_j$. The marginal of $V_i$ is the
$r$-th smallest pooled child increment clipped to $[-D_i,A_i]$, with
$-\infty$ before the first rank and $+\infty$ after the last. This follows
by taking cheapest increments first: disposal and purchases supply the
two outside marginal prices. The result is nondecreasing, so adding the
convex edge toll preserves the ordering by induction from the leaves.

The baseline batches one breadth-first level at a time. It sorts runs
by parent and marginal cost, keeping multiplicities instead of expanding
each unit. It clips subtree slopes, coalesces adjacent equal slopes and
splits runs at tariff changes. Each
run also stores the slope before freight. It sets the root price to the
right marginal at zero. A downward pass takes all increments strictly
cheaper than the parent price and as many tied units as needed for balance,
using sibling order to distribute ties. A child's price supports its
subtree cost at the chosen export and makes its edge optimal at the parent
price. The implementation never calls a general LP optimizer.

For a level with $m$ nodes and $k$ incoming runs, sorting and binary
search take $O((m+k)\log(1+m+k))$ work. Storage sums $O(m+k)$ over
levels. A segmented merge could exploit already sorted children.
The weighted-union approach in Section 5 also suggests reusing large
subtrees, provided the reverse pass can recover each child's allocation
after clipping and tariff splits.

Each tariff regime has five progressive scales with a second independent
draw at the largest scale. Holdouts increase tree
size and route capacity and change branching and price granularity.
The two-warehouse example in instruction.md is executable via worked_sample().

Original: @2018cx with Dot (GPT-6.3 Astra, persistent).
Revision: @2018cx with Codex (GPT-6.3 Astra, medium).
Screening and baseline optimization: DeepSeek V4.1 Flash and GPT-6.2 Sol (high).
