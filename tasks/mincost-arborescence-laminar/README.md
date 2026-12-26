# Minimum-cost rooted arborescences with laminar cut prices

## Problem Background

A source must reach every site through directed links. Each site pays for one incoming link. Picking the cheapest incoming link independently can leave a whole region in a directed cycle, disconnected from the source. The minimum-cost rooted arborescence problem asks which links to replace and how to pay for those replacements.

The two synthetic network families stress different cycle structures. In `peer_overlay` the sites receive independently priced one-way offers, often producing long cycles. In `reciprocal_mesh` local links and shortcuts share a charge across both directions, with directional surcharges that favor many short cycles. More expensive gateway links join the source to the sites. A destination credit shifts every incoming price at a site by the same amount, allowing signed costs without changing the optimal trees. Each family spans three scales with shuffled vertex and arc labels.

Jack Edmonds formalized the prescribed-root problem in [*Optimum branchings*](https://doi.org/10.6028/jres.071B.032), *Journal of Research of the National Bureau of Standards B* **71B**(4), 233–240 (1967). The [LEMON 1.3.1 `MinCostArborescence` interface](https://sources.debian.org/src/liblemon/1.3.1%2Bdfsg-2/lemon/min_cost_arborescence.h) exposes predecessor arcs and the dual variables through `dualValue`, `dualSize` and `DualIt`. This task encodes those sets compactly so that even deeply nested certificates occupy linear space.

## Mathematical Certificate

The primal witness is one incoming arc per nonroot vertex. The verifier checks each arc ID and head, then traverses the chosen arcs from $r$ to establish reachability. Strictly increasing parent IDs encode a tree whose leaves are the graph vertices. Every internal node below the artificial top has at least two children. The root leaf is a direct child of the top. The remaining subtrees therefore define a laminar family of nonempty sets $S$ excluding $r$.

Let $\delta^-(S)$ denote the arcs entering $S$. A singleton has a signed price $y_S$ because every arborescence enters it exactly once. Larger sets have nonnegative prices because every arborescence enters them at least once. Only positive-price internal sets are reported. Removing a zero-price node and lifting its children leaves every arc charge unchanged. If $\ell_e=\sum_{S:e\in\delta^-(S)}y_S\le c_e$ for all arcs, then every feasible arborescence $A$ satisfies

$$
\sum_{e\in A} c_e \ge \sum_{e\in A}\ell_e
= \sum_S y_S \lvert A\cap\delta^-(S)\rvert \ge \sum_S y_S.
$$

The returned tree must attain this lower bound, agree with the reported cost and use only tight arcs. This proves optimality without a reference solution or a tolerance. A positive price on a nonsingleton forces exactly one entry into that set.

For arc $(u,v)$ the charge is $P(v)-P(\mathrm{LCA}(u,v))$, where $P$ sums prices from the top through the indicated node. The maximum ID between first visits on an Euler tour is the lowest common ancestor, since IDs increase toward the top. The verifier divides a tour of length $L$ into blocks of width $b=\max(1,\lfloor(\log_2 L)/2\rfloor)$. A monotone stack records suffix maxima in a word per position. A lookup table of size $2^b$ answers a partial block query. A sparse table over the block maxima needs $O((L/b)\log L)=O(L)$ work and space. Two partial blocks and at most two table entries suffice per arc. Total verification time and space are $O(n+m)$.

With $C=10^9$, singleton minima lie in $[-C,C]$. Subtracting them leaves costs in $[0,2C]$. Every subsequent contraction subtracts a nonnegative minimum, so this bound persists. The verifier checks price ranges before summing. Even twice the sum of absolute prices is below $2^{50}$ for the allowed sizes.

## Baseline & Algorithmic Headroom

The single-thread C++17 baseline follows cheapest incoming arcs backward. A repeated vertex identifies a suffix of the current path. The solver contracts that cycle, records the child prices and compacts only the affected incoming lists in place. Discovery times identify internal arcs in constant time. Expanding the contractions in reverse order erases each displaced choice at most once. Storage is $O(n+m)$. A surviving arc can pass through $O(n)$ nested contractions, giving $O(nm)$ worst-case time.

Robert E. Tarjan, [*Finding optimum branchings*](https://doi.org/10.1002/net.3230070103), *Networks* **7**(1), 25–35 (1977), gave an $O(m\log n)$ approach. Meldable priority queues with lazy cost adjustments avoid scanning the full incoming list on every contraction. Parallel arcs with identical endpoints can first be reduced to a cheapest representative in linear time. Maximilian Böther, Otto Kißig and Christopher Weyand, [*Efficiently Computing Directed Minimum Spanning Trees*](https://doi.org/10.1137/1.9781611977561.ch8), *ALENEX* (2023), 86–95, discuss the contraction algorithms and edge reconstruction in [Sections 2.1–2.4](https://arxiv.org/pdf/2208.02590). The public Harbor smoke oracle runs the baseline.
