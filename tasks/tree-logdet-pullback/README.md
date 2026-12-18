# Log-determinant gradients on a block tree with global observations

## Problem Background

Andersen, Dahl and Vandenberghe, [Logarithmic barriers for sparse matrix
cones](https://arxiv.org/abs/1203.2742), Section 4.1, Eq. (22) and
Algorithm 4.1, compute the projected inverse needed for the gradient of
the negative log determinant. Here the sign is reversed. A block tree is
a chordal pattern: each adjacent pair of triples forms a clique. We add
low-rank observations and request their derivatives as well. The observation
model and synthetic test distributions are specific to this benchmark.

Consider a vector-valued field with three coordinates per vertex. Local
quadratic energies couple adjacent vertices of a tree in different coordinate
frames. A set of aggregate observations adds a dense term to the precision
matrix. To fit these interactions, one needs the log normalizer and its
derivatives with respect to *every* local block and observation vector, not
just a linear solve for one load.

Write the precision as `A = Q + U Uᵀ`, where `Q` has diagonal blocks `D_i`
and oriented edge blocks `Q_ij = B_e`, `Q_ji = B_eᵀ`. For `P = A⁻¹`,
the identity `d log det A = tr(P dA)` gives the gradients
`P_ii`, `2 P_ij` and `2 P U`. The off-diagonal blocks need not be symmetric.
Swapping an edge's endpoints must transpose its gradient.

## Mathematical Certificate

The checker uses only the inputs and the proposed outputs. Let `X` be half
the proposed observation gradient and `T = I − Uᵀ X`. The equation
`Q X = U T` uniquely specifies `X = A⁻¹ U`. Since `Q` is positive definite,
`T = (I + Uᵀ Q⁻¹ U)⁻¹` is also positive definite. A rank downdate then gives

    Q⁻¹ = P + X T⁻¹ Xᵀ,            det A = det Q / det T.

Apply the first identity only on vertices and edges. Denote the resulting
candidate vertex covariances by `S_i` and the two-vertex covariances by
`C_e` (each contains both incident `S_i` blocks). Require positive
definiteness and check, with each local inverse embedded on its coordinates,

    Q = Σ_e embed(C_e⁻¹) − Σ_i (degree(i) − 1) embed(S_i⁻¹),
    log det A = Σ_i (degree(i) − 1) log det S_i − Σ_e log det C_e − log det T.

**Why this is sufficient.** Root the tree anywhere. Draw a centered Gaussian
at the root with the given covariance, then draw each child conditionally on
its parent from their proposed edge Gaussian. The shared diagonal blocks
ensure, by induction, that every edge marginal is exactly the proposed one.
The joint density is the product of edge densities divided by each vertex
density to the power `degree(i) − 1`. Its quadratic term and normalization
constant give the two identities above. Matching the input precision thus
fixes every proposed marginal, and the rank correction fixes every gradient.
This argument does not assume the solver's elimination order or use a
reference output. Numerical bounds are specified in `instruction.md`.

## Baseline & Algorithmic Headroom

The baseline roots the tree once. Each round eliminates all leaves and
an independent set of one-child vertices, batching the 3-by-3 pivots and
all observation columns. A removed one-child vertex leaves a shortcut
between its two neighbors. The reverse sweep uses the covariance on this
shortcut to recover both original edge blocks and the vertex variance.
Finally, two triangular solves reuse one small Cholesky factor for the
low-rank update. For fixed
block size, the update costs O(n r^2 + r^3), with O(n r + r^2) storage.

The schedule draws on Miller and Reif, [Parallel Tree Contraction](https://doi.org/10.1109/SFCS.1985.43)
(1985). On one CPU thread, contraction reduces interpreter dispatches.
The baseline still allocates an n-entry degree table each round and
scatters even unique-parent updates. Compacting the active frontier,
reducing sibling contributions by parent and fusing small-block operations
target these costs without changing the dense observation algebra.

Branching and long-spine trees are timed separately. Each has three
progressive public scales and three larger holdout scales with weaker
anchors and more observation columns. Labels, edge order and orientations
vary independently. The two-node example in instruction.md is also
available through worked_sample() in tests/task.py.

Original proposal: @2018cx with Dot (GPT-6.3 Astra, persistent).
Revision: @2018cx with Codex (GPT-6.3 Astra, medium).
Local screening: DeepSeek V4.1 Flash and GPT-6.2 Sol (high).
