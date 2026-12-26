# Extended polynomial GCD and reduced Bézout coefficients

## Problem Background

A computer algebra system cancels a common factor in a rational function by computing a monic GCD and its two cofactors. The extended calculation supplies a certificate that no further cancellation is possible. Another important input family occurs at the start of square-free decomposition, where a polynomial and its formal derivative share the repeated factors.

This task measures that calculation in $\mathbb F_{998244353}[x]$. The `dense_pair` group samples independent polynomials with varying degree gaps. The `repeated_roots` group pairs a polynomial containing a repeated dense factor with its derivative. The two regimes exercise different stopping degrees in the Euclidean remainder sequence. Each group contains three progressive scales.

Joris van der Hoeven, [*Optimizing the half-gcd algorithm*](https://doi.org/10.1007/s00200-025-00690-w), *Applicable Algebra in Engineering, Communication and Computing* **37**, 853–877 (2026), describes the Bézout matrix product in [§3.1 and the general half-GCD in Algorithm 4](https://arxiv.org/pdf/2212.12389). FLINT exposes [both Euclidean and half-GCD implementations of polynomial XGCD](https://flintlib.org/doc/nmod_poly/_nmod_poly_xgcd_euclidean.html). Here the second row of the final transformation also supplies the two exact quotients.

## Mathematical Certificate

For inputs of degrees $n>m$, the solver returns a monic polynomial $G$ of degree $0\le d\le m$ and four polynomials satisfying

$$
GU=A,\qquad GV=B,\qquad SU+TV=1,\qquad
\deg S<m-d,\qquad \deg T<n-d .
$$

The first two identities prove divisibility. Multiplying the third by $G$ gives $SA+TB=G$, so every common divisor divides $G$. Monicity fixes the unit. Any two Bézout pairs differ by $(KV,-KU)$, and the degree bounds force $K=0$. This also covers a constant $V$, for which $S=0$.

The verifier checks exact array lengths and canonical residues before doing arithmetic. Every residual has degree at most $D=\max(n,n+m-2d-1)$. It evaluates all seven polynomials on the full set of $L$-th roots of unity, where $L$ is the smallest power of two strictly larger than $D$. Since $n\le65535$, $L\le2^{17}$ divides $p-1=119\cdot2^{23}$. The element $3^{(p-1)/L}$ has order $L$. A nonzero residual cannot vanish at all $L$ points. This deterministic test costs $O(L\log L)$ field operations and uses no reference output, tolerance or random sample. Signed 64-bit arithmetic suffices since the largest sum of products is bounded by $2(p-1)^2<2^{63}$ and each transform stage reduces modulo $p$.

## Baseline & Algorithmic Headroom

The single-thread C++17 baseline carries both rows of the extended Euclidean transformation. A typical linear quotient costs one contiguous pass per polynomial. The update combines two products before one Montgomery reduction and keeps residues below $2p$. Larger quotients use successive pairs of terms. When the remainder vanishes, the determinant is $\pm1$, so the zero row yields both cofactors without two more polynomial divisions.

For dense pairs, classical Euclid takes quadratic work and linear storage. The published half-GCD algorithm batches degree reductions on leading coefficients and composes polynomial matrices in $O(M(n)\log n)$ field operations, where $M(n)$ is the cost of polynomial multiplication. The field supports radix-two transforms at all required lengths. A fast implementation must also handle non-linear quotients and termination at a nonconstant GCD. The public Harbor smoke oracle runs the classical baseline.
