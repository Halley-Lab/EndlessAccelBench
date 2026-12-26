# Pressure correction in a thin fluid layer

## Problem Background

Semi-implicit flow models need an elliptic pressure solve at each time
step. The distance between vertical levels can be much smaller than the
horizontal mesh spacing. A pressure difference across a thin cell then
drives a much larger flux divergence than the same difference across a
horizontal neighbour. The resulting system has both stiff vertical modes
and slowly varying modes that extend across the domain.

The model comes from [Dedner, Müller and Scheichl, Eq. (21)](https://arxiv.org/pdf/1408.2981#page=7)
([International Journal for Numerical Methods in Fluids, 2016](https://doi.org/10.1002/fld.4072)).
It retains the symmetric pressure operator
$-\nabla\cdot(K\nabla u)+cu=f$ with positive reaction. The benchmark
replaces the spherical shell by a Cartesian patch, absorbs the time-step
factor into $K$, and allows nonseparable coefficients. It uses the
cell-centred seven-point discretization and vertical anisotropy mechanism
described by [Müller and Scheichl, §3.1 and Eq. (18)](https://arxiv.org/pdf/1307.2036#page=4)
([Quarterly Journal of the Royal Meteorological Society, 2014](https://doi.org/10.1002/qj.2327)).
The lateral pressure is fixed at zero and the lids are impermeable.

The two timing groups test different spatial structures. In
`multiscale_fronts`, broad oblique fronts carry finer oscillations.
In `stratified_jets`, discontinuous strata intersect meandering bands
of high horizontal mobility. Each group spans three grid sizes. Hidden
instances vary horizontal dimensions and parity, increase mesh size and
vertical coupling, and sharpen material contrast. Smooth forcing and
cell-scale fluctuations excite both long and short wavelengths. The
generator never solves for a target field.

## Mathematical Certificate

Let $D$ take one oriented difference per interior face and let $W$ contain
the harmonic means of the two normal coefficients, including inverse
squared mesh spacing. Two half-cell resistances in series give the
harmonic mean. The half-cell distance at a lateral wall doubles the
coefficient there. With $b_i$ the number of lateral wall faces, the operator
is

$$
A = D^\top W D + \operatorname{diag}(c_i+2b_i a_{h,i}).
$$

For any field $v$, $v^\top A v\ge c_{\min}\|v\|_2^2$ with
$c_{\min}>0$. Hence there is a unique pressure field $u_*$.
The verifier evaluates each face flux once, adding it with opposite signs
to its two neighbours. It needs $O(N)$ work, no matrix factorization and
no reference answer. A finite `float64` field of the correct shape must
satisfy both

$$
\|Au-f\|_2\le 10^{-9}\|f\|_2,\qquad
\|Au-f\|_\infty\le 10^{-8}\|f\|_\infty.
$$

The first test controls global imbalance, and the second catches a local
defect even on a large mesh. At a cell maximizing $|v_i|$, multiplication
by the sign of $v_i$ makes every outward flux nonnegative. Thus
$\|Av\|_\infty\ge c_{\min}\|v\|_\infty$. Applying this to $v=u-u_*$
bounds the pointwise error by $\|Au-f\|_\infty/c_{\min}$.

The same inequality rules out $\tfrac12 c_{\min}\|u\|_\infty>
\|f\|_\infty$ before any potentially overflowing differences. For a
nonzero source the verifier then divides both fields by $\|f\|_\infty$.
The normalized pressure is bounded by $2/c_{\min}\le 2000$ and the
normalized source has a unit entry in magnitude. This keeps the stencil
and squared norms in range even for tiny forcing. Zero forcing requires
an exactly zero field.

## Baseline & Algorithmic Headroom

The single-thread C++17 baseline uses Jacobi-preconditioned conjugate
gradients. It forms $S=\operatorname{diag}(A)^{-1/2}$ once and applies the
unit-diagonal stencil $SAS$ using one stored weight per interior face.
Zero weights at row and plane boundaries allow contiguous sweeps. The
dot products use independent partial sums, and the solver checks the
unpreconditioned residual before accepting a solution.

Each iteration costs $O(N)$. Point scaling leaves slow errors that are
nearly constant within vertical columns. A line smoother can resolve
strong vertical couplings together while a coarse grid communicates
horizontal corrections over longer distances. The multigrid methods
in [Dedner et al., §3](https://arxiv.org/pdf/1408.2981#page=6) motivate
this approach. With bounded work per cell on each level and a bounded
cycle count, geometric coarsening gives linear work at fixed accuracy.
Iteration counts for the nonseparable, discontinuous test media remain
an empirical question.
