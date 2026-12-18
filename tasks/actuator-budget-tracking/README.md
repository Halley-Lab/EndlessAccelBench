# Finite-horizon robot tracking under actuator effort budgets

## Problem Background

When planning a robot motion, a controller can compare tracking error over
a range of possible actuator limits. A single cap applies to the weighted
sum of squared inputs over all joints and times. Tracking several such
operating points requires the whole trade-off curve, including the point
beyond which extra effort buys no improvement.

Write $x_t$ for the deviation from unforced motion, with two fixed zero
initial deviations. In normalized time units the inverse dynamics are

$$
u_t=M_t(x_t-2x_{t-1}+x_{t-2})+C_t(x_{t-1}-x_{t-2})+K_t x_{t-1}.
$$

The inertia, damping and stiffness matrices vary with time and generally
have different eigenvectors. Denote this linear map by $D$. The generator
provides its three block diagonals, a reference motion $r$, and diagonal
weights $Q,P,W$. For each supplied cap $b$ the solver minimizes

$$
\tfrac12\|x-r\|_Q^2+\tfrac12\|Dx\|_P^2
\quad \text{subject to}\quad \|Dx\|_W^2\le b .
$$

The two timing groups cover shorter and longer sweeps of the budget curve.
The out-of-distribution cases increase the horizon and sweep length, expand
the weight and inertia ranges, and include more restrictive caps.

The tracking and input penalties follow the offline formulation of
[Karapetyan et al., Eqs. (4)–(5)](https://arxiv.org/pdf/2303.10260#page=2).
Here we work in position coordinates with time-varying weights and
eliminate the controls using the mechanical inverse dynamics $u=Dx$.
Each constrained problem is exactly the ellipsoidal trust-region problem
of [Adachi et al., Eq. (1.1)](https://doi.org/10.1137/16M1058200) up to an
additive constant. In their notation the step is $x$, the linear term
is $g=-Qr$, $A=Q+D^\top P D$, $B=D^\top W D$ and $\Delta=\sqrt b$.
The invertible leading blocks of $D$ make $B$ positive definite.
The shared mechanical instance, shuffled sweep of effort caps and required
shadow prices for both active and slack caps are benchmark choices.

## Mathematical Certificate

For $u=Dx$, $e=u^\top W u$ and a multiplier $\lambda$ on $(e-b)/2$, the
verifier applies the original mechanical stencil and its transpose. Each
trajectory must satisfy

$$
\begin{aligned}
\|Q(x-r)+D^\top(P+\lambda W)u\|_2 &\le 2\cdot 10^{-9},\\
\lambda &\ge 0,\\
e-b &\le 2\cdot10^{-10} b,\\
|\lambda(e-b)| &\le 2\cdot10^{-9}.
\end{aligned}
$$

These are the stationarity, dual feasibility, primal feasibility and
complementarity tests. Zero displacement is strictly feasible because
$b>0$. Since $Q\succeq I$, the problem is strongly convex and its exact
KKT conditions characterize the unique optimum. The verifier checks every
budget separately without using a stored reference output.

## Baseline & Algorithmic Headroom

The baseline forms the block-pentadiagonal matrices
$H=Q+D^\top P D$ and $G=D^\top W D$ once and uses banded Cholesky to
solve $(H+\lambda G)x=Qr$. A descending sweep through the caps lets each
new solve start at the previous multiplier. For active caps Newton's method
targets $1/\sqrt{e(\lambda)}=1/\sqrt{b}$. Its derivative follows from
$e'=-2(Gx)^\top(H+\lambda G)^{-1}(Gx)$, reusing the same factorization.

This avoids dense trajectory matrices, but each new shift still costs a
banded factorization. All budgets share one matrix pencil and one right-hand
side. A reduced basis spanning solutions at selected shifts can amortize
work across the sweep. Approximation quality must hold for the full
mechanical residual even at the tightest budgets.
