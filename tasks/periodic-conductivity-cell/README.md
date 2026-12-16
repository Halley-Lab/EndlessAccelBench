# Periodic homogenization of anisotropic thermal composites

## Problem Background

A small periodic sample of a composite can predict how the bulk material
conducts heat. To measure each column of its effective tensor, impose a unit
macroscopic gradient and compute the adjustment that conserves flux in
every cell. Even with diagonal local conductivities, oblique material
interfaces can produce a macroscopic response across the imposed gradient.

The two-dimensional finite-volume problem uses harmonic face conductances
and periodic boundaries. Both coefficients vary in both coordinates.
The two timing groups exchange the strongly conducting axis. The larger
holdout grids vary in shape and parity, contain more inclusions and have
stronger directional anisotropy and local material contrast.

## Mathematical Certificate

Let $D$ be the periodic forward difference, $K$ the diagonal matrix of face
conductances, and $L=D^\top K D$. Positive conductances make the grid
connected, so fixing the mean removes the only null mode. For each unit
gradient $e_j$, the verifier forms $q_j=K(e_j+D u_j)$ and $r_j=D^\top q_j$
directly on the lattice. It checks the zero-mean gauge to $2\cdot10^{-11}$
and local balance to $\|r_j\|_\infty\le 2\cdot10^{-9}\sqrt{\max K}$.
It checks each tensor entry against its mean flux $m$ to absolute tolerance
$2\cdot10^{-10}\max(1,|m|)$.

A small local residual alone can conceal a slowly varying error in the
weak direction. Set $L_0=(\min k_x)D_x^\top D_x+(\min k_y)D_y^\top D_y$.
On mean-zero fields, $0\prec L_0\preceq L$. If $u_j^*$ is the exact
corrector and $N$ is the number of cells, then

$$
\frac{\|K^{1/2}D(u_j-u_j^*)\|_2^2}{N}
=\frac{r_j^\top L^\dagger r_j}{N}
\le \frac{r_j^\top L_0^\dagger r_j}{N}.
$$

The verifier requires the square root of the right-hand side to be at most
$2\cdot10^{-9}$. It evaluates this quadratic form by a discrete Fourier
transform with the constant mode removed. The bound uses only the inputs
and submitted fields.

## Baseline & Algorithmic Headroom

The baseline applies the variable-coefficient stencil without assembling a
matrix. Two conjugate-gradient solves share batched transforms while
keeping separate step lengths and stopping tests. The preconditioner
inverts a periodic operator with the two arithmetic mean conductances by
FFT. Spatial variation still requires repeated applications.

An alternative exploits the different scales in the two directions. Flux
balance makes the total transverse flux through each parallel cut constant.
Separating line means from fluctuations permits a lower-dimensional balance
solve and cumulative integration of periodic line equations. This can
reduce the number of full-grid transforms while retaining accuracy on
long-wavelength modes.
