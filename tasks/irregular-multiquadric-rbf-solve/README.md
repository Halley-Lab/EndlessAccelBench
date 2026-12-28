# Multi-output inverse multiquadric RBF solve on irregular sites

## Problem Background

Fitting several fields at the same sites requires solving one interpolation system with many right-hand sides. This task isolates the coefficient solve in the global path of [SciPy RBFInterpolator, Notes](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html#notes) with `kernel="inverse_multiquadric"`, `degree=-1`, `neighbors=None` and per-site smoothing.

Let $G=\operatorname{diag}(g)$, $D=\operatorname{diag}(d)$ and $\Phi_{ij}=(1+((x_i-x_j)/h)^2)^{-1/2}$. The benchmark solves
$$ (D+G\Phi G/(Nh))X=Y. $$
Writing $a=GX$ gives precisely the RBF coefficient system
$$ (\Phi+NhG^{-1}DG^{-1})a=NhG^{-1}Y. $$
Use `epsilon=1/h`, `smoothing=N*h*d/g**2` and data `N*h*Y/g[:, None]` in SciPy. The returned benchmark variable is $X=G^{-1}a$. The inverse multiquadric is a positive mixture of Gaussian kernels, so the positive ridge makes this system strictly positive definite even at coincident sites.

The two point distributions use different geometry. In `center_graded`, a signed power map has zero derivative at the center, concentrating sites near $x=0.5$. In `multicluster_irregular`, clusters vary in width and population. Both groups use shuffled indices, nonuniform spacing and a kernel length proportional to $1/N$. The resulting matrix generally lacks Toeplitz structure.

Cross-checks against SciPy on macOS and Linux gave relative coefficient differences below `5e-12` on all six public examples. Predictions on 137 additional evenly spaced sites in `[-0.1, 1.1]` differed by less than `2e-12` in relative Frobenius norm. The verifier itself applies the original operator directly.

## Mathematical Certificate

`verify(inp, out, ref_out)` ignores `ref_out` and certifies the candidate matrix `X` directly against the exact operator in `float64`. It checks that `out` is a dictionary with exact key set `{"X"}` and that `X` is a finite plain `float64` NumPy `ndarray` of shape `(N, M)`.

The verifier computes `AX = D X + K X` using symmetric 256-by-256 tiles without allocating an `N` by `N` dense matrix, then forms `R = AX - Y`. Both of the following bounds must hold.

1. The global Frobenius relative residual `||R||_F / max(||Y||_F, 1e-30)` must be at most `1e-10`.
2. The maximum per-column Euclidean relative residual `max_m (||R[:, m]||_2 / max(||Y[:, m]||_2, 1e-30))` must be at most `2e-10`.

The per-column bound prevents a solver from hiding corruption in a single column of a multi-column right-hand side.

## Baseline & Algorithmic Headroom

The single-thread NumPy/SciPy baseline divides out $G$, computes squared distances with `cdist`, transforms them in place and adds the scaled ridge. The symmetric C-contiguous matrix has a Fortran-contiguous transpose, so LAPACK can overwrite the view during Cholesky factorization. Two triangular solves reuse the factor across all output columns. Dense factorization costs $O(N^3)$ time and $O(N^2)$ memory.

On the six public cases, split the unweighted kernel between the first `floor(N/2)` sites and the rest. Counting singular values above `1e-12` times the largest gives ranks 293–716 in input order and 20–28 after sorting by coordinate. This allows local compression even when a single low-rank approximation to the whole matrix misses the short-range interactions. [Ambikasaran and Darve (2013)](https://doi.org/10.1007/s10915-013-9714-z) describe hierarchical direct solvers for radial basis function interpolation. Hierarchical compression and recursive elimination can reuse local factors across right-hand sides. Both residual bounds apply to the original operator, including near-field interactions.
