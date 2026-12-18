# 2D Nonlinear PDE-Constrained Electrical Impedance Tomography & Posterior Sensitivity

## Problem Background

Electrical Impedance Tomography (EIT) and geophysical DC resistivity tomography recover an unknown interior spatially varying log-conductivity parameterization $\sigma(\theta) = \exp(\Phi \theta)$ from boundary current-to-voltage measurements governed by the variable-coefficient elliptic PDE $\nabla \cdot (\sigma \nabla u) = 0$ with Robin electrode boundary conditions:

- **Somersalo, Cheney & Isaacson (1992)**, *"Existence and Uniqueness for Electrode Models for Electric Current Computed Tomography"*, *SIAM Journal on Applied Mathematics* 52(4):1023–1040 (`doi:10.1137/0152060`).
- **Haber, Ascher & Oldenburg (2000)**, *"On optimization techniques for solving nonlinear inverse problems"*, *Inverse Problems* 16(5):1263 (`doi:10.1088/0266-5611/16/5/309`), foundational to open-source PDE inversion suites (`SimPEG`, `pyGIMLi`, `EIDORS`).

Because the mesh metric $w_{\text{face}}$ is curvilinear and $\sigma(\theta)$ varies spatially across every face, constant-coefficient spectral transforms (FFT/DST) cannot diagonalize $A(\theta)$.

## Mathematical Certificate

`verify(inp, out, ref_out)` is 100% reference-free and certifies optimality using a single sparse LU factorization of $A(\theta^\star)$:
1. Exact forward PDE consistency $\|\text{pred\_Y} - M A(\theta^\star)^{-1} B\|_F \le 10^{-9} \|M U^\star\|_F$;
2. First-order PDE-constrained KKT stationarity $\|\nabla \mathcal{J}(\theta^\star)\|_\infty \le 10^{-8} (\|\nabla \mathcal{J}(0)\|_\infty + 1)$ and $\mathcal{J}(\theta^\star) \le \mathcal{J}(0)$;
3. Exact second-order PDE-adjoint Hessian system residual $\|\nabla^2 \mathcal{J}(\theta^\star) Z^\star - W\|_F \le 10^{-7} \|W\|_F$ with positive curvature $(Z_j^\star)^\top \nabla^2 \mathcal{J}(\theta^\star) Z_j^\star > 0$.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already uses precomputed static CSC nonzero scatter assembly (`copy=False`), Eisenstat-Walker exact PDE-adjoint Newton-CG reusing one `scipy.sparse.linalg.splu` factorization per outer step across all $K$ injection patterns, and one Fortran-ordered multi-RHS sparse-LU sensitivity solve across $P \cdot K$ columns to form the exact $P \times P$ second-order Hessian at convergence. Across two physical regimes (`moderate_contrast` and `anisotropic_high_contrast`, each spanning 3 progressive mesh & parameter scales up to $P = 81$), `splu`-based Newton-CG and $P \cdot K$-column back-solves still pay general sparse LU fill-in and $O(P K)$ PDE back-substitutions. Exploiting **electrode reciprocity / Green's functions** ($G = A(\theta)^{-1} M^\top$, since $E \ll P \ll N$), **banded SPD Cholesky / Block $LDL^\top$** on the variable-coefficient 2D grid stencil, quasi-Newton / Gauss-Newton preconditioning, and **electrode-mode low-rank / signed-Gram exact second-order Hessian assembly** unlocks substantial algorithmic acceleration.
