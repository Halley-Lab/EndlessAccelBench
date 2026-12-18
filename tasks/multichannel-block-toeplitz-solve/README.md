# Multichannel Symmetric Positive-Definite Block-Toeplitz Linear Systems

## Problem Background

Multichannel Wiener–Hopf predictive deconvolution in seismic reflection arrays, MIMO equalization, and vector autoregressive (VAR) Kalman/linear prediction requires solving symmetric positive-definite `N p × N p` Block-Toeplitz systems `T(R) X = B` across multiple filter targets `Q` where lag matrices `R_k ∈ ℝ^{p × p}` do not commute:

- **Wiggins & Robinson (1965)**, *"Recursive Solution to the Multichannel Filtering Problem"*, *Journal of Geophysical Research* 70(8):1885–1891 (`doi:10.1029/JZ070i008p01885`).
- **Kailath, Kung & Morf (1979)**, *"Displacement Ranks of Matrices and Linear Equations"*, *Journal of Mathematical Analysis and Applications* 68(2):395–407 (`doi:10.1016/0022-247X(79)90124-0`).
- **Chan (1988)**, *"An Optimal Circulant Preconditioner for Toeplitz Systems"*, *SIAM Journal on Scientific and Statistical Computing* 9(4):766–771 (`doi:10.1137/0909051`).

## Mathematical Certificate

`verify(inp, out, ref_out)` is 100% reference-free: it applies the exact block-Toeplitz convolution operator `T(R) X` via zero-padded `scipy.fft.rfft`/`irfft` in `O(p^2 Q N log N)` time and certifies `‖T(R) X - B‖_∞ <= 1e-10 * (1 + ‖B‖_∞)`.

## Baseline & Algorithmic Headroom

`environment/baseline.py` (`1.00x`) already avoids dense `N p × N p` assembly (`O(N^3 p^3)`) and power-of-two FFT waste: it implements smooth-length (`scipy.fft.next_fast_len(2N - 1)`) **Natural Block-Circulant Preconditioned Batched Conjugate Gradients** using hoisted buffers and batched `scipy.fft.rfft`/`irfft` + BLAS `zgemm` across all `Q` right-hand sides simultaneously. Because even the exact `(2N - 1)` spectral-symbol circulant preconditioner requires ~25–50 batched FFT CG iterations on `narrowband_resonant_array` spectra (due to boundary truncation coupling across high-Q near-unit-circle poles), exploiting **displacement-rank `2p` structure**—via **Wiggins–Robinson Block-Levinson + Block Gohberg–Semencul generator convolution** (computing `2p` boundary generator columns in `O(N p^3)` and applying `T(R)^{-1}` to all `Q` right-hand sides in just 4 batched FFTs) or **mixed-precision (`float32` inner / `float64` outer) iterative refinement**—unlocks major algorithmic acceleration.
