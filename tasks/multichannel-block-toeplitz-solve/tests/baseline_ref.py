"""Clean 1.00x baseline for Multichannel SPD Block-Toeplitz Linear Systems.

Implements matrix-free (2N-1) Natural Block-Circulant Preconditioned Batched Conjugate Gradients
on smooth real-FFT lengths (`scipy.fft.next_fast_len`) with hoisted workspace buffers across all Q RHS.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def solve(inp):
    R = np.asarray(inp["R"], dtype=np.float64)
    B = np.asarray(inp["B"], dtype=np.float64)
    n, p, q = B.shape

    if n == 1:
        return np.linalg.solve(R[0], B[0])[None, :, :]

    l_fft = int(next_fast_len(2 * n - 1, real=True))

    c_embed = np.zeros((l_fft, p, p), dtype=np.float64)
    c_embed[:n] = R
    c_embed[l_fft - n + 1 :] = R[1:][::-1].transpose(0, 2, 1)
    f_toep = rfft(c_embed, axis=0)

    # Exact (2N-1) natural block-circulant spectral symbol preconditioner
    sym = 0.5 * (f_toep + f_toep.conj().transpose(0, 2, 1))
    min_eig = float(np.min(np.linalg.eigvalsh(sym)))
    if min_eig <= 1e-6:
        sym = sym + (1e-6 - min_eig) * np.eye(p, dtype=np.complex128)[None, :, :]
    p_inv = np.linalg.inv(sym)
    p_inv = 0.5 * (p_inv + p_inv.conj().transpose(0, 2, 1))

    pad = np.zeros((l_fft, p, q), dtype=np.float64)
    X = np.zeros_like(B)
    Res = B.copy()
    pad[:n] = Res
    Z = irfft(p_inv @ rfft(pad, axis=0), n=l_fft, axis=0)[:n]
    P_dir = Z.copy()
    rz = np.sum(Res * Z, axis=(0, 1))
    tol = 1e-11 * (1.0 + float(np.max(np.abs(B))))
    tmp = np.empty_like(P_dir)

    for _ in range(360):
        if float(np.max(np.abs(Res))) <= tol:
            break
        pad[n:] = 0.0
        pad[:n] = P_dir
        AP = irfft(f_toep @ rfft(pad, axis=0), n=l_fft, axis=0)[:n]
        pAp = np.maximum(np.sum(P_dir * AP, axis=(0, 1)), 1e-300)
        alpha = rz / pAp
        np.multiply(P_dir, alpha[None, None, :], out=tmp)
        X += tmp
        np.multiply(AP, alpha[None, None, :], out=tmp)
        Res -= tmp
        pad[n:] = 0.0
        pad[:n] = Res
        Z = irfft(p_inv @ rfft(pad, axis=0), n=l_fft, axis=0)[:n]
        rz_new = np.sum(Res * Z, axis=(0, 1))
        P_dir *= (rz_new / np.maximum(rz, 1e-300))[None, None, :]
        P_dir += Z
        rz = rz_new

    return X
