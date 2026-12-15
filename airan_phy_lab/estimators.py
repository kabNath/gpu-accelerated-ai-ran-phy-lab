import numpy as np
from .config import OFDMConfig

def linear_interpolate_complex(pilot_indices,pilot_values,n):
    x=np.arange(n); pilot_indices=np.asarray(pilot_indices); pilot_values=np.asarray(pilot_values)
    return (np.interp(x,pilot_indices,pilot_values.real)+1j*np.interp(x,pilot_indices,pilot_values.imag)).astype(np.complex64)

def ls_channel_estimate(y_grid,x_grid,cfg:OFDMConfig):
    pilots=cfg.pilot_indices; hp=y_grid[pilots]/(x_grid[pilots]+1e-8)
    return linear_interpolate_complex(pilots,hp,cfg.n_subcarriers)

def frequency_correlation_matrix(n_subcarriers,n_taps,decay=0.5):
    pdp=np.exp(-decay*np.arange(n_taps)); pdp=pdp/pdp.sum(); k=np.arange(n_subcarriers)
    R=np.zeros((n_subcarriers,n_subcarriers),dtype=np.complex64)
    for l,p in enumerate(pdp): R += p*np.exp(-1j*2*np.pi*np.subtract.outer(k,k)*l/n_subcarriers)
    return R.astype(np.complex64)

def frequency_correlation_matrix_toeplitz(n_subcarriers,n_taps,decay=0.5):
    """Same R as `frequency_correlation_matrix`, built in O(n*n_taps) instead of O(n^2*n_taps).

    R[r,c] = sum_l pdp[l] * exp(-j 2pi (r-c) l / n) depends only on the lag
    d = r - c, so R is Hermitian Toeplitz and only `n` distinct values exist.
    The naive version above evaluates n^2 complex exponentials per tap, which
    on a CPU dominates the whole MMSE estimate (57-86% of its runtime at
    n = 256..1024). Keeping both is deliberate: the naive one is the
    literal transcription of the equation, this one is what a CPU baseline
    must use before any GPU speedup is quoted against it.

    Verified equivalent to 1e-7 (float32 rounding) in
    tests/test_estimators_toeplitz.py.
    """
    pdp=np.exp(-decay*np.arange(n_taps)); pdp=pdp/pdp.sum()
    d=np.arange(n_subcarriers); l=np.arange(n_taps)
    # c[d] = sum_l pdp[l] exp(-j2pi d l / n): the first column of R
    c=(pdp[None,:]*np.exp(-1j*2*np.pi*np.outer(d,l)/n_subcarriers)).sum(axis=1)
    lag=np.subtract.outer(np.arange(n_subcarriers),np.arange(n_subcarriers))
    R=np.where(lag>=0,c[np.abs(lag)],np.conj(c[np.abs(lag)]))
    return R.astype(np.complex64)

def mmse_channel_estimate(h_ls,noise_variance,n_taps=8,fast_corr=False):
    """MMSE channel estimate.

    `fast_corr=False` keeps the original O(n^2*n_taps) correlation build so
    historical numbers stay reproducible; `fast_corr=True` uses the Toeplitz
    build and is the baseline any GPU comparison should be made against.
    """
    n=len(h_ls)
    build=frequency_correlation_matrix_toeplitz if fast_corr else frequency_correlation_matrix
    R=build(n,n_taps); A=R+noise_variance*np.eye(n,dtype=np.complex64)
    Wt=np.linalg.solve(A.T,R.T); return (Wt.T @ h_ls).astype(np.complex64)

def mse(a,b): return float(np.mean(np.abs(np.asarray(a)-np.asarray(b))**2))
