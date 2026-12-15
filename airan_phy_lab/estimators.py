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

def dft_interpolate_channel(y_grid,x_grid,cfg,n_taps=8):
    """LS on the pilots, then DFT interpolation instead of linear.

    Why this exists
    ---------------
    `ls_channel_estimate` interpolates between pilots linearly. Linear
    interpolation is not the right reconstruction filter for a band-limited
    channel: at high SNR the residual error is interpolation *bias*, not noise,
    and MMSE denoising cannot remove a deterministic bias. That is why
    benchmarks/mse_vs_snr.py measures an MMSE gain of 0.06-2.3 dB here against
    the 9 dB the textbook formula predicts for this N and L.

    With P uniformly spaced pilots, the pilot-domain LS estimate is the P-point
    DFT of the channel's time-domain taps aliased with period P. For a channel
    shorter than P taps there is no aliasing, so the taps can be recovered
    exactly: inverse-DFT to P taps, keep the first `n_taps`, zero the rest
    (that is the band-limiting step that removes the noise outside the channel's
    support), and forward-DFT to all N subcarriers.

    Requires uniformly spaced pilots and n_taps <= number of pilots.
    """
    pilots=np.asarray(cfg.pilot_indices)
    spacing=np.diff(pilots)
    if len(spacing) and not np.all(spacing==spacing[0]):
        raise ValueError("DFT interpolation needs uniformly spaced pilots")
    n=cfg.n_subcarriers; p=len(pilots)
    if n_taps>p:
        raise ValueError(f"n_taps={n_taps} exceeds the {p} pilots available")
    h_p=(y_grid[pilots]/(x_grid[pilots]+1e-8)).astype(np.complex64)
    taps=np.fft.ifft(h_p)                      # P aliased time-domain taps
    g=np.zeros(n,dtype=complex); g[:n_taps]=taps[:n_taps]
    return np.fft.fft(g).astype(np.complex64)

def mmse_interpolate_channel(y_grid,x_grid,cfg,noise_variance,n_taps=8,decay=0.5):
    """DFT interpolation with an MMSE denoise applied in the pilot domain.

    Same band-limiting as `dft_interpolate_channel`, but the pilot-domain
    estimate is first filtered by R_P (R_P + sigma^2 I)^-1 built on the P pilot
    tones. Hard truncation already discards out-of-band noise; this additionally
    weights the in-band components by their SNR.
    """
    pilots=np.asarray(cfg.pilot_indices)
    spacing=np.diff(pilots)
    if len(spacing) and not np.all(spacing==spacing[0]):
        raise ValueError("MMSE interpolation needs uniformly spaced pilots")
    n=cfg.n_subcarriers; p=len(pilots)
    h_p=(y_grid[pilots]/(x_grid[pilots]+1e-8)).astype(np.complex64)
    # correlation across the pilot tones: lag is measured in pilot spacing
    pdp=np.exp(-decay*np.arange(n_taps)); pdp=pdp/pdp.sum()
    d=np.subtract.outer(pilots,pilots)
    r=np.zeros((p,p),dtype=complex)
    for l,w in enumerate(pdp): r+=w*np.exp(-1j*2*np.pi*d*l/n)
    a=r+noise_variance*np.eye(p)
    h_den=(r@np.linalg.solve(a,h_p)).astype(np.complex64)
    taps=np.fft.ifft(h_den)
    g=np.zeros(n,dtype=complex); g[:min(n_taps,p)]=taps[:min(n_taps,p)]
    return np.fft.fft(g).astype(np.complex64)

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
