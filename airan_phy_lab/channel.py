import numpy as np

def exponential_pdp(n_taps,decay=0.5):
    taps=np.exp(-decay*np.arange(n_taps)); return taps/taps.sum()

def rayleigh_multipath(n_taps=8,rng=None):
    rng=np.random.default_rng() if rng is None else rng; pdp=exponential_pdp(n_taps)
    h=(rng.normal(size=n_taps)+1j*rng.normal(size=n_taps))/np.sqrt(2)
    return (h*np.sqrt(pdp)).astype(np.complex64)

def apply_channel_time(x,h): return np.convolve(np.asarray(x),np.asarray(h),mode='full')[:len(x)].astype(np.complex64)

def awgn(x,snr_db,rng=None):
    rng=np.random.default_rng() if rng is None else rng; x=np.asarray(x)
    p=np.mean(np.abs(x)**2); nv=p/(10**(snr_db/10))
    noise=np.sqrt(nv/2)*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
    return (x+noise).astype(np.complex64), float(nv)

def channel_frequency_response(h,n_subcarriers):
    """Frequency response as the OFDM receiver actually sees it.

    NOTE (fixed 2026-12-15): this used norm='ortho', which was wrong and made
    every channel-MSE number in this repository meaningless.

    ofdm_ifft and ofdm_fft are an orthonormal pair, so their 1/sqrt(N) factors
    cancel across the link. What remains in Y[k]/X[k] is therefore the PLAIN
    DFT of the tap vector, not the orthonormal one. Returning the orthonormal
    version made the ground truth sqrt(N) too small in amplitude -- a factor of
    N = 64 in power at the default size -- so mse(h_true, h_est) was dominated
    by a constant scale mismatch rather than by estimation error. Measured
    before the fix at 40 dB SNR: mean |H|^2 = 0.0151 against an LS estimate
    whose relative error read 4901%.

    Nothing that only uses the estimate is affected: ofdm_receive equalises by
    h_est and is self-consistent, so BER was always correct. What was wrong is
    every number of the form "channel MSE", including the ones committed in
    results/windows_cpu_run.md.
    """
    hpad=np.zeros(n_subcarriers,dtype=np.complex64); hpad[:len(h)]=h
    return np.fft.fft(hpad).astype(np.complex64)
