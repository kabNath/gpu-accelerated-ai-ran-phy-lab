# Every channel-MSE number in this repo was wrong — fixed 2026-12-15

## The defect

```python
def channel_frequency_response(h, n_subcarriers):
    hpad = np.zeros(n_subcarriers, dtype=np.complex64); hpad[:len(h)] = h
    return np.fft.fft(hpad, norm='ortho').astype(np.complex64)   # <-- wrong
```

`ofdm_ifft` and `ofdm_fft` are an orthonormal pair, so their `1/sqrt(N)` factors
cancel across the link. What survives in `Y[k]/X[k]` is the **plain** DFT of the
tap vector. Returning the orthonormal version made the ground truth `sqrt(N)` too
small in amplitude — a factor of **N = 64 in power** at the default size.

Every `mse(h_true, h_est)` was therefore dominated by a constant scale mismatch
rather than by estimation error.

Measured before the fix, 200 realisations at 40 dB SNR:

| quantity | value |
|---|---|
| mean \|H_true\|² | 0.0151 ≈ 1/64 |
| MSE of LS **at the pilots**, before any interpolation | 7.40e-01 |
| relative error at the pilots | **4901 %** |

After the fix, at 60 dB SNR: relative error at the pilots **7.6e-07**.

## What it invalidated

- `results/windows_cpu_run.md`: "Channel MSE LS 2.846e-01 / MMSE 2.810e-01",
  read as a 0.055 dB MMSE gain. Artifact.
- The first version of `benchmarks/mse_vs_snr.py` and its conclusion that the
  MMSE gain is 0.06–2.3 dB "because the high-SNR error is interpolation bias".
  The floor was the scale mismatch, not bias.
- Any figure derived from those numbers.

## What it did not touch

- `ofdm_receive` equalises by `h_est` and never uses `channel_frequency_response`,
  so **BER was always correct**.
- The MMSE estimator, the CUDA kernels, the Toeplitz baseline finding and the
  24.81×/133.6× benchmark contradiction are all independent of this bug.

## How it was found

By an improvement that appeared to fail. DFT interpolation is *exact* for an
L-tap channel sampled at P ≥ L uniform pilots, so if the error floor really were
linear-interpolation bias, it had to remove it. It came out slightly **worse**
instead. A method that is exact by construction failing to help the problem it
solves exactly is a sign the diagnosis is wrong, so the chain was instrumented
rather than the method abandoned — and the LS estimate at the pilots, upstream
of any interpolation, already carried the whole floor.

## Why no test caught it

`tests/test_estimators_shapes` asserts shapes and finiteness. Nothing compared
the ground truth's scale against what the receiver measures.
`tests/test_ground_truth_scale.py` now does, and would fail loudly on this bug:
it asserts the relative error at the pilots is below 1e-4 at 60 dB SNR, where
the broken version read 49.0.

## The corrected measurement

Re-running with a correct ground truth, 200 realisations per point:

| SNR (dB) | LS + linear | MMSE on linear | DFT interp | MMSE interp |
|---:|---:|---:|---:|---:|
| 0 | 6.87e-01 | 2.80e-01 | 4.73e-01 | 2.52e-01 |
| 10 | 9.17e-02 | 4.81e-02 | 4.79e-02 | 4.20e-02 |
| 20 | 3.18e-02 | 1.78e-02 | 4.90e-03 | 4.82e-03 |
| 30 | 2.40e-02 | 1.38e-02 | 5.23e-04 | 5.21e-04 |
| 40 | 2.49e-02 | 1.41e-02 | 4.93e-05 | 4.94e-05 |

Gain over the pipeline the repo actually ran (LS + linear):

| estimator | range | mean |
|---|---|---|
| MMSE on linear | +2.39 to +3.91 dB | +2.77 dB |
| DFT interpolation | +1.62 to **+27.03 dB** | +9.37 dB |
| MMSE interpolation | +3.36 to **+27.03 dB** | **+10.01 dB** |

Now the physics is visible. LS + linear floors at 2.4e-02 regardless of SNR —
*that* is the real interpolation bias, and MMSE filtering cannot remove it
(it buys a flat ~2.5 dB). Band-limiting to the channel's L taps removes it
entirely, so DFT and MMSE interpolation keep improving with SNR. MMSE
interpolation is the better of the two where noise dominates (+4.36 vs +1.62 dB
at 0 dB SNR) and identical once bias dominates.

**Recommended estimator: `mmse_interpolate_channel`.** Reproduce with
`python benchmarks/mse_vs_snr.py --json results/mse_vs_snr.json`.
