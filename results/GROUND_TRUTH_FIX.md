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

### How to read these gains — and how not to

| estimator | gain over LS + linear | at which SNR |
|---|---|---|
| MMSE on linear | +2.4 to +3.9 dB | roughly flat across 0–40 dB |
| DFT interpolation | +1.6 dB at 0 dB, +8.1 at 20, **+27.0 at 40** | grows with SNR |
| MMSE interpolation | +4.4 dB at 0 dB, +8.2 at 20, **+27.0 at 40** | grows with SNR |

**+27.0 dB is not a general improvement.** It is the value at 40 dB SNR in this
one configuration, and it grows with SNR only because the baseline it is
measured against has an error floor that does not. Quoted alone it is
misleading. The absolute numbers are the honest form:

| SNR (dB) | LS + linear | MMSE interp | note |
|---:|---:|---:|---|
| 0 | 6.87e-01 | 2.52e-01 | both noise-dominated |
| 10 | 9.17e-02 | 4.20e-02 | crossover region |
| 20 | 3.18e-02 | 4.82e-03 | the baseline is flooring |
| 40 | 2.49e-02 | 4.93e-05 | the baseline has stopped improving entirely |

Conditions under which the figure holds: N = 64 subcarriers, L = 8 taps,
16 uniformly spaced pilots, cyclic prefix 16 ≥ L, perfect synchronisation,
unit-power pilots and data, exponential PDP. Violate any of them and the gain
shrinks or vanishes — `benchmarks/verify_chain.py` section F violates each in
turn and measures the damage.

### Independent analytic references

The measured values are checked against closed forms, not only against each
other (`verify_chain.py` section E). With \|X\| = 1 the LS estimate at a
pilot carries the full per-subcarrier noise variance, and band-limiting to L of
P delay taps divides it by P/L:

| SNR (dB) | LS at pilot, measured | analytic σ² | DFT, measured | analytic (L/P)σ² |
|---:|---:|---:|---:|---:|
| 20 | 9.334e-03 | 9.485e-03 | 4.733e-03 | 4.743e-03 |
| 30 | 9.334e-04 | 9.485e-04 | 4.733e-04 | 4.743e-04 |
| 40 | 9.334e-05 | 9.485e-05 | 4.733e-05 | 4.743e-05 |

The DFT gain over *pilot-domain LS* is exactly 10·log₁₀(P/L) = **3.0 dB**. The
much larger gains in the first table are against *linearly interpolated* LS,
whose bias the band-limited estimator also removes. Both numbers are true; they
answer different questions, and only the first table's baseline is what the
repo actually ran.

### Effect on BER and block error

The metric that matters end to end. Uncoded QPSK, 200 realisations per point:

| SNR (dB) | LS + linear | MMSE on linear | DFT | MMSE interp | perfect CSI |
|---:|---:|---:|---:|---:|---:|
| 0 | 2.81e-01 | 2.50e-01 | 2.61e-01 | 2.47e-01 | 2.00e-01 |
| 10 | 6.41e-02 | 5.04e-02 | 5.02e-02 | 4.83e-02 | 3.45e-02 |
| 15 | 2.77e-02 | 1.98e-02 | 1.51e-02 | 1.56e-02 | 1.03e-02 |
| 20 | 1.66e-02 | 8.44e-03 | 4.22e-03 | 4.38e-03 | 2.50e-03 |

Uncoded block error (a block is one OFDM symbol's data bits — **not** a 5G
coded BLER, which would need the LDPC chain):

| SNR (dB) | LS + linear | MMSE interp | perfect CSI |
|---:|---:|---:|---:|
| 10 | 0.985 | 0.960 | 0.915 |
| 15 | 0.810 | 0.685 | 0.575 |
| 20 | 0.650 | 0.300 | 0.190 |

At 20 dB the band-limited estimators cut BER by about 4× against the pipeline
the repo ran, and land within a factor of 1.8 of perfect CSI. That is the claim
worth making — not the 27 dB.

### Definition of the two diagnostic figures

Both are `mean_k |ĥ[k] − h_true[k]|²` over the **pilot subcarriers only**,
before any interpolation, divided by `mean_k |h_true[k]|²` over all
subcarriers, averaged over realisations.

| condition | value |
|---|---|
| 40 dB SNR, broken ground truth | 49.0, i.e. **4901 %** |
| 40 dB SNR, corrected | 9.667e-05 |
| 60 dB SNR, corrected | 9.667e-07 |

The "7.6e-07" quoted on 2026-12-15 came from a smaller sample inside the test
suite; the reproducible value from `verify_chain.py` at 200 realisations is
**9.667e-07**, and that is the figure to cite.

### Other consumers of the old ground truth

| file | status |
|---|---|
| `benchmarks/mse_vs_snr.py` | rewritten |
| `benchmarks/run_end_to_end.py` | unchanged code, output regenerated |
| `results/windows_cpu_run.md` | **marked invalid**, superseded by `end_to_end_run.md` |
| `docs/NVIDIA_REVIEW.md` | claim table corrected |
| notebooks | none consumed it directly |

Nothing else in the repository calls `channel_frequency_response`.

**Recommended estimator: `mmse_interpolate_channel`.** Reproduce the whole
audit with `python benchmarks/verify_chain.py --json results/chain_audit.json`.
