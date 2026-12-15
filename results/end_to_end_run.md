# End-to-end run — regenerated 2026-12-15 with the corrected ground truth

Replaces `windows_cpu_run.md`, whose channel-MSE figures were produced with the
orthonormal-FFT ground truth and are invalid (see `GROUND_TRUTH_FIX.md`). The
BER lines in that file were always correct; only the MSE lines were wrong.

Command: `python benchmarks/run_end_to_end.py` (single realisation, seed 42).
A single realisation is an illustration, not a measurement: for ensemble
figures use `benchmarks/mse_vs_snr.py` and `benchmarks/verify_chain.py`.

```
SNR=20.0 dB
Noise variance: 4.260e-03
Channel MSE LS  : 7.449e-03
Channel MSE MMSE: 4.161e-03
BER with LS     : 4.167e-02
BER with MMSE   : 3.125e-02
Selected MCS by OLLA at 20.0 dB: 8
```

Generated with numpy 2.5.3 on 2026-12-15T05:46:54+00:00
