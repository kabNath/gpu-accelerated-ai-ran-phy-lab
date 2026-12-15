# OFDM PHY + AI-RAN Lab

[![tests](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab/actions/workflows/tests.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

A compact, honest wireless-PHY research stack for AI-RAN / 6G work:

- **GPU-accelerated MMSE channel estimation** with hand-written CUDA kernels +
  cuSolver/cuBLAS, verified correct against a CPU reference (~1e-4 relative
  error). The speedup figure is **being re-measured** — see
  [`results/BENCHMARK_DISCREPANCY.md`](results/BENCHMARK_DISCREPANCY.md).
- **A 5G link-level BLER simulator** (NVIDIA Sionna): OFDM + 5G LDPC over a
  3GPP TR38.901 TDL channel, swept over MCS × SNR.
- **Link adaptation** on the measured BLER curves: OLLA baseline, a model-based
  greedy, and a **model-free learned policy** that uses only ACK/NACK feedback
  (a deep-RL PPO agent is included as a scaffold for the stateful extension).

The goal isn't to replace a production 5G NR stack — it's to show end-to-end
engineering judgment: real GPU kernels, a verifiable CPU ground truth, a
standards-based link, and honest limitations. Design rationale and a
claim-by-claim verification guide are in
[`docs/NVIDIA_REVIEW.md`](docs/NVIDIA_REVIEW.md); status and next steps in
[`ROADMAP.md`](ROADMAP.md).

> **Companion repo:** the GPU-kernel deep-dive (naive → shared-memory tiled →
> cuBLAS, profiled with Nsight Compute) lives in
> [cuda-phy-channel-estimation](https://github.com/kabNath/cuda-phy-channel-estimation).

---

## 1. GPU-accelerated MMSE channel estimation

`H_mmse = R (R + σ²I)⁻¹ H_ls`, with `R` built from a power-delay profile.

The pipeline never forms the Wiener matrix explicitly: it builds `R` with a
**custom CUDA kernel**, solves the Hermitian system with **cuSolver**
(`Cpotrf`/`Cpotrs`), and applies `R` with **cuBLAS** (`Cgemm`). Re-implementing
a dense Cholesky by hand would be slower and less numerically robust than the
vendor libraries — knowing *when not* to write a kernel is part of the point.

### Speedup: withdrawn pending re-measurement

This repo previously headlined "up to 133× faster than NumPy". That claim is
withdrawn, for two reasons found on 2026-12-15:

1. **Two committed files disagree.** `results/rtx4090_gpu_benchmark.md` (pasted
   output of the benchmark script) reports 24.8× at N=1024; the hand-maintained
   `results/cuda_benchmark.json` that fed the table above reports 133.6× for the
   same size on the same machine. They agree at N=256 and N=512 and diverge by
   5.3× only at N=1024 — the size the headline rested on.
2. **The CPU baseline was unnecessarily slow.** It built the correlation matrix
   with `n²` complex exponentials per tap. R is Hermitian Toeplitz, so only `n`
   distinct entries exist; the structure-aware build is 15–18× cheaper and
   numerically identical (rel. Frobenius 7e-8). That build alone was 57–86% of
   total CPU runtime, so fixing it speeds the CPU reference by ~3×, and any
   speedup quoted against the old baseline is inflated by about that factor.

Full working: [`results/BENCHMARK_DISCREPANCY.md`](results/BENCHMARK_DISCREPANCY.md).

### A second, larger defect found on the way

While testing an interpolation improvement, the repository's **ground truth**
turned out to be wrong. `channel_frequency_response` used `norm='ortho'`, but
`ofdm_ifft`/`ofdm_fft` are an orthonormal pair whose factors cancel across the
link, so `Y[k]/X[k]` carries the plain DFT of the taps. The reference was
`sqrt(N)` too small in amplitude — N = 64 in power — and **every channel-MSE
number in this repo was measuring that scale mismatch**, including the
`results/windows_cpu_run.md` figures. At 40 dB SNR the LS estimate read a 4901%
relative error against it; after the fix, 7.6e-07.

BER was never affected (`ofdm_receive` equalises by the estimate and never uses
the reference), and neither are the CUDA kernels or the speedup question above.

With a correct reference, the estimator comparison finally behaves as theory
predicts, and the interpolation fix is worth a great deal:

| estimator | gain over LS + linear | mean |
|---|---|---|
| MMSE on linear (what the repo ran) | +2.39 to +3.91 dB | +2.77 dB |
| DFT interpolation | +1.62 to **+27.03 dB** | +9.37 dB |
| **MMSE interpolation** | +3.36 to **+27.03 dB** | **+10.01 dB** |

![Channel estimation MSE vs SNR](results/figures/mse_vs_snr.png)

LS + linear floors at 2.4e-02 whatever the SNR — *that* is the interpolation
bias, and frequency-domain MMSE cannot remove it. Band-limiting to the
channel's L taps removes it outright, so the band-limited estimators keep
improving with SNR. Full working, including how the bug was found and why no
test caught it: [`results/GROUND_TRUTH_FIX.md`](results/GROUND_TRUTH_FIX.md).

What stands unchanged is **numerical correctness** of the GPU path: the GPU path matches the CPU
reference to ~1e-4 relative error, enforced in `tests/test_cuda_mmse.py` (GPU vs
CPU, and the compiled CUDA binary vs CPU).

To regenerate the table honestly on a CUDA machine:

```bash
python benchmarks/benchmark_cpu_gpu.py --json results/cuda_benchmark.json
```

The script now writes that JSON itself — with device, driver, CuPy version and
timestamp — and reports speedup against **both** the naive and the
structure-aware CPU baseline. Quote `speedup_vs_toeplitz`. The JSON is no longer
hand-maintained, which is how the two records drifted apart in the first place.

![GPU numerical accuracy vs CPU](results/figures/mmse_relative_error.png)

```bash
make -C csrc ARCH=sm_89                  # sm_80 A100, sm_75 T4
csrc/mmse_est --bench --n 1024 --B 4096
python benchmarks/benchmark_cpu_gpu.py --sizes 256 512 1024
```

---

## 2. Sionna 5G BLER link

A SISO OFDM link built with **NVIDIA Sionna (PHY 1.x)**:

- 5G LDPC encoder/decoder, QAM mapping (QPSK→256QAM)
- OFDM resource grid (128 subcarriers, 14 symbols, 30 kHz SCS, Kronecker pilots)
- 3GPP TR38.901 **TDL-A** channel (100 ns delay spread, 3 m/s)
- LS channel estimation + LMMSE equalization + APP demapping

`benchmarks/run_sionna_bler.py` sweeps the **block-error rate over MCS × SNR**
with `sim_ber` and exports `results/sionna_bler_curves.json`.

![Sionna 5G BLER curves](results/figures/sionna_bler_curves.png)

```bash
pip install -r requirements-sionna.txt   # Sionna PHY 1.x + TensorFlow (GPU)
python benchmarks/run_sionna_bler.py     # writes results/sionna_bler_curves.json
```

Standards detail handled honestly: the 5G LDPC code supports coderates in
`[1/5, 8/9]` and ≤ 8448 information bits per codeword. MCS below 1/5 are clamped
to 1/5, and the highest-order MCS (256QAM) is capped at 8448 info bits
(effective rate ≈ 0.69 instead of 0.75) rather than segmented into multiple
code blocks.

---

## 3. Link adaptation on the measured BLER curves

`airan_phy_lab/bler_table.py` loads the swept curves and exposes
`bler(snr_db, mcs)` plus `best_mcs(snr_db, target_bler)`, with a transparent
fallback to the analytic model when the curves file is absent
(`load_or_synthetic(...).source` reports `"sionna"` vs `"synthetic"`).

`experiments/la_compare.py` compares four MCS-selection policies on a
non-stationary SNR trace with **delayed (+3 slots) and noisy (2 dB) CQI** — the
regime where adaptation matters. `random`, `greedy` and `olla` use the BLER
curves as a model; the **learned** policy is a model-free contextual bandit that
sees only ACK/NACK feedback, never the curves.

![Link adaptation under delayed / noisy CQI](results/figures/la_throughput.png)

| policy | throughput (bits/sym) | achieved BLER |
|---|---:|---:|
| Random | 0.75 | 38.8% |
| Greedy (model) | 1.56 | 31.4% |
| OLLA (tuned) | 1.52 | 27.7% |
| **Learned (model-free)** | 1.44 | **23.8%** |

The model-free agent recovers **~93%** of the model-based greedy's throughput
and **~95%** of the tuned OLLA's, **while achieving the lowest block-error rate
(23.8%)** — using only ACK/NACK feedback, never the channel model. Greedy wins
raw throughput by trusting the (noisy, delayed) CQI most aggressively; the
learned policy independently settles on a more conservative, more reliable
operating point. Under HARQ, where each retransmission costs a slot (not modelled
here), that reliability gap would partly close the throughput difference.

```bash
python experiments/la_compare.py     # writes results/la_results.json + the figure above
```

**Honest scope:** a memoryless/lightly-contextual policy cannot dramatically beat
a model-based controller sharing the same observation — so this is framed as
*matching* tuned/industrial baselines from feedback alone, **not** "RL beats
OLLA". Larger gains need temporal structure (HARQ value, fading prediction); the
stateful PPO agent in `airan_phy_lab/ppo_link_adaptation.py` is the scaffold for
that direction — see [`ROADMAP.md`](ROADMAP.md).

---

---

## Interactive demonstration

```bash
pip install -r requirements.txt
python app.py            # http://127.0.0.1:7860
```

Three tabs, each built so a claim can be falsified from the controls rather
than taken on trust:

| Tab | What it shows |
|---|---|
| **1. Estimator comparison** | LS with linear interpolation, DFT interpolation and MMSE interpolation against SNR, with perfect CSI as the floor, in channel MSE and uncoded BER. Reports the gain as the **range across the sweep**, not its maximum. |
| **2. Exactness conditions** | DFT interpolation is exact under two conditions. Raise the channel's tap count past the pilot count, or drop the cyclic prefix below the delay spread, and watch the error stop falling with SNR. |
| **3. The ground-truth bug** | Reproduces the `norm='ortho'` ground-truth error from the controls: the plain/ortho amplitude ratio against sqrt(N), and the resulting MSE inflation. Also why the end-to-end link kept working while every channel-MSE figure was wrong. |

Tab 2 exists because of the +27.03 dB figure. That is the **maximum** of a curve,
measured where both exactness conditions hold. Under delay-domain aliasing the
same estimator's error rises by roughly three orders of magnitude, and the tab
reproduces that from the sliders. A gain quoted without its conditions is not a
measurement.

CPU only. The CUDA path is compiled and timed in
[`notebooks/colab_gpu_benchmark.ipynb`](notebooks/colab_gpu_benchmark.ipynb).

## Repository layout

```
airan_phy_lab/
  ofdm.py, modulation.py, channel.py, estimators.py   # classical PHY + LS/MMSE
  cuda/mmse_kernels.py                                 # CuPy RawKernels (real PHY work)
  sionna_link.py                                       # 5G TDL OFDM + LDPC BLER link
  bler_table.py                                        # Sionna curves -> OLLA/bandit/PPO bridge
  link_adaptation.py, ppo_link_adaptation.py           # OLLA + PPO
csrc/mmse_channel_est.cu                               # standalone CUDA C++ (cuSolver/cuBLAS)
benchmarks/                                            # CPU-vs-GPU, Sionna sweep, figures
experiments/la_compare.py                              # OLLA/greedy/random/learned comparison
results/                                               # measured benchmarks, BLER curves, figures
docs/NVIDIA_REVIEW.md                                  # design choices + verification + limits
tests/                                                 # CPU + GPU correctness (GPU self-skips)
.github/workflows/tests.yml                            # CI: CPU tests + CUDA compile-check
```

## Setup notes

- GPU work (CUDA build, CuPy, TensorFlow/Sionna) runs on Linux or **WSL2**
  (TensorFlow has no native-Windows GPU support since 2.11). Keep Sionna in its
  own venv to avoid a numpy conflict with CuPy.
- CI runs CPU tests on every push and **compile-checks the CUDA** (no GPU needed
  on the runner); GPU tests self-skip when no GPU is present.

## Limitations

SISO link, single LDPC codeword (no code-block segmentation), TDL (not
ray-traced) channel, and a simplified MCS table. Link-adaptation results assume
no HARQ retransmission combining. These are natural next extensions, not hidden
assumptions — see [`ROADMAP.md`](ROADMAP.md).

## License

MIT.
