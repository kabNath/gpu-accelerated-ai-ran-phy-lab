---
title: OFDM Channel Estimation — Browser
emoji: 📡
colorFrom: indigo
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
---

# OFDM channel estimation — computed in your browser

The CPU path of `airan_phy_lab`, reimplemented in JavaScript and run live:
QPSK mapping, orthonormal IFFT, cyclic prefix, multipath channel, AWGN, FFT,
least-squares estimation at the pilots, and an MMSE estimator that solves a
**64×64 complex linear system** on every slider move. Nothing is replayed from
a stored result.

Controls: SNR, channel taps, MMSE assumed taps, pilot spacing, seed. Outputs:
channel estimate against truth, both equalised constellations, MSE and BER
against SNR over 19 full link runs.

## Self-check against the Python library

Reference vectors from `airan_phy_lab` ship with the page. The check feeds the
JavaScript the **same received grid Python saw**, so it compares estimators
rather than two different noise draws.

| case | max \|Δ\| h_LS | max \|Δ\| h_MMSE | MSE LS here | MSE LS Python | MSE MMSE here | MSE MMSE Python | |
|---|---|---|---|---|---|---|---|
| SNR 0 dB | 5.49e-8 | 3.65e-7 | 6.60851e-1 | 6.60851e-1 | 1.69228e-1 | 1.69228e-1 | match |
| SNR 10 dB | 7.25e-8 | 1.12e-6 | 8.61817e-2 | 8.61817e-2 | 4.47979e-2 | 4.47979e-2 | match |
| SNR 20 dB | 7.26e-8 | 3.09e-6 | 6.77081e-3 | 6.77081e-3 | 3.81132e-3 | 3.81132e-3 | match |
| SNR 30 dB | 7.26e-8 | 1.24e-5 | 1.17840e-3 | 1.17840e-3 | 4.50435e-4 | 4.50435e-4 | match |

MSE agrees to six significant figures. The MMSE column is the largest
disagreement because the library solves its 64×64 system in `complex64` while
this page uses float64 — the gap grows with SNR as the system stiffens, and it
is Python losing precision there, not the browser.

Two conventions the implementation had to get right, both documented in
`ofdm.js`: the IFFT/FFT pair is **orthonormal** so the 1/√N factors cancel
across the link, which means `channel_frequency_response` is the **plain** DFT
of the tap vector. Using the orthonormal one makes the ground truth √N too
small and every channel-MSE number meaningless — the exact bug this repository
records having had.

## What is measured, and what is not

**Everything here is a live CPU measurement in your browser.** No GPU is
involved and none is claimed.

The repository's CUDA kernels are real and were written and run on an **RTX
4090 (sm_89, CUDA 12.8, driver 596.36)**. That card is on a university server
currently unreachable, so **no figure here has been re-measured on it**. Two
committed 4090 records disagree by 5.3× at N=1024 while agreeing at N=256 and
N=512; that cannot be settled without the card, and the lower figure is not
assumed correct for being lower.

**A compile check is not a GPU run.** CI compiles the CUDA sources with `nvcc`
on a runner with no GPU — that catches syntax, not behaviour. The repository's
Colab notebook is the path that executes the kernels, on a free T4, labelled as
a different card.

**The MMSE gain shown is this configuration's** — 16 pilots, linear
interpolation — not the ~9 dB the textbook formula gives in the configuration
it assumes.

## Files

| File | |
|---|---|
| `ofdm.js` | the chain: FFT, QPSK, channel, LS, MMSE with a complex Gaussian solver |
| `ofdm_reference.json` | Python reference vectors and intermediates |
| `index.html` | interface and self-check |

Code: [kabNath/gpu-accelerated-ai-ran-phy-lab](https://github.com/kabNath/gpu-accelerated-ai-ran-phy-lab) ·
`pip install airan-phy-lab`
