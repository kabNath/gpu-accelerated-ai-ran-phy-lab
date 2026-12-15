# Benchmark discrepancy — recorded 2026-12-15

Two files in this repository report the same measurement on the same machine
and disagree. Both were committed on 2026-06-12. This note records the facts;
it does not resolve them, because resolving them requires the GPU.

## The two records

`results/rtx4090_gpu_benchmark.md` — pasted output of `benchmarks/benchmark_cpu_gpu.py`:

```
     N |  CPU (ms) |  GPU (ms) | speedup |   rel.err
   256 |    14.611 |     0.572 |  25.54x |  1.60e-04
   512 |    60.638 |     1.232 |  49.21x |  1.50e-04
  1024 |   311.415 |    12.554 |  24.81x |  3.45e-04
```

`results/cuda_benchmark.json` — hand-maintained, and the source of the README table:

```
cpu_ms  [13.9, 88.9, 313.0]
gpu_ms  [0.61, 1.40, 2.35]
speedup [22.8, 63.4, 133.6]
```

## What differs

| N | GPU ms (logged) | GPU ms (json) | speedup (logged) | speedup (json) |
|---:|---:|---:|---:|---:|
| 256 | 0.572 | 0.61 | 25.5x | 22.8x |
| 512 | 1.232 | 1.40 | 49.2x | 63.4x |
| 1024 | **12.554** | **2.35** | **24.8x** | **133.6x** |

At N=256 and N=512 the two agree to within run-to-run variance. At N=1024 they
differ by 5.3x, and that is precisely the size the README's headline claim
("up to 133x faster than NumPy") rests on.

Note also that `benchmark_cpu_gpu.py` reports the *minimum* over 20 repetitions.
A min-of-20 is robust to transient noise, so the N=1024 gap is unlikely to be
scheduler jitter. Candidate explanations, none verified:

- the json row was taken from the standalone CUDA C++ binary
  (`csrc/mmse_est --bench --n 1024 --B 4096` reports 2.1523 ms/batch), which is
  a *batched* throughput figure and not comparable to the single-vector NumPy time;
- the two runs differ in whether input was already GPU-resident
  (`results/example_results.md` explicitly names this as a factor);
- a cuSolver workspace allocation or an algorithm switch at that size.

The 12.554 ms value is the one consistent with an O(N^3) solve scaling from the
1.232 ms measured at N=512 (2x size -> ~8x time -> ~9.9 ms). The 2.35 ms value
implies near-linear scaling, which happens only if the GPU is launch-latency
bound rather than compute bound at these sizes. Both regimes are physically
possible; the repo does not record which applied.

**Status: unresolved.** `benchmarks/benchmark_cpu_gpu.py` now writes the json
itself (`--json results/cuda_benchmark.json`) and records the device, driver,
CuPy version and timestamp, so the next run on the RTX 4090 settles it and
cannot drift again.

## The separate, larger problem: the CPU baseline

Independently of which GPU number is right, the CPU column in both files was
measured against `frequency_correlation_matrix`, which evaluates `n^2`
complex exponentials per channel tap. R is Hermitian Toeplitz — it has only `n`
distinct entries — so this is 15-18x more work than the same mathematics requires.

Measured 2026-12-15 on a 2-core cloud container, numpy 2.5.3 / scipy-openblas,
min of 3-5 reps (`frequency_correlation_matrix_toeplitz` vs
`frequency_correlation_matrix`, verified identical to rel. Frobenius 7e-8):

| N | R build naive (ms) | R build Toeplitz (ms) | ratio | R build as % of total CPU MMSE |
|---:|---:|---:|---:|---:|
| 256 | 13.29 | 0.75 | 17.6x | 56.7% |
| 512 | 87.97 | 5.78 | 15.2x | 86.4% |
| 1024 | 387.95 | 24.64 | 15.7x | 65.1% |

Fixing only the CPU R build accelerates the **whole** CPU MMSE estimate by
2.7x (N=1024) to 3.6x (N=256) on that machine. So any speedup quoted against
the old CPU column is inflated by roughly 3x from an avoidable CPU
inefficiency, before the GPU question above is even considered.

That container is not the RTX 4090 workstation, so the 2.7-3.6x figure must be
re-measured there. The underlying cause is algorithmic (O(n^2 * n_taps) vs
O(n * n_taps)), not a property of the hardware, so the direction of the
correction is not in doubt — only its exact size.

The GPU kernel builds R the same entry-by-entry way. A fair comparison therefore
has two legitimate forms, and the README should say which it uses:

1. identical algorithms on both sides (current state) — honest only if labelled
   as comparing a suboptimal algorithm implemented twice;
2. best CPU implementation vs best GPU implementation — which requires the GPU
   kernel to exploit the Toeplitz structure too.

`benchmarks/benchmark_cpu_gpu.py` now reports both `speedup_vs_naive` and
`speedup_vs_toeplitz` so the distinction is visible in the output itself.

## Required before the headline claim is restated

1. Run `python benchmarks/benchmark_cpu_gpu.py --json results/cuda_benchmark.json`
   on the RTX 4090 and commit the generated file.
2. Replace the README table with the generated numbers and quote
   `speedup_vs_toeplitz`.
3. Keep this note. A corrected claim is more persuasive with its correction
   history attached than a headline number with none.
