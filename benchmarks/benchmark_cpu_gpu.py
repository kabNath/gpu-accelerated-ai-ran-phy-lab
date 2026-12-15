"""CPU vs GPU benchmark on the REAL channel-estimation workload.

Three baselines, not two. The MMSE estimator is R-build + an N x N Hermitian
solve + a matmul. The naive R build evaluates n^2 complex exponentials per tap
and dominates CPU runtime, so a GPU compared only against it is being flattered
by an avoidable CPU inefficiency rather than by GPU throughput:

  cpu_naive    : the literal transcription of the equation (O(n^2 * n_taps))
  cpu_toeplitz : the same R exploiting Hermitian-Toeplitz structure (O(n * n_taps))
  gpu          : custom build_corr kernel + cuSolver solve + cuBLAS matmul
  gpu_toeplitz : the two-stage GPU build (n distinct values, then a scatter)

Quote `speedup_like_for_like`: cpu_toeplitz against gpu_toeplitz. Comparing an
optimised CUDA kernel against a naive CPU implementation is not a measurement of
what a GPU buys, and neither is the reverse. The naive columns are kept so the
repo's historical figures remain reproducible and the gap stays visible.

    python benchmarks/benchmark_cpu_gpu.py
    python benchmarks/benchmark_cpu_gpu.py --sizes 256 512 1024 --reps 20
    python benchmarks/benchmark_cpu_gpu.py --json results/cuda_benchmark.json

This script WRITES results/cuda_benchmark.json. Do not hand-edit that file:
a hand-maintained copy already drifted from the measured run once (see
results/BENCHMARK_DISCREPANCY.md).
"""
import argparse, json, platform, subprocess, sys, time
from datetime import datetime, timezone

import numpy as np

from airan_phy_lab.estimators import mmse_channel_estimate
from airan_phy_lab.cuda.mmse_kernels import cupy_available, mmse_channel_estimate_gpu

NV = 0.1


def time_call(fn, reps):
    """Minimum wall time over `reps` calls, in ms. Minimum, not mean: it is the
    estimate least polluted by scheduler noise on a shared machine."""
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t) * 1e3)
    return best


def gpu_environment():
    """Record what the GPU numbers were actually measured on."""
    env = {}
    try:
        import cupy as cp
        env["cupy"] = cp.__version__
        dev = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(dev.id)
        env["device"] = props["name"].decode()
        env["compute_capability"] = f"sm_{props['major']}{props['minor']}"
        env["cuda_runtime"] = str(cp.cuda.runtime.runtimeGetVersion())
    except Exception as exc:                                    # pragma: no cover
        env["error"] = f"{type(exc).__name__}: {exc}"
    try:
        env["driver"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:
        pass
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json", default=None,
                    help="write machine-readable results here, e.g. results/cuda_benchmark.json")
    args = ap.parse_args()

    have_gpu = cupy_available()
    if not have_gpu:
        print("CuPy not installed - CPU-only run (gpu columns omitted).\n")

    rec = {
        "generated_by": "benchmarks/benchmark_cpu_gpu.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "dtype": "complex64",
        "reps": args.reps,
        "timing": "min over reps, milliseconds",
        "sizes": list(args.sizes),
        "cpu_naive_ms": [], "cpu_toeplitz_ms": [], "gpu_ms": [],
        "speedup_vs_naive": [], "speedup_vs_toeplitz": [], "rel_err": [],
    }
    if have_gpu:
        rec["gpu_environment"] = gpu_environment()

    rec["gpu_toeplitz_ms"] = []
    rec["speedup_like_for_like"] = []

    hdr = (f"{'N':>6} | {'CPUnaive':>9} | {'CPUtoepl':>9} | {'GPUnaive':>9} | "
           f"{'GPUtoepl':>9} | {'naive/naive':>11} | {'toepl/toepl':>11} | {'rel.err':>9}")
    print(hdr)
    print("-" * len(hdr))

    for n in args.sizes:
        rng = np.random.default_rng(0)
        h_ls = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)

        cpu_naive = time_call(lambda: mmse_channel_estimate(h_ls, NV, fast_corr=False), args.reps)
        cpu_toep = time_call(lambda: mmse_channel_estimate(h_ls, NV, fast_corr=True), args.reps)
        rec["cpu_naive_ms"].append(round(cpu_naive, 4))
        rec["cpu_toeplitz_ms"].append(round(cpu_toep, 4))

        if have_gpu:
            import cupy as cp
            for fast in (False, True):                          # warm up both paths
                mmse_channel_estimate_gpu(h_ls, NV, fast_corr=fast)
            cp.cuda.Stream.null.synchronize()

            gpu = time_call(lambda: (mmse_channel_estimate_gpu(h_ls, NV, fast_corr=False),
                                     cp.cuda.Stream.null.synchronize()), args.reps)
            gpu_toep = time_call(lambda: (mmse_channel_estimate_gpu(h_ls, NV, fast_corr=True),
                                          cp.cuda.Stream.null.synchronize()), args.reps)

            ref = mmse_channel_estimate(h_ls, NV, fast_corr=True)
            got = mmse_channel_estimate_gpu(h_ls, NV, fast_corr=True)
            rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))

            rec["gpu_ms"].append(round(gpu, 4))
            rec["gpu_toeplitz_ms"].append(round(gpu_toep, 4))
            rec["speedup_vs_naive"].append(round(cpu_naive / gpu, 2))
            rec["speedup_vs_toeplitz"].append(round(cpu_toep / gpu, 2))
            # The only comparison that answers "what does the GPU buy": each
            # device running the algorithm it should be running.
            rec["speedup_like_for_like"].append(round(cpu_toep / gpu_toep, 2))
            rec["rel_err"].append(rel)
            print(f"{n:>6} | {cpu_naive:>9.3f} | {cpu_toep:>9.3f} | {gpu:>9.3f} | "
                  f"{gpu_toep:>9.3f} | {cpu_naive/gpu:>10.1f}x | "
                  f"{cpu_toep/gpu_toep:>10.1f}x | {rel:>9.2e}")
        else:
            print(f"{n:>6} | {cpu_naive:>9.3f} | {cpu_toep:>9.3f} | {'-':>9} | "
                  f"{'-':>9} | {'-':>11} | {'-':>11} | {'-':>9}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2)
            fh.write("\n")
        print(f"\nwrote {args.json}")
    print("\nQuote speedup_like_for_like: CPU Toeplitz against GPU Toeplitz, each "
          "device\nrunning the algorithm it should run. speedup_vs_naive compares the "
          "naive build\non both devices and is kept for continuity with this repo's "
          "earlier figures;\nspeedup_vs_toeplitz mixes the two builds and flatters the "
          "GPU, so it is not the\nheadline either.")


if __name__ == "__main__":
    main()
