"""CPU vs GPU benchmark on the REAL channel-estimation workload.

Three baselines, not two. The MMSE estimator is R-build + an N x N Hermitian
solve + a matmul. The naive R build evaluates n^2 complex exponentials per tap
and dominates CPU runtime, so a GPU compared only against it is being flattered
by an avoidable CPU inefficiency rather than by GPU throughput:

  cpu_naive    : the literal transcription of the equation (O(n^2 * n_taps))
  cpu_toeplitz : the same R exploiting Hermitian-Toeplitz structure (O(n * n_taps))
  gpu          : custom build_corr kernel + cuSolver solve + cuBLAS matmul

Quote the speedup against `cpu_toeplitz`. The `cpu_naive` column is kept so the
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

    hdr = f"{'N':>6} | {'CPU naive':>10} | {'CPU toepl':>10} | {'GPU':>8} | {'x naive':>8} | {'x toepl':>8} | {'rel.err':>9}"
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
            mmse_channel_estimate_gpu(h_ls, NV)                 # warm up JIT + cuSolver workspace
            cp.cuda.Stream.null.synchronize()
            gpu = time_call(lambda: (mmse_channel_estimate_gpu(h_ls, NV),
                                     cp.cuda.Stream.null.synchronize()), args.reps)
            ref = mmse_channel_estimate(h_ls, NV, fast_corr=True)
            got = mmse_channel_estimate_gpu(h_ls, NV)
            rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
            rec["gpu_ms"].append(round(gpu, 4))
            rec["speedup_vs_naive"].append(round(cpu_naive / gpu, 2))
            rec["speedup_vs_toeplitz"].append(round(cpu_toep / gpu, 2))
            rec["rel_err"].append(rel)
            print(f"{n:>6} | {cpu_naive:>10.3f} | {cpu_toep:>10.3f} | {gpu:>8.3f} | "
                  f"{cpu_naive/gpu:>7.1f}x | {cpu_toep/gpu:>7.1f}x | {rel:>9.2e}")
        else:
            print(f"{n:>6} | {cpu_naive:>10.3f} | {cpu_toep:>10.3f} | {'-':>8} | {'-':>8} | {'-':>8} | {'-':>9}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2)
            fh.write("\n")
        print(f"\nwrote {args.json}")
    print("\nQuote speedup_vs_toeplitz. speedup_vs_naive is kept only for continuity "
          "with the repo's earlier figures.")


if __name__ == "__main__":
    main()
