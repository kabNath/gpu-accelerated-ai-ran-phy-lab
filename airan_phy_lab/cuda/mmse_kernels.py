"""Real GPU PHY kernels for channel estimation.

Replaces the placeholder `complex_scale_kernel` with kernels that do actual
channel-estimation work:

  * build_corr_kernel          : power-delay profile -> frequency correlation
                                 matrix R, one sincos per tap per matrix entry
                                 (n^2 * n_taps transcendentals)
  * corr_first_column_kernel   : the n distinct values of R, one thread each
                                 (n * n_taps transcendentals)
  * fill_toeplitz_kernel       : scatter those n values into the n^2 matrix
  * ls_divide_kernel           : elementwise complex LS division Y ./ X

The dense solve and matmul that turn R into the MMSE estimate are delegated to
CuPy's cuSolver/cuBLAS backends (`cp.linalg.solve`, `@`). The GPU MMSE here is
numerically identical to `airan_phy_lab.estimators.mmse_channel_estimate`
(verified to < 1e-4 relative error in tests/test_cuda_mmse.py), so the CPU
result is a real ground truth for the GPU path.

Why there are two correlation builds
------------------------------------
`build_corr_kernel` is the literal transcription of the equation and does
n^2 * n_taps work. R is Hermitian Toeplitz -- it depends only on the lag
d = r - c -- so only n distinct values exist, and the two-stage path computes
those n values and then scatters them.

On the CPU that same waste was measured at 57-86 % of total MMSE runtime at
n = 256..1024, and removing it sped the CPU reference up 2.7-3.6x. The GPU
kernel had the identical waste. Fixing only the CPU side would have left the
comparison measuring how well a GPU brute-forces redundant transcendentals,
which is not the question anyone is asking; the standing rule in this
repository is that an optimised CUDA kernel is never compared against a naive
CPU implementation, and the converse holds too.

**Status: written, not yet measured.** The two-stage kernels below have not
been compiled or timed -- the RTX 4090 sits on a university server that is not
currently reachable, and no GPU was available where this was written. Their
arithmetic is verified against the CPU reference by
`numpy_reference_two_stage`, which implements the same algorithm the kernels
implement, so a numerical error would be caught; a compilation or launch error
would not. `notebooks/colab_gpu_benchmark.ipynb` compiles and times both paths
on whatever GPU it finds, and that is where the speedup should be read from.
"""
from __future__ import annotations
import numpy as np

# --- Real CUDA C++ source, compiled at runtime by CuPy RawModule -------------
_KERNEL_SRC = r'''
extern "C" __global__
void build_corr_kernel(float2* R, const float* pdp, int n, int n_taps)
{
    // One thread per (row, col) entry of the n x n correlation matrix.
    // R[r,c] = sum_l pdp[l] * exp(-j 2pi (r-c) l / n)
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= n || c >= n) return;
    float dk = (float)(r - c);
    float re = 0.f, im = 0.f;
    const float TWO_PI = 6.283185307179586f;
    for (int l = 0; l < n_taps; ++l) {
        float theta = -TWO_PI * dk * (float)l / (float)n;
        float s, co; __sincosf(theta, &s, &co);
        re += pdp[l] * co;
        im += pdp[l] * s;
    }
    R[r * n + c] = make_float2(re, im);   // row-major (C order)
}

extern "C" __global__
void corr_first_column_kernel(float2* c, const float* pdp, int n, int n_taps)
{
    // One thread per lag d in [0, n). c[d] = sum_l pdp[l] exp(-j 2pi d l / n).
    // n * n_taps transcendentals in total, against n^2 * n_taps above.
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n) return;
    float re = 0.f, im = 0.f;
    const float TWO_PI = 6.283185307179586f;
    for (int l = 0; l < n_taps; ++l) {
        float theta = -TWO_PI * (float)d * (float)l / (float)n;
        float s, co; __sincosf(theta, &s, &co);
        re += pdp[l] * co;
        im += pdp[l] * s;
    }
    c[d] = make_float2(re, im);
}

extern "C" __global__
void fill_toeplitz_kernel(float2* R, const float2* c, int n)
{
    // R[r,c] = cvals[|r-c|], conjugated below the diagonal. Pure bandwidth:
    // no transcendentals at all. Same convention as the CPU reference in
    // estimators.frequency_correlation_matrix_toeplitz, which takes c[|lag|]
    // and conjugates for a negative lag rather than indexing modulo n. The two
    // agree exactly because exp(-j 2pi d l / n) with integer l is periodic in
    // d with period n, so c[n-|d|] equals conj(c[|d|]).
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= n || col >= n) return;
    int lag = r - col;
    float2 v = c[lag >= 0 ? lag : -lag];
    if (lag < 0) v.y = -v.y;            // conjugate for the lower triangle
    R[r * n + col] = v;
}

extern "C" __global__
void ls_divide_kernel(const float2* Y, const float2* X, float2* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 y = Y[i], x = X[i];
    float den = x.x * x.x + x.y * x.y + 1e-12f;
    out[i] = make_float2((y.x * x.x + y.y * x.y) / den,
                         (y.y * x.x - y.x * x.y) / den);
}
'''

_module = None


def cupy_available() -> bool:
    try:
        import cupy  # noqa: F401
        return True
    except Exception:
        return False


def _get_module():
    global _module
    import cupy as cp
    if _module is None:
        _module = cp.RawModule(code=_KERNEL_SRC, options=('--std=c++11',))
    return _module


def _pdp(n_taps: int, decay: float):
    p = np.exp(-decay * np.arange(n_taps)).astype(np.float32)
    return p / p.sum()


def frequency_correlation_matrix_gpu(n_subcarriers: int, n_taps: int = 8, decay: float = 0.5):
    """Build R on the GPU with the custom kernel. Returns a CuPy (n, n) complex64."""
    import cupy as cp
    R = cp.empty((n_subcarriers, n_subcarriers), dtype=cp.complex64)
    pdp = cp.asarray(_pdp(n_taps, decay))
    k = _get_module().get_function('build_corr_kernel')
    block = (16, 16)
    grid = ((n_subcarriers + 15) // 16, (n_subcarriers + 15) // 16)
    k(grid, block, (R, pdp, np.int32(n_subcarriers), np.int32(n_taps)))
    return R


def frequency_correlation_matrix_gpu_toeplitz(n_subcarriers: int, n_taps: int = 8,
                                              decay: float = 0.5):
    """Build the same R in two stages: n distinct values, then a scatter.

    n * n_taps transcendentals instead of n^2 * n_taps. Numerically identical
    to `frequency_correlation_matrix_gpu` up to float32 rounding, which
    `tests/test_cuda_toeplitz.py` asserts against the CPU reference.

    Not yet compiled or timed on a GPU -- see this module's docstring.
    """
    import cupy as cp
    mod = _get_module()
    cvals = cp.empty(n_subcarriers, dtype=cp.complex64)
    pdp = cp.asarray(_pdp(n_taps, decay))
    k1 = mod.get_function('corr_first_column_kernel')
    k1(((n_subcarriers + 255) // 256,), (256,),
       (cvals, pdp, np.int32(n_subcarriers), np.int32(n_taps)))

    R = cp.empty((n_subcarriers, n_subcarriers), dtype=cp.complex64)
    k2 = mod.get_function('fill_toeplitz_kernel')
    grid = ((n_subcarriers + 15) // 16, (n_subcarriers + 15) // 16)
    k2(grid, (16, 16), (R, cvals, np.int32(n_subcarriers)))
    return R


def numpy_reference_two_stage(n_subcarriers: int, n_taps: int = 8,
                              decay: float = 0.5) -> np.ndarray:
    """The two-stage algorithm in NumPy, step for step as the kernels do it.

    This exists so the kernels' arithmetic can be checked without a GPU. It is
    not a second implementation of the physics -- it mirrors
    `corr_first_column_kernel` followed by `fill_toeplitz_kernel`, including the
    |lag|-and-conjugate indexing, so a disagreement with
    `estimators.frequency_correlation_matrix` points at the algorithm rather
    than at CUDA. Passing this does NOT establish that the kernels compile or
    launch correctly; only running them on a GPU does.
    """
    pdp = _pdp(n_taps, decay).astype(np.float64)
    d = np.arange(n_subcarriers)
    l = np.arange(n_taps)
    cvals = (pdp[None, :] * np.exp(-1j * 2 * np.pi * np.outer(d, l) / n_subcarriers)).sum(axis=1)
    lag = np.subtract.outer(np.arange(n_subcarriers), np.arange(n_subcarriers))
    R = np.where(lag >= 0, cvals[np.abs(lag)], np.conj(cvals[np.abs(lag)]))
    return R.astype(np.complex64)


def mmse_channel_estimate_gpu(h_ls, noise_variance: float, n_taps: int = 8,
                              decay: float = 0.5, fast_corr: bool = False):
    """GPU MMSE estimate; mirrors estimators.mmse_channel_estimate exactly.

    Uses a custom kernel for R, then a cuSolver-backed Hermitian solve
    (R @ A^{-1} h_ls) instead of forming the full Wiener matrix.

    `fast_corr=False` keeps the n^2 * n_taps build so historical GPU timings
    stay reproducible; `fast_corr=True` uses the two-stage Toeplitz build. Both
    must be reported when a speedup is quoted, against the matching CPU build --
    naive against naive, Toeplitz against Toeplitz.
    """
    import cupy as cp
    h = cp.asarray(h_ls, dtype=cp.complex64)
    n = h.size
    build = (frequency_correlation_matrix_gpu_toeplitz if fast_corr
             else frequency_correlation_matrix_gpu)
    R = build(n, n_taps, decay)
    A = R + cp.float32(noise_variance) * cp.eye(n, dtype=cp.complex64)
    h_mmse = R @ cp.linalg.solve(A, h)          # = (R A^{-1}) h_ls
    return cp.asnumpy(h_mmse).astype(np.complex64)


def ls_pilot_divide_gpu(y_pilots, x_pilots):
    """Elementwise LS division on the GPU via the custom kernel."""
    import cupy as cp
    Y = cp.asarray(y_pilots, dtype=cp.complex64).ravel()
    X = cp.asarray(x_pilots, dtype=cp.complex64).ravel()
    out = cp.empty_like(Y)
    k = _get_module().get_function('ls_divide_kernel')
    block = (256,)
    grid = ((Y.size + 255) // 256,)
    k(grid, block, (Y, X, out, np.int32(Y.size)))
    return cp.asnumpy(out)
