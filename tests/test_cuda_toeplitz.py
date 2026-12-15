"""The two-stage GPU correlation build must agree with the CPU reference.

`airan_phy_lab.cuda.mmse_kernels` now carries a Toeplitz-aware path:
`corr_first_column_kernel` computes the n distinct correlation values and
`fill_toeplitz_kernel` scatters them, replacing n^2 * n_taps transcendentals
with n * n_taps.

Two layers of test, and the difference between them matters:

* the NumPy mirror of that algorithm is checked against the CPU reference on
  every run, which catches an arithmetic or indexing error -- above all the
  |lag|-and-conjugate convention, where an off-by-one or a missing conjugate
  silently produces a plausible-looking Hermitian matrix that is wrong;
* the kernels themselves are checked only where CuPy and a GPU exist, and are
  skipped otherwise.

A pass on the first layer says nothing about whether the CUDA compiles. The
skip count in this file is the honest record of what was not run.
"""
from __future__ import annotations

import numpy as np
import pytest

from airan_phy_lab.cuda.mmse_kernels import (
    cupy_available,
    frequency_correlation_matrix_gpu,
    frequency_correlation_matrix_gpu_toeplitz,
    numpy_reference_two_stage,
)
from airan_phy_lab.estimators import (
    frequency_correlation_matrix,
    frequency_correlation_matrix_toeplitz,
)

SIZES = [16, 64, 256]


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("n_taps", [1, 4, 8, 16])
def test_two_stage_algorithm_matches_the_naive_equation(n, n_taps):
    """The algorithm the kernels implement, against the literal equation."""
    naive = frequency_correlation_matrix(n, n_taps)
    staged = numpy_reference_two_stage(n, n_taps)
    rel = np.linalg.norm(staged - naive) / np.linalg.norm(naive)
    assert rel < 1e-6, f"relative Frobenius difference {rel:.3e} at n={n}, L={n_taps}"


@pytest.mark.parametrize("n", SIZES)
def test_two_stage_algorithm_matches_the_cpu_toeplitz_build(n):
    """And against the CPU Toeplitz build the benchmark actually uses."""
    cpu = frequency_correlation_matrix_toeplitz(n, 8)
    staged = numpy_reference_two_stage(n, 8)
    assert np.allclose(staged, cpu, atol=1e-6)


@pytest.mark.parametrize("n", SIZES)
def test_result_is_hermitian_toeplitz(n):
    """Hermitian and constant along each diagonal -- the property being exploited.

    A build that got the conjugate wrong would still be Toeplitz, so both
    checks are needed; neither alone would catch a dropped conjugate.
    """
    R = numpy_reference_two_stage(n, 8)
    assert np.allclose(R, R.conj().T, atol=1e-6), "not Hermitian"
    for lag in (1, 3, min(7, n - 1)):
        diag = np.diagonal(R, offset=lag)
        assert np.allclose(diag, diag[0], atol=1e-6), f"diagonal {lag} is not constant"


def test_conjugate_convention_is_not_vacuous():
    """Guard the guard: the matrix must have a genuinely complex off-diagonal.

    If the correlation values came out real, the Hermitian test above would
    pass whether or not the conjugate were applied, and the convention would go
    unchecked. One tap gives a real R, so this uses several.
    """
    R = numpy_reference_two_stage(64, 8)
    assert np.abs(R[0, 1].imag) > 1e-3, (
        "off-diagonal is effectively real, so the conjugate convention is "
        "untested by the Hermitian assertion"
    )
    assert R[1, 0] == pytest.approx(np.conj(R[0, 1]))


@pytest.mark.skipif(not cupy_available(), reason="CuPy not installed")
@pytest.mark.parametrize("n", SIZES)
def test_gpu_two_stage_matches_gpu_naive(n):
    """Only this test exercises the CUDA. Skipped without a GPU."""
    import cupy as cp
    a = cp.asnumpy(frequency_correlation_matrix_gpu(n, 8))
    b = cp.asnumpy(frequency_correlation_matrix_gpu_toeplitz(n, 8))
    rel = np.linalg.norm(b - a) / np.linalg.norm(a)
    assert rel < 1e-5, f"GPU builds disagree, relative difference {rel:.3e}"


@pytest.mark.skipif(not cupy_available(), reason="CuPy not installed")
@pytest.mark.parametrize("n", SIZES)
def test_gpu_two_stage_matches_cpu(n):
    import cupy as cp
    gpu = cp.asnumpy(frequency_correlation_matrix_gpu_toeplitz(n, 8))
    cpu = frequency_correlation_matrix_toeplitz(n, 8)
    rel = np.linalg.norm(gpu - cpu) / np.linalg.norm(cpu)
    assert rel < 1e-5, f"GPU disagrees with CPU, relative difference {rel:.3e}"


@pytest.mark.skipif(not cupy_available(), reason="CuPy not installed")
def test_gpu_mmse_estimate_agrees_across_both_builds():
    from airan_phy_lab.cuda.mmse_kernels import mmse_channel_estimate_gpu
    rng = np.random.default_rng(0)
    h = (rng.normal(size=256) + 1j * rng.normal(size=256)).astype(np.complex64)
    slow = mmse_channel_estimate_gpu(h, 0.01, fast_corr=False)
    fast = mmse_channel_estimate_gpu(h, 0.01, fast_corr=True)
    rel = np.linalg.norm(fast - slow) / np.linalg.norm(slow)
    assert rel < 1e-4, f"the estimate changed with the build, by {rel:.3e}"
