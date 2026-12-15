"""The Toeplitz correlation build must be mathematically identical to the naive one.

This exists because the repo's published CPU-vs-GPU speedups were measured
against the naive O(n^2 * n_taps) build, which is 15-18x more expensive than
necessary and accounts for the majority of the CPU runtime. Replacing it is
only legitimate if the numbers are unchanged, so that is asserted here rather
than assumed.
"""
import numpy as np
import pytest

from airan_phy_lab.estimators import (
    frequency_correlation_matrix,
    frequency_correlation_matrix_toeplitz,
    mmse_channel_estimate,
)


@pytest.mark.parametrize("n", [16, 64, 128, 257])      # 257: non-power-of-two
@pytest.mark.parametrize("n_taps", [1, 4, 8, 16])
def test_toeplitz_build_matches_naive(n, n_taps):
    a = frequency_correlation_matrix(n, n_taps)
    b = frequency_correlation_matrix_toeplitz(n, n_taps)
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    assert rel < 1e-6, f"n={n} n_taps={n_taps}: rel Frobenius diff {rel:.3e}"


@pytest.mark.parametrize("decay", [0.1, 0.5, 2.0])
def test_toeplitz_build_matches_naive_decay(decay):
    n, n_taps = 96, 8
    a = frequency_correlation_matrix(n, n_taps, decay)
    b = frequency_correlation_matrix_toeplitz(n, n_taps, decay)
    assert np.allclose(a, b, atol=1e-5), f"decay={decay}: max diff {np.abs(a-b).max():.3e}"


def test_correlation_matrix_is_hermitian_toeplitz():
    """Structural properties the fast build relies on."""
    R = frequency_correlation_matrix_toeplitz(64, 8)
    assert np.allclose(R, R.conj().T, atol=1e-6), "R must be Hermitian"
    # constant along every diagonal
    for k in (-7, -1, 0, 1, 13):
        diag = np.diag(R, k)
        assert np.allclose(diag, diag[0], atol=1e-6), f"diagonal {k} is not constant"


def test_diagonal_is_unit_power():
    """pdp is normalised, so R[r,r] = sum_l pdp[l] = 1."""
    R = frequency_correlation_matrix_toeplitz(32, 8)
    assert np.allclose(np.diag(R).real, 1.0, atol=1e-5)
    assert np.allclose(np.diag(R).imag, 0.0, atol=1e-5)


@pytest.mark.parametrize("n", [64, 256])
def test_mmse_estimate_unchanged_by_fast_corr(n):
    rng = np.random.default_rng(n)
    h_ls = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
    slow = mmse_channel_estimate(h_ls, 0.1, 8, fast_corr=False)
    fast = mmse_channel_estimate(h_ls, 0.1, 8, fast_corr=True)
    rel = np.linalg.norm(fast - slow) / np.linalg.norm(slow)
    # float32 conditioning through the dense solve; same order as the
    # GPU-vs-CPU tolerance already used in test_cuda_mmse.py
    assert rel < 1e-3, f"n={n}: fast vs slow MMSE rel diff {rel:.3e}"


def test_fast_corr_is_actually_faster():
    """Guards against a future refactor silently reintroducing the O(n^2) build."""
    import time
    n, n_taps, reps = 512, 8, 3

    def best(fn):
        return min(
            (lambda t0: (fn(), time.perf_counter() - t0)[1])(time.perf_counter())
            for _ in range(reps)
        )

    slow = best(lambda: frequency_correlation_matrix(n, n_taps))
    fast = best(lambda: frequency_correlation_matrix_toeplitz(n, n_taps))
    # measured 15-18x on CI-class hardware; assert a loose 3x so the test is
    # about the algorithm, not about the machine it runs on
    assert slow / fast > 3.0, f"expected >3x, got {slow/fast:.1f}x (slow={slow*1e3:.1f}ms fast={fast*1e3:.1f}ms)"
