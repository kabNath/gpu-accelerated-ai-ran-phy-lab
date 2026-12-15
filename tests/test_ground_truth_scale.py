"""The ground truth must live on the same scale as what the receiver measures.

This is the test that was missing. `channel_frequency_response` used
`np.fft.fft(..., norm='ortho')`, but `ofdm_ifft`/`ofdm_fft` are an orthonormal
pair whose 1/sqrt(N) factors cancel across the link, so Y[k]/X[k] carries the
PLAIN DFT of the taps. The ground truth was therefore sqrt(N) too small in
amplitude -- N = 64 in power -- and every `mse(h_true, h_est)` in the repo was
dominated by that constant mismatch instead of by estimation error.

The existing suite could not catch it: `test_estimators_shapes` only asserts
shapes and finiteness. Nothing compared the two scales. These tests do.
"""
import numpy as np
import pytest

from airan_phy_lab.config import OFDMConfig
from airan_phy_lab.channel import (rayleigh_multipath, apply_channel_time, awgn,
                                   channel_frequency_response)
from airan_phy_lab.ofdm import ofdm_transmit, remove_cp, ofdm_fft
from airan_phy_lab.estimators import (ls_channel_estimate, dft_interpolate_channel,
                                      mmse_interpolate_channel, mse)

CFG = OFDMConfig(n_subcarriers=64, cp_len=16, pilot_spacing=4)
L = 8


def _one_realisation(seed, snr_db):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, 2 * len(CFG.data_indices), dtype=np.int8)
    tx_cp, tx_grid, _ = ofdm_transmit(bits, CFG)
    h = rayleigh_multipath(n_taps=L, rng=rng)
    rx, nv = awgn(apply_channel_time(tx_cp, h), snr_db, rng=rng)
    y = ofdm_fft(remove_cp(rx, CFG))
    return y, tx_grid, channel_frequency_response(h, CFG.n_subcarriers), nv


def test_ground_truth_matches_what_the_receiver_measures():
    """At very high SNR the pilot LS estimate IS the ground truth, to rounding."""
    pilots = np.asarray(CFG.pilot_indices)
    rels = []
    for seed in range(20):
        y, tx_grid, h_true, _ = _one_realisation(seed, 60.0)
        h_p = y[pilots] / (tx_grid[pilots] + 1e-8)
        rels.append(np.mean(np.abs(h_p - h_true[pilots]) ** 2)
                    / np.mean(np.abs(h_true) ** 2))
    rel = float(np.mean(rels))
    assert rel < 1e-4, (
        f"relative error at the pilots is {rel:.3e} at 60 dB SNR. The ground "
        f"truth and the measured response are on different scales -- check the "
        f"FFT normalisation in channel_frequency_response (this read 49.0 "
        f"before the norm='ortho' fix)")


def test_ground_truth_power_is_order_one():
    """Taps have unit total power, so |H|^2 should average near 1, not 1/N."""
    powers = [np.mean(np.abs(channel_frequency_response(
        rayleigh_multipath(n_taps=L, rng=np.random.default_rng(s)),
        CFG.n_subcarriers)) ** 2) for s in range(200)]
    p = float(np.mean(powers))
    assert 0.5 < p < 2.0, (
        f"mean |H|^2 = {p:.4f}; an orthonormal FFT would give about "
        f"{1/CFG.n_subcarriers:.4f}")


def test_dft_interpolation_is_exact_without_noise():
    """With L <= P pilots and no noise, DFT interpolation recovers H exactly."""
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 2 * len(CFG.data_indices), dtype=np.int8)
    tx_cp, tx_grid, _ = ofdm_transmit(bits, CFG)
    h = rayleigh_multipath(n_taps=L, rng=rng)
    y = ofdm_fft(remove_cp(apply_channel_time(tx_cp, h), CFG))     # noiseless
    h_true = channel_frequency_response(h, CFG.n_subcarriers)
    rel = mse(h_true, dft_interpolate_channel(y, tx_grid, CFG, L)) / np.mean(np.abs(h_true) ** 2)
    assert rel < 1e-6, f"noiseless DFT interpolation should be exact, rel {rel:.3e}"


def test_linear_interpolation_is_not_exact_without_noise():
    """The contrast that explains the error floor: linear interpolation is biased."""
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, 2 * len(CFG.data_indices), dtype=np.int8)
    tx_cp, tx_grid, _ = ofdm_transmit(bits, CFG)
    h = rayleigh_multipath(n_taps=L, rng=rng)
    y = ofdm_fft(remove_cp(apply_channel_time(tx_cp, h), CFG))
    h_true = channel_frequency_response(h, CFG.n_subcarriers)
    rel = mse(h_true, ls_channel_estimate(y, tx_grid, CFG)) / np.mean(np.abs(h_true) ** 2)
    assert rel > 1e-3, (
        "linear interpolation was expected to leave a bias even without noise; "
        "if this now passes exactly, the pilot grid or the channel length changed")


@pytest.mark.parametrize("snr", [20.0, 30.0])
def test_dft_interpolation_beats_linear_at_high_snr(snr):
    """Where the error is bias rather than noise, band-limiting must win."""
    lin, dft = [], []
    for seed in range(40):
        y, tx_grid, h_true, _ = _one_realisation(seed, snr)
        lin.append(mse(h_true, ls_channel_estimate(y, tx_grid, CFG)))
        dft.append(mse(h_true, dft_interpolate_channel(y, tx_grid, CFG, L)))
    gain_db = 10 * np.log10(np.mean(lin) / np.mean(dft))
    assert gain_db > 3.0, f"expected a clear gain at {snr} dB SNR, got {gain_db:+.2f} dB"


def test_mmse_interpolation_helps_most_at_low_snr():
    """MMSE weighting should add to plain band-limiting where noise dominates."""
    dft, mmse_i = [], []
    for seed in range(60):
        y, tx_grid, h_true, nv = _one_realisation(seed, 0.0)
        dft.append(mse(h_true, dft_interpolate_channel(y, tx_grid, CFG, L)))
        mmse_i.append(mse(h_true, mmse_interpolate_channel(y, tx_grid, CFG, nv, L)))
    assert np.mean(mmse_i) < np.mean(dft), (
        f"MMSE interpolation {np.mean(mmse_i):.4e} should beat plain DFT "
        f"{np.mean(dft):.4e} at 0 dB")


def test_dft_interpolation_rejects_too_many_taps():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, 2 * len(CFG.data_indices), dtype=np.int8)
    tx_cp, tx_grid, _ = ofdm_transmit(bits, CFG)
    y = ofdm_fft(remove_cp(tx_cp, CFG))
    with pytest.raises(ValueError):
        dft_interpolate_channel(y, tx_grid, CFG, n_taps=len(CFG.pilot_indices) + 1)
