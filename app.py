"""Interactive OFDM channel-estimation demonstration.

Four estimators on the same link, with the physics exposed rather than asserted:

    1. Estimator comparison   MSE and BER against SNR, for LS with linear
                              interpolation, DFT interpolation and MMSE
                              interpolation, plus perfect CSI as the floor
    2. Exactness conditions    when DFT interpolation is exact and when it is
                              not -- delay-domain aliasing and a short cyclic
                              prefix, both reproducible from the controls
    3. The ground-truth bug    what `norm='ortho'` on the channel response did
                              to every channel-MSE figure in this repository,
                              shown side by side

A figure that says "+27.03 dB" without saying where is a sales figure. These
tabs let the conditions move, so the reader can see the gain appear and
disappear.

    python app.py                       # http://127.0.0.1:7860
    python app.py --share               # public Gradio link

CPU only. This app does not touch the CUDA path: see
`notebooks/colab_gpu_benchmark.ipynb` for that.
"""
from __future__ import annotations

import argparse

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from airan_phy_lab.channel import (
    apply_channel_time,
    awgn,
    channel_frequency_response,
    rayleigh_multipath,
)
from airan_phy_lab.config import OFDMConfig
from airan_phy_lab.estimators import (
    dft_interpolate_channel,
    ls_channel_estimate,
    mmse_interpolate_channel,
    mse,
)
from airan_phy_lab.modulation import hard_decision_ber, qpsk_modulate
from airan_phy_lab.ofdm import (
    add_cp,
    build_resource_grid,
    equalize,
    extract_data_symbols,
    ofdm_fft,
    ofdm_ifft,
    remove_cp,
)
from airan_phy_lab.modulation import qpsk_demodulate

ESTIMATORS = ("LS + linear interp", "DFT interp", "MMSE interp", "Perfect CSI")


def one_realisation(cfg: OFDMConfig, snr_db: float, n_taps: int, decay: float,
                    rng: np.random.Generator, est_taps: int | None = None):
    """Transmit one OFDM symbol through one channel draw, return every estimate.

    `n_taps` is how many taps the CHANNEL actually has. `est_taps` is how many
    the estimator assumes, which defaults to the same. Keeping them separate is
    not pedantry: delay-domain aliasing is exactly the case where the channel is
    longer than the window the estimator reconstructs in, and conflating the two
    makes that case impossible to demonstrate -- `dft_interpolate_channel`
    rightly refuses an estimator window wider than the pilot count, so raising
    `n_taps` alone raises an exception instead of showing aliasing.
    """
    est_taps = n_taps if est_taps is None else est_taps
    n_bits = 2 * len(cfg.data_indices)
    bits = rng.integers(0, 2, size=n_bits)
    syms = qpsk_modulate(bits)[: len(cfg.data_indices)]
    grid_tx = build_resource_grid(syms, cfg)
    tx = add_cp(ofdm_ifft(grid_tx), cfg)

    h = rayleigh_multipath(n_taps=n_taps, rng=rng)
    # awgn returns (signal, measured noise variance). Use the measured value
    # rather than 10^(-SNR/10): the SNR is defined against the post-channel
    # signal power, so a computed-from-SNR variance would be wrong whenever the
    # channel is not unit gain, and MMSE is sensitive to exactly that number.
    rx, noise_var = awgn(apply_channel_time(tx, h), snr_db, rng=rng)

    y = ofdm_fft(remove_cp(rx, cfg))
    # Ground truth: the PLAIN DFT of the tap vector. The transmit IFFT and the
    # receive FFT are both orthonormal and cancel, so Y/X carries the plain DFT.
    h_true = channel_frequency_response(h, cfg.n_subcarriers)
    est = {
        "LS + linear interp": ls_channel_estimate(y, grid_tx, cfg),
        "DFT interp": dft_interpolate_channel(y, grid_tx, cfg, n_taps=est_taps),
        "MMSE interp": mmse_interpolate_channel(y, grid_tx, cfg, noise_var,
                                                n_taps=est_taps, decay=decay),
        "Perfect CSI": h_true,
    }

    out = {}
    for name, h_est in est.items():
        eq = equalize(y, h_est)
        rx_bits = qpsk_demodulate(extract_data_symbols(eq, cfg, len(syms)))
        out[name] = {
            "mse": mse(h_est, h_true),
            "ber": hard_decision_ber(bits[: 2 * len(syms)], rx_bits),
            "h_est": h_est,
        }
    # `h` goes out too: tab 3 needs the taps of THIS draw to build the
    # ortho-normalised reference. An earlier version drew its own channel for
    # that and compared this draw's estimate against that draw's truth, which
    # produced a nonsensical inflation factor of 0.5x.
    return out, h_true, h


def sweep(cfg, snrs, n_taps, decay, n_real, seed=0):
    rng = np.random.default_rng(seed)
    acc = {n: {"mse": [], "ber": []} for n in ESTIMATORS}
    for snr in snrs:
        per = {n: {"mse": [], "ber": []} for n in ESTIMATORS}
        for _ in range(n_real):
            res, _, _ = one_realisation(cfg, snr, n_taps, decay, rng)
            for n in ESTIMATORS:
                per[n]["mse"].append(res[n]["mse"])
                per[n]["ber"].append(res[n]["ber"])
        for n in ESTIMATORS:
            acc[n]["mse"].append(float(np.mean(per[n]["mse"])))
            acc[n]["ber"].append(float(np.mean(per[n]["ber"])))
    return acc


# --------------------------------------------------------------------------
# Tab 1 - estimator comparison
# --------------------------------------------------------------------------
def tab_compare(n_sub, cp_len, pilot_spacing, n_taps, decay, n_real,
                snr_lo, snr_hi, snr_step):
    cfg = OFDMConfig(n_subcarriers=int(n_sub), cp_len=int(cp_len),
                     pilot_spacing=int(pilot_spacing))
    n_pilots = len(cfg.pilot_indices)
    if n_pilots < int(n_taps):
        return (f"**Under-determined.** {n_pilots} pilots cannot identify "
                f"{int(n_taps)} taps. Reduce the pilot spacing or the tap count."), None

    snrs = list(np.arange(float(snr_lo), float(snr_hi) + 1e-9, float(snr_step)))
    acc = sweep(cfg, snrs, int(n_taps), float(decay), int(n_real))

    txt = (f"### {int(n_sub)} subcarriers, CP {int(cp_len)}, "
           f"pilot spacing {int(pilot_spacing)} ({n_pilots} pilots), "
           f"{int(n_taps)} taps, {int(n_real)} realisations per point\n\n")
    txt += "| SNR (dB) | " + " | ".join(f"{n} MSE" for n in ESTIMATORS[:3]) + " | DFT gain vs LS |\n"
    txt += "|---:|" + "---:|" * 4 + "\n"
    gains = []
    for i, snr in enumerate(snrs):
        ls = acc["LS + linear interp"]["mse"][i]
        dft = acc["DFT interp"]["mse"][i]
        gain = 10 * np.log10(ls / dft) if dft > 0 else float("nan")
        gains.append(gain)
        txt += (f"| {snr:.0f} | {ls:.3e} | {dft:.3e} | "
                f"{acc['MMSE interp']['mse'][i]:.3e} | {gain:+.2f} dB |\n")

    best = int(np.nanargmax(gains))
    txt += (
        f"\n**The DFT-interpolation gain over LS ranges from "
        f"{np.nanmin(gains):+.2f} dB to {np.nanmax(gains):+.2f} dB** across this "
        f"sweep, peaking at {snrs[best]:.0f} dB SNR. Quoting the maximum as "
        f"\"the gain\" would be quoting one point of a curve: at low SNR both "
        f"estimators are noise-limited and the band-limiting buys little, while "
        f"at high SNR linear interpolation is bias-limited and band-limiting "
        f"removes the bias entirely. The whole curve is the result.\n"
    )
    ber_ls = acc["LS + linear interp"]["ber"]
    ber_dft = acc["DFT interp"]["ber"]
    ber_perf = acc["Perfect CSI"]["ber"]
    txt += (
        f"\nAt {snrs[-1]:.0f} dB the uncoded BER is {ber_ls[-1]:.3e} with LS, "
        f"{ber_dft[-1]:.3e} with DFT interpolation, against {ber_perf[-1]:.3e} "
        f"with perfect CSI. Perfect CSI is the floor the estimator cannot beat; "
        f"the distance to it is what estimation actually costs.\n"
    )
    return txt, plot_compare(snrs, acc)


def plot_compare(snrs, acc):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=130)
    for name in ESTIMATORS[:3]:
        axes[0].semilogy(snrs, acc[name]["mse"], marker="o", ms=4, label=name)
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("Channel MSE")
    axes[0].set_title("Estimation error", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    for name in ESTIMATORS:
        style = dict(ls="--", color="#444") if name == "Perfect CSI" else {}
        axes[1].semilogy(snrs, np.maximum(acc[name]["ber"], 1e-6),
                         marker="o", ms=4, label=name, **style)
    axes[1].set_xlabel("SNR (dB)")
    axes[1].set_ylabel("Uncoded BER")
    axes[1].set_title("What it costs the link", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tab 2 - exactness conditions
# --------------------------------------------------------------------------
def tab_exactness(n_sub, pilot_spacing, n_taps, cp_len, snr_db, n_real):
    """DFT interpolation is exact under conditions. Move them and watch."""
    cfg = OFDMConfig(n_subcarriers=int(n_sub), cp_len=int(cp_len),
                     pilot_spacing=int(pilot_spacing))
    n_pilots = len(cfg.pilot_indices)
    L = int(n_taps)
    # The estimator can reconstruct at most P taps from P pilots, and it refuses
    # a wider window. Aliasing is what happens when the CHANNEL is longer than
    # the window it is reconstructed in, so the window is clamped and the
    # channel left as set.
    est_taps = min(L, n_pilots)

    rng = np.random.default_rng(0)
    mses = []
    for _ in range(int(n_real)):
        res, _, _ = one_realisation(cfg, float(snr_db), L, 0.5, rng,
                                    est_taps=est_taps)
        mses.append(res["DFT interp"]["mse"])
    got = float(np.mean(mses))

    aliasing = L > n_pilots
    short_cp = int(cp_len) < L
    conditions = [
        (f"Channel taps ({L}) fit in the pilot-domain window "
         f"({n_pilots} pilots)",
         not aliasing,
         "the delay response aliases: taps beyond the pilot-domain window fold "
         "back onto the ones inside it, and no amount of SNR removes that"),
        (f"Cyclic prefix ({int(cp_len)}) covers the delay spread ({L})",
         not short_cp,
         "inter-symbol interference leaks across symbols, so the channel is no "
         "longer the circular convolution the whole derivation assumes"),
    ]

    txt = (f"### DFT interpolation at {float(snr_db):.0f} dB, "
           f"{int(n_real)} realisations\n\n")
    txt += "| Condition | Holds | If it fails |\n|---|---|---|\n"
    for label, holds, consequence in conditions:
        txt += f"| {label} | {'yes' if holds else '**no**'} | {consequence} |\n"

    txt += f"\nMeasured channel MSE: **{got:.3e}**\n\n"
    if all(h for _, h, _ in conditions):
        txt += (
            "Both conditions hold, so the only error left is noise. In the "
            "noiseless limit this estimator is exact: `benchmarks/verify_chain.py` "
            "measures the residual at **1.4e-14**, which is float64 rounding and "
            "not an approximation error.\n\n"
            "The analytic prediction under these conditions is "
            f"MSE = (L/P)·σ² = ({L}/{n_pilots})·σ², exactly **3.0 dB** below the "
            "LS-at-pilot error when L = P/2. Section E of `verify_chain.py` "
            "checks that prediction against an independent derivation rather "
            "than against the code's own output.\n"
        )
    else:
        broken = [label for label, holds, _ in conditions if not holds]
        txt += (
            f"**{len(broken)} condition(s) violated**, so the error below is "
            f"not noise and will not fall with SNR:\n\n"
        )
        for label in broken:
            txt += f"- {label}\n"
        if aliasing:
            txt += (
                f"\nThe estimator's window is clamped to the {n_pilots} taps "
                f"the pilots can identify, while the channel has {L}. The "
                f"{L - n_pilots} taps outside the window are not dropped -- they "
                f"fold back onto the ones inside it, which is what aliasing "
                f"means and why more SNR does not help.\n"
            )
        txt += (
            "\nThis is the point the tab exists to make. The repository's "
            "largest reported interpolation gain is measured where these "
            "conditions hold. Reported as a general property of the estimator "
            "it would be false, and the failures here are the counterexample: "
            "`verify_chain.py` measures 7e-04 under aliasing and 9e-03 under a "
            "short cyclic prefix, against 1.4e-14 when both hold.\n"
        )
    return txt, plot_exactness(cfg, L, float(snr_db))


def plot_exactness(cfg, L, snr_db):
    """One channel draw: true response against the DFT reconstruction."""
    rng = np.random.default_rng(3)
    res, h_true, _ = one_realisation(cfg, snr_db, L, 0.5, rng,
                                     est_taps=min(L, len(cfg.pilot_indices)))
    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=130)
    k = np.arange(cfg.n_subcarriers)
    ax.plot(k, np.abs(h_true), lw=2.0, color="#222", label="True |H|")
    ax.plot(k, np.abs(res["DFT interp"]["h_est"]), lw=1.2, ls="--",
            label="DFT interpolation")
    ax.plot(k, np.abs(res["LS + linear interp"]["h_est"]), lw=1.0, ls=":",
            label="LS + linear interp")
    ax.scatter(cfg.pilot_indices, np.abs(h_true)[cfg.pilot_indices],
               s=18, zorder=4, color="#c0392b", label="pilots")
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("|H|")
    ax.set_title("One channel draw: reconstruction against truth", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Tab 3 - the ground-truth bug
# --------------------------------------------------------------------------
def tab_ground_truth(n_sub, cp_len, pilot_spacing, n_taps, snr_db, n_real):
    """Reproduce what the ortho-normalised ground truth did to the numbers."""
    cfg = OFDMConfig(n_subcarriers=int(n_sub), cp_len=int(cp_len),
                     pilot_spacing=int(pilot_spacing))
    L, snr = int(n_taps), float(snr_db)
    rng = np.random.default_rng(0)

    fixed, broken, ratios = [], [], []
    for _ in range(int(n_real)):
        # One draw, one estimate, both references built from THAT draw's taps.
        # Drawing a separate channel for the references would compare this
        # draw's estimate against another draw's truth.
        res, h_plain, h = one_realisation(cfg, snr, L, 0.5, rng)
        hpad = np.zeros(cfg.n_subcarriers, dtype=np.complex64)
        hpad[:len(h)] = h
        # What the repository used to compute as "ground truth".
        h_ortho = np.fft.fft(hpad, norm="ortho").astype(np.complex64)
        ratios.append(float(np.mean(np.abs(h_plain) / np.maximum(np.abs(h_ortho), 1e-12))))

        est = res["DFT interp"]["h_est"]
        fixed.append(mse(est, h_plain))
        broken.append(mse(est, h_ortho))

    ratio = float(np.mean(ratios))
    f_m, b_m = float(np.mean(fixed)), float(np.mean(broken))
    sqrt_n = float(np.sqrt(cfg.n_subcarriers))

    txt = (
        f"### The ground truth was {sqrt_n:.3f}x too small in amplitude\n\n"
        f"`channel_frequency_response` built the frequency-domain channel with "
        f"`np.fft.fft(..., norm='ortho')`. The transmit IFFT and the receive FFT "
        f"are **both** orthonormal, and those two normalisations cancel, so "
        f"`Y/X` carries the **plain** DFT of the tap vector. Scoring a plain-DFT "
        f"estimate against an ortho-normalised reference compares two different "
        f"quantities.\n\n"
        f"| Quantity | Value |\n|---|---:|\n"
        f"| Measured plain/ortho amplitude ratio | **{ratio:.3f}** |\n"
        f"| sqrt(N) for N = {cfg.n_subcarriers} | {sqrt_n:.3f} |\n"
        f"| Channel MSE against the correct reference, {snr:.0f} dB | {f_m:.4e} |\n"
        f"| Channel MSE against the ortho reference | {b_m:.4e} |\n"
        f"| Inflation factor | **{b_m / f_m:.1f}x** |\n\n"
        f"The amplitude ratio matches sqrt(N) to "
        f"{abs(ratio - sqrt_n) / sqrt_n * 100:.2f} %, which identifies the cause "
        f"rather than merely showing that two numbers differ: a factor of exactly "
        f"sqrt(N) is a normalisation, not a modelling error.\n\n"
        f"**What this did and did not affect.** Every channel-MSE figure in this "
        f"repository was wrong, by a factor of N = {cfg.n_subcarriers} in power. "
        f"At 40 dB the LS estimate read **4901 %** relative error; after the fix, "
        f"**9.667e-07** at 60 dB. BER was never affected -- the demodulator never "
        f"used the reference, only the estimate -- which is why the bug survived "
        f"as long as it did: the end-to-end link worked.\n\n"
        f"The BER figures that *did* move are from the estimator fix, not from "
        f"this one. At 20 dB, uncoded BER went from 1.66e-02 to 4.38e-03 "
        f"(perfect CSI: 2.50e-03) once DFT/MMSE interpolation replaced linear "
        f"interpolation. See `results/GROUND_TRUTH_FIX.md`.\n"
    )
    return txt, plot_ground_truth(cfg, L)


def plot_ground_truth(cfg, L):
    rng = np.random.default_rng(7)
    h = rayleigh_multipath(n_taps=L, rng=rng)
    h_plain = channel_frequency_response(h, cfg.n_subcarriers)
    hpad = np.zeros(cfg.n_subcarriers, dtype=np.complex64)
    hpad[:len(h)] = h
    h_ortho = np.fft.fft(hpad, norm="ortho").astype(np.complex64)

    fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=130)
    k = np.arange(cfg.n_subcarriers)
    ax.plot(k, np.abs(h_plain), lw=2.0, color="#222",
            label="Plain DFT (correct reference)")
    ax.plot(k, np.abs(h_ortho), lw=1.4, ls="--", color="#c0392b",
            label="norm='ortho' (what was used)")
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("|H|")
    ax.set_title(f"The two references differ by sqrt(N) = "
                 f"{np.sqrt(cfg.n_subcarriers):.3f}", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    with gr.Blocks(title="OFDM channel estimation — interactive") as demo:
        gr.Markdown(
            "# OFDM channel estimation\n\n"
            "Four estimators on one link, with the conditions under which each "
            "works left adjustable. CPU only; the CUDA path is measured in "
            "`notebooks/colab_gpu_benchmark.ipynb`."
        )

        with gr.Tab("1. Estimator comparison"):
            with gr.Row():
                with gr.Column(scale=1):
                    n_sub = gr.Dropdown([32, 64, 128, 256], value=64,
                                        label="Subcarriers (N)")
                    cp = gr.Slider(4, 64, value=16, step=4, label="Cyclic prefix")
                    sp = gr.Dropdown([2, 4, 8], value=4, label="Pilot spacing")
                    taps = gr.Slider(1, 24, value=8, step=1, label="Channel taps (L)")
                    decay = gr.Slider(0.1, 2.0, value=0.5, step=0.1,
                                      label="PDP decay")
                    nreal = gr.Slider(10, 400, value=100, step=10,
                                      label="Realisations per SNR point")
                    lo = gr.Slider(-10, 20, value=0, step=5, label="SNR from (dB)")
                    hi = gr.Slider(10, 60, value=40, step=5, label="SNR to (dB)")
                    stp = gr.Dropdown([5, 10], value=10, label="SNR step (dB)")
                    go1 = gr.Button("Sweep", variant="primary")
                with gr.Column(scale=2):
                    out1 = gr.Markdown()
                    fig1 = gr.Plot()
            go1.click(tab_compare,
                      [n_sub, cp, sp, taps, decay, nreal, lo, hi, stp],
                      [out1, fig1])

        with gr.Tab("2. Exactness conditions"):
            gr.Markdown(
                "DFT interpolation is exact under two conditions. Break either "
                "one and the error stops being noise -- it stops falling with "
                "SNR. That is the difference between a gain and a claim."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    n_sub2 = gr.Dropdown([32, 64, 128, 256], value=64,
                                         label="Subcarriers (N)")
                    sp2 = gr.Dropdown([2, 4, 8, 16], value=4, label="Pilot spacing")
                    taps2 = gr.Slider(1, 40, value=8, step=1,
                                      label="Channel taps (L) — raise past N/spacing to alias")
                    cp2 = gr.Slider(1, 64, value=16, step=1,
                                    label="Cyclic prefix — lower below L for ISI")
                    snr2 = gr.Slider(0, 60, value=40, step=5, label="SNR (dB)")
                    nr2 = gr.Slider(10, 400, value=100, step=10, label="Realisations")
                    go2 = gr.Button("Check", variant="primary")
                with gr.Column(scale=2):
                    out2 = gr.Markdown()
                    fig2 = gr.Plot()
            go2.click(tab_exactness, [n_sub2, sp2, taps2, cp2, snr2, nr2],
                      [out2, fig2])

        with gr.Tab("3. The ground-truth bug"):
            gr.Markdown(
                "Reproduce, from the controls, the bug that made every "
                "channel-MSE number in this repository wrong — and see why the "
                "end-to-end link kept working anyway."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    n_sub3 = gr.Dropdown([16, 32, 64, 128, 256], value=64,
                                         label="Subcarriers (N)")
                    cp3 = gr.Slider(4, 64, value=16, step=4, label="Cyclic prefix")
                    sp3 = gr.Dropdown([2, 4, 8], value=4, label="Pilot spacing")
                    taps3 = gr.Slider(1, 24, value=8, step=1, label="Channel taps")
                    snr3 = gr.Slider(0, 60, value=40, step=5, label="SNR (dB)")
                    nr3 = gr.Slider(10, 400, value=100, step=10, label="Realisations")
                    go3 = gr.Button("Reproduce", variant="primary")
                with gr.Column(scale=2):
                    out3 = gr.Markdown()
                    fig3 = gr.Plot()
            go3.click(tab_ground_truth, [n_sub3, cp3, sp3, taps3, snr3, nr3],
                      [out3, fig3])

        gr.Markdown(
            "---\n"
            "Three performance claims were withdrawn from this repository on "
            "2026-12-15: a 133.6x GPU speedup that contradicts a 24.81x log at "
            "the same size, a CPU baseline that was 15-18x slower than it needed "
            "to be, and a \"9 dB MMSE gain\" cited to a script that had never "
            "existed. See `results/BENCHMARK_DISCREPANCY.md` and "
            "`results/GROUND_TRUTH_FIX.md`."
        )
    return demo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_app().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
