"""Channel-estimation MSE vs SNR, and what actually limits it.

History, because the conclusion changed twice and both turns matter.

1. `docs/NVIDIA_REVIEW.md` claimed an "MMSE ~ 9 dB gain" and cited this file as
   the verification. The file did not exist.
2. Written, it measured a gain of 0.06-2.3 dB, and the error floored near 0.72
   at every SNR. That was read as linear-interpolation bias.
3. Reading (2) as bias predicted that DFT interpolation -- which is exact for an
   L-tap channel sampled at P >= L pilots -- would remove the floor. It did not:
   it came out slightly WORSE. A correct method failing to help a problem it
   should solve exactly is a sign the diagnosis is wrong, so the chain was
   instrumented instead of the method being abandoned.
4. The real defect was upstream of all of it. `channel_frequency_response` used
   `norm='ortho'`, but `ofdm_ifft`/`ofdm_fft` are an orthonormal pair whose
   1/sqrt(N) factors cancel across the link, so Y[k]/X[k] carries the PLAIN DFT
   of the taps. The ground truth was sqrt(N) too small in amplitude. At 40 dB
   SNR the LS estimate read a 4901% relative error against it. Every channel-MSE
   number in this repository, including `results/windows_cpu_run.md`, was
   measuring that constant scale mismatch.

With the ground truth fixed (relative error at the pilots: 7.6e-07 at 60 dB),
all four estimators behave as theory says, and the DFT work from (3) turns out
to be worth up to +26.7 dB -- it had been entirely masked.

    python benchmarks/mse_vs_snr.py
    python benchmarks/mse_vs_snr.py --n-real 500 --json results/mse_vs_snr.json

Four estimators, all on the same 16 pilots:

  ls_linear        LS at the pilots, linear interpolation  (what the repo ran)
  mmse_on_linear   the above, then the MMSE frequency filter
  dft              LS at the pilots, band-limited to L taps, DFT-interpolated
  mmse_interp      MMSE denoise in the pilot domain, then the same band-limiting
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np

from airan_phy_lab.config import OFDMConfig
from airan_phy_lab.channel import (rayleigh_multipath, apply_channel_time, awgn,
                                   channel_frequency_response)
from airan_phy_lab.ofdm import ofdm_transmit, remove_cp, ofdm_fft
from airan_phy_lab.estimators import (ls_channel_estimate, mmse_channel_estimate, mse,
                                      dft_interpolate_channel, mmse_interpolate_channel)

L_TAPS = 8
ARMS = ("ls_linear", "mmse_on_linear", "dft", "mmse_interp")
LABELS = {"ls_linear": "LS + linear", "mmse_on_linear": "MMSE on linear",
          "dft": "DFT interpolation", "mmse_interp": "MMSE interpolation"}


def sweep(snrs, n_real, cfg):
    out = {k: [] for k in ARMS}
    for snr in snrs:
        acc = {k: [] for k in ARMS}
        for r in range(n_real):
            rng = np.random.default_rng(10_000 * int(snr) + r)
            bits = rng.integers(0, 2, 2 * len(cfg.data_indices), dtype=np.int8)
            tx_cp, tx_grid, _ = ofdm_transmit(bits, cfg)
            h = rayleigh_multipath(n_taps=L_TAPS, rng=rng)
            rx, nv = awgn(apply_channel_time(tx_cp, h), float(snr), rng=rng)
            y = ofdm_fft(remove_cp(rx, cfg))
            h_true = channel_frequency_response(h, cfg.n_subcarriers)

            h_ls = ls_channel_estimate(y, tx_grid, cfg)
            acc["ls_linear"].append(mse(h_true, h_ls))
            acc["mmse_on_linear"].append(mse(h_true, mmse_channel_estimate(h_ls, nv, L_TAPS)))
            acc["dft"].append(mse(h_true, dft_interpolate_channel(y, tx_grid, cfg, L_TAPS)))
            acc["mmse_interp"].append(
                mse(h_true, mmse_interpolate_channel(y, tx_grid, cfg, nv, L_TAPS)))
        for k in ARMS:
            out[k].append(float(np.mean(acc[k])))
    return out


def gain_db(ref, arm):
    return [10 * np.log10(a / b) for a, b in zip(ref, arm)]


def make_figure(snrs, res, cfg, n_real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })
    grey, focal, second, third = "#6B6B6B", "#0B5FA5", "#C2451E", "#2E7D32"
    style = {"ls_linear": (grey, "--", "o"), "mmse_on_linear": (third, "-.", "^"),
             "dft": (second, "-", "s"), "mmse_interp": (focal, "-", "D")}

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for k in ARMS:
        c, ls, mk = style[k]
        axes[0].semilogy(snrs, res[k], ls, color=c, marker=mk, ms=3.5, lw=1.6,
                         label=LABELS[k])
    axes[0].set_xlabel("Signal-to-noise ratio (dB)")
    axes[0].set_ylabel("Channel estimate MSE (lower = better)")
    axes[0].set_title("Band-limiting removes the error floor", loc="left")
    axes[0].margins(0.06)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)

    for k in ("mmse_on_linear", "dft", "mmse_interp"):
        c, ls, mk = style[k]
        axes[1].plot(snrs, gain_db(res["ls_linear"], res[k]), ls, color=c,
                     marker=mk, ms=3.5, lw=1.6, label=LABELS[k])
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xlabel("Signal-to-noise ratio (dB)")
    axes[1].set_ylabel("Gain over LS + linear (dB)")
    axes[1].set_title("The gain grows with SNR once the bias is gone", loc="left")
    axes[1].margins(0.06)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)

    for ax, letter in zip(axes, "ab"):
        ax.annotate(letter, xy=(-0.17, 1.06), xycoords="axes fraction",
                    fontweight="bold", fontsize=10)
    fig.suptitle(f"N={cfg.n_subcarriers} subcarriers, L={L_TAPS} taps, "
                 f"{len(cfg.pilot_indices)} pilots, {n_real} realisations per point",
                 fontsize=8, color=grey, y=1.07)
    fig.subplots_adjust(wspace=0.30)
    return fig, axes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--snrs", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25, 30, 40])
    ap.add_argument("--json", default=None)
    ap.add_argument("--figure", default="results/figures/mse_vs_snr.png")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)

    cfg = OFDMConfig(n_subcarriers=64, cp_len=16, pilot_spacing=4)
    print(f"N={cfg.n_subcarriers}, L={L_TAPS}, pilot_spacing={cfg.pilot_spacing} "
          f"-> {len(cfg.pilot_indices)} pilots, {args.n_real} realisations/point\n")

    res = sweep(args.snrs, args.n_real, cfg)
    print(f"{'SNR':>4} | " + " | ".join(f"{LABELS[k]:>18}" for k in ARMS))
    print("-" * (7 + 21 * len(ARMS)))
    for i, s in enumerate(args.snrs):
        print(f"{s:>4} | " + " | ".join(f"{res[k][i]:>18.3e}" for k in ARMS))

    print(f"\ngain over LS + linear (dB)")
    print(f"{'SNR':>4} | " + " | ".join(f"{LABELS[k]:>18}" for k in ARMS[1:]))
    for i, s in enumerate(args.snrs):
        print(f"{s:>4} | " + " | ".join(
            f"{gain_db(res['ls_linear'], res[k])[i]:>18.2f}" for k in ARMS[1:]))
    for k in ARMS[1:]:
        g = gain_db(res["ls_linear"], res[k])
        print(f"\n{LABELS[k]:20s}: {min(g):+.2f} to {max(g):+.2f} dB (mean {np.mean(g):+.2f})")

    if args.json:
        rec = dict(generated_by="benchmarks/mse_vs_snr.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   numpy=np.__version__, python=sys.version.split()[0],
                   n_subcarriers=cfg.n_subcarriers, n_taps=L_TAPS,
                   pilot_spacing=cfg.pilot_spacing, n_pilots=len(cfg.pilot_indices),
                   n_realisations=args.n_real, snr_db=list(args.snrs),
                   ground_truth="plain DFT (norm='ortho' bug fixed 2026-12-15)",
                   mse={k: [float(f"{v:.6e}") for v in res[k]] for k in ARMS},
                   gain_db_over_ls_linear={k: [round(v, 3) for v in
                                               gain_db(res["ls_linear"], res[k])]
                                           for k in ARMS[1:]})
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"\nwrote {args.json}")

    if not args.no_figure:
        fig, _ = make_figure(args.snrs, res, cfg, args.n_real)
        fig.savefig(args.figure)
        print(f"wrote {args.figure}")
    return res


if __name__ == "__main__":
    main()
