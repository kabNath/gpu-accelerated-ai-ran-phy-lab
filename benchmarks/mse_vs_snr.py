"""Channel-estimation MSE vs SNR: does MMSE actually beat LS in this link?

`docs/NVIDIA_REVIEW.md` used to claim a "MMSE ~ 9 dB gain" verified by this
script. The script did not exist. This is it, and the answer is more interesting
than the claim:

  * In the configuration this repo actually simulates -- 16 pilots, linearly
    interpolated to 64 subcarriers -- MMSE buys 0.06 to 2.4 dB, and the gain
    collapses toward zero as SNR rises.
  * In the configuration the 10*log10(N/L) formula assumes -- one independent
    noisy observation per subcarrier, no interpolation -- the gain is 8.9 to
    11.3 dB, i.e. the formula is right about its own setup.

The reason is that at high SNR the LS error is dominated by *interpolation
bias*, not noise, and MMSE denoising cannot remove a deterministic bias. The
error floor near 0.70 in panel (a) is that bias. The honest reading: the 9 dB
figure is a correct textbook result applied to a link that does not satisfy its
assumptions.

    python benchmarks/mse_vs_snr.py
    python benchmarks/mse_vs_snr.py --n-real 500 --json results/mse_vs_snr.json

Cross-check: `results/windows_cpu_run.md` logs LS 2.846e-01 / MMSE 2.810e-01 at
20 dB, a 0.055 dB gain, consistent with panel (a).
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np

from airan_phy_lab.config import OFDMConfig
from airan_phy_lab.channel import (rayleigh_multipath, apply_channel_time, awgn,
                                   channel_frequency_response)
from airan_phy_lab.ofdm import ofdm_transmit, remove_cp, ofdm_fft
from airan_phy_lab.estimators import ls_channel_estimate, mmse_channel_estimate, mse

L_TAPS = 8


def sweep(snrs, n_real, cfg):
    """Return mean channel MSE per SNR for four estimators."""
    out = {k: [] for k in ("ls", "mmse", "ls_perfect_pilots", "mmse_perfect_pilots")}
    n = cfg.n_subcarriers
    for snr in snrs:
        acc = {k: [] for k in out}
        for r in range(n_real):
            rng = np.random.default_rng(10_000 * int(snr) + r)
            bits = rng.integers(0, 2, 2 * len(cfg.data_indices), dtype=np.int8)
            tx_cp, tx_grid, _ = ofdm_transmit(bits, cfg)
            h = rayleigh_multipath(n_taps=L_TAPS, rng=rng)
            rx, nv = awgn(apply_channel_time(tx_cp, h), float(snr), rng=rng)
            y = ofdm_fft(remove_cp(rx, cfg))
            h_true = channel_frequency_response(h, n)

            # (a) what this repo simulates: LS on pilots -> linear interpolation
            h_ls = ls_channel_estimate(y, tx_grid, cfg)
            acc["ls"].append(mse(h_true, h_ls))
            acc["mmse"].append(mse(h_true, mmse_channel_estimate(h_ls, nv, n_taps=L_TAPS)))

            # (b) what 10log10(N/L) assumes: one noisy observation per subcarrier
            noise = ((rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex64)
                     * np.sqrt(nv / 2))
            h_full = (h_true + noise).astype(np.complex64)
            acc["ls_perfect_pilots"].append(mse(h_true, h_full))
            acc["mmse_perfect_pilots"].append(
                mse(h_true, mmse_channel_estimate(h_full, nv, n_taps=L_TAPS)))
        for k in out:
            out[k].append(float(np.mean(acc[k])))
    return out


def gain_db(ls, mmse):
    return [10 * np.log10(a / b) for a, b in zip(ls, mmse)]


def make_figure(snrs, res, cfg, n_real):
    """Draw the two-panel figure; returns (fig, axes) so callers can inspect it."""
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

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    grey, focal = "#6B6B6B", "#0B5FA5"

    panels = [
        (axes[0], "ls", "mmse",
         f"{len(cfg.pilot_indices)} interpolated pilots: gain vanishes", (0.52, 0.06)),
        (axes[1], "ls_perfect_pilots", "mmse_perfect_pilots",
         "One observation per subcarrier: ~9 dB", (0.42, 0.88)),
    ]
    for ax, k_ls, k_mmse, title, gain_xy in panels:
        ax.semilogy(snrs, res[k_ls], marker="o", ms=4, lw=1.4, color=grey,
                    ls="--", label="LS")
        ax.semilogy(snrs, res[k_mmse], marker="s", ms=4, lw=2.0, color=focal,
                    label="MMSE")
        ax.set_xlabel("Signal-to-noise ratio (dB)")
        ax.set_title(title, loc="left")
        ax.margins(0.06)
        g = gain_db(res[k_ls], res[k_mmse])
        ax.annotate(f"gain {min(g):.1f}-{max(g):.1f} dB", xy=gain_xy,
                    xycoords="axes fraction", fontsize=8, color=grey)

    # The two curves in panel (a) nearly coincide, so end-of-line labels collide:
    # one frameless legend in panel (a)'s empty lower half serves both panels.
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    axes[0].set_ylabel("Channel estimate MSE (lower = better)")
    for ax, letter in zip(axes, "ab"):
        ax.annotate(letter, xy=(-0.16, 1.07), xycoords="axes fraction",
                    fontweight="bold", fontsize=10)
    fig.suptitle(
        f"N={cfg.n_subcarriers} subcarriers, L={L_TAPS} taps, "
        f"{n_real} Rayleigh realisations per point", fontsize=8, color=grey, y=1.08)
    fig.subplots_adjust(wspace=0.16)
    return fig, axes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--snrs", type=int, nargs="+", default=[0, 5, 10, 15, 20, 25, 30])
    ap.add_argument("--json", default=None)
    ap.add_argument("--figure", default="results/figures/mse_vs_snr.png")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)

    cfg = OFDMConfig(n_subcarriers=64, cp_len=16, pilot_spacing=4)
    print(f"N={cfg.n_subcarriers}, L={L_TAPS}, pilot_spacing={cfg.pilot_spacing} "
          f"-> {len(cfg.pilot_indices)} pilots, {args.n_real} realisations/point")
    print(f"10log10(N/L) = {10*np.log10(cfg.n_subcarriers/L_TAPS):.2f} dB   "
          f"10log10(pilots/L) = {10*np.log10(len(cfg.pilot_indices)/L_TAPS):.2f} dB\n")

    res = sweep(args.snrs, args.n_real, cfg)
    g_interp = gain_db(res["ls"], res["mmse"])
    g_full = gain_db(res["ls_perfect_pilots"], res["mmse_perfect_pilots"])

    print(f"{'SNR':>4} | {'MSE LS':>10} | {'MSE MMSE':>10} | {'gain dB':>8} || "
          f"{'LS 1/sc':>10} | {'MMSE 1/sc':>10} | {'gain dB':>8}")
    print("-" * 82)
    for i, snr in enumerate(args.snrs):
        print(f"{snr:>4} | {res['ls'][i]:>10.3e} | {res['mmse'][i]:>10.3e} | "
              f"{g_interp[i]:>7.2f}  || {res['ls_perfect_pilots'][i]:>10.3e} | "
              f"{res['mmse_perfect_pilots'][i]:>10.3e} | {g_full[i]:>7.2f}")
    print(f"\ninterpolated pilots (what this repo runs): "
          f"{min(g_interp):.2f} to {max(g_interp):.2f} dB")
    print(f"one observation per subcarrier           : "
          f"{min(g_full):.2f} to {max(g_full):.2f} dB")

    if args.json:
        rec = dict(generated_by="benchmarks/mse_vs_snr.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   numpy=np.__version__, python=sys.version.split()[0],
                   n_subcarriers=cfg.n_subcarriers, n_taps=L_TAPS,
                   pilot_spacing=cfg.pilot_spacing, n_pilots=len(cfg.pilot_indices),
                   n_realisations=args.n_real, snr_db=list(args.snrs),
                   gain_db_interpolated=[round(v, 3) for v in g_interp],
                   gain_db_one_obs_per_subcarrier=[round(v, 3) for v in g_full],
                   **{k: [float(f"{v:.6e}") for v in vals] for k, vals in res.items()})
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"wrote {args.json}")

    if not args.no_figure:
        fig, _ = make_figure(args.snrs, res, cfg, args.n_real)
        fig.savefig(args.figure)
        print(f"wrote {args.figure}")
    return res


if __name__ == "__main__":
    main()
