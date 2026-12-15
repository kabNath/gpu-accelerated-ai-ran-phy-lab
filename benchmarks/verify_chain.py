"""End-to-end numerical audit of the OFDM chain and the channel estimators.

Written after `channel_frequency_response` was found to use an orthonormal FFT,
which made every channel-MSE number in this repository meaningless. One wrong
convention invalidated years of figures, so the conventions are now asserted
against analytic references rather than inspected by eye.

What this checks, in order:

  A. transform conventions   ofdm_ifft/ofdm_fft orthonormal and mutually inverse
  B. the channel the receiver sees equals the PLAIN DFT of the taps
  C. SNR and noise power     requested vs realised, time domain vs subcarrier
  D. pilot and data power    whether pilots are boosted (they are not)
  E. analytic MSE references LS and DFT interpolation against closed forms
  F. DFT exactness conditions each assumption violated in turn
  G. the 4901% / 7.6e-07 figures, defined precisely and recomputed
  H. BER and uncoded block error for every estimator

    python benchmarks/verify_chain.py
    python benchmarks/verify_chain.py --n-real 500 --json results/chain_audit.json

Exit code 0 only if every assertion holds.
"""
from __future__ import annotations

import argparse, json, sys
from datetime import datetime, timezone

import numpy as np

from airan_phy_lab.config import OFDMConfig
from airan_phy_lab.channel import (rayleigh_multipath, apply_channel_time, awgn,
                                   channel_frequency_response)
from airan_phy_lab.ofdm import (ofdm_transmit, ofdm_receive, ofdm_ifft, ofdm_fft,
                                remove_cp, add_cp)
from airan_phy_lab.modulation import hard_decision_ber
from airan_phy_lab.estimators import (ls_channel_estimate, mmse_channel_estimate, mse,
                                      dft_interpolate_channel, mmse_interpolate_channel)

CFG = OFDMConfig(n_subcarriers=64, cp_len=16, pilot_spacing=4)
L = 8
PILOTS = np.asarray(CFG.pilot_indices)
P = len(PILOTS)

_fails: list[str] = []


def ck(name, passed, detail=""):
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not passed:
        _fails.append(name)


def frame(seed, snr_db, n_taps=L, cfg=CFG):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, 2 * len(cfg.data_indices), dtype=np.int8)
    tx_cp, tx_grid, n_sym = ofdm_transmit(bits, cfg)
    h = rayleigh_multipath(n_taps=n_taps, rng=rng)
    rx, nv = awgn(apply_channel_time(tx_cp, h), float(snr_db), rng=rng)
    y = ofdm_fft(remove_cp(rx, cfg))
    return dict(bits=bits, tx_grid=tx_grid, n_sym=n_sym, h=h, rx=rx, y=y, nv=nv,
                h_true=channel_frequency_response(h, cfg.n_subcarriers))


# ---------------------------------------------------------------- A, B
def section_ab():
    print("\nA. transform conventions")
    rng = np.random.default_rng(0)
    g = (rng.normal(size=64) + 1j * rng.normal(size=64)).astype(np.complex64)
    ck("ofdm_fft(ofdm_ifft(x)) == x", np.allclose(ofdm_fft(ofdm_ifft(g)), g, atol=1e-5))
    ck("the pair is orthonormal (Parseval holds)",
       np.isclose(np.sum(np.abs(ofdm_ifft(g)) ** 2), np.sum(np.abs(g) ** 2), rtol=1e-5),
       f"{np.sum(np.abs(ofdm_ifft(g))**2):.4f} vs {np.sum(np.abs(g)**2):.4f}")
    ck("remove_cp(add_cp(x)) == x", np.allclose(remove_cp(add_cp(g, CFG), CFG), g))

    print("\nB. the channel the receiver actually sees")
    f = frame(1, 200.0)                       # effectively noiseless
    seen = f["y"][PILOTS] / f["tx_grid"][PILOTS]
    plain = np.fft.fft(np.pad(f["h"], (0, 64 - L)))[PILOTS]
    ortho = np.fft.fft(np.pad(f["h"], (0, 64 - L)), norm="ortho")[PILOTS]
    ck("Y/X equals the PLAIN DFT of the taps",
       np.allclose(seen, plain, rtol=1e-3, atol=1e-4),
       f"max dev {np.max(np.abs(seen-plain)):.2e}")
    ck("Y/X does NOT equal the orthonormal DFT (the old ground truth)",
       not np.allclose(seen, ortho, rtol=1e-2),
       f"ratio |plain|/|ortho| = {np.mean(np.abs(plain))/np.mean(np.abs(ortho)):.3f}, "
       f"sqrt(N) = {np.sqrt(64):.3f}")
    ck("channel_frequency_response now returns the plain DFT",
       np.allclose(f["h_true"], np.fft.fft(np.pad(f["h"], (0, 64 - L))), atol=1e-4))


# ---------------------------------------------------------------- C, D
def section_cd(n_real):
    print("\nC. SNR and noise power")
    rows = []
    for snr in (0.0, 20.0):
        tds, scs, nvs = [], [], []
        for s in range(n_real):
            f = frame(s, snr)
            clean = apply_channel_time(ofdm_transmit(f["bits"], CFG)[0], f["h"])
            tds.append(np.mean(np.abs(clean) ** 2) / f["nv"])
            # noise variance per subcarrier after the orthonormal FFT
            noise_t = f["rx"] - clean
            scs.append(np.var(ofdm_fft(remove_cp(noise_t, CFG))))
            # nv is derived from this realisation's own signal power, so it
            # varies across the ensemble; comparing the mean per-subcarrier
            # variance against ONE realisation's nv is a mistake an earlier
            # version of this check made, and it reported a false 23% gap.
            nvs.append(f["nv"])
        realised = 10 * np.log10(np.mean(tds))
        nv_mean = float(np.mean(nvs))
        ck(f"realised time-domain SNR matches the request at {snr:.0f} dB",
           abs(realised - snr) < 0.5, f"realised {realised:.2f} dB")
        ck(f"orthonormal FFT preserves noise variance at {snr:.0f} dB",
           np.isclose(np.mean(scs), nv_mean, rtol=0.15),
           f"per-subcarrier {np.mean(scs):.3e} vs time-domain {nv_mean:.3e} "
           f"(both averaged over {n_real} realisations)")
        rows.append(dict(snr_db=snr, realised_time_snr_db=float(realised),
                         noise_var_time=nv_mean,
                         noise_var_subcarrier=float(np.mean(scs))))

    print("\nD. pilot and data power")
    f = frame(2, 30.0)
    pil = np.mean(np.abs(f["tx_grid"][PILOTS]) ** 2)
    dat = np.mean(np.abs(f["tx_grid"][CFG.data_indices]) ** 2)
    ck("pilots are not boosted relative to data", np.isclose(pil, dat, rtol=1e-3),
       f"|pilot|^2 = {pil:.4f}, |data|^2 = {dat:.4f}")
    ck("both are unit power", np.isclose(pil, 1.0, rtol=1e-3))
    return rows


# ---------------------------------------------------------------- E
def section_e(n_real):
    """Analytic references. |X| = 1, so the LS estimate at a pilot carries the
    full per-subcarrier noise variance; band-limiting to L of P taps divides it
    by P/L."""
    print("\nE. analytic MSE references")
    out = []
    for snr in (20.0, 30.0, 40.0):
        ls_p, dft_e, nvs = [], [], []
        for s in range(n_real):
            f = frame(s, snr)
            h_p = f["y"][PILOTS] / f["tx_grid"][PILOTS]
            ls_p.append(np.mean(np.abs(h_p - f["h_true"][PILOTS]) ** 2))
            dft_e.append(mse(f["h_true"], dft_interpolate_channel(f["y"], f["tx_grid"], CFG, L)))
            nvs.append(f["nv"])
        nv = float(np.mean(nvs))
        ls_m, dft_m = float(np.mean(ls_p)), float(np.mean(dft_e))
        ck(f"LS-at-pilot MSE == noise variance at {snr:.0f} dB",
           np.isclose(ls_m, nv, rtol=0.15), f"measured {ls_m:.3e}, analytic {nv:.3e}")
        ck(f"DFT-interp MSE == (L/P) * noise variance at {snr:.0f} dB",
           np.isclose(dft_m, (L / P) * nv, rtol=0.25),
           f"measured {dft_m:.3e}, analytic {(L/P)*nv:.3e} = {10*np.log10(P/L):.1f} dB below LS")
        out.append(dict(snr_db=snr, noise_var=nv, ls_at_pilot_mse=ls_m,
                        ls_analytic=nv, dft_mse=dft_m, dft_analytic=(L / P) * nv))
    return out


# ---------------------------------------------------------------- F
def section_f():
    print("\nF. conditions for DFT-interpolation exactness")
    f = frame(5, 200.0)
    base = mse(f["h_true"], dft_interpolate_channel(f["y"], f["tx_grid"], CFG, L)) \
        / np.mean(np.abs(f["h_true"]) ** 2)
    ck("exact when every condition holds (uniform pilots, L<=P, CP>=L, noiseless)",
       base < 1e-6, f"relative {base:.2e}")

    try:
        dft_interpolate_channel(f["y"], f["tx_grid"], CFG, P + 1)
        ck("rejects n_taps > number of pilots", False)
    except ValueError:
        ck("rejects n_taps > number of pilots", True)

    class _NonUniform(OFDMConfig):
        @property
        def pilot_indices(self):
            return [0, 1, 5, 12, 20, 33, 41, 50, 60]
    try:
        dft_interpolate_channel(f["y"], f["tx_grid"], _NonUniform(), L)
        ck("rejects non-uniform pilot spacing", False)
    except ValueError:
        ck("rejects non-uniform pilot spacing", True)

    # channel longer than P taps -> delay-domain aliasing, no longer exact
    g = frame(6, 200.0, n_taps=P + 6)
    rel = mse(g["h_true"], dft_interpolate_channel(g["y"], g["tx_grid"], CFG, P)) \
        / np.mean(np.abs(g["h_true"]) ** 2)
    ck("degrades when the channel is longer than the pilot count (aliasing)",
       rel > 1e-4, f"relative {rel:.2e} with L={P+6} > P={P}")

    # CP shorter than the channel -> inter-symbol interference
    short = OFDMConfig(n_subcarriers=64, cp_len=2, pilot_spacing=4)
    s = frame(7, 200.0, n_taps=L, cfg=short)
    rel_isi = mse(s["h_true"], dft_interpolate_channel(s["y"], s["tx_grid"], short, L)) \
        / np.mean(np.abs(s["h_true"]) ** 2)
    ck("degrades when the cyclic prefix is shorter than the channel",
       rel_isi > 1e-4, f"relative {rel_isi:.2e} with cp_len=2 < L={L}")
    return dict(exact_relative=float(base), aliasing_relative=float(rel),
                short_cp_relative=float(rel_isi))


# ---------------------------------------------------------------- G
def section_g(n_real):
    """The two headline diagnostic numbers, defined so they can be reproduced.

    relative error = mean_k |h_hat[k] - h_true[k]|^2  /  mean_k |h_true[k]|^2
    evaluated at the PILOT subcarriers only, before any interpolation,
    averaged over realisations. The denominator uses all N subcarriers.
    """
    print("\nG. the 4901% and 7.6e-07 figures, defined")
    out = {}
    for snr, label in ((40.0, "the 4901% figure was taken at 40 dB"),
                       (60.0, "the 7.6e-07 figure was taken at 60 dB")):
        num, den = [], []
        for s in range(n_real):
            f = frame(s, snr)
            h_p = f["y"][PILOTS] / f["tx_grid"][PILOTS]
            num.append(np.mean(np.abs(h_p - f["h_true"][PILOTS]) ** 2))
            den.append(np.mean(np.abs(f["h_true"]) ** 2))
        rel = float(np.mean(num) / np.mean(den))
        print(f"  {label}: relative error now {rel:.3e} ({100*rel:.4f} %)")
        out[f"relative_error_at_{int(snr)}dB"] = rel
    ck("the 40 dB relative error is now far below 1 (was 49.0 = 4901%)",
       out["relative_error_at_40dB"] < 1e-2,
       f"{out['relative_error_at_40dB']:.3e}")
    out["definition"] = ("mean_k |h_hat - h_true|^2 over pilot subcarriers, "
                         "divided by mean_k |h_true|^2 over all subcarriers, "
                         "averaged over realisations, LS at pilots before "
                         "interpolation")
    return out


# ---------------------------------------------------------------- H
def section_h(n_real):
    print("\nH. BER and uncoded block error per estimator")
    snrs = [0, 5, 10, 15, 20]
    res = {k: {"ber": [], "bler": []} for k in
           ("ls_linear", "mmse_on_linear", "dft", "mmse_interp", "perfect_csi")}
    for snr in snrs:
        acc = {k: {"ber": [], "err": []} for k in res}
        for s in range(n_real):
            f = frame(s, snr)
            h_ls = ls_channel_estimate(f["y"], f["tx_grid"], CFG)
            ests = {
                "ls_linear": h_ls,
                "mmse_on_linear": mmse_channel_estimate(h_ls, f["nv"], L),
                "dft": dft_interpolate_channel(f["y"], f["tx_grid"], CFG, L),
                "mmse_interp": mmse_interpolate_channel(f["y"], f["tx_grid"], CFG, f["nv"], L),
                "perfect_csi": f["h_true"],
            }
            for k, h_est in ests.items():
                bits_rx, _, _ = ofdm_receive(f["rx"], h_est, CFG, f["n_sym"])
                ber = hard_decision_ber(f["bits"], bits_rx)
                acc[k]["ber"].append(ber)
                acc[k]["err"].append(1.0 if ber > 0 else 0.0)
        for k in res:
            res[k]["ber"].append(float(np.mean(acc[k]["ber"])))
            res[k]["bler"].append(float(np.mean(acc[k]["err"])))

    print(f"\n  {'SNR':>4} | " + " | ".join(f"{k:>14}" for k in res))
    print("  " + "-" * (7 + 17 * len(res)))
    for i, s in enumerate(snrs):
        print(f"  {s:>4} | " + " | ".join(f"{res[k]['ber'][i]:>14.4e}" for k in res))
    print("\n  uncoded block error (block = one OFDM symbol's data bits; "
          "NOT a 5G coded BLER)")
    for i, s in enumerate(snrs):
        print(f"  {s:>4} | " + " | ".join(f"{res[k]['bler'][i]:>14.3f}" for k in res))

    i20 = snrs.index(20)
    ck("every estimator beats or matches LS+linear on BER at 20 dB",
       all(res[k]["ber"][i20] <= res["ls_linear"]["ber"][i20] + 1e-9
           for k in ("mmse_on_linear", "dft", "mmse_interp", "perfect_csi")))
    ck("band-limited estimators approach perfect-CSI BER at 20 dB",
       res["mmse_interp"]["ber"][i20] <= 2 * max(res["perfect_csi"]["ber"][i20], 1e-6),
       f"mmse_interp {res['mmse_interp']['ber'][i20]:.3e} vs "
       f"perfect {res['perfect_csi']['ber'][i20]:.3e}")
    return {"snr_db": snrs, **{k: res[k] for k in res}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-real", type=int, default=200)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    print("OFDM chain audit — every convention asserted against an analytic reference")
    print(f"N={CFG.n_subcarriers}, L={L}, cp={CFG.cp_len}, pilots={P} "
          f"(spacing {CFG.pilot_spacing}), {args.n_real} realisations")

    section_ab()
    snr_rows = section_cd(args.n_real)
    analytic = section_e(args.n_real)
    conds = section_f()
    diag = section_g(args.n_real)
    ber = section_h(args.n_real)

    print(f"\n{'ALL CHECKS PASSED' if not _fails else 'FAILURES: ' + ', '.join(_fails)}")
    if args.json:
        rec = dict(generated_by="benchmarks/verify_chain.py",
                   generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   numpy=np.__version__, python=sys.version.split()[0],
                   config=dict(n_subcarriers=CFG.n_subcarriers, cp_len=CFG.cp_len,
                               pilot_spacing=CFG.pilot_spacing, n_pilots=P, n_taps=L),
                   n_realisations=args.n_real, snr_and_noise=snr_rows,
                   analytic_references=analytic, dft_conditions=conds,
                   diagnostic_figures=diag, ber_bler=ber, failures=_fails)
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2); fh.write("\n")
        print(f"wrote {args.json}")
    return 1 if _fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
