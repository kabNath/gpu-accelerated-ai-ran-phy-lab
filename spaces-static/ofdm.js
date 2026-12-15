// OFDM + LS/MMSE channel estimation, computed in the browser.
//
// This is a reimplementation of airan_phy_lab's CPU path in JavaScript, not a
// playback of precomputed numbers. It is held to the Python implementation by
// reference vectors shipped alongside (ofdm_reference.json) and checked in the
// page itself, because a demo that silently drifts from the library it
// advertises is worse than no demo.
//
// Two conventions matter and are easy to get wrong:
//
//   * ofdm_ifft and ofdm_fft are an ORTHONORMAL pair (1/sqrt(N) each way), so
//     their factors cancel across the link.
//   * channel_frequency_response is therefore the PLAIN DFT of the tap vector,
//     with no 1/sqrt(N). Using the orthonormal one makes the ground truth
//     sqrt(N) too small and every channel-MSE number meaningless — the exact
//     bug this repository documents having had.

'use strict';

// ---------------------------------------------------------------- complex ---
// Complex vectors are {re: Float64Array, im: Float64Array}.
const cx = (n) => ({re: new Float64Array(n), im: new Float64Array(n)});

function cxFrom(reArr, imArr) {
  return {re: Float64Array.from(reArr), im: Float64Array.from(imArr)};
}

// ------------------------------------------------------------------- FFT ---
// Iterative radix-2 Cooley-Tukey. N must be a power of two; 64 here.
function fftInPlace(v, inverse) {
  const n = v.re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [v.re[i], v.re[j]] = [v.re[j], v.re[i]];
      [v.im[i], v.im[j]] = [v.im[j], v.im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inverse ? 2 : -2) * Math.PI / len;
    const wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ur = v.re[i + k], ui = v.im[i + k];
        const vr = v.re[i + k + len / 2] * cr - v.im[i + k + len / 2] * ci;
        const vi = v.re[i + k + len / 2] * ci + v.im[i + k + len / 2] * cr;
        v.re[i + k] = ur + vr;      v.im[i + k] = ui + vi;
        v.re[i + k + len / 2] = ur - vr; v.im[i + k + len / 2] = ui - vi;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
  if (inverse) for (let i = 0; i < n; i++) { v.re[i] /= n; v.im[i] /= n; }
  return v;
}

const clone = (v) => ({re: Float64Array.from(v.re), im: Float64Array.from(v.im)});

function fftOrtho(v)  { const o = fftInPlace(clone(v), false); const s = 1 / Math.sqrt(v.re.length);
                        for (let i = 0; i < o.re.length; i++) { o.re[i] *= s; o.im[i] *= s; } return o; }
function ifftOrtho(v) { const o = fftInPlace(clone(v), true);  const s = Math.sqrt(v.re.length);
                        for (let i = 0; i < o.re.length; i++) { o.re[i] *= s; o.im[i] *= s; } return o; }
// Plain, unnormalised forward DFT — what the link actually leaves behind.
const fftPlain = (v) => fftInPlace(clone(v), false);

// --------------------------------------------------------------- QPSK/grid ---
function qpskModulate(bits) {
  const n = Math.floor(bits.length / 2), s = cx(n), r = 1 / Math.SQRT2;
  for (let k = 0; k < n; k++) {
    s.re[k] = (1 - 2 * bits[2 * k]) * r;
    s.im[k] = (1 - 2 * bits[2 * k + 1]) * r;
  }
  return s;
}

function qpskDemodulate(sym) {
  const out = new Int8Array(sym.re.length * 2);
  for (let k = 0; k < sym.re.length; k++) {
    out[2 * k] = sym.re[k] < 0 ? 1 : 0;
    out[2 * k + 1] = sym.im[k] < 0 ? 1 : 0;
  }
  return out;
}

function buildGrid(sym, cfg) {
  const g = cx(cfg.N);
  for (const p of cfg.pilotIndices) { g.re[p] = 1; g.im[p] = 0; }   // pilot = 1+0j
  cfg.dataIndices.forEach((d, i) => {
    if (i < sym.re.length) { g.re[d] = sym.re[i]; g.im[d] = sym.im[i]; }
  });
  return g;
}

function addCP(x, cp) {
  const n = x.re.length, o = cx(n + cp);
  for (let i = 0; i < cp; i++) { o.re[i] = x.re[n - cp + i]; o.im[i] = x.im[n - cp + i]; }
  for (let i = 0; i < n; i++) { o.re[cp + i] = x.re[i]; o.im[cp + i] = x.im[i]; }
  return o;
}

function removeCP(x, cfg) {
  const o = cx(cfg.N);
  for (let i = 0; i < cfg.N; i++) { o.re[i] = x.re[cfg.cp + i]; o.im[i] = x.im[cfg.cp + i]; }
  return o;
}

// ---------------------------------------------------------------- channel ---
// Linear convolution truncated to the input length, matching np.convolve(...)[:len(x)].
function applyChannelTime(x, h) {
  const n = x.re.length, L = h.re.length, o = cx(n);
  for (let i = 0; i < n; i++) {
    let sr = 0, si = 0;
    for (let l = 0; l < L && l <= i; l++) {
      sr += x.re[i - l] * h.re[l] - x.im[i - l] * h.im[l];
      si += x.re[i - l] * h.im[l] + x.im[i - l] * h.re[l];
    }
    o.re[i] = sr; o.im[i] = si;
  }
  return o;
}

function channelFrequencyResponse(h, N) {
  const pad = cx(N);
  for (let i = 0; i < h.re.length; i++) { pad.re[i] = h.re[i]; pad.im[i] = h.im[i]; }
  return fftPlain(pad);   // plain DFT, deliberately not orthonormal
}

// Box-Muller on a seeded LCG, so a given seed gives a given noise realisation.
function makeRng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function awgn(x, snrDb, rng) {
  const n = x.re.length;
  let p = 0;
  for (let i = 0; i < n; i++) p += x.re[i] * x.re[i] + x.im[i] * x.im[i];
  p /= n;
  const nv = p / Math.pow(10, snrDb / 10), sd = Math.sqrt(nv / 2);
  const o = cx(n);
  for (let i = 0; i < n; i++) {
    const u1 = Math.max(rng(), 1e-12), u2 = rng();
    const g1 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    const g2 = Math.sqrt(-2 * Math.log(u1)) * Math.sin(2 * Math.PI * u2);
    o.re[i] = x.re[i] + sd * g1;
    o.im[i] = x.im[i] + sd * g2;
  }
  return {y: o, noiseVar: nv};
}

// -------------------------------------------------------------- estimators ---
function lsEstimate(y, xGrid, cfg) {
  const P = cfg.pilotIndices.length;
  const hp = cx(P);
  for (let i = 0; i < P; i++) {
    const k = cfg.pilotIndices[i];
    const dr = xGrid.re[k] + 1e-8, di = xGrid.im[k];
    const den = dr * dr + di * di;
    hp.re[i] = (y.re[k] * dr + y.im[k] * di) / den;
    hp.im[i] = (y.im[k] * dr - y.re[k] * di) / den;
  }
  // np.interp semantics: clamp outside the pilot range, linear between.
  const out = cx(cfg.N);
  for (let k = 0; k < cfg.N; k++) {
    let j = 0;
    while (j < P - 1 && cfg.pilotIndices[j + 1] < k) j++;
    const x0 = cfg.pilotIndices[j], x1 = cfg.pilotIndices[Math.min(j + 1, P - 1)];
    let t = x1 === x0 ? 0 : (k - x0) / (x1 - x0);
    t = Math.max(0, Math.min(1, t));
    const j1 = Math.min(j + 1, P - 1);
    out.re[k] = hp.re[j] + t * (hp.re[j1] - hp.re[j]);
    out.im[k] = hp.im[j] + t * (hp.im[j1] - hp.im[j]);
  }
  return out;
}

// R[k,l] = sum_t pdp[t] * exp(-j 2 pi (k-l) t / N), pdp exponential over n_taps.
function correlationMatrix(N, nTaps, decay = 0.5) {
  const pdp = new Float64Array(nTaps);
  let s = 0;
  for (let t = 0; t < nTaps; t++) { pdp[t] = Math.exp(-decay * t); s += pdp[t]; }
  for (let t = 0; t < nTaps; t++) pdp[t] /= s;
  const Rr = new Float64Array(N * N), Ri = new Float64Array(N * N);
  for (let k = 0; k < N; k++) {
    for (let l = 0; l < N; l++) {
      let ar = 0, ai = 0;
      for (let t = 0; t < nTaps; t++) {
        const ang = -2 * Math.PI * (k - l) * t / N;
        ar += pdp[t] * Math.cos(ang);
        ai += pdp[t] * Math.sin(ang);
      }
      Rr[k * N + l] = ar; Ri[k * N + l] = ai;
    }
  }
  return {Rr, Ri, N};
}

// Solve A X = B for complex A (n x n) and B (n x m) by Gaussian elimination
// with partial pivoting. Mirrors np.linalg.solve closely enough for float64.
function cSolve(Ar, Ai, Br, Bi, n, m) {
  const ar = Float64Array.from(Ar), ai = Float64Array.from(Ai);
  const br = Float64Array.from(Br), bi = Float64Array.from(Bi);
  for (let col = 0; col < n; col++) {
    let piv = col, best = -1;
    for (let r = col; r < n; r++) {
      const mag = ar[r * n + col] ** 2 + ai[r * n + col] ** 2;
      if (mag > best) { best = mag; piv = r; }
    }
    if (piv !== col) {
      for (let c = 0; c < n; c++) {
        [ar[col * n + c], ar[piv * n + c]] = [ar[piv * n + c], ar[col * n + c]];
        [ai[col * n + c], ai[piv * n + c]] = [ai[piv * n + c], ai[col * n + c]];
      }
      for (let c = 0; c < m; c++) {
        [br[col * m + c], br[piv * m + c]] = [br[piv * m + c], br[col * m + c]];
        [bi[col * m + c], bi[piv * m + c]] = [bi[piv * m + c], bi[col * m + c]];
      }
    }
    const dr = ar[col * n + col], di = ai[col * n + col];
    const den = dr * dr + di * di || 1e-300;
    for (let r = col + 1; r < n; r++) {
      const nr = ar[r * n + col], ni = ai[r * n + col];
      const fr = (nr * dr + ni * di) / den, fi = (ni * dr - nr * di) / den;
      if (fr === 0 && fi === 0) continue;
      for (let c = col; c < n; c++) {
        ar[r * n + c] -= fr * ar[col * n + c] - fi * ai[col * n + c];
        ai[r * n + c] -= fr * ai[col * n + c] + fi * ar[col * n + c];
      }
      for (let c = 0; c < m; c++) {
        br[r * m + c] -= fr * br[col * m + c] - fi * bi[col * m + c];
        bi[r * m + c] -= fr * bi[col * m + c] + fi * br[col * m + c];
      }
    }
  }
  const xr = new Float64Array(n * m), xi = new Float64Array(n * m);
  for (let c = 0; c < m; c++) {
    for (let r = n - 1; r >= 0; r--) {
      let sr = br[r * m + c], si = bi[r * m + c];
      for (let k = r + 1; k < n; k++) {
        sr -= ar[r * n + k] * xr[k * m + c] - ai[r * n + k] * xi[k * m + c];
        si -= ar[r * n + k] * xi[k * m + c] + ai[r * n + k] * xr[k * m + c];
      }
      const dr = ar[r * n + r], di = ai[r * n + r];
      const den = dr * dr + di * di || 1e-300;
      xr[r * m + c] = (sr * dr + si * di) / den;
      xi[r * m + c] = (si * dr - sr * di) / den;
    }
  }
  return {xr, xi};
}

// Python: A = R + nv*I ; Wt = solve(A.T, R.T) ; h_mmse = Wt.T @ h_ls
function mmseEstimate(hLs, noiseVar, N, nTaps) {
  const {Rr, Ri} = correlationMatrix(N, nTaps);
  const Atr = new Float64Array(N * N), Ati = new Float64Array(N * N);
  const Rtr = new Float64Array(N * N), Rti = new Float64Array(N * N);
  for (let k = 0; k < N; k++) {
    for (let l = 0; l < N; l++) {
      Atr[k * N + l] = Rr[l * N + k] + (k === l ? noiseVar : 0);
      Ati[k * N + l] = Ri[l * N + k];
      Rtr[k * N + l] = Rr[l * N + k];
      Rti[k * N + l] = Ri[l * N + k];
    }
  }
  const {xr: Wtr, xi: Wti} = cSolve(Atr, Ati, Rtr, Rti, N, N);
  // h = Wt.T @ h_ls  ->  h[k] = sum_l Wt[l,k] * h_ls[l]
  const out = cx(N);
  for (let k = 0; k < N; k++) {
    let sr = 0, si = 0;
    for (let l = 0; l < N; l++) {
      const wr = Wtr[l * N + k], wi = Wti[l * N + k];
      sr += wr * hLs.re[l] - wi * hLs.im[l];
      si += wr * hLs.im[l] + wi * hLs.re[l];
    }
    out.re[k] = sr; out.im[k] = si;
  }
  return out;
}

function equalize(y, h) {
  const n = y.re.length, o = cx(n);
  for (let k = 0; k < n; k++) {
    const dr = h.re[k] + 1e-8, di = h.im[k];
    const den = dr * dr + di * di;
    o.re[k] = (y.re[k] * dr + y.im[k] * di) / den;
    o.im[k] = (y.im[k] * dr - y.re[k] * di) / den;
  }
  return o;
}

function mse(a, b) {
  let s = 0;
  for (let i = 0; i < a.re.length; i++) {
    const dr = a.re[i] - b.re[i], di = a.im[i] - b.im[i];
    s += dr * dr + di * di;
  }
  return s / a.re.length;
}

// ------------------------------------------------------------------ chain ---
function runChain(cfg, bits, hTaps, snrDb, seed, nTaps) {
  const sym = qpskModulate(bits);
  const grid = buildGrid(sym, cfg);
  const txCp = addCP(ifftOrtho(grid), cfg.cp);
  const rx = applyChannelTime(txCp, hTaps);
  const {y: rxN, noiseVar} = awgn(rx, snrDb, makeRng(seed));
  const yGrid = fftOrtho(removeCP(rxN, cfg));
  const hLs = lsEstimate(yGrid, grid, cfg);
  const hMmse = mmseEstimate(hLs, noiseVar, cfg.N, nTaps);
  const hTrue = channelFrequencyResponse(hTaps, cfg.N);

  const eqLs = equalize(yGrid, hLs), eqMm = equalize(yGrid, hMmse);
  const take = (eq) => {
    const d = cx(cfg.dataIndices.length);
    cfg.dataIndices.forEach((k, i) => { d.re[i] = eq.re[k]; d.im[i] = eq.im[k]; });
    return d;
  };
  const berOf = (eq) => {
    const got = qpskDemodulate(take(eq));
    let e = 0;
    for (let i = 0; i < bits.length; i++) if (got[i] !== bits[i]) e++;
    return e / bits.length;
  };
  return {
    noiseVar, hTrue, hLs, hMmse, yGrid,
    eqLs: take(eqLs), eqMmse: take(eqMm),
    mseLs: mse(hLs, hTrue), mseMmse: mse(hMmse, hTrue),
    berLs: berOf(eqLs), berMmse: berOf(eqMm),
  };
}

window.OFDM = {cx, cxFrom, runChain, channelFrequencyResponse, mse,
               fftOrtho, ifftOrtho, fftPlain, makeRng, awgn,
               lsEstimate, mmseEstimate, qpskModulate, qpskDemodulate};
