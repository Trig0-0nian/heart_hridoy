/* Hridoy core: the same signal processing and CNN as src/hridoy (Python), in plain JavaScript,
   so the demo runs fully in the browser with no server. scripts/06_parity_check.py checks that
   this file and the Python code give the same scores on held-out recordings. */
(function (root) {
  "use strict";
  const C = {
    SR: 4000, N_FFT: 256, HOP: 80, F_LO: 2, F_HI: 50, EPS: 1e-10,
    WIN_FRAMES: 197, WIN_HOP: 100, QI_LO: 2, QI_HI: 11, QI_MIN_LAG: 14, QI_MAX_LAG: 75,
  };
  const N = C.N_FFT, NB = C.F_HI - C.F_LO, NH = N / 2 + 1;

  // ---- FFT tables (radix-2, N = 256) ----
  const HANN = new Float64Array(N), COS = new Float64Array(N / 2), SIN = new Float64Array(N / 2);
  const REV = new Uint16Array(N);
  for (let i = 0; i < N; i++) HANN[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N);
  for (let i = 0; i < N / 2; i++) { COS[i] = Math.cos((2 * Math.PI * i) / N); SIN[i] = -Math.sin((2 * Math.PI * i) / N); }
  for (let i = 0, bits = Math.log2(N); i < N; i++) {
    let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); REV[i] = r;
  }
  const re = new Float64Array(N), im = new Float64Array(N);

  function fftPower(x, start, mean, out, outOff) {
    for (let i = 0; i < N; i++) { const j = REV[i]; re[j] = (x[start + i] - mean) * HANN[i]; im[j] = 0; }
    for (let size = 2; size <= N; size <<= 1) {
      const half = size >> 1, step = N / size;
      for (let s = 0; s < N; s += size) {
        for (let k = 0; k < half; k++) {
          const tr = COS[k * step], ti = SIN[k * step];
          const a = s + k, b = a + half;
          const xr = re[b] * tr - im[b] * ti, xi = re[b] * ti + im[b] * tr;
          re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
        }
      }
    }
    for (let k = 0; k < NH; k++) out[outOff + k] = re[k] * re[k] + im[k] * im[k];
  }

  /** Power spectrum of every 64 ms frame. Returns {P (frames x 129), n}. */
  function powerFrames(x) {
    let mean = 0; for (let i = 0; i < x.length; i++) mean += x[i]; mean /= x.length || 1;
    let src = x;
    if (x.length < N) { src = new Float64Array(N); src.set(x); }
    const n = x.length >= N ? 1 + Math.floor((x.length - N) / C.HOP) : 1;
    const P = new Float64Array(n * NH);
    if (x.length < N) { // match numpy: pad AFTER removing the mean
      const tmp = new Float64Array(N); for (let i = 0; i < x.length; i++) tmp[i] = x[i] - mean;
      fftPower(tmp, 0, 0, P, 0);
    } else {
      for (let f = 0; f < n; f++) fftPower(src, f * C.HOP, mean, P, f * NH);
    }
    return { P, n };
  }

  /** Log power 31-766 Hz, standardised per recording. Returns {S (bins x frames, row-major), n}. */
  function logSpec(pf) {
    const { P, n } = pf, S = new Float32Array(NB * n);
    let sum = 0;
    const tmp = new Float64Array(NB * n);
    for (let f = 0; f < n; f++) for (let b = 0; b < NB; b++) {
      const v = Math.log10(P[f * NH + C.F_LO + b] + C.EPS); tmp[b * n + f] = v; sum += v;
    }
    const mu = sum / tmp.length; let ss = 0;
    for (let i = 0; i < tmp.length; i++) ss += (tmp[i] - mu) ** 2;
    const sd = Math.sqrt(ss / tmp.length) + 1e-6;
    for (let i = 0; i < tmp.length; i++) S[i] = (tmp[i] - mu) / sd;
    return { S, n };
  }

  /** 0..1: how strongly the 31-156 Hz energy repeats at a heart-rate period. */
  function quality(pf) {
    const { P, n } = pf, e = new Float64Array(n);
    let mean = 0;
    for (let f = 0; f < n; f++) {
      let s = 0; for (let b = C.QI_LO; b < C.QI_HI; b++) s += P[f * NH + b];
      e[f] = Math.log10(s + C.EPS); mean += e[f];
    }
    mean /= n || 1;
    let denom = 0; for (let f = 0; f < n; f++) { e[f] -= mean; denom += e[f] * e[f]; }
    if (denom <= 0 || n <= C.QI_MAX_LAG + 1) return 0;
    let best = 0;
    for (let k = C.QI_MIN_LAG; k <= C.QI_MAX_LAG; k++) {
      let r = 0; for (let t = 0; t + k < n; t++) r += e[t] * e[t + k];
      best = Math.max(best, r / denom);
    }
    return best;
  }

  /** Overlapping 4 s windows (bins x 197). Short recordings are zero-padded. */
  function windows(spec) {
    const { S, n } = spec, W = C.WIN_FRAMES, out = [];
    if (n < W) {
      const w = new Float32Array(NB * W);
      for (let b = 0; b < NB; b++) for (let f = 0; f < n; f++) w[b * W + f] = S[b * n + f];
      out.push({ data: w, start: 0 }); return out;
    }
    for (let s = 0; s + W <= n; s += C.WIN_HOP) {
      const w = new Float32Array(NB * W);
      for (let b = 0; b < NB; b++) w.set(S.subarray(b * n + s, b * n + s + W), b * W);
      out.push({ data: w, start: s });
    }
    return out;
  }

  // ---- CNN (BatchNorm already folded into each conv by scripts/05_export_web.py) ----
  function b64f32(s) {
    const bin = typeof atob === "function" ? atob(s) : Buffer.from(s, "base64").toString("binary");
    const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(u8.buffer);
  }
  function loadModel(m) {
    return { convs: m.convs.map(c => ({ cin: c.cin, cout: c.cout, w: b64f32(c.w), b: b64f32(c.b), pool: c.pool })),
             hw: b64f32(m.head.w), hb: b64f32(m.head.b)[0] };
  }
  function conv3x3Relu(x, cin, H, W, w, b, cout) {
    const y = new Float32Array(cout * H * W);
    for (let o = 0; o < cout; o++) {
      const yo = o * H * W;
      for (let i = 0; i < H * W; i++) y[yo + i] = b[o];
      for (let c = 0; c < cin; c++) {
        const xc = c * H * W, wb = (o * cin + c) * 9;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const k = w[wb + (dy + 1) * 3 + (dx + 1)];
          if (k === 0) continue;
          const y0 = Math.max(0, -dy), y1 = Math.min(H, H - dy), x0 = Math.max(0, -dx), x1 = Math.min(W, W - dx);
          for (let r = y0; r < y1; r++) {
            const yr = yo + r * W, xr = xc + (r + dy) * W + dx;
            for (let q = x0; q < x1; q++) y[yr + q] += k * x[xr + q];
          }
        }
      }
      for (let i = 0; i < H * W; i++) if (y[yo + i] < 0) y[yo + i] = 0;
    }
    return y;
  }
  function maxPool2(x, c, H, W) {
    const h = Math.floor(H / 2), w = Math.floor(W / 2), y = new Float32Array(c * h * w);
    for (let k = 0; k < c; k++) for (let r = 0; r < h; r++) for (let q = 0; q < w; q++) {
      const a = k * H * W + 2 * r * W + 2 * q;
      y[k * h * w + r * w + q] = Math.max(x[a], x[a + 1], x[a + W], x[a + W + 1]);
    }
    return { y, h, w };
  }
  function forwardFull(model, win) {
    let x = win, H = NB, W = C.WIN_FRAMES, ch = 1;
    for (const c of model.convs) {
      x = conv3x3Relu(x, ch, H, W, c.w, c.b, c.cout); ch = c.cout;
      if (c.pool) { const p = maxPool2(x, ch, H, W); x = p.y; H = p.h; W = p.w; }
    }
    const gap = new Float64Array(ch); let z = model.hb;
    for (let k = 0; k < ch; k++) {
      let s = 0; for (let i = 0; i < H * W; i++) s += x[k * H * W + i];
      gap[k] = s / (H * W); z += model.hw[k] * gap[k];
    }
    // class activation map: sum_k w_k * A_k, positive part (exact for global-average-pool + linear head)
    const cam = new Float64Array(H * W);
    for (let k = 0; k < ch; k++) { const w = model.hw[k]; for (let i = 0; i < H * W; i++) cam[i] += w * x[k * H * W + i]; }
    for (let i = 0; i < H * W; i++) if (cam[i] < 0) cam[i] = 0;
    return { p: 1 / (1 + Math.exp(-z)), gap, cam, H, W };
  }
  function forward(model, win) { return forwardFull(model, win).p; }

  // ---- pre-model signal checks (same as src/hridoy/gate.py) ----
  function sosfilt(sos, x) {
    let y = Float64Array.from(x);
    for (const [b0, b1, b2, a0, a1, a2] of sos) {
      let z1 = 0, z2 = 0; const out = new Float64Array(y.length);
      for (let i = 0; i < y.length; i++) { const v = y[i], o = b0 * v + z1; z1 = b1 * v - a1 * o + z2; z2 = b2 * v - a2 * o; out[i] = o; }
      y = out;
    }
    return y;
  }
  function percentile(a, q) {
    const s = Float64Array.from(a).sort(), pos = q / 100 * (s.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, s.length - 1);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }
  function signalChecks(x, sos) {
    let mean = 0; for (let i = 0; i < x.length; i++) mean += x[i]; mean /= x.length;
    const xc = new Float64Array(x.length); let peak = 0, ex = 0;
    for (let i = 0; i < x.length; i++) { xc[i] = x[i] - mean; peak = Math.max(peak, Math.abs(xc[i])); ex += xc[i] * xc[i]; }
    peak += 1e-12; let nclip = 0; for (let i = 0; i < xc.length; i++) if (Math.abs(xc[i]) >= 0.99 * peak) nclip++;
    const y = sosfilt(sos, xc); let ey = 0; for (let i = 0; i < y.length; i++) ey += y[i] * y[i];
    const n = Math.floor(y.length / C.HOP), e = new Float64Array(n);
    for (let f = 0; f < n; f++) { let s = 0; for (let i = 0; i < C.HOP; i++) { const v = y[f * C.HOP + i]; s += v * v; } e[f] = s / C.HOP + 1e-20; }
    return { clip_rate: nclip / xc.length, band_ratio: ey / (ex + 1e-20), snr_db: 10 * Math.log10(percentile(e, 95) / percentile(e, 20)) };
  }
  function siteStatus(ck, quality, th) {
    if (ck.clip_rate > th.clip_max) return [false, "clipped"];
    if (ck.snr_db < th.snr_min) return [false, "too_noisy"];
    if (ck.band_ratio < th.band_min) return [false, "weak_heart_sound"];
    if (quality < th.quality_min) return [false, "no_steady_beat"];
    return [true, "ok"];
  }
  function mahalanobis(e, ood) {
    const d = e.map((v, i) => v - ood.mean[i]); let s = 0;
    for (let i = 0; i < d.length; i++) { let r = 0; const row = ood.precision[i]; for (let j = 0; j < d.length; j++) r += row[j] * d[j]; s += d[i] * r; }
    return Math.sqrt(Math.max(0, s));
  }

  // ---- heart-cycle segmentation (same as src/hridoy/segment.py) ----
  function segmentCycle(spec, seg) {
    const { S, n } = spec, K = 3, F = NB * (2 * K + 1), W = seg.W, b = seg.b, lp = new Float64Array(n * 4);
    for (let t = 0; t < n; t++) {
      const z = [b[0], b[1], b[2], b[3]];
      for (let c = 0; c <= 2 * K; c++) { const tt = Math.min(n - 1, Math.max(0, t + c - K));
        for (let q = 0; q < NB; q++) { const v = S[q * n + tt], row = W[c * NB + q]; z[0] += v * row[0]; z[1] += v * row[1]; z[2] += v * row[2]; z[3] += v * row[3]; } }
      const m = Math.max(...z); let se = 0; for (let k = 0; k < 4; k++) se += Math.exp(z[k] - m);
      for (let k = 0; k < 4; k++) lp[t * 4 + k] = z[k] - m - Math.log(se) - seg.log_prior[k];
    }
    let d = [lp[0], lp[1], lp[2], lp[3]]; const back = new Int8Array(n * 4);
    for (let t = 1; t < n; t++) {
      const nd = [0, 0, 0, 0];
      for (let k = 0; k < 4; k++) { const stay = d[k] + seg.log_stay[k], prev = (k + 3) % 4, move = d[prev] + seg.log_move[prev];
        back[t * 4 + k] = stay >= move ? 0 : 1; nd[k] = Math.max(stay, move) + lp[t * 4 + k]; }
      d = nd;
    }
    const path = new Int8Array(n); let best = 0; for (let k = 1; k < 4; k++) if (d[k] > d[best]) best = k; path[n - 1] = best;
    for (let t = n - 1; t > 0; t--) path[t - 1] = back[t * 4 + path[t]] === 0 ? path[t] : (path[t] + 3) % 4;
    return path;
  }
  function heartRate(path) {
    const on = []; for (let t = 0; t < path.length; t++) { const prev = path[(t - 1 + path.length) % path.length]; if (path[t] === 0 && prev === 3) on.push(t); }
    if (on.length < 3) return null;
    const iv = []; for (let i = 1; i < on.length; i++) iv.push((on[i] - on[i - 1]) * C.HOP / C.SR);
    iv.sort((a, b) => a - b); const m = iv.length % 2 ? iv[(iv.length - 1) / 2] : (iv[iv.length / 2 - 1] + iv[iv.length / 2]) / 2;
    return 60 / m;
  }

  /** Everything for one recording: spectrogram, quality, per-window murmur probability, mean score. */
  function analyse(model, x, safety) {
    const pf = powerFrames(x), spec = logSpec(pf), q = quality(pf);
    const wins = windows(spec), outs = wins.map(w => forwardFull(model, w.data));
    const probs = outs.map(o => o.p), score = probs.reduce((a, b) => a + b, 0) / probs.length;
    const a = { spec, quality: q, probs, starts: wins.map(w => w.start), score };
    if (safety) Object.assign(a, extras(spec, x, q, outs, a.starts, safety));
    return a;
  }
  function extras(spec, x, q, outs, starts, safety) {
    const n = spec.n, emb = new Array(outs[0].gap.length).fill(0);
    outs.forEach(o => o.gap.forEach((v, i) => { emb[i] += v / outs.length; }));
    const cam = new Float64Array(NB * n), cnt = new Float64Array(n);
    outs.forEach((o, w) => { const s0 = starts[w];
      for (let fi = 0; fi < o.H; fi++) for (let tj = 0; tj < o.W; tj++) { const v = o.cam[fi * o.W + tj];
        for (let bb = 0; bb < 8; bb++) for (let ff = 0; ff < 8; ff++) { const t = s0 + tj * 8 + ff; if (t < n) cam[(fi * 8 + bb) * n + t] += v; } }
      for (let t = s0; t < Math.min(n, s0 + o.W * 8); t++) cnt[t]++; });
    for (let b = 0; b < NB; b++) for (let t = 0; t < n; t++) cam[b * n + t] /= Math.max(cnt[t], 1);
    const checks = signalChecks(x, safety.sos), [usable, reason] = siteStatus(checks, q, safety.gate);
    const oodDist = mahalanobis(emb, safety.ood), path = segmentCycle(spec, safety.seg);
    return { emb, cam, checks, usable, reason, oodDist, ood: oodDist > safety.ood.threshold, path, hr: heartRate(path) };
  }

  /** Version-2 child rule (scripts/13_safety_layer.py): returns {d, why, best, ...}. */
  function decideChild(list, rule, safety) {
    const usable = list.filter(s => s.a.usable), all = list;
    const best = usable.length ? usable.reduce((p, c) => (c.a.score > p.a.score ? c : p)) : null;
    const loud = all.reduce((p, c) => (c.a.score > p.a.score ? c : p));
    const flags = { borderline: false, ood: all.some(s => s.a.ood) };
    if (best && best.a.score >= rule.tau) return { d: "Refer", why: "murmur", site: best, flags };
    if (usable.length < safety.min_sites) return { d: "Re-record", why: "few_sites", site: loud, flags, bad: all.filter(s => !s.a.usable) };
    const noisyHigh = all.find(s => !s.a.usable && s.a.score >= rule.tau);
    if (noisyHigh) return { d: "Re-record", why: "noisy_high", site: noisyHigh, flags, bad: [noisyHigh] };
    if (safety.keep_v1_quality && Math.max(...all.map(s => s.a.quality)) < safety.q_gate) return { d: "Re-record", why: "no_beat", site: loud, flags };
    flags.borderline = best.a.score >= safety.tau_borderline;
    return { d: "No murmur found", why: "clear", site: best, flags };
  }

  function decide(childScore, childQuality, rule) {
    if (childScore >= rule.tau) return "Refer";
    if (childQuality < rule.q_gate) return "Re-record";
    return "No murmur found";
  }

  const api = { C, powerFrames, logSpec, quality, windows, loadModel, forward, forwardFull, analyse, extras, decide, decideChild,
                signalChecks, siteStatus, mahalanobis, segmentCycle, heartRate, sosfilt, percentile, b64f32 };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Hridoy = api;
})(typeof window !== "undefined" ? window : globalThis);
