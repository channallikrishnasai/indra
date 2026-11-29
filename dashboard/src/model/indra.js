// INDRA in the browser: a line-for-line port of indra_model/net.py and risk.py (same operations, same order).
// Reference implementation on the CPU. Weights come from tools/export_browser.py (dashboard/public/model/).
// Every tensor is channel-major Float32Array: index = c * (H * W) + y * W + x.
export const NC = 6, H = 32, W = 36, HW = H * W, PW = W + 2, PH = H + 2;
const CH_IN = 30, WIDTH = 96, GROUPS = 8, RISK_IN = 17;
const LAT = Array.from({ length: H }, (_, i) => 6.5 + i), LON = Array.from({ length: W }, (_, j) => 65.5 + j);

export class Engine {
  constructor(manifest, buf) {
    this.buf = buf;
    this.gpu = null;
    this.t = {};
    for (const [name, m] of Object.entries(manifest)) {
      if (name.startsWith('_')) continue;
      const n = m.shape.reduce((a, b) => a * b, 1);
      this.t[name] = { data: new Float32Array(buf, m.offset * 4, n), shape: m.shape };
    }
    this.width = manifest._meta.width;
    this.qmix = manifest._meta.qmix;
    this.mean = this.t['indra.mean'].data; this.std = this.t['indra.std'].data;
    this.static = this.t['indra.static'].data;            // [2,H,W], already normalised by the export
    this.clim = this.t['indra.clim'].data;                 // [366,6,H,W] transformed (log-rain) space
    this.latlon = this.t['indra.latlon'].data;             // [2,H,W]
    this.alpha = this.t['alpha'].data; this.alphaTp = this.t['alpha_tp'].data; this.climTp = this.t['clim_tp'].data;
    this.qPred = this.t['qmap_pred'].data; this.qObs = this.t['qmap_obs'].data;   // [10,201]
    this.blocks = [0, 1, 2].map(i => ({
      c1w: this.t[`indra.net.blocks.${i}.c1.weight`].data, c1b: this.t[`indra.net.blocks.${i}.c1.bias`].data,
      c2w: this.t[`indra.net.blocks.${i}.c2.weight`].data, c2b: this.t[`indra.net.blocks.${i}.c2.bias`].data,
      gnw: this.t[`indra.net.blocks.${i}.n.weight`].data, gnb: this.t[`indra.net.blocks.${i}.n.bias`].data,
    }));
    this.stemW = this.t['indra.net.stem.weight'].data; this.stemB = this.t['indra.net.stem.bias'].data;
    this.h1w = this.t['indra.net.head.1.weight'].data; this.h1b = this.t['indra.net.head.1.bias'].data;
    this.h3w = this.t['indra.net.head.3.weight'].data; this.h3b = this.t['indra.net.head.3.bias'].data;
    this.rc1w = this.t['risk.c1.weight'].data; this.rc1b = this.t['risk.c1.bias'].data;
    this.rc2w = this.t['risk.c2.weight'].data; this.rc2b = this.t['risk.c2.bias'].data;
    this.rowW = this.t['risk.out.weight'].data; this.rowB = this.t['risk.out.bias'].data;
    // hard limits in normalised space, per channel
    const lo = [233.5, 0, -60, -60, 90000, 0], hi = [332.5, 7, 60, 60, 110000, 90];
    this.lo = lo.map((v, c) => (v - this.mean[c]) / this.std[c]);
    this.hi = hi.map((v, c) => (v - this.mean[c]) / this.std[c]);
  }

  // ----- primitives -------------------------------------------------------------------------
  static gelu(x) {                        // exact GELU: x * Phi(x), erf via Abramowitz-Stegun 7.1.26 (<1.5e-7)
    const z = x / Math.SQRT2, s = z < 0 ? -1 : 1, a = Math.abs(z);
    const t = 1 / (1 + 0.3275911 * a);
    const erf = s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
    return 0.5 * x * (1 + erf);
  }
  static geluArr(a) { for (let i = 0; i < a.length; i++) a[i] = Engine.gelu(a[i]); return a; }

  // 3x3 conv with replicate padding: inp [Cin,H,W] -> [Cout,H,W]. weights [Cout,Cin,3,3].
  static conv3(inp, Cin, w, b, Cout) {
    const P = new Float32Array(Cin * PH * PW);
    for (let c = 0; c < Cin; c++) for (let y = 0; y < PH; y++) {
      const sy = Math.min(H - 1, Math.max(0, y - 1));
      for (let x = 0; x < PW; x++) {
        const sx = Math.min(W - 1, Math.max(0, x - 1));
        P[c * PH * PW + y * PW + x] = inp[c * HW + sy * W + sx];
      }
    }
    const out = new Float32Array(Cout * HW);
    for (let o = 0; o < Cout; o++) {
      const oo = o * HW; out.fill(b[o], oo, oo + HW);
      for (let i = 0; i < Cin; i++) for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
        const wv = w[((o * Cin + i) * 3 + ky) * 3 + kx]; if (wv === 0) continue;
        const pb = i * PH * PW + ky * PW + kx;
        for (let y = 0; y < H; y++) {
          const po = pb + y * PW, oy = oo + y * W;
          for (let x = 0; x < W; x++) out[oy + x] += wv * P[po + x];
        }
      }
    }
    return out;
  }
  static conv1(inp, Cin, w, b, Cout) {
    const out = new Float32Array(Cout * HW);
    for (let o = 0; o < Cout; o++) {
      const oo = o * HW; out.fill(b[o], oo, oo + HW);
      for (let i = 0; i < Cin; i++) { const wv = w[o * Cin + i]; if (wv === 0) continue; const ib = i * HW;
        for (let p = 0; p < HW; p++) out[oo + p] += wv * inp[ib + p]; }
    }
    return out;
  }
  static groupNorm(x, C, gw, gb) {        // GroupNorm(8, C), eps 1e-5, affine
    const out = new Float32Array(C * HW), per = C / GROUPS, n = per * HW;
    for (let g = 0; g < GROUPS; g++) {
      const s0 = g * per * HW; let m = 0, v = 0;
      for (let i = 0; i < n; i++) m += x[s0 + i]; m /= n;
      for (let i = 0; i < n; i++) { const d = x[s0 + i] - m; v += d * d; } v /= n;
      const inv = 1 / Math.sqrt(v + 1e-5);
      for (let c = g * per; c < (g + 1) * per; c++) for (let p = 0; p < HW; p++) {
        out[c * HW + p] = (x[c * HW + p] - m) * inv * gw[c] + gb[c];
      }
    }
    return out;
  }

  // convolution backend: WebGL2 when attached (see gpu.js), otherwise the CPU reference. K is read from the weights.
  useGPU(gpuConv) { this.gpu = gpuConv; }
  convolve(inp, Cin, w, b, Cout) {
    const K = Math.round(Math.sqrt(w.length / (Cout * Cin)));
    if (this.gpu) return this.gpu.run(this.gpu.layer(w, b, Cin, Cout, K), inp);
    return K === 3 ? Engine.conv3(inp, Cin, w, b, Cout) : Engine.conv1(inp, Cin, w, b, Cout);
  }

  // ----- stepper ----------------------------------------------------------------------------
  climAt(doy) {                           // normalised climatology, linear interpolation over day of year
    const fl = Math.floor(doy), d0 = ((fl % 366) + 366) % 366, d1 = (d0 + 1) % 366, f = doy - fl;
    const out = new Float32Array(NC * HW);
    for (let c = 0; c < NC; c++) for (let p = 0; p < HW; p++) {
      const a = this.clim[(d0 * NC + c) * HW + p], b = this.clim[(d1 * NC + c) * HW + p];
      out[c * HW + p] = ((a * (1 - f) + b * f) - this.mean[c]) / this.std[c];
    }
    return out;
  }
  constrain(z) {
    for (let c = 0; c < NC; c++) for (let p = 0; p < HW; p++) {
      const i = c * HW + p; z[i] = Math.max(this.lo[c], Math.min(this.hi[c], z[i]));
    }
    return z;
  }
  step(z0, z1, z2, doyNext) {             // z0 oldest .. z2 newest, each [6,H,W] normalised -> next [6,H,W]
    const f = new Float32Array(CH_IN * HW);
    f.set(z2, 0);
    for (let i = 0; i < NC * HW; i++) f[NC * HW + i] = z2[i] - z1[i];
    for (let i = 0; i < NC * HW; i++) f[2 * NC * HW + i] = z1[i] - z0[i];
    f.set(this.climAt(doyNext), 3 * NC * HW);
    f.set(this.static, 4 * NC * HW);                              // 2 static planes
    const ang = 2 * Math.PI * doyNext / 365;
    f.fill(Math.sin(ang), 4 * NC * HW + 2 * HW, 4 * NC * HW + 3 * HW);
    f.fill(Math.cos(ang), 4 * NC * HW + 3 * HW, 4 * NC * HW + 4 * HW);
    f.set(this.latlon, 4 * NC * HW + 4 * HW);                      // 2 lat/lon planes
    let x = this.convolve(f, CH_IN, this.stemW, this.stemB, WIDTH);
    for (const b of this.blocks) {
      const n = Engine.groupNorm(x, WIDTH, b.gnw, b.gnb);
      const h1 = this.convolve(Engine.geluArr(n), WIDTH, b.c1w, b.c1b, WIDTH);
      const h2 = this.convolve(Engine.geluArr(h1), WIDTH, b.c2w, b.c2b, WIDTH);
      for (let i = 0; i < x.length; i++) x[i] += h2[i];
    }
    let hd = Engine.geluArr(x);
    hd = Engine.geluArr(this.convolve(hd, WIDTH, this.h1w, this.h1b, WIDTH));
    const res = this.convolve(hd, WIDTH, this.h3w, this.h3b, NC);
    const nxt = new Float32Array(NC * HW);
    for (let i = 0; i < NC * HW; i++) nxt[i] = z2[i] + res[i];
    return this.constrain(nxt);
  }
  // z3: [t-2, t-1, t] normalised; returns [steps][6*HW] normalised
  rolloutZ(z3, doyLast, steps) {
    let [a, b, c] = z3; const outs = [];
    for (let k = 0; k < steps; k++) {
      const nx = this.step(a, b, c, doyLast + k + 1); outs.push(nx); a = b; b = c; c = nx;
    }
    return outs;
  }

  // ----- transforms -------------------------------------------------------------------------
  toModel(x) {                            // physical [6,H,W] -> transformed (rain -> log1p), copy
    const y = Float32Array.from(x); for (let p = 0; p < HW; p++) y[HW + p] = Math.log1p(Math.max(y[HW + p], 0)); return y;
  }
  norm(x) { const y = new Float32Array(x.length); for (let c = 0; c < NC; c++) for (let p = 0; p < HW; p++) { const i = c * HW + p; y[i] = (x[i] - this.mean[c]) / this.std[c]; } return y; }
  denorm(z) { const y = new Float32Array(z.length); for (let c = 0; c < NC; c++) for (let p = 0; p < HW; p++) { const i = c * HW + p; y[i] = z[i] * this.std[c] + this.mean[c]; } return y; }
  toPhys(y) {                             // transformed -> physical (rain expm1 of max(.,0)), copy
    const x = Float32Array.from(y); for (let p = 0; p < HW; p++) x[HW + p] = Math.expm1(Math.max(x[HW + p], 0)); return x;
  }
  phys(z) { return this.toPhys(this.denorm(z)); }

  // calibrated: clim + alpha_k (state - clim) per lead, rain shrunk in physical space. Output normalised, constrained.
  calibrated(outZ, doyLast) {
    return outZ.map((zk, k) => {
      const c = this.climAt(doyLast + k + 1), ai = Math.min(k, 13);
      const z = new Float32Array(NC * HW);
      for (let ch = 0; ch < NC; ch++) { const a = this.alpha[ai * NC + ch]; for (let p = 0; p < HW; p++) { const i = ch * HW + p; z[i] = c[i] + a * (zk[i] - c[i]); } }
      const d = doyLast + k + 1, fl = Math.floor(d), d0 = ((fl % 366) + 366) % 366, d1 = (d0 + 1) % 366, f = d - fl;
      for (let p = 0; p < HW; p++) {
        const ct = this.climTp[d0 * HW + p] * (1 - f) + this.climTp[d1 * HW + p] * f;
        const raw = Math.max(Math.expm1(zk[HW + p] * this.std[1] + this.mean[1]), 0);
        const tp = Math.max(ct + this.alphaTp[ai] * (raw - ct), 0);
        z[HW + p] = (Math.log1p(tp) - this.mean[1]) / this.std[1];
      }
      return this.constrain(z);
    });
  }

  // quantile rain map on physical rollout (per step), np.interp semantics (clamped outside the table)
  mapRain(phys) {
    return phys.map((x, k) => {
      const kk = Math.min(k, 9), qp = this.qPred.subarray(kk * 201, kk * 201 + 201), qo = this.qObs.subarray(kk * 201, kk * 201 + 201);
      const y = Float32Array.from(x);
      for (let p = 0; p < HW; p++) {
        const v = Math.max(x[HW + p], 0);
        const m = interp(v, qp, qo);
        y[HW + p] = (1 - this.qmix) * x[HW + p] + this.qmix * m;
      }
      return y;
    });
  }

  // simulate: init [3][6*HW] physical, perturbation [6*HW] physical delta on last day (or null)
  simulate(init, doyLast, steps, pert) {
    const zOf = arr => this.norm(this.toModel(arr));
    const base = [zOf(init[0]), zOf(init[1]), zOf(init[2])];
    const hasPert = pert && pert.some(v => v !== 0);
    if (!hasPert) {
      const raw = this.rolloutZ(base, doyLast, steps);
      const cal = this.calibrated(raw, doyLast);
      return this.mapRain(cal.map(z => this.phys(z)));
    }
    const shocked = init.map(a => Float32Array.from(a));
    for (let i = 0; i < NC * HW; i++) shocked[2][i] += pert[i];
    for (let p = 0; p < HW; p++) { shocked[2][HW + p] = Math.max(shocked[2][HW + p], 0); shocked[2][5 * HW + p] = Math.max(shocked[2][5 * HW + p], 0); }
    const sh = [zOf(shocked[0]), zOf(shocked[1]), zOf(shocked[2])];
    const rawB = this.rolloutZ(base, doyLast, steps), rawS = this.rolloutZ(sh, doyLast, steps);
    const primeP = this.mapRain(this.calibrated(rawB, doyLast).map(z => this.phys(z)));
    const out = primeP.map((pp, k) => {
      const sP = this.phys(rawS[k]), bP = this.phys(rawB[k]), r = new Float32Array(NC * HW);
      for (let i = 0; i < NC * HW; i++) r[i] = pp[i] + (sP[i] - bP[i]);
      return r;
    });
    return out.map(o => this.phys(this.constrain(this.norm(this.toModel(o)))));
  }

  // ----- INDRA-Risk ----------------------------------------------------------------------------
  risk(rollout, doyLast) {                // rollout [steps][6*HW] physical -> probabilities [steps][2*HW]
    const res = [];
    rollout.forEach((r, k) => {
      const z = this.norm(this.toModel(r)), lead = k + 1, doy = doyLast + lead;
      const cl = this.climAt(doy), ang = 2 * Math.PI * doy / 365;
      const f = new Float32Array(RISK_IN * HW);
      f.set(z, 0);
      for (let i = 0; i < NC * HW; i++) f[NC * HW + i] = z[i] - cl[i];
      f.set(this.static, 2 * NC * HW);
      f.fill(lead / 10, 2 * NC * HW + 2 * HW, 2 * NC * HW + 3 * HW);
      f.fill(Math.sin(ang), 2 * NC * HW + 3 * HW, 2 * NC * HW + 4 * HW);
      f.fill(Math.cos(ang), 2 * NC * HW + 4 * HW, 2 * NC * HW + 5 * HW);
      const h1 = Engine.geluArr(this.convolve(f, RISK_IN, this.rc1w, this.rc1b, 48));
      const h2 = Engine.geluArr(this.convolve(h1, 48, this.rc2w, this.rc2b, 48));
      const lg = this.convolve(h2, 48, this.rowW, this.rowB, 2);
      res.push(Float32Array.from(lg, v => 1 / (1 + Math.exp(-v))));
    });
    return res;
  }
}

// np.interp for a single sorted table xp -> fp, clamped at the ends
function interp(x, xp, fp) {
  const n = xp.length;
  if (x <= xp[0]) return fp[0];
  if (x >= xp[n - 1]) return fp[n - 1];
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= x) lo = mid; else hi = mid; }
  const t = (x - xp[lo]) / (xp[hi] - xp[lo]);
  return fp[lo] + t * (fp[hi] - fp[lo]);
}

export { LAT, LON };
