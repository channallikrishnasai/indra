// In-browser stand-in for the serve.py endpoints. Same routes, same JSON shapes and the same rounding as serve.py,
// so the dashboard code does not change: main.js sends every request to browserPost() when VITE_ENGINE=browser.
import { Engine, NC, H, W, HW } from './indra.js';
import { GPUConv } from './gpu.js';

const NCHW = NC * HW;
let ready = null, E = null;

export function engine() {
  if (!ready) ready = (async () => {
    const man = await (await fetch('/model/manifest.json')).json();
    const buf = await (await fetch('/model/weights.bin')).arrayBuffer();
    E = new Engine(man, buf);
    try { E.useGPU(new GPUConv(document.createElement('canvas'), W, H)); }
    catch (e) { console.warn('WebGL2 unavailable, running the CPU reference:', e.message); }
    return E;
  })();
  return ready;
}

// doy_from_sincos: 0-based day of year of the last input day, positive modulus like Python's %
const doyFrom = (s, c) => ((Math.atan2(s, c) / (2 * Math.PI) * 365) % 365 + 365) % 365;
const roundHalfEven = x => { const r = Math.round(x), d = Math.abs(x % 1); return d === 0.5 && r % 2 !== 0 ? r - 1 : r; };
const toFlat = x => (x && x.b64) ? new Float32Array(Uint8Array.from(atob(x.b64), ch => ch.charCodeAt(0)).buffer) : Float32Array.from(x.flat(Infinity));
const nest = (flat, dec, ...shape) => {
  const m = 10 ** dec, rec = (off, d) => {
    const stride = shape.slice(d + 1).reduce((a, b) => a * b, 1);
    if (d === shape.length - 1) return Array.from(flat.subarray(off, off + shape[d]), v => Math.round(v * m) / m);
    return Array.from({ length: shape[d] }, (_, k) => rec(off + k * stride, d + 1));
  };
  return rec(0, 0);
};

async function simulate(body) {
  const e = await engine(), t0 = performance.now();
  const init = toFlat(body.init_states);
  const pert = body.perturbation == null ? null : toFlat(body.perturbation);
  const steps = Math.max(1, Math.min(60, Math.trunc(body.steps ?? 10)));
  const [s, c] = body.doy_sincos.map(Number);
  const roll = e.simulate([0, 1, 2].map(k => init.subarray(k * NCHW, (k + 1) * NCHW)), doyFrom(s, c), steps, pert);
  return { rollout: roll.map(r => nest(r, 4, NC, H, W)), inference_ms: performance.now() - t0 };
}

async function climatology(body) {
  const e = await engine();
  const [s, c] = body.doy_sincos.map(Number), d = doyFrom(s, c);
  const steps = Math.max(1, Math.min(60, Math.trunc(body.steps ?? 10)));
  const out = [];
  for (let k = 1; k <= steps; k++) {
    const day = ((roundHalfEven(d + k) % 366) + 366) % 366, cl = new Float32Array(NCHW);
    for (let ch = 0; ch < NC; ch++) for (let p = 0; p < HW; p++) {
      const v = e.clim[(day * NC + ch) * HW + p];
      cl[ch * HW + p] = ch === 1 ? e.climTp[day * HW + p] : v;   // rain: the true mean (clim_tp), not the log-space value
    }
    // non-rain channels are stored in the physical space already (only rain is log1p in the table)
    out.push(nest(cl, 3, NC, H, W));
  }
  return { clim: out };
}

async function risk(body) {
  const e = await engine();
  const flat = toFlat(body.rollout), steps = flat.length / NCHW;
  const roll = Array.from({ length: steps }, (_, k) => flat.subarray(k * NCHW, (k + 1) * NCHW));
  const [s, c] = body.doy_sincos.map(Number);
  return { risk: e.risk(roll, doyFrom(s, c)).map(p => nest(p, 4, 2, H, W)) };
}

async function staticFields() {
  const e = await engine(), s = e.static.subarray(0, HW);
  let mn = Infinity, mx = -Infinity;
  for (const v of s) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const mid = (mn + mx) / 2, land = Float32Array.from(s, v => (v > mid ? 1 : 0));
  return { land: nest(land, 0, H, W), lat: Array.from({ length: H }, (_, i) => 6.5 + i), lon: Array.from({ length: W }, (_, j) => 65.5 + j) };
}

export async function browserPost(path, body) {
  switch (path) {
    case '/health': await engine(); return { status: 'ready', model_name: 'INDRA-v1 (residual CNN)' };
    case '/simulate': return simulate(body ?? {});
    case '/climatology': return climatology(body ?? {});
    case '/risk': return risk(body ?? {});
    case '/static': return staticFields();
    default: throw new Error(`no in-browser endpoint for ${path}`);
  }
}
