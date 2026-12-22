// Closed-form diffusion in the browser. No network and no training: at every noise level the
// best possible denoiser is a weighted average of the collection itself, so each pixel's weights
// say exactly which works it is made of.
//
//   D(x)[p] = sum_i w_i(p) * work_i[p]      w_i(p) = softmax_i( -|x - work_i|^2 over a window at p / 2 sigma^2 )
//
// The window shrinks with the noise. After Kamb & Ganguli (2025) and Lukoianov et al. (2025).

export const STEPS = 40;
const SMAX = 80, SMIN = 0.03, RHO = 7, CHUNK = 125, MINR = 5;

export const SIGMAS = Array.from({ length: STEPS }, (_, i) =>
  (SMAX ** (1 / RHO) + i / (STEPS - 1) * (SMIN ** (1 / RHO) - SMAX ** (1 / RHO))) ** RHO).concat(0);

const HEAD = /* wgsl */`
struct P { size: u32, count: u32, r: i32, base: u32, sigma: f32, next: f32, n: u32, first: u32 }
@group(0) @binding(0) var<uniform> p: P;
`;

const ROWS = HEAD + /* wgsl */`
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> tmp: array<f32>;
fn term(o: u32, q: u32) -> f32 {
  let v = unpack4x8unorm(img[o + q]).rgb * 2. - 1.;
  return dot(x[q].rgb, v) - .5 * dot(v, v);
}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let S = p.size; let i = g.x / S; if (i >= p.count) { return; }
  let q = (g.x % S) * S; let o = i * S * S; let n = i32(S);
  if (p.r <= 8) {
    for (var c = 0; c < n; c++) {
      var s = 0.;
      for (var k = max(0, c - p.r); k <= min(n - 1, c + p.r); k++) { s += term(o, q + u32(k)); }
      tmp[o + q + u32(c)] = s;
    }
    return;
  }
  var s = 0.;
  for (var k = 0; k < min(n, p.r); k++) { s += term(o, q + u32(k)); }
  for (var c = 0; c < n; c++) {
    if (c + p.r < n) { s += term(o, q + u32(c + p.r)); }
    if (c - p.r - 1 >= 0) { s -= term(o, q + u32(c - p.r - 1)); }
    tmp[o + q + u32(c)] = s;
  }
}`;

const COLS = HEAD + /* wgsl */`
@group(0) @binding(1) var<storage, read> tmp: array<f32>;
@group(0) @binding(2) var<storage, read> on: array<u32>;
@group(0) @binding(3) var<storage, read_write> score: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let S = p.size; let i = g.x / S; if (i >= p.count) { return; }
  let c = g.x % S; let o = i * S * S + c; let n = i32(S); let d = 1. / (p.sigma * p.sigma);
  if (on[p.base + i] == 0u) { for (var y = 0u; y < S; y++) { score[o + y * S] = -1e30; } return; }
  if (p.r <= 8) {
    for (var y = 0; y < n; y++) {
      var s = 0.;
      for (var k = max(0, y - p.r); k <= min(n - 1, y + p.r); k++) { s += tmp[o + u32(k) * S]; }
      score[o + u32(y) * S] = s * d;
    }
    return;
  }
  var s = 0.;
  for (var k = 0; k < min(n, p.r); k++) { s += tmp[o + u32(k) * S]; }
  for (var y = 0; y < n; y++) {
    if (y + p.r < n) { s += tmp[o + u32(y + p.r) * S]; }
    if (y - p.r - 1 >= 0) { s -= tmp[o + u32(y - p.r - 1) * S]; }
    score[o + u32(y) * S] = s * d;
  }
}`;

const STATE = /* wgsl */`struct T { c: vec3f, s: f32, m: f32, i: u32, a: u32, b: u32 }`;

// Running softmax: exact, and needs only one pass over the collection.
const GATHER = HEAD + STATE + /* wgsl */`
@group(0) @binding(1) var<storage, read> img: array<u32>;
@group(0) @binding(2) var<storage, read> score: array<f32>;
@group(0) @binding(3) var<storage, read_write> st: array<T>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = p.size * p.size; let q = g.x; if (q >= n) { return; }
  var t = st[q];
  if (p.first == 1u) { t.c = vec3f(0.); t.s = 0.; t.m = -1e35; t.i = 0u; }
  for (var i = 0u; i < p.count; i++) {
    let l = score[i * n + q];
    if (l < -1e29 || l < t.m - 30.) { continue; }
    let v = unpack4x8unorm(img[i * n + q]).rgb;
    if (l > t.m) {
      let k = exp(max(t.m - l, -80.)) * f32(t.s > 0.);
      t.c = t.c * k + v; t.s = t.s * k + 1.; t.m = l; t.i = p.base + i;
    } else { let w = exp(l - t.m); t.c += w * v; t.s += w; }
  }
  st[q] = t;
}`;

const SHARE = HEAD + STATE + /* wgsl */`
@group(0) @binding(1) var<storage, read> score: array<f32>;
@group(0) @binding(2) var<storage, read> st: array<T>;
@group(0) @binding(3) var<storage, read_write> rows: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let S = p.size; let i = g.x / S; if (i >= p.count) { return; }
  let y = g.x % S; var a = 0.;
  for (var c = 0u; c < S; c++) {
    let q = y * S + c; let l = score[i * S * S + q] - st[q].m;
    if (l > -30.) { a += exp(l) / st[q].s; }
  }
  rows[(p.base + i) * S + y] = a / f32(S * S);
}`;

const FINISH = HEAD + STATE + /* wgsl */`
@group(0) @binding(1) var<storage, read> st: array<T>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4f>;
@group(0) @binding(3) var<storage, read> rows: array<f32>;
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = p.size * p.size; let q = g.x;
  if (q < n) {
    let c = st[q].c / st[q].s; let d = c * 2. - 1.;
    x[q] = vec4f(x[q].rgb + (p.next - p.sigma) * (x[q].rgb - d) / p.sigma, 0.);
    out[q] = pack4x8unorm(vec4f(c, 1.)); out[n + q] = st[q].i;
  }
  if (q < p.n) {
    var a = 0.; for (var y = 0u; y < p.size; y++) { a += rows[q * p.size + y]; }
    out[2u * n + q] = bitcast<u32>(a);
  }
}`;

export function gaussian(size, seed) {
  let a = (seed * 2654435761) >>> 0 || 1;
  const rnd = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const out = new Float32Array(size * size * 3);
  for (let i = 0; i < out.length; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - rnd())), t = 2 * Math.PI * rnd();
    out[i] = r * Math.cos(t); if (i + 1 < out.length) out[i + 1] = r * Math.sin(t);
  }
  return out;
}

export class Engine {
  static async create(size, n) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    const e = new Engine(); Object.assign(e, { device, size, n, px: size * size, run: 0 });
    const B = GPUBufferUsage, buf = (bytes, usage = B.STORAGE | B.COPY_DST | B.COPY_SRC) => device.createBuffer({ size: bytes, usage });
    const px = e.px, pipe = code => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    const [rows, cols, gather, share, finish] = [ROWS, COLS, GATHER, SHARE, FINISH].map(pipe);
    e.x = buf(px * 16); e.on = buf(n * 4); const st = buf(px * 32), tmp = buf(CHUNK * px * 4), sums = buf(n * size * 4);
    e.out = buf((2 * px + n) * 4);
    const bind = (pl, ...b) => ({ pl, g: device.createBindGroup({ layout: pl.getBindGroupLayout(0), entries: b.map((buffer, binding) => ({ binding, resource: { buffer } })) }) });
    e.chunks = [];
    for (let base = 0; base < n; base += CHUNK) {
      const count = Math.min(CHUNK, n - base), u = buf(32, B.UNIFORM | B.COPY_DST), img = buf(CHUNK * px * 4), score = buf(CHUNK * px * 4);
      e.chunks.push({ base, count, u, img, rows: bind(rows, u, img, e.x, tmp), cols: bind(cols, u, tmp, e.on, score), gather: bind(gather, u, img, score, st), share: bind(share, u, score, st, sums) });
    }
    e.finish = bind(finish, e.chunks[0].u, st, e.x, sums, e.out);
    e.lost = device.lost;
    return e;
  }

  // sheet: ImageData of 10 x 10 tiles, first = index of its first work
  load(sheet, first) {
    const { size, px, n } = this, src = new Uint32Array(sheet.data.buffer), t = new Uint32Array(px);
    for (let k = 0; k < 100 && first + k < n; k++) {
      const ox = k % 10 * size, oy = Math.floor(k / 10) * size;
      for (let y = 0; y < size; y++) t.set(src.subarray((oy + y) * sheet.width + ox, (oy + y) * sheet.width + ox + size), y * size);
      const c = this.chunks[Math.floor((first + k) / CHUNK)];
      this.device.queue.writeBuffer(c.img, (first + k - c.base) * px * 4, t);
    }
  }

  async step(sigma, next, r) {
    const { device, size, px, n } = this;
    for (const c of this.chunks) {
      const u = new ArrayBuffer(32), d = new DataView(u);
      [size, c.count, r, c.base].forEach((v, i) => d.setInt32(i * 4, v, true));
      d.setFloat32(16, sigma, true); d.setFloat32(20, next, true); d.setUint32(24, n, true); d.setUint32(28, c.base ? 0 : 1, true);
      device.queue.writeBuffer(c.u, 0, u);
    }
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    const go = ({ pl, g }, count) => { pass.setPipeline(pl); pass.setBindGroup(0, g); pass.dispatchWorkgroups(Math.ceil(count / 64)); };
    for (const c of this.chunks) { go(c.rows, c.count * size); go(c.cols, c.count * size); go(c.gather, px); }
    for (const c of this.chunks) go(c.share, c.count * size);
    go(this.finish, Math.max(px, n)); pass.end();
    const back = this.spare?.pop() ?? device.createBuffer({ size: this.out.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyBufferToBuffer(this.out, 0, back, 0, this.out.size); device.queue.submit([enc.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const a = back.getMappedRange(), res = {
      rgba: new Uint8ClampedArray(a.slice(0, px * 4)), owner: Uint16Array.from(new Uint32Array(a, px * 4, px)), share: new Float32Array(a.slice(px * 8)),
    };
    back.unmap(); (this.spare ??= []).push(back);
    return res;
  }

  setWorks(active) { this.device.queue.writeBuffer(this.on, 0, Uint32Array.from(active)); }

  // One run at a time: a new call makes the old one stop. onStep(i, result) gets each noise level.
  async generate({ active, noise, piece, onStep }) {
    const id = ++this.run; await this.busy; if (id !== this.run) return false;
    let done; this.busy = new Promise(r => done = r);
    try {
      const x = new Float32Array(this.px * 4);
      for (let i = 0; i < this.px; i++) for (let c = 0; c < 3; c++) x[i * 4 + c] = noise[i * 3 + c] * SIGMAS[0];
      this.setWorks(active); this.device.queue.writeBuffer(this.x, 0, x);
      const f = this.size / 256;
      for (let i = 0; i < STEPS; i++) {
        const r = Math.min(this.size, Math.max(Math.round(MINR * f), Math.floor(piece * SIGMAS[i] * f)));
        const res = await this.step(SIGMAS[i], SIGMAS[i + 1], r);
        if (id !== this.run) return false;
        await onStep(i, res);
        if (id !== this.run) return false;
      }
      return true;
    } finally { done(); }
  }

  // Plain average: the same formula with so much noise that every work weighs the same.
  async mean(active) {
    const id = ++this.run; await this.busy; if (id !== this.run) return null;
    let done; this.busy = new Promise(r => done = r);
    try { this.setWorks(active); this.device.queue.writeBuffer(this.x, 0, new Float32Array(this.px * 4)); return await this.step(1e6, 1e6, this.size); } finally { done(); }
  }
}
