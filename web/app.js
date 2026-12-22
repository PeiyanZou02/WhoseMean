import { Engine, STEPS, SIGMAS, gaussian } from './engine.js';
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const SIZE = 256, PX = SIZE * SIZE, calm = matchMedia('(prefers-reduced-motion: reduce)');
const pct = v => v >= .0995 ? Math.round(v * 100) + '%' : v >= .001 ? (v * 100).toFixed(1) + '%' : v > 0 ? '<0.1%' : '0%';
const num = n => n.toLocaleString('en-US'), many = n => `${num(n)} work${n === 1 ? '' : 's'}`;
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids); return e; };

const S = { tab: 'diffusion', out: new Set(), undo: [], seed: 7, frames: [], step: STEPS - 1, group: 'work', order: 'kind', q: '', found: null, sel: null, hot: null, prev: null, borders: false, sd: { group: 'all', from: 'text', seed: 0, live: false } };
let W = [], N = 0, engine, thumbs, sdToken = 0;
const pic = $('#pic').getContext('2d'), mask = $('#mask').getContext('2d');
const active = () => W.map((_, i) => S.out.has(i) ? 0 : 1);
const piece = () => .5 * 14 ** ($('#piece').value / 100);
const frame = () => S.tab === 'average' ? S.mean : S.tab === 'diffusion' ? S.frames[S.step] : null;
const share = () => frame()?.share ?? null;

/* ---------- segmented controls: one Tab stop, arrows move and choose ---------- */
function seg(id, attr, get, set) {
  const box = $(id), bs = [...box.children], key = attr === 'aria-selected' ? 'tab' : 'v';
  const show = () => bs.forEach(b => { const on = b.dataset[key] === String(get()); b.setAttribute(attr, on); b.tabIndex = on ? 0 : -1; });
  bs.forEach(b => b.onclick = () => { set(b.dataset[key]); show(); });
  box.onkeydown = e => {
    const i = bs.indexOf(document.activeElement), d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    const j = d ? (i + d + bs.length) % bs.length : e.key === 'Home' ? 0 : e.key === 'End' ? bs.length - 1 : -1;
    if (j < 0) return; e.preventDefault(); bs[j].click(); bs[j].focus();
  };
  show(); return show;
}

/* ---------- picture ---------- */
function drawPic() {
  const f = S.showPrev ? S.prev : frame(); if (!f) return;
  pic.canvas.width = pic.canvas.height = SIZE; pic.putImageData(new ImageData(f.rgba, SIZE), 0, 0); drawMask();
}
function drawMask() {
  const f = frame(), im = mask.createImageData(SIZE, SIZE), a = im.data, h = S.hot;
  if (f && S.tab === 'diffusion' && !S.showPrev) for (let q = 0; q < PX; q++) {
    const o = f.owner[q];
    if (h && !h.has(o)) a[q * 4 + 3] = 165;
    if (S.borders && ((q % SIZE < SIZE - 1 && f.owner[q + 1] !== o) || (q < PX - SIZE && f.owner[q + SIZE] !== o))) a.set([255, 255, 255, 120], q * 4);
  }
  mask.putImageData(im, 0, 0);
}
const tick = () => new Promise(r => { const t = setTimeout(r, 60); requestAnimationFrame(() => { clearTimeout(t); r(); }); });

async function generate(play = true) {
  if (!engine) return;
  const t0 = performance.now(); let work = 0; S.playing = play;
  const fresh = []; $('#play').textContent = play ? 'Pause' : 'Play';
  const ok = await engine.generate({
    active: active(), noise: S.noise ??= gaussian(SIZE, S.seed), piece: piece(),
    onStep: async (i, r) => {
      r.half = half(r.share); fresh[i] = r; work = performance.now() - t0;
      if (play && !calm.matches) { S.frames = fresh; S.step = i; showStep(i % 4 === 0); await tick(); await tick(); }
    },
  });
  if (!ok) return;
  S.frames = fresh; S.step = STEPS - 1; S.playing = false; $('#play').textContent = 'Play';
  if (!play) $('#info').textContent = `${STEPS} noise levels in ${(work / 1000).toFixed(1)} s on this computer`;
  showStep(true);
}
let timer;
function replay() {
  clearInterval(timer);
  if (S.playing) { S.playing = false; engine.run++; $('#play').textContent = 'Play'; return; }
  if (S.frames.length < STEPS) return generate();
  S.playing = true; $('#play').textContent = 'Pause'; if (S.step >= STEPS - 1) S.step = -1;
  timer = setInterval(() => {
    if (!S.playing || S.step >= STEPS - 1) { clearInterval(timer); S.playing = false; $('#play').textContent = 'Play'; return showStep(true); }
    S.step++; showStep(S.step % 4 === 0);
  }, 60);
}
const half = s => { const a = Float32Array.from(s).sort(); let t = 0, n = 0; for (let i = a.length - 1; i >= 0 && t < .5; i--, n++) t += a[i]; return n; };
function showStep(full) {
  if (S.tab !== 'diffusion' || !S.frames[S.step]) return;
  drawPic(); dirty = true; if (full) ledger();
  $('#step').value = S.step; const h = S.frames[S.step].half;
  $('#step').setAttribute('aria-valuetext', `Step ${S.step + 1} of ${STEPS}, ${many(h)} make half`); $('#stepout').textContent = `Step ${S.step + 1} of ${STEPS}`;
  const y = f => 100 - 100 * Math.log(f.half + 1) / Math.log(N / 2 + 1), pts = S.frames.map((f, i) => `${i / (STEPS - 1) * 100},${y(f)}`);
  $('#curve path').setAttribute('d', `M0,100L${pts.join('L')}L${(S.frames.length - 1) / (STEPS - 1) * 100},100Z`);
}
async function refresh(play = true) {
  clearInterval(timer); S.playing = false; S.hot = null; clearLink();
  $$('.for').forEach(p => p.classList.toggle('on', p.dataset.for === S.tab)); $('#stage').setAttribute('aria-labelledby', 'tab-' + S.tab);
  if (S.tab === 'sd') return drawSD();
  if (!engine) return wait('This view needs WebGPU. Open the studio in a current version of Edge or Chrome.');
  wait('');
  if (S.tab === 'average') { const m = await engine.mean(active()); if (m && S.tab === 'average') { S.mean = m; $('#info').textContent = ''; drawPic(); ledger(); dirty = true; } }
  else await generate(play);
}
function wait(t) { $('#wait').textContent = t; $('#wait').hidden = !t; }

/* ---------- Stable Diffusion ---------- */
async function drawSD() {
  const id = ++sdToken, { group, from, seed } = S.sd; ledger(); drawMask(); dirty = true; $('#info').textContent = '';
  const slow = setTimeout(() => id === sdToken && wait('Drawing'), 300);
  try {
    let r;
    if (group === 'mine') r = await fetch('sd', { method: 'POST', body: JSON.stringify({ works: W.flatMap((_, i) => S.out.has(i) ? [] : [i]), seed, source: from }) });
    else r = await fetch(`data/sd/${group}-${from}-${seed}.webp`);
    if (!r.ok) throw 0;
    const b = await createImageBitmap(await r.blob()); if (id !== sdToken || S.tab !== 'sd') return;
    pic.canvas.width = pic.canvas.height = b.width; pic.drawImage(b, 0, 0); wait('');
  } catch { if (id === sdToken && S.tab === 'sd') wait('This picture could not be drawn. Choose another group or attempt.'); }
  finally { clearTimeout(slow); }
}
async function probe() {
  try { const { state } = await (await fetch('sd')).json(); S.sd.live = state === 'ready'; mine(); if (state === 'loading') setTimeout(probe, 2000); } catch {}
}
function mine() { const o = $('#sdgroup [value=mine]'); o.hidden = !(S.sd.live && S.out.size); if (o.hidden && S.sd.group === 'mine') $('#sdgroup').value = S.sd.group = 'all'; }

/* ---------- shares ---------- */
const nameOf = (i, by) => by === 'work' ? i : W[i][by];
function totals(by) {
  const s = share(), m = new Map(), live = N - S.out.size;
  W.forEach((_, i) => { if (S.out.has(i)) return; const k = nameOf(i, by), t = m.get(k) ?? { k, v: 0, c: 0, ids: [] }; t.v += s ? s[i] : 0; t.c += 1 / live; t.ids.push(i); m.set(k, t); });
  return [...m.values()].sort((a, b) => b.v - a.v || b.c - a.c);
}
function ledger() {
  const s = share(), sd = S.tab === 'sd';
  $('#group').hidden = $('.key').hidden = $('#list').hidden = sd; $('#sdnote').hidden = !sd;
  if (sd) {
    $('#answer').textContent = S.sd.from === 'text' ? 'The model cannot say whose this is.' : 'This is what the model sees in the average.';
    $('#sdnote').textContent = S.sd.from === 'text' ? 'Its input is one average of the museum\'s descriptions, each with the same weight. The picture itself comes from images on the web that Stable Diffusion 1.5 was trained on, and it keeps no record of which ones it used.' : 'Its input is the plain average picture and no words. Whatever it adds comes from its own training images, and it keeps no record of which ones it used.';
    point(null); return;
  }
  if (!s) return;
  const h = half(s);
  $('#answer').textContent = S.tab === 'average' ? `Each of the ${num(N - S.out.size)} works holds ${pct(1 / (N - S.out.size))}.` : h === 1 ? 'One work holds more than half of this picture.' : `${num(h)} works hold half of this picture.`;
  const rows = totals(S.group).slice(0, 60), top = Math.max(...rows.map(r => Math.max(r.v, r.c)));
  $('#list').replaceChildren(...rows.map(r => {
    const name = S.group === 'work' ? W[r.k].title : r.k, b = el('button', { className: 'item', title: name }, el('b', { textContent: name }), el('i', { textContent: pct(r.v) }));
    const m = el('span', { className: 'meter' }), u = el('u'), t = el('s'); u.style.width = r.v / top * 100 + '%'; t.style.left = r.c / top * 100 + '%'; m.append(u, t); b.append(m);
    b.setAttribute('aria-label', `${name}, ${pct(r.v)} of the picture, ${pct(r.c)} of the collection`);
    b.onpointerenter = b.onfocus = () => { if (!S.playing) heat(r.ids); }; b.onpointerleave = b.onblur = () => heat(null);
    b.onclick = () => open(S.group === 'work' ? { i: r.k } : { name, ids: r.ids, v: r.v, c: r.c }); return b;
  }));
  if (S.sel?.i != null && !$('#detail').hidden) $('#detail .share').textContent = shareLine(S.sel.i);
}
const shareLine = i => S.out.has(i) ? 'Left out of the picture.' : share() ? `${pct(share()[i])} of this picture.` : '';
function heat(ids) { S.hot = ids ? new Set(ids) : null; drawMask(); dirty = true; }
const thumb = i => { const d = el('div', { className: 'th' }); d.style.backgroundPosition = `${-(i % 40) * 64}px ${-Math.floor(i / 40) * 64}px`; return d; };
function point(i) {
  const p = $('#point'); p.className = i == null ? 'none' : '';
  if (i == null) { p.textContent = S.tab === 'diffusion' ? 'Point at the picture to see whose it is.' : 'Point at a work to see what it is.'; return; }
  const v = share(); p.replaceChildren(thumb(i), el('div', {}, el('div', { className: 'name', textContent: W[i].title }), el('div', { className: 'by' }, el('span', { textContent: W[i].artist }), el('b', { textContent: v && !S.out.has(i) ? pct(v[i]) : '' }))));
}

/* ---------- detail ---------- */
let from;
function open(d) {
  from = document.activeElement; S.sel = d; const box = $('#detail'); const before = document.activeElement; if (before instanceof HTMLElement) before.blur(); $('#listview').hidden = true; box.hidden = false;
  const back = el('button', { textContent: 'Back', title: 'Back (Esc)', onclick: close }), acts = el('div', { className: 'acts' }, back);
  if (d.i != null) {
    const w = W[d.i], out = S.out.has(d.i);
    acts.append(el('button', { textContent: out ? 'Put back' : 'Leave out', className: 'main', onclick: () => change([d.i], !out) }));
    const im = el('img', { alt: '', src: `${w.iiif}/full/!600,600/0/default.jpg` }); im.onerror = () => im.replaceWith(thumb(d.i));
    box.replaceChildren(acts, im, el('h2', { textContent: w.title }), el('p', { textContent: [w.artist, w.date].filter(Boolean).join(', ') }), el('div', { className: 'share', textContent: shareLine(d.i) }),
      el('p', { textContent: w.medium }), el('p', { textContent: w.credit }), el('p', { textContent: w.text }), el('a', { href: `https://www.nga.gov/artworks/${w.id}`, target: '_blank', rel: 'noopener', textContent: 'Open at the National Gallery of Art' }));
    heat([d.i]);
  } else {
    acts.append(el('button', { textContent: 'Leave out', className: 'main', onclick: () => change(d.ids, true) }), el('button', { textContent: 'Keep only', onclick: () => keep(d.ids) }));
    box.replaceChildren(acts, el('h2', { textContent: d.name }), el('p', { textContent: `${many(d.ids.length)}, ${pct(d.c)} of the collection and ${pct(d.v)} of this picture.` })); heat(d.ids);
  }
  back.focus({ preventScroll: true });
}
function close() { if ($('#detail').hidden) return false; $('#detail').hidden = true; $('#listview').hidden = false; S.sel = null; heat(null); ledger(); (from?.isConnected ? from : $('#field')).focus(); return true; }

/* ---------- leaving works out ---------- */
function commit(next, text) {
  if (N - next.size < 2) return toast('At least two works must stay in.', false);
  S.undo.push(S.out); if (S.tab === 'diffusion' && S.frames[STEPS - 1]) S.prev = S.frames[STEPS - 1];
  S.out = next; changed(); toast(text, true);
}
function changed() {
  const left = N - S.out.size; $('#count').textContent = S.out.size ? `${num(left)} of ${num(N)} works in the picture` : `${num(N)} works in the picture`;
  $('#reset').hidden = !S.out.size; $('#undo').disabled = !S.undo.length; $('#before').disabled = !S.prev; mine();
  if (S.tab === 'sd' && S.sd.live && S.out.size) $('#sdgroup').value = S.sd.group = 'mine';
  if (!$('#detail').hidden) close(); dirty = true; refresh();
}
const change = (ids, out) => { const n = new Set(S.out); ids.forEach(i => out ? n.add(i) : n.delete(i)); commit(n, `${many(ids.length)} ${out ? 'left out' : 'put back'}.`); };
const keep = ids => { const k = new Set(ids); commit(new Set(W.keys().filter(i => !k.has(i))), `Kept ${many(ids.length)}.`); };
function undo() { if (!S.undo.length) return; S.out = S.undo.pop(); S.prev = S.frames[STEPS - 1] ?? null; $('#toast').hidden = true; changed(); }
let gone;
function toast(t, can) { const b = $('#toast'); b.hidden = false; b.firstElementChild.textContent = t; b.lastElementChild.hidden = !can; clearTimeout(gone); const go = () => gone = setTimeout(() => b.hidden = true, 5000); b.onpointerenter = () => clearTimeout(gone); b.onpointerleave = go; go(); }

/* ---------- collection ---------- */
const field = $('#field'), g = field.getContext('2d'); let dirty = true, fw = 0, fh = 0, pos = [], labels = [], cur = -1, yaw = .6, pitch = .35, T = 16;
function buckets() {
  const by = S.order, all = [...W.keys()], key = i => by === 'date' ? (W[i].year ? Math.floor(W[i].year / 100) + 1 : 0) : W[i][by], m = new Map();
  all.forEach(i => { const k = key(i); m.has(k) ? m.get(k).push(i) : m.set(k, [i]); });
  let b = [...m]; b.sort((x, y) => by === 'date' ? (x[0] || 99) - (y[0] || 99) : y[1].length - x[1].length);
  if (by === 'donor') b = [...b.slice(0, 5), [`${b.length - 5} other donors`, b.slice(5).flatMap(x => x[1])]];
  const nth = c => c + (c === 21 ? 'st' : 'th');
  return b.map(([k, ids]) => [by === 'date' ? (k ? `${nth(k)} century` : 'No date recorded') : by === 'kind' ? k + 's' : k, ids.sort((a, c) => (W[a].year ?? 9999) - (W[c].year ?? 9999))]);
}
function layout(jump) {
  const r = $('#fieldbox').getBoundingClientRect(), d = devicePixelRatio; if (!r.width || !N) return;
  fw = r.width; fh = r.height; field.width = fw * d; field.height = fh * d; labels = [];
  if (S.order === 'space') { project(jump); return; }
  const b = buckets(); let t = 60, c;
  for (; t > 5; t -= .25) { c = Math.floor(fw / t); if (b.reduce((s, x) => s + 24 + Math.ceil(x[1].length / c) * t + 6, 0) <= fh) break; }
  T = t; let y = 0;
  b.forEach(([k, ids]) => { labels.push([`${k}`, num(ids.length), y + 14]); y += 24; ids.forEach((i, n) => aim(i, n % c * t, y + Math.floor(n / c) * t, t - 1, 0, jump)); y += Math.ceil(ids.length / c) * t + 6; });
  dirty = true;
}
function aim(i, x, y, s, z, jump) { const p = pos[i] ??= { x, y, s }; p.tx = x; p.ty = y; p.ts = s; p.z = z; if (jump || calm.matches) Object.assign(p, { x, y, s }); }
function spin(a, b, c) { const x = a * Math.cos(yaw) - c * Math.sin(yaw), z = a * Math.sin(yaw) + c * Math.cos(yaw), y = b * Math.cos(pitch) - z * Math.sin(pitch), w = b * Math.sin(pitch) + z * Math.cos(pitch), k = 3.2 / (3.2 - w), u = Math.min(fw, fh) * .36; return [fw / 2 + x * k * u, fh / 2 - y * k * u, k, w]; }
function project(jump) {
  T = Math.max(12, Math.min(fw, fh) / 30);
  W.forEach((w, i) => { const [x, y, k, z] = spin(...w.f), s = T * k; aim(i, x - s / 2, y - s / 2, s, z, jump); }); dirty = true;
}
function paint() {
  requestAnimationFrame(paint); if (!dirty || !pos.length || !thumbs || document.hidden) return; dirty = false;
  const d = devicePixelRatio, s = share(), live = N - S.out.size; g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, fw, fh); g.font = '12px "TWK Everett",sans-serif';
  if (S.order === 'space') {
    g.strokeStyle = '#555'; g.fillStyle = '#a3a3a3';
    [['Warm', 1, 0, 0], ['Light', 0, 1, 0], ['Detailed', 0, 0, 1]].forEach(([n, ...v]) => { const a = spin(...v.map(q => -q)), b = spin(...v.map(q => q * 1.1)); g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke(); g.fillText(n, Math.min(b[0] + 4, fw - g.measureText(n).width), b[1]); });
  }
  labels.forEach(([k, n, y]) => { g.fillStyle = '#f2f2f2'; g.fillText(k, 0, y); g.fillStyle = '#a3a3a3'; g.fillText(n, g.measureText(k).width + 8, y); });
  const seq = S.order === 'space' ? [...W.keys()].sort((a, b) => pos[a].z - pos[b].z) : W.keys();
  for (const i of seq) {
    const p = pos[i]; for (const [a, b] of [['x', 'tx'], ['y', 'ty'], ['s', 'ts']]) { const v = p[b] - p[a]; if (Math.abs(v) > .3) { p[a] += v * .2; dirty = true; } else p[a] = p[b]; }
    if (S.out.has(i)) { g.globalAlpha = 1; g.strokeStyle = '#444'; g.lineWidth = 1; g.strokeRect(p.x + .5, p.y + .5, p.s - 1, p.s - 1); continue; }
    let a = s && S.tab === 'diffusion' ? .13 + .87 * Math.min(1, Math.sqrt(s[i] * live)) : 1;
    if (S.found && !S.found.has(i)) a *= .22; else if (S.found) a = Math.max(a, .75);
    if (S.hot) a = S.hot.has(i) ? 1 : a * .4;
    g.globalAlpha = a; g.drawImage(thumbs, i % 40 * 64, Math.floor(i / 40) * 64, 64, 64, p.x, p.y, p.s, p.s);
  }
  g.globalAlpha = 1;
  if (cur >= 0) { const p = pos[cur], z = Math.max(56, p.s * 2.4), x = Math.max(1, Math.min(fw - z - 1, p.x + p.s / 2 - z / 2)), y = Math.max(1, Math.min(fh - z - 1, p.y + p.s / 2 - z / 2)); g.drawImage(thumbs, cur % 40 * 64, Math.floor(cur / 40) * 64, 64, 64, x, y, z, z); g.strokeStyle = '#fff'; g.lineWidth = 2; g.strokeRect(x, y, z, z); }
}
function hit(e) { const r = field.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top; let best = -1, z = -9; pos.forEach((p, i) => { if (x >= p.x && x < p.x + p.s + 1 && y >= p.y && y < p.y + p.s + 1 && p.z >= z) { best = i; z = p.z; } }); return best; }
function hover(i) { if (i === cur) return; cur = i; dirty = true; point(i < 0 ? null : i); if (!S.playing) { S.hot = i < 0 ? null : new Set([i]); drawMask(); } }
let drag;
field.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY, yaw, pitch, moved: false }; field.setPointerCapture(e.pointerId); };
field.onpointermove = e => {
  if (drag && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) drag.moved = true;
  if (drag?.moved && S.order === 'space') { yaw = drag.yaw + (e.clientX - drag.x) * .008; pitch = Math.max(-1.4, Math.min(1.4, drag.pitch + (e.clientY - drag.y) * .008)); hover(-1); return project(true); }
  hover(hit(e));
};
field.onpointerup = e => { const m = drag?.moved; drag = null; if (!m) { const i = hit(e); if (i >= 0) open({ i }); } };
field.onpointerleave = () => { if (!drag) hover(-1); };
field.onkeydown = e => {
  const v = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (v) { e.preventDefault(); if (cur < 0) return hover(0); const p = pos[cur]; let b = -1, m = 1e9; pos.forEach((q, i) => { const x = q.tx - p.tx, y = q.ty - p.ty, f = x * v[0] + y * v[1], s = Math.abs(x * v[1]) + Math.abs(y * v[0]); if (f > 1 && f + s * 3 < m) { m = f + s * 3; b = i; } }); if (b >= 0) hover(b); }
  else if (e.key === 'Enter' && cur >= 0) open({ i: cur });
};

/* ---------- pointing at the picture ---------- */
const mk = $('#mask'); let spot = null;
function link(q) {
  const f = frame(); if (S.tab !== 'diffusion' || !f || S.playing || S.showPrev) return;
  const i = f.owner[q], r = mk.getBoundingClientRect(), b = field.getBoundingClientRect(), p = pos[i], x = r.left + (q % SIZE + .5) / SIZE * r.width, y = r.top + (Math.floor(q / SIZE) + .5) / SIZE * r.height;
  if (cur !== i) hover(i);
  Object.entries({ x1: x, y1: y, x2: b.left + p.x + p.s / 2, y2: b.top + p.y + p.s / 2 }).forEach(([k, v]) => $('#link line').setAttribute(k, v));
  $('#link circle').setAttribute('cx', x); $('#link circle').setAttribute('cy', y); $('#link').classList.add('on');
}
function clearLink() { $('#link').classList.remove('on'); }
const at = e => { const r = mk.getBoundingClientRect(), c = v => Math.max(0, Math.min(SIZE - 1, Math.floor(v * SIZE))); return c((e.clientY - r.top) / r.height) * SIZE + c((e.clientX - r.left) / r.width); };
mk.onpointermove = e => { spot = at(e); link(spot); };
mk.onpointerleave = mk.onblur = () => { clearLink(); hover(-1); };
mk.onclick = () => { const f = frame(); if (f && S.tab === 'diffusion' && spot != null) open({ i: f.owner[spot] }); };
mk.onkeydown = e => {
  const v = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key], n = e.shiftKey ? 24 : 6;
  if (v) { e.preventDefault(); spot ??= PX / 2 + SIZE / 2; const c = a => Math.max(0, Math.min(SIZE - 1, a)); spot = c(Math.floor(spot / SIZE) + v[1] * n) * SIZE + c(spot % SIZE + v[0] * n); link(spot); }
  else if (e.key === 'Enter') mk.onclick();
};

/* ---------- export ---------- */
function save(blob, name) { const a = el('a', { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
function exportAll() {
  const c = el('canvas', { width: 1024, height: 1024 }), x = c.getContext('2d'); x.imageSmoothingQuality = 'high'; x.drawImage(pic.canvas, 0, 0, 1024, 1024);
  c.toBlob(b => save(b, `whose-mean-${S.tab}.png`)); if (S.tab === 'sd') return toast('Picture exported.', false);
  const q = v => `"${String(v).replace(/"/g, '""')}"`, rows = totals('work').map(({ k, v }) => [W[k].id, q(W[k].title), q(W[k].artist), q(W[k].date), W[k].kind, q(W[k].credit), v.toFixed(6)].join(','));
  save(new Blob(['\ufeffid,title,artist,date,medium,credit,share\n' + rows.join('\n')], { type: 'text/csv' }), `whose-mean-${S.tab}-shares.csv`); toast('Picture and list of shares exported.', false);
}

/* ---------- wiring ---------- */
const tabs = seg('#tabs', 'aria-selected', () => S.tab, v => { if (S.tab === v) return; engine && engine.run++; S.tab = v; S.showPrev = false; close(); point(null); refresh(!S.frames.length); });
seg('#order', 'aria-checked', () => S.order, v => { S.order = v; cur = -1; layout(); });
seg('#group', 'aria-checked', () => S.group, v => { S.group = v; ledger(); $('#list').scrollTop = 0; });
seg('#sdfrom', 'aria-checked', () => S.sd.from, v => { S.sd.from = v; drawSD(); });
seg('#sdseed', 'aria-checked', () => S.sd.seed, v => { S.sd.seed = +v; drawSD(); });
$('#sdgroup').onchange = e => { S.sd.group = e.target.value; drawSD(); };
$('#play').onclick = replay;
$('#step').oninput = e => { clearInterval(timer); S.playing = false; $('#play').textContent = 'Play'; S.step = Math.min(+e.target.value, S.frames.length - 1); showStep(true); };
const pieceText = () => { const v = +$('#piece').value, t = v < 40 ? 'Dust' : v < 72 ? 'Small' : v < 91 ? 'Medium' : 'Whole works'; $('#pieceout').textContent = t; $('#piece').setAttribute('aria-valuetext', t); };
// While the slider moves, finish the picture being made, then make the latest one, so the picture follows the hand
let busy = false, again = false;
$('#piece').oninput = async () => {
  pieceText(); if (busy) { again = true; return; }
  busy = true; try { do { again = false; await generate(false); } while (again); } finally { busy = false; }
};
const newNoise = () => { if (S.tab !== 'diffusion') return; S.seed = Math.floor(Math.random() * 1e9); S.noise = null; S.prev = S.frames[STEPS - 1] ?? null; $('#before').disabled = !S.prev; refresh(); };
$('#noise').onclick = newNoise;
const borders = () => { S.borders = !S.borders; $('#owners').setAttribute('aria-pressed', S.borders); drawMask(); }; $('#owners').onclick = borders;
const before = on => { if (!S.prev) return; S.showPrev = on; $('#before').setAttribute('aria-pressed', on); drawPic(); }; $('#before').onclick = () => before(!S.showPrev);
$('#undo').onclick = undo; $('#toast button').onclick = undo; $('#export').onclick = exportAll; $('#about').onclick = () => $('#help').showModal();
$('#reset').onclick = () => commit(new Set(), 'All works put back.');
$('#q').oninput = e => {
  const t = e.target.value.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [], res = t.map(k => new RegExp(`(^|[^\\p{L}])${k.replace(/s$/, '')}(s|es)?($|[^\\p{L}])`, 'iu'));
  S.found = t.length ? new Set(W.keys().filter(i => res.every(r => r.test(W[i].all)))) : null; const n = S.found?.size;
  $('#found').hidden = !S.found; if (S.found) $('#found span').textContent = n ? `${many(n)} found` : 'Nothing found. Try another word.'; $$('#found button').forEach(b => b.hidden = !n); requestAnimationFrame(() => layout());
};
$('#found').onclick = e => { const a = e.target.dataset.act; if (!a) return; const ids = [...S.found]; $('#q').value = ''; $('#q').oninput({ target: $('#q') }); a === 'keep' ? keep(ids) : change(ids, true); };
const split = $('#split'), setLeft = v => { v = Math.max(25, Math.min(55, v)); document.documentElement.style.setProperty('--left', v + '%'); split.setAttribute('aria-valuenow', Math.round(v)); };
split.onpointerdown = e => split.setPointerCapture(e.pointerId); split.onpointermove = e => { if (split.hasPointerCapture(e.pointerId)) setLeft(e.clientX / innerWidth * 100); };
split.onkeydown = e => { const d = { ArrowLeft: -2, ArrowRight: 2 }[e.key]; if (d) setLeft(+split.getAttribute('aria-valuenow') + d); };
addEventListener('keydown', e => {
  if ($('#help').open) return; const k = e.key.toLowerCase(), typing = e.target.matches('input[type=search],select');
  if (e.ctrlKey || e.metaKey) { const f = { z: undo, s: exportAll, f: () => $('#q').focus() }[k]; if (f && !(typing && k === 'z')) { e.preventDefault(); f(); } return; }
  if (k === 'f1') { e.preventDefault(); return $('#help').showModal(); }
  if (k === 'escape') { if (typing) { $('#q').value = ''; $('#q').oninput({ target: $('#q') }); } else close(); return; }
  if (typing || e.altKey) return;
  if ('123'.includes(k)) $$('#tabs button')[k - 1].click();
  else if (k === ' ' && !e.target.matches('button') && S.tab === 'diffusion') { e.preventDefault(); replay(); }
  else if (k === 'n') newNoise(); else if (k === 'b' && S.tab === 'diffusion') borders(); else if (k === 'x' && !e.repeat && S.tab === 'diffusion') before(true);
  else if (k === 'delete') { const i = S.sel?.i ?? cur; if (i >= 0 && !S.out.has(i)) change([i], true); }
});
addEventListener('keyup', e => { if (e.key.toLowerCase() === 'x') before(false); });
new ResizeObserver(() => layout(true)).observe($('#fieldbox'));

/* ---------- start ---------- */
pieceText(); point(null); $$('.for').forEach(p => p.classList.toggle('on', p.dataset.for === S.tab));
try {
  const load = async u => { const r = await fetch(u); if (!r.ok) throw new Error(u); return r; };
  W = await (await load('data/works.json')).json(); N = W.length; W.forEach(w => w.all = [w.title, w.artist, w.kind, w.medium, w.donor, w.text].join(' '));
  thumbs = await createImageBitmap(await (await load('data/thumbs.jpg')).blob()); await document.fonts.load('12px "TWK Everett"').catch(() => {});
  $('#count').textContent = `${num(N)} works in the picture`; layout(true); paint(); probe();
  engine = await Engine.create(SIZE, N).catch(() => null);
  if (engine) {
    let got = 0; engine.lost.then(() => { engine = null; wait('The graphics card stopped responding. Reload the studio.'); });
    await Promise.all(Array.from({ length: Math.ceil(N / 100) }, async (_, s) => {
      const b = await createImageBitmap(await (await load(`data/256-${s}.jpg`)).blob()), c = new OffscreenCanvas(b.width, b.height), x = c.getContext('2d', { willReadFrequently: true });
      x.drawImage(b, 0, 0); engine.load(x.getImageData(0, 0, b.width, b.height), s * 100); wait(`Loading ${num(Math.min(N, ++got * 100))} of ${num(N)} works`);
    }));
  }
  await refresh();
} catch (e) { console.error(e); wait('The collection could not be loaded. Close the studio and open it again.'); }
Object.assign(window, { studio: { S, get engine() { return engine; } } });
