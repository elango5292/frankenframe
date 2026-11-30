// =============================================================================
// stitch/app.js — where the two halves of the monster are sewn together.
//   raw/   : the WebGL2 engine — owns the world (geometry, every grass blade, base
//            colour, the drifting wisps) and none of the expensive light
//   model/ : the ONNX painter (PyTorch-trained) running in onnxruntime-web
// TAA (camera jitter + reprojection) is available on G but off by default: the
// blades are already anti-aliased analytically in the raw pass. The film-grade reference is too slow for live play; it is
// rendered in strips whenever the camera rests (wisps pause so both sides match).
// =============================================================================
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs';
import { RawEngine, loadShaderSources } from '../raw/web/engine.js';
import { Camera, Player, Wisps } from '../raw/web/game.js';
import { Painter } from '../model/web/painter.js';

ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const W = 320, H = 192, UP = 2;
const REF_STRIP = 16;          // output rows per reference strip
const REF_BUDGET_MS = 16;      // reference work allowed per animation frame (at least one strip always runs)
const $ = id => document.getElementById(id);
const canvas = $('view'), stage = $('stage'), labels = $('labels'), handle = $('splitHandle');

const LABEL = {
  'raw:frame': 'RAW · base colour × cheap light + outlines', 'raw:normals': 'RAW · normals', 'raw:depth': 'RAW · depth',
  'raw:tags': 'RAW · tags', 'raw:shades': 'RAW · shades', 'raw:contours': 'RAW · world position',
  'raw:blades': 'RAW · grass blades (engine geometry, 2×)', 'raw:albedo': 'RAW · base colour',
  'raw:lights': 'RAW · unshadowed light (moving wisps)',
  'raw:fogglow': 'RAW · fog glow (unshadowed wisp in-scattering)',
  paint: `PAINTED · live · ${W * UP}×${H * UP}`, ref: 'REFERENCE',
};

const state = { layout: 'split', left: 'raw:frame', right: 'paint', split: 0.5, taa: false, freeze: false };
const stats = { raw: 0, read: 0, paint: 0, fps: 0 };
const ema = (k, v) => { stats[k] = stats[k] ? stats[k] * 0.9 + v * 0.1 : v; };

// progressive reference render (only while a reference view is on screen)
const ref = { key: null, cam: null, row: 0, ms: 0, done: false, stale: false, lastMove: 0, lastKey: null };
const camKey = c => `${c.pos.map(v => v.toFixed(3))}|${c.yaw.toFixed(4)}|${c.pitch.toFixed(4)}`;

function viewsForLayout() {
  if (state.layout === 'quad') return [state.left.startsWith('raw:') ? state.left : 'raw:frame', 'paint', 'raw:blades', 'ref'];
  if (state.layout === 'single') return [state.right];
  return [state.left, state.right];
}

function refLabel() {
  if (ref.done && ref.stale) return 'REFERENCE · stale — stop moving to re-render';
  if (ref.done) return `REFERENCE · film shader · ${Math.round(ref.ms).toLocaleString()} ms`;
  if (ref.key) return `REFERENCE · rendering ${Math.round(100 * ref.row / (H * UP))}% · ${Math.round(ref.ms).toLocaleString()} ms`;
  return 'REFERENCE · too slow for live — stop to render';
}

function renderLabels(ids) {
  const text = id => (id === 'ref' ? refLabel() : id === 'paint' && state.taa ? `${LABEL.paint} · TAA` : LABEL[id]);
  const cls = id => (id.startsWith('raw:') ? 'raw' : id === 'paint' ? 'paint' : 'ref');
  const spans = [];
  if (state.layout === 'quad') {
    const pos = [['2%', '2%'], ['52%', '2%'], ['2%', '52%'], ['52%', '52%']];
    ids.forEach((id, i) => spans.push(`<span class="${cls(id)}" style="left:${pos[i][0]};top:${pos[i][1]}">${text(id)}</span>`));
  } else if (state.layout === 'single') {
    spans.push(`<span class="${cls(ids[0])}" style="right:2%;top:3%">${text(ids[0])}</span>`);
  } else {
    spans.push(`<span class="${cls(ids[0])}" style="left:2%;top:3%">${text(ids[0])}</span>`);
    spans.push(`<span class="${cls(ids[1])}" style="right:2%;top:3%">${text(ids[1])}</span>`);
  }
  const html = spans.join('');
  if (labels.innerHTML !== html) labels.innerHTML = html;
  handle.hidden = state.layout !== 'split';
  handle.style.left = `${state.split * 100}%`;
}

function cloneCam(c) {
  const k = new Camera();
  k.pos = [...c.pos]; k.yaw = c.yaw; k.pitch = c.pitch;
  return k;
}

/** Advance the progressive reference: restart when the camera has rested, then render strips within budget. */
function stepReference(now) {
  const key = camKey(player.cam);
  if (key !== ref.lastKey) { ref.lastKey = key; ref.lastMove = now; }
  ref.stale = key !== ref.key;
  if (key !== ref.key && now - ref.lastMove > 250) {
    Object.assign(ref, { key, cam: cloneCam(player.cam), row: 0, ms: 0, done: false, wisps: new Float32Array(engine.wisps) });
  }
  if (key !== ref.key || ref.done) {
    if (key !== ref.key && ref.key && !ref.done) ref.key = null;   // moved mid-render: abandon
    return;
  }
  const refStart = performance.now();
  do {
    const y1 = Math.min(ref.row + REF_STRIP, H * UP);
    ref.ms += engine.renderReferenceRows(ref.cam, ref.row, y1, 1, ref.wisps);
    ref.row = y1;
    if (ref.row >= H * UP) {
      ref.done = true;
      document.querySelector('#pipe li[data-k="ref"] i').textContent = `${Math.round(ref.ms).toLocaleString()} ms`;
    }
  } while (!ref.done && performance.now() - refStart < REF_BUDGET_MS);
}

// ------------------------------------------------------------------ boot ---
let engine, player, painter, wisps;
async function boot() {
  const msg = $('loadingMsg');
  try {
    msg.textContent = 'Compiling the engine…';
    const src = await loadShaderSources('../raw/shaders');
    engine = new RawEngine(canvas, src, { width: W, height: H, up: UP });
    player = new Player(canvas);
    wisps = new Wisps();
    engine.setWisps(wisps.update(0, true));
    msg.textContent = 'Stitching in the painter…';
    painter = await Painter.load(ort, '../model/export/haunt.onnx?v=7', { width: W, height: H, inputs: 8 });   // ?v: bust caches when the model changes
    window.__ff = { engine, player, painter, wisps, state, W, H, UP, ref };   // debugging / automated checks
    $('epLabel').textContent = `ONNX · ${painter.ep === 'webgpu' ? 'WebGPU' : 'WASM (CPU)'} · ${W}×${H} → ${W * UP}×${H * UP}`;
    msg.textContent = 'Compiling the film-grade reference shaders (comparison only)…';
    await new Promise(r => setTimeout(r, 30));
    engine.ensureReference();
    $('loading').hidden = true;
    requestAnimationFrame(frame);
  } catch (err) {
    console.error(err);
    $('loading').classList.add('error');
    msg.textContent = `The monster would not wake: ${err.message}`;
  }
}

// ---------------------------------------------------------------- frame ---
let last = performance.now(), busy = false, frames = 0, fpsT = performance.now();
async function frame(now) {
  if (busy) return;
  busy = true;
  try {
    const dt = (now - last) / 1000; last = now;
    player.update(dt);
    const cam = player.cam;
    const ids = viewsForLayout();
    const showsRef = ids.includes('ref');
    // wisps pause while the reference is on screen, so painted and reference show the same moment
    engine.setWisps(wisps.update(dt, state.freeze || showsRef));
    engine.nextJitter(state.taa);

    ema('raw', engine.timeGBuffer(cam));
    let t = performance.now();
    const g = engine.readGBuffer();
    ema('read', performance.now() - t);

    if (ids.includes('paint')) {
      const rgba = await painter.paint(...g);
      engine.uploadPainted(rgba);
      ema('paint', painter.lastMs);
    }
    if (showsRef) stepReference(now);

    // per-stream textures for this frame (TAA resolves happen once per stream)
    const tex = {};
    if (ids.includes('paint')) tex.paint = engine.resolveTAA('paint', cam, state.taa);
    const firstRaw = ids.find(id => id.startsWith('raw:'));
    if (firstRaw && engine.taa.raw.mode !== firstRaw) { engine.taa.raw.valid = false; engine.taa.raw.mode = firstRaw; }

    const { w, h } = engine.beginDisplay();
    const tsec = now / 1000;
    const draw = (id, rect, scissor) => {
      if (id.startsWith('raw:')) {
        engine.renderRawView(id.slice(4));
        const rt = id === firstRaw ? engine.resolveTAA('raw', cam, state.taa) : engine.color.raw.tex;
        engine.drawTexture(rt, rect, scissor, tsec, 0);
      } else if (id === 'paint') {
        engine.drawTexture(tex.paint, rect, scissor, tsec, 1);
      } else {
        engine.drawTexture(engine.color.ref.tex, rect, scissor, tsec, 1);
      }
    };
    if (state.layout === 'quad') {
      const hw = Math.floor(w / 2), hh = Math.floor(h / 2);
      const rects = [[0, hh, hw, h - hh], [hw, hh, w - hw, h - hh], [0, 0, hw, hh], [hw, 0, w - hw, hh]];
      ids.forEach((id, i) => draw(id, rects[i], null));
    } else if (state.layout === 'single') {
      draw(ids[0], [0, 0, w, h], null);
    } else {
      const sx = Math.round(state.split * w);
      draw(ids[0], [0, 0, w, h], [0, 0, sx, h]);
      draw(ids[1], [0, 0, w, h], [sx, 0, w - sx, h]);
    }
    engine.endFrame(cam);
    renderLabels(ids);

    frames++;
    if (now - fpsT > 500) {
      stats.fps = frames * 1000 / (now - fpsT); frames = 0; fpsT = now;
      for (const k of ['raw', 'read', 'paint']) {
        const el = document.querySelector(`#pipe li[data-k="${k}"] i`);
        el.textContent = stats[k] ? `${stats[k].toFixed(1)} ms` : '–';
      }
      $('fps').textContent = stats.fps.toFixed(0);
    }
  } finally {
    busy = false;
    requestAnimationFrame(frame);
  }
}

// ------------------------------------------------------------- controls ---
document.querySelectorAll('#layout button').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('#layout button').forEach(x => x.classList.toggle('on', x === b));
  state.layout = b.dataset.layout;
}));
$('leftView').addEventListener('change', e => { state.left = e.target.value; });
$('rightView').addEventListener('change', e => { state.right = e.target.value; });
$('tourBtn').addEventListener('click', () => player?.startTour());
const taaBtn = $('taaBtn');
const syncTaa = () => { taaBtn.textContent = state.taa ? 'TAA: on' : 'TAA: off'; taaBtn.classList.toggle('on', state.taa); };
taaBtn.addEventListener('click', () => { state.taa = !state.taa; syncTaa(); });
syncTaa();
window.addEventListener('keydown', e => {
  if (e.target instanceof HTMLSelectElement) return;
  const map = { Digit1: 'paint', Digit2: 'ref' };
  if (map[e.code]) { state.right = map[e.code]; $('rightView').value = state.right; }
  if (e.code === 'KeyT') player?.startTour();
  if (e.code === 'KeyG') { state.taa = !state.taa; syncTaa(); }
  if (e.code === 'KeyF') state.freeze = !state.freeze;
});
{
  let drag = false;
  handle.addEventListener('pointerdown', e => { drag = true; handle.setPointerCapture(e.pointerId); e.stopPropagation(); });
  handle.addEventListener('pointerup', e => { drag = false; handle.releasePointerCapture(e.pointerId); });
  handle.addEventListener('pointermove', e => {
    if (!drag) return;
    const r = stage.getBoundingClientRect();
    state.split = Math.min(0.98, Math.max(0.02, (e.clientX - r.left) / r.width));
  });
}

// ------------------------------------------------------------ benchmark ---
async function referenceFrameMs(cam, quality) {
  let ms = 0;
  for (let y = 0; y < H * UP; y += REF_STRIP) {
    ms += engine.renderReferenceRows(cam, y, Math.min(y + REF_STRIP, H * UP), quality);
    await new Promise(r => setTimeout(r, 0));   // yield between strips: never stall the browser
  }
  return ms;
}

$('benchBtn').addEventListener('click', async () => {
  if (!engine || !painter) return;
  while (busy) await new Promise(r => setTimeout(r, 5));   // let the in-flight frame finish
  busy = true;                                             // pauses the frame loop
  const out = $('benchOut'); $('bench').hidden = false;
  out.innerHTML = '<p class="note">Measuring… (medians of GPU-synchronised runs)</p>';
  await new Promise(r => setTimeout(r, 50));
  try {
    const cam = cloneCam(player.cam);
    const median = a => a.sort((x, y) => x - y)[a.length >> 1];
    const time = async (fn, n) => { const a = []; for (let i = 0; i < n; i++) a.push(await fn()); return median(a); };
    const raw = await time(() => engine.timeGBuffer(cam), 21);
    const read = await time(() => { const t = performance.now(); engine.readGBuffer(); return performance.now() - t; }, 21);
    const g = engine.readGBuffer().map(a => a.slice());
    const pt = await time(async () => { await painter.paint(...g); return painter.lastMs; }, 21);
    const rows = [];
    for (const q of [0, 0.5, 1]) rows.push([q, await time(() => referenceFrameMs(cam, q), 3)]);
    ref.key = null;   // the benchmark overwrote the reference texture: re-render it
    const f = v => v.toFixed(1);
    const live = raw + read + pt;
    out.innerHTML = `
      <table>
        <tr><th>path (${W * UP}×${H * UP} output)</th><th>ms</th><th>fps</th></tr>
        <tr><td>engine + hand-off + painter</td><td>${f(live)}</td><td>${f(1000 / live)}</td></tr>
        ${rows.map(([q, ms]) => `<tr><td>reference @ quality ${q}${q === 1 ? ' (film)' : ''}</td><td>${f(ms)}</td><td>${f(1000 / ms)}</td></tr>`).join('')}
      </table>
      <p class="note">This camera, this device. Engine ${f(raw)} · hand-off ${f(read)} · painter ${f(pt)}.
        The painter was trained on the quality-1 film reference; its cost does not depend on how expensive that lighting is.</p>`;
  } finally {
    busy = false;
    requestAnimationFrame(frame);
  }
});

boot();
