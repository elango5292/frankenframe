// =============================================================================
// stitch/eval.js — measurement harness for the painter (standalone; does not load app.js).
//
// For 5 fixed views x 3 wisp layouts it renders the G-buffer, the painted frame (ONNX) and the
// film-grade reference in the browser, and reports:
//   * PSNR of painted vs reference over all 640x384 pixels and 3 colour channels,
//   * a square-halo metric around every visible wisp (8-pixel seam energy / elsewhere),
//   * GPU-synchronised stage timings (engine, hand-off, painter, TAA), medians.
// Results are shown on the page and as JSON in the #results textarea (copy it out by hand).
//
//   eval.html?model=../model/export/haunt.onnx&runs=30
// =============================================================================
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.mjs';
import { RawEngine, loadShaderSources } from '../raw/web/engine.js';
import { Camera, Wisps, groundH } from '../raw/web/game.js';
import { Painter } from '../model/web/painter.js';

ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;

const W = 320, H = 192, UP = 2, OW = W * UP, OH = H * UP;
const REF_STRIP = 16;
const EYE = 1.65;
const FOV = 62 * Math.PI / 180;
const WISP_FACING = 4;
// x, z, yaw, pitch
const VIEWS = [[0.6, -12, Math.PI, 0], [-4, -2, Math.PI * 0.83, 0.1], [6, -6, -0.7, -0.15], [0.8, 6, 0, 0.05], [-3.0, -6.0, 2.4, -0.1]];
const LAYOUT_T = [0, 40, 90];
const HALO_WIN = 96, HALO_CELL = 8;   // window (output px) and the coarse-branch cell size (1/4 raw res = 8 output px)

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const MODEL = params.get('model') || '../model/export/haunt.onnx?v=7';
const RUNS = Math.max(1, parseInt(params.get('runs') || '30', 10) || 30);
const tick = () => new Promise(r => setTimeout(r, 0));
const median = a => { const s = [...a].sort((x, y) => x - y); const n = s.length; return n % 2 ? s[n >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2]); };
const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
const round = (v, d = 3) => Math.round(v * 10 ** d) / 10 ** d;
const status = (msg, err = false) => { $('status').textContent = msg; $('status').classList.toggle('error', err); };

function makeCamera([x, z, yaw, pitch]) {
  const c = new Camera();
  c.pos = [x, groundH(x, z) + EYE, z]; c.yaw = yaw; c.pitch = pitch;
  return c;
}

/** Wisp layouts exactly as the demo produces them: a fresh Wisps, t = 0, then update(T, false). */
function makeLayouts() {
  const w = new Wisps();
  return LAYOUT_T.map(T => { w.t = 0; return w.update(T, false).map(p => [...p]); });
}

// ----------------------------------------------------------------- metrics ---
function psnr(painted, ref) {
  let sum = 0;
  for (let i = 0; i < OW * OH; i++) {
    for (let c = 0; c < 3; c++) {
      const p = Math.min(1, Math.max(0, painted[i * 4 + c]));
      const d = p - ref[i * 4 + c] / 255;
      sum += d * d;
    }
  }
  return -10 * Math.log10(sum / (OW * OH * 3));
}

/** Screen position (output pixels, bottom-up like readPixels) of a world point; null if behind the camera. */
function project(cam, p) {
  const m = cam.basis();   // columns: right, up, back
  const v = [p[0] - cam.pos[0], p[1] - cam.pos[1], p[2] - cam.pos[2]];
  const xr = v[0] * m[0] + v[1] * m[1] + v[2] * m[2];
  const yu = v[0] * m[3] + v[1] * m[4] + v[2] * m[5];
  const zb = v[0] * m[6] + v[1] * m[7] + v[2] * m[8];
  const depth = -zb;
  if (depth <= 0.05) return null;
  const th = Math.tan(FOV / 2), aspect = W / H;
  const nx = xr / (depth * th * aspect), ny = yu / (depth * th);
  return { x: (nx * 0.5 + 0.5) * OW, y: (ny * 0.5 + 0.5) * OH, depth };
}

/**
 * Square-halo metric. e = luminance(painted) - luminance(reference) in a 96x96 window around the wisp.
 * A = mean |step in e| across the 8-pixel cell seams (columns and rows), B = same at all other pixel pairs.
 * Smooth halo: A/B about 1. Blocky halo: A/B above 1.
 */
function haloMetric(painted, ref, cx, cy) {
  const x0 = Math.min(OW - HALO_WIN, Math.max(0, Math.round(cx) - HALO_WIN / 2));
  const y0 = Math.min(OH - HALO_WIN, Math.max(0, Math.round(cy) - HALO_WIN / 2));
  const e = new Float32Array(HALO_WIN * HALO_WIN);
  for (let y = 0; y < HALO_WIN; y++) {
    for (let x = 0; x < HALO_WIN; x++) {
      const i = (y0 + y) * OW + (x0 + x);
      const lp = 0.2126 * Math.min(1, Math.max(0, painted[i * 4])) + 0.7152 * Math.min(1, Math.max(0, painted[i * 4 + 1])) +
                 0.0722 * Math.min(1, Math.max(0, painted[i * 4 + 2]));
      const lr = (0.2126 * ref[i * 4] + 0.7152 * ref[i * 4 + 1] + 0.0722 * ref[i * 4 + 2]) / 255;
      e[y * HALO_WIN + x] = lp - lr;
    }
  }
  let sa = 0, na = 0, sb = 0, nb = 0;
  for (let y = 0; y < HALO_WIN; y++) {
    for (let x = 0; x < HALO_WIN; x++) {
      const v = e[y * HALO_WIN + x];
      if (x < HALO_WIN - 1) {
        const d = Math.abs(e[y * HALO_WIN + x + 1] - v);
        if ((x0 + x) % HALO_CELL === HALO_CELL - 1) { sa += d; na++; } else { sb += d; nb++; }
      }
      if (y < HALO_WIN - 1) {
        const d = Math.abs(e[(y + 1) * HALO_WIN + x] - v);
        if ((y0 + y) % HALO_CELL === HALO_CELL - 1) { sa += d; na++; } else { sb += d; nb++; }
      }
    }
  }
  const A = sa / na, B = sb / nb;
  return { ratio: B > 1e-9 ? A / B : null, seam: A, other: B, window: [x0, y0, HALO_WIN, HALO_WIN] };
}

// ------------------------------------------------------------------ stages ---
let engine, painter, layouts;

function readReference() {
  const gl = engine.gl;
  gl.bindFramebuffer(gl.FRAMEBUFFER, engine.color.ref.fbo);
  const px = new Uint8Array(OW * OH * 4);
  gl.readPixels(0, 0, OW, OH, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return px;
}

async function evaluateView(v) {
  const cam = makeCamera(VIEWS[v]);
  const layout = layouts[v % 3];
  engine.jitter = [0, 0];
  engine.setWisps(layout);
  engine.renderGBuffer(cam);
  const g = engine.readGBuffer().map(a => a.slice());
  const painted = await painter.paint(...g);
  const painted32 = new Float32Array(painted);   // copy: the backend may reuse its buffer
  let refMs = 0;
  for (let y = 0; y < OH; y += REF_STRIP) {
    refMs += engine.renderReferenceRows(cam, y, Math.min(y + REF_STRIP, OH), 1);
    $('status').textContent = `view ${v + 1}/5 · reference ${Math.round(100 * (y + REF_STRIP) / OH)}%`;
    await tick();
  }
  const ref = readReference();
  const halos = [];
  layout.forEach((p, i) => {
    const s = project(cam, p);
    if (!s || s.x < 0 || s.x >= OW || s.y < 0 || s.y >= OH) return;
    const m = haloMetric(painted32, ref, s.x, s.y);
    halos.push({ wisp: i, screen: [round(s.x, 1), round(s.y, 1)], depth: round(s.depth, 2), ratio: m.ratio === null ? null : round(m.ratio, 4), seam: round(m.seam, 6), other: round(m.other, 6) });
  });
  const ratios = halos.map(h => h.ratio).filter(r => r !== null);
  return {
    view: v, layout: v % 3, camera: { pos: cam.pos.map(x => round(x, 4)), yaw: round(cam.yaw, 4), pitch: round(cam.pitch, 4) },
    psnr: round(psnr(painted32, ref), 3), referenceMs: round(refMs, 1),
    halos, haloMax: ratios.length ? Math.max(...ratios) : null,
  };
}

async function timeStages(v) {
  const cam = makeCamera(VIEWS[v]);
  engine.jitter = [0, 0];
  engine.setWisps(layouts[v % 3]);
  const gl = engine.gl;
  const eng = [], read = [], pt = [], taa = [];
  let g, rgba;
  for (let i = 0; i < RUNS + 3; i++) {   // 3 warm-up runs, discarded
    const e = engine.timeGBuffer(cam);
    const t = performance.now();
    g = engine.readGBuffer();
    const r = performance.now() - t;
    rgba = await painter.paint(...g);
    if (i >= 3) { eng.push(e); read.push(r); pt.push(painter.lastMs); }
  }
  // TAA: prime history so the timed passes do the full reprojection path (a reset pass returns early)
  engine.uploadPainted(rgba);
  engine.taa.paint.valid = false; engine.prevCam = null;
  engine.resolveTAA('paint', cam, true); engine.endFrame(cam);
  const px = new Float32Array(4);
  for (let i = 0; i < RUNS + 3; i++) {
    const t = performance.now();
    engine.resolveTAA('paint', cam, true);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, px);   // GPU sync (framebuffer written by the resolve is still bound)
    const d = performance.now() - t;
    engine.endFrame(cam);
    if (i >= 3) taa.push(d);
  }
  engine.taa.paint.valid = false; engine.prevCam = null;
  return { engine: median(eng), handoff: median(read), painter: median(pt), taa: median(taa) };
}

// -------------------------------------------------------------------- run ---
function renderTables(res) {
  const rows = res.views.map(v => `<tr><td>view ${v.view + 1}${v.view === WISP_FACING ? ' (wisp-facing)' : ''}</td><td>${v.layout}</td><td>${v.psnr.toFixed(2)}</td>` +
    `<td>${v.halos.length ? v.halos.map(h => `w${h.wisp}:${h.ratio === null ? '–' : h.ratio.toFixed(2)}`).join(' ') : '–'}</td><td>${v.haloMax === null ? '–' : v.haloMax.toFixed(2)}</td></tr>`).join('');
  const t = res.timingMs;
  $('tables').innerHTML = `
    <table><tr><th>view</th><th>layout</th><th>PSNR dB</th><th>halo ratio per wisp</th><th>max</th></tr>${rows}
      <tr><td>wisp-facing PSNR</td><td></td><td>${res.wispFacingPsnr.toFixed(2)}</td><td></td><td></td></tr>
      <tr><td>mean of other 4 views</td><td></td><td>${res.meanOtherPsnr.toFixed(2)}</td><td></td><td>${res.haloMax === null ? '–' : res.haloMax.toFixed(2)}</td></tr></table>
    <table><tr><th>stage (median of ${res.runs} runs)</th><th>ms</th></tr>
      <tr><td>engine G-buffer</td><td>${t.engine.toFixed(2)}</td></tr><tr><td>hand-off (readGBuffer)</td><td>${t.handoff.toFixed(2)}</td></tr>
      <tr><td>painter (${res.painterEp})</td><td>${t.painter.toFixed(2)}</td></tr><tr><td>TAA</td><td>${t.taa.toFixed(2)}</td></tr>
      <tr><td><b>total</b></td><td><b>${t.total.toFixed(2)}</b></td></tr></table>`;
}

async function run() {
  $('rerun').disabled = true;
  try {
    const views = [];
    for (let v = 0; v < VIEWS.length; v++) { views.push(await evaluateView(v)); await tick(); }
    const stages = [];
    for (let v = 0; v < VIEWS.length; v++) {
      status(`timing view ${v + 1}/5 · ${RUNS} runs`);
      await tick();
      stages.push(await timeStages(v));
    }
    const timingMs = {};
    for (const k of ['engine', 'handoff', 'painter', 'taa']) timingMs[k] = round(median(stages.map(s => s[k])), 3);
    timingMs.total = round(timingMs.engine + timingMs.handoff + timingMs.painter + timingMs.taa, 3);
    const others = views.filter(v => v.view !== WISP_FACING);
    const maxes = views.map(v => v.haloMax).filter(r => r !== null);
    const res = {
      model: new URL(MODEL, location.href).href, modelParam: MODEL,
      userAgent: navigator.userAgent, timestamp: new Date().toISOString(),
      painterEp: painter.ep, runs: RUNS, size: { W, H, UP },
      definition: { views: VIEWS, wispFacingView: WISP_FACING, layoutT: LAYOUT_T, eyeHeight: EYE, fovDeg: 62, haloWindow: HALO_WIN, haloCell: HALO_CELL, haloNote: 'wisps inside the frame and in front of the camera; occlusion not checked' },
      wispFacingPsnr: views[WISP_FACING].psnr,
      meanOtherPsnr: round(mean(others.map(v => v.psnr)), 3),
      haloMax: maxes.length ? Math.max(...maxes) : null,
      views, timingMs, timingPerView: stages.map(s => Object.fromEntries(Object.entries(s).map(([k, x]) => [k, round(x, 3)]))),
    };
    $('results').value = JSON.stringify(res, null, 2);
    renderTables(res);
    status(`done · model ${MODEL} · ${painter.ep}`);
    window.__evalResults = res;
  } catch (err) {
    console.error(err);
    status(`failed: ${err.message}`, true);
  } finally {
    $('rerun').disabled = false;
  }
}

async function boot() {
  try {
    status('Compiling the engine…');
    const src = await loadShaderSources('../raw/shaders');
    engine = new RawEngine($('gl'), src, { width: W, height: H, up: UP });
    layouts = makeLayouts();
    status(`Loading the painter ${MODEL}…`);
    painter = await Painter.load(ort, MODEL, { width: W, height: H, inputs: 8 });
    status('Compiling the film-grade reference shaders…');
    await tick();
    engine.ensureReference();
    $('rerun').addEventListener('click', run);
    await run();
  } catch (err) {
    console.error(err);
    status(`could not start: ${err.message}`, true);
  }
}

boot();
