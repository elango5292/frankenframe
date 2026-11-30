// =============================================================================
// raw/web/engine.js — the ENGINE half of FrankenFrame, in the browser.
//
// A WebGL2 renderer that owns the world state and none of the expensive light.
// Every frame it produces a 32-channel G-buffer (geometry, tags, every grass blade,
// base colour, unshadowed light and the fog glow of the moving wisps) from the shared SDF scene in
// raw/shaders. It jitters its camera by a sub-pixel amount each frame and resolves
// the final image with temporal anti-aliasing. It can also run the expensive
// reference shaders, which exist only so the demo can compare against them.
// =============================================================================

const ES_HEADER = '#version 300 es\nprecision highp float;\nprecision highp int;\n';
export const N_TARGETS = 8;

async function fetchText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`failed to load ${url}: ${r.status}`);
  return r.text();
}

export async function loadShaderSources(base) {
  const names = ['scene.glsl', 'ref_common.glsl', 'materials.glsl', 'haunt_common.glsl', 'gbuffer.frag',
                 'ref_haunt_surface.frag', 'ref_haunt_fog.frag', 'ref_resolve.frag',
                 'fullscreen.vert', 'raw_view.frag', 'present.frag', 'taa.frag'];
  const src = {};
  await Promise.all(names.map(async n => { src[n] = await fetchText(`${base}/${n}`); }));
  return src;
}

function compile(gl, type, source, label) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`${label}: ${gl.getShaderInfoLog(s)}`);
  return s;
}

function program(gl, vsrc, fsrc, label) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl, gl.VERTEX_SHADER, vsrc, label + '.vert'));
  gl.attachShader(p, compile(gl, gl.FRAGMENT_SHADER, fsrc, label + '.frag'));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`${label}: ${gl.getProgramInfoLog(p)}`);
  const uniforms = {};
  const n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const info = gl.getActiveUniform(p, i);
    uniforms[info.name.replace(/\[0\]$/, '')] = gl.getUniformLocation(p, info.name);   // arrays: "uWisps[0]" -> uWisps
  }
  return { p, u: uniforms };
}

function makeTex(gl, w, h, internal, format, type, filter) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, format, type, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

export const RAW_MODES = { frame: 0, normals: 1, depth: 2, tags: 3, shades: 4, contours: 5, blades: 6, albedo: 7, lights: 8, fogglow: 9 };

// Halton (2, 3): low-discrepancy sub-pixel offsets for TAA, in [-0.5, 0.5) pixels
function halton(i, b) { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; }
const JITTER = Array.from({ length: 8 }, (_, i) => [halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5]);

export class RawEngine {
  constructor(canvas, src, { width = 320, height = 192, up = 2, fov = 62 } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float is required.');
    if (gl.getParameter(gl.MAX_DRAW_BUFFERS) < N_TARGETS || gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) < N_TARGETS) {
      throw new Error(`${N_TARGETS} render targets are required (MAX_DRAW_BUFFERS ${gl.getParameter(gl.MAX_DRAW_BUFFERS)}, MAX_COLOR_ATTACHMENTS ${gl.getParameter(gl.MAX_COLOR_ATTACHMENTS)}).`);
    }
    this.gl = gl; this.canvas = canvas;
    this.w = width; this.h = height; this.up = up; this.fov = fov * Math.PI / 180;
    this.ow = width * up; this.oh = height * up;   // painted / reference output size
    this.vao = gl.createVertexArray();
    this.wisps = new Float32Array(18);
    this.jitter = [0, 0];
    this.frameIndex = 0;

    const vs = ES_HEADER + src['fullscreen.vert'];
    const scene = src['scene.glsl'];
    const mats = src['ref_common.glsl'] + src['materials.glsl'];
    this.progs = {
      gbuffer: program(gl, vs, ES_HEADER + scene + mats + src['gbuffer.frag'], 'gbuffer'),
      surface: null, fog: null, resolve: null,   // reference passes: compiled lazily (big, comparison-only)
      rawView: program(gl, vs, ES_HEADER + src['raw_view.frag'], 'raw_view'),
      present: program(gl, vs, ES_HEADER + src['present.frag'], 'present'),
      taa: program(gl, vs, ES_HEADER + src['taa.frag'], 'taa'),
    };
    const haunt = scene + mats + src['haunt_common.glsl'];
    this.refSrc = {
      surface: ES_HEADER + haunt + src['ref_haunt_surface.frag'],
      fog: ES_HEADER + haunt + src['ref_haunt_fog.frag'],
      resolve: ES_HEADER + src['ref_resolve.frag'],
    };
    this.vs = vs;

    // G-buffer: 8 x RGBA32F (see gbuffer.frag for the layout)
    this.gtex = Array.from({ length: N_TARGETS }, () => makeTex(gl, width, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST));
    this.gfbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.gfbo);
    this.gtex.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.drawBuffers(this.gtex.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('G-buffer FBO incomplete');

    const target = (w, h, internal, format, type, filter) => {
      const tex = makeTex(gl, w, h, internal, format, type, filter);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fbo };
    };
    this._target = target;
    const out8 = () => target(this.ow, this.oh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR);
    const out16 = () => target(this.ow, this.oh, gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gl.LINEAR);
    this.color = { ref: out8(), paint: out8(), raw: out8() };
    // TAA history (ping-pong) per stream
    this.taa = { paint: { a: out16(), b: out16(), valid: false }, raw: { a: out16(), b: out16(), valid: false, mode: null } };
    this._ss = {};     // supersampling factor -> intermediate float targets for the reference passes
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.readback = Array.from({ length: N_TARGETS }, () => new Float32Array(width * height * 4));
    this.u8 = new Uint8ClampedArray(this.ow * this.oh * 4);   // clamps + rounds on assignment
    this.prevCam = null;
  }

  setWisps(list) { list.forEach((p, i) => this.wisps.set(p, i * 3)); }

  /** Advance the TAA jitter (call once per frame before rendering the G-buffer). */
  nextJitter(enabled) {
    this.frameIndex++;
    this.jitter = enabled ? JITTER[this.frameIndex % JITTER.length] : [0, 0];
  }

  ensureReference() {
    for (const k of ['surface', 'fog', 'resolve']) {
      if (!this.progs[k]) this.progs[k] = program(this.gl, this.vs, this.refSrc[k], `ref_${k}`);
    }
  }

  _ssTargets(f) {
    if (!this._ss[f]) {
      const gl = this.gl, w = this.ow * f, h = this.oh * f;
      this._ss[f] = {
        surface: this._target(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
        fog: this._target(w, h, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST),
      };
    }
    return this._ss[f];
  }

  _camUniforms(prog, cam, scale = 1, jitter = [0, 0], wisps = this.wisps) {
    const gl = this.gl;
    gl.uniform2f(prog.u.uRes, this.w * scale, this.h * scale);
    gl.uniform3f(prog.u.uCamPos, cam.pos[0], cam.pos[1], cam.pos[2]);
    gl.uniformMatrix3fv(prog.u.uCamRot, false, cam.basis());
    gl.uniform1f(prog.u.uFov, this.fov);
    if (prog.u.uJitter) gl.uniform2f(prog.u.uJitter, jitter[0], jitter[1]);
    if (prog.u.uWisps) gl.uniform3fv(prog.u.uWisps, wisps);
  }

  _fullscreen() {
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** Render the raw G-buffer for this camera (stays on the GPU). */
  renderGBuffer(cam) {
    const gl = this.gl, prog = this.progs.gbuffer;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.gfbo);
    gl.viewport(0, 0, this.w, this.h);
    gl.useProgram(prog.p);
    this._camUniforms(prog, cam, 1, this.jitter);
    this._fullscreen();
  }

  /** Copy the G-buffer targets to the CPU (the hand-off to the painter). */
  readGBuffer() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.gfbo);
    for (let i = 0; i < N_TARGETS; i++) {
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
      gl.readPixels(0, 0, this.w, this.h, gl.RGBA, gl.FLOAT, this.readback[i]);
    }
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    return this.readback;
  }

  /**
   * Render output rows [y0, y1) of the film-grade reference: surface pass -> fog pass
   * (both at f x the output size, f = 2 at quality 1: 2x2 supersampling) -> resolve.
   * Same three shaders the training targets were rendered with. Rendered in strips
   * so one frame never stalls the browser long enough to lose the GPU context.
   * Returns wall time including a GPU sync.
   */
  renderReferenceRows(cam, y0, y1, quality = 1, wisps = this.wisps) {
    this.ensureReference();
    const gl = this.gl, f = quality >= 0.999 ? 2 : 1, t = this._ssTargets(f);
    const W = this.ow * f, s = this.up * f;
    const t0 = performance.now();
    gl.enable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, W, this.oh * f);
    gl.scissor(0, y0 * f, W, (y1 - y0) * f);
    for (const [name, fbo] of [['surface', t.surface.fbo], ['fog', t.fog.fbo]]) {
      const prog = this.progs[name];
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.useProgram(prog.p);
      this._camUniforms(prog, cam, s, [0, 0], wisps);
      gl.uniform1f(prog.u.uQuality, quality);
      if (name === 'fog') {
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.surface.tex);
        gl.uniform1i(prog.u.uSurface, 0);
      }
      this._fullscreen();
    }
    const r = this.progs.resolve;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.color.ref.fbo);
    gl.viewport(0, 0, this.ow, this.oh);
    gl.scissor(0, y0, this.ow, y1 - y0);
    gl.useProgram(r.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t.fog.tex);
    gl.uniform1i(r.u.uSrc, 0); gl.uniform1i(r.u.uFactor, f);
    this._fullscreen();
    gl.disable(gl.SCISSOR_TEST);
    const px = new Uint8Array(4);
    gl.readPixels(0, y0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);   // forces completion
    return performance.now() - t0;
  }

  /** Upload the painter's NHWC float RGBA output (output size) into the display texture. */
  uploadPainted(rgba) {
    const gl = this.gl, u8 = this.u8;
    for (let i = 0; i < u8.length; i++) u8[i] = rgba[i] * 255;
    gl.bindTexture(gl.TEXTURE_2D, this.color.paint.tex);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, this.ow, this.oh, gl.RGBA, gl.UNSIGNED_BYTE, u8);
  }

  /** Timed G-buffer pass with GPU sync, for honest per-pass numbers. */
  timeGBuffer(cam) {
    const t0 = performance.now();
    this.renderGBuffer(cam);
    const px = new Float32Array(4);
    this.gl.bindFramebuffer(this.gl.READ_FRAMEBUFFER, this.gfbo);
    this.gl.readBuffer(this.gl.COLOR_ATTACHMENT0);
    this.gl.readPixels(0, 0, 1, 1, this.gl.RGBA, this.gl.FLOAT, px);
    return performance.now() - t0;
  }

  _bindGBuffer(prog) {
    const gl = this.gl;
    this.gtex.forEach((t, i) => {
      if (prog.u[`uG${i}`] === undefined) return;
      gl.activeTexture(gl.TEXTURE0 + 2 + i); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.uniform1i(prog.u[`uG${i}`], 2 + i);
    });
  }

  /** Render a raw G-buffer visualisation into the offscreen raw colour target (output size). */
  renderRawView(mode) {
    const gl = this.gl, prog = this.progs.rawView;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.color.raw.fbo);
    gl.viewport(0, 0, this.ow, this.oh);
    gl.useProgram(prog.p);
    this._bindGBuffer(prog);
    gl.uniform1i(prog.u.uMode, RAW_MODES[mode] ?? 0);
    gl.uniform4f(prog.u.uViewport, 0, 0, this.ow, this.oh);
    this._fullscreen();
  }

  /**
   * Temporal anti-aliasing of one colour stream ('paint' or 'raw'): blend this frame
   * into the reprojected history. Returns the texture to display.
   */
  resolveTAA(stream, cam, enabled) {
    const src = this.color[stream];
    const h = this.taa[stream];
    if (!enabled) { h.valid = false; return src.tex; }
    const gl = this.gl, prog = this.progs.taa;
    gl.bindFramebuffer(gl.FRAMEBUFFER, h.b.fbo);
    gl.viewport(0, 0, this.ow, this.oh);
    gl.useProgram(prog.p);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, src.tex); gl.uniform1i(prog.u.uCurrent, 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, h.a.tex); gl.uniform1i(prog.u.uHistory, 1);
    this._bindGBuffer(prog);
    const prev = this.prevCam || { pos: cam.pos, rot: cam.basis() };
    gl.uniform3f(prog.u.uPrevPos, prev.pos[0], prev.pos[1], prev.pos[2]);
    gl.uniformMatrix3fv(prog.u.uPrevRot, false, prev.rot);
    gl.uniform1f(prog.u.uTanHalfFov, Math.tan(this.fov / 2));
    gl.uniform1f(prog.u.uAspect, this.w / this.h);
    gl.uniform1f(prog.u.uBlend, 0.12);
    gl.uniform1i(prog.u.uReset, h.valid && this.prevCam ? 0 : 1);
    this._fullscreen();
    h.valid = true;
    [h.a, h.b] = [h.b, h.a];
    return h.a.tex;
  }

  /** Remember this frame's camera for next frame's reprojection (call after all TAA resolves). */
  endFrame(cam) {
    this.prevCam = { pos: [...cam.pos], rot: new Float32Array(cam.basis()) };
  }

  // ------------------------------------------------------------- display ---
  beginDisplay() {
    const gl = this.gl;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = Math.round(this.canvas.clientWidth * dpr), ch = Math.round(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== cw || this.canvas.height !== ch) { this.canvas.width = cw; this.canvas.height = ch; }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, cw, ch);
    gl.disable(gl.SCISSOR_TEST);
    gl.clearColor(0.02, 0.015, 0.03, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    return { w: cw, h: ch };
  }

  /** Draw a colour texture into a canvas rectangle [x, y, w, h], optionally clipped by a scissor. */
  drawTexture(tex, rect, scissor = null, time = 0, finish = 1) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(rect[0], rect[1], rect[2], rect[3]);
    if (scissor) { gl.enable(gl.SCISSOR_TEST); gl.scissor(scissor[0], scissor[1], scissor[2], scissor[3]); }
    else gl.disable(gl.SCISSOR_TEST);
    const prog = this.progs.present;
    gl.useProgram(prog.p);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(prog.u.uColor, 0);
    gl.uniform4f(prog.u.uViewport, rect[0], rect[1], rect[2], rect[3]);
    gl.uniform1f(prog.u.uTime, time);
    gl.uniform1f(prog.u.uFinish, finish);
    this._fullscreen();
    gl.disable(gl.SCISSOR_TEST);
  }
}
