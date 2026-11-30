// =============================================================================
// raw/web/engine.js — the RAW half of FrankenFrame, in the browser.
//
// A WebGL2 renderer that ships no textures and no materials. Every frame it
// produces a 12-channel G-buffer (geometry, shades, tags) from the shared SDF
// scene in raw/shaders. It can also run the expensive reference shaders, which
// exist only so the demo can compare painted frames against "ground truth".
// =============================================================================

const ES_HEADER = '#version 300 es\nprecision highp float;\nprecision highp int;\n';

async function fetchText(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`failed to load ${url}: ${r.status}`);
  return r.text();
}

export async function loadShaderSources(base) {
  const names = ['scene.glsl', 'ref_common.glsl', 'haunt_common.glsl', 'gbuffer.frag',
                 'ref_haunt_surface.frag', 'ref_haunt_fog.frag', 'ref_resolve.frag',
                 'fullscreen.vert', 'raw_view.frag', 'present.frag'];
  const src = {};
  await Promise.all(names.map(async n => { src[n] = await fetchText(`${base}/${n}`); }));
  return src;
}

function compile(gl, type, source, label) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    throw new Error(`${label}: ${log}`);
  }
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
    uniforms[info.name] = gl.getUniformLocation(p, info.name);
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

export const RAW_MODES = { frame: 0, normals: 1, depth: 2, tags: 3, shades: 4, contours: 5, blades: 6 };

export class RawEngine {
  constructor(canvas, src, { width = 320, height = 192, up = 2, fov = 62 } = {}) {
    const gl = canvas.getContext('webgl2', { antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    if (!gl) throw new Error('WebGL2 is not available in this browser.');
    if (!gl.getExtension('EXT_color_buffer_float')) throw new Error('EXT_color_buffer_float is required.');
    this.gl = gl; this.canvas = canvas;
    this.w = width; this.h = height; this.up = up; this.fov = fov * Math.PI / 180;
    this.ow = width * up; this.oh = height * up;   // painted / reference output size
    this.vao = gl.createVertexArray();

    const vs = ES_HEADER + src['fullscreen.vert'];
    const scene = src['scene.glsl'];
    this.progs = {
      gbuffer: program(gl, vs, ES_HEADER + scene + src['gbuffer.frag'], 'gbuffer'),
      surface: null, fog: null, resolve: null,   // reference passes: compiled lazily (big, comparison-only)
      rawView: program(gl, vs, ES_HEADER + src['raw_view.frag'], 'raw_view'),
      present: program(gl, vs, ES_HEADER + src['present.frag'], 'present'),
    };
    const haunt = scene + src['ref_common.glsl'] + src['haunt_common.glsl'];
    this.refSrc = {
      surface: ES_HEADER + haunt + src['ref_haunt_surface.frag'],
      fog: ES_HEADER + haunt + src['ref_haunt_fog.frag'],
      resolve: ES_HEADER + src['ref_resolve.frag'],
    };
    this.vs = vs;

    // G-buffer: 4 x RGBA32F (see gbuffer.frag for the layout)
    this.gtex = [0, 1, 2, 3].map(() => makeTex(gl, width, height, gl.RGBA32F, gl.RGBA, gl.FLOAT, gl.NEAREST));
    this.gfbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.gfbo);
    this.gtex.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1, gl.COLOR_ATTACHMENT2, gl.COLOR_ATTACHMENT3]);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('G-buffer FBO incomplete');

    // colour targets at the output size: the reference (rendered here) and the painted frame (from the model)
    const target = (w, h, internal, format, type, filter) => {
      const tex = makeTex(gl, w, h, internal, format, type, filter);
      const fbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      return { tex, fbo };
    };
    this.color = {
      ref: target(this.ow, this.oh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR),
      paint: target(this.ow, this.oh, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, gl.LINEAR),
    };
    this._target = target;
    this._ss = {};     // supersampling factor -> intermediate float targets for the reference passes
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.readback = [0, 1, 2, 3].map(() => new Float32Array(width * height * 4));
    this.u8 = new Uint8ClampedArray(this.ow * this.oh * 4);   // clamps + rounds on assignment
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

  _camUniforms(prog, cam, scale = 1) {
    const gl = this.gl;
    gl.uniform2f(prog.u.uRes, this.w * scale, this.h * scale);
    gl.uniform3f(prog.u.uCamPos, cam.pos[0], cam.pos[1], cam.pos[2]);
    gl.uniformMatrix3fv(prog.u.uCamRot, false, cam.basis());
    gl.uniform1f(prog.u.uFov, this.fov);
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
    this._camUniforms(prog, cam);
    this._fullscreen();
  }

  /** Copy the four G-buffer targets to the CPU (the hand-off to the painter). */
  readGBuffer() {
    const gl = this.gl;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.gfbo);
    for (let i = 0; i < 4; i++) {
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
  renderReferenceRows(cam, y0, y1, quality = 1) {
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
      this._camUniforms(prog, cam, s);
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

  /** Draw one view into a canvas rectangle [x, y, w, h], optionally clipped by a scissor. */
  drawView(view, rect, scissor = null, time = 0, finish = 1) {
    const gl = this.gl;
    gl.viewport(rect[0], rect[1], rect[2], rect[3]);
    if (scissor) { gl.enable(gl.SCISSOR_TEST); gl.scissor(scissor[0], scissor[1], scissor[2], scissor[3]); }
    else gl.disable(gl.SCISSOR_TEST);
    if (view.kind === 'raw') {
      const prog = this.progs.rawView;
      gl.useProgram(prog.p);
      this.gtex.forEach((t, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, t); });
      gl.uniform1i(prog.u.uG0, 0); gl.uniform1i(prog.u.uG1, 1); gl.uniform1i(prog.u.uG2, 2); gl.uniform1i(prog.u.uG3, 3);
      gl.uniform1i(prog.u.uMode, RAW_MODES[view.mode] ?? 0);
      gl.uniform4f(prog.u.uViewport, rect[0], rect[1], rect[2], rect[3]);
    } else {
      const prog = this.progs.present;
      gl.useProgram(prog.p);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.color[view.tex].tex);
      gl.uniform1i(prog.u.uColor, 0);
      gl.uniform4f(prog.u.uViewport, rect[0], rect[1], rect[2], rect[3]);
      gl.uniform1f(prog.u.uTime, time);
      gl.uniform1f(prog.u.uFinish, finish);
    }
    this._fullscreen();
    gl.disable(gl.SCISSOR_TEST);
  }
}
