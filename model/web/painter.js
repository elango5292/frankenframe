// =============================================================================
// model/web/painter.js — the MODEL half of FrankenFrame, in the browser.
//
// Loads a trained single-style painter (ONNX) into onnxruntime-web and runs it
// on WebGPU when available (falling back to WASM). Input: the raw
// G-buffer planes exactly as WebGL readPixels returns them. Output: RGBA float.
// =============================================================================

export class Painter {
  static _queue = Promise.resolve();

  static async load(ort, url, { width, height, inputs = 8, preferWebGPU = true } = {}) {
    const providers = [];
    if (preferWebGPU && 'gpu' in navigator) providers.push('webgpu');
    providers.push('wasm');
    let session, ep;
    for (const p of providers) {
      try {
        session = await ort.InferenceSession.create(url, { executionProviders: [p], graphOptimizationLevel: 'all' });
        ep = p;
        break;
      } catch (err) {
        console.warn(`[painter] ${p} unavailable for ${url}:`, err);
      }
    }
    if (!session) throw new Error(`could not load painter ${url}`);
    const painter = new Painter(ort, session, ep, width, height);
    await painter.paint(...Array.from({ length: inputs }, () => new Float32Array(width * height * 4)));   // warm-up (shader compile)
    return painter;
  }

  constructor(ort, session, ep, width, height) {
    this.ort = ort; this.session = session; this.ep = ep;
    this.w = width; this.h = height;
    this.lastMs = 0;
  }

  /** Serialised across ALL painters: onnxruntime-web's WebGPU/WASM backend rejects
   *  a run() while any other session's run is in flight ("Session already started"),
   *  so every call queues behind the previous one, whichever painter made it. */
  paint(...planes) {
    const next = Painter._queue.then(() => this._paint(planes));
    Painter._queue = next.catch(() => {});
    return next;
  }

  async _paint(planes) {
    const { ort, w, h } = this;
    const dims = [1, h, w, 4];
    const t0 = performance.now();
    const feeds = {};
    // a model may take fewer inputs than the engine produces (the 7-input v6 baseline next to the 8-input v7):
    // feed only the inputs the session declares, in order t0, t1, ...
    const n = this.session.inputNames ? this.session.inputNames.length : planes.length;
    planes.slice(0, n).forEach((p, i) => { feeds[`t${i}`] = new ort.Tensor('float32', p, dims); });
    const out = await this.session.run(feeds);
    const rgba = out.rgba.data;   // Float32Array, NHWC
    this.lastMs = performance.now() - t0;
    return rgba;
  }
}
