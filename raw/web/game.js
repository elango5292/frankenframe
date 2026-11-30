// =============================================================================
// raw/web/game.js — the (deliberately tiny) game: walk the graveyard.
// First-person controls, terrain following, a fence you can't leave, simple
// circle colliders for the big props, and a scripted "tour" for recording.
// =============================================================================

export function groundH(x, z) {   // mirror of groundH() in scene.glsl
  return 0.18 * Math.sin(0.31 * x) * Math.cos(0.23 * z) + 0.06 * Math.sin(1.13 * x + 0.71 * z);
}

const EYE = 1.65;
const TREES = [[-8.0, -6.5], [9.5, 4.0], [-12.5, 8.0], [13.0, -10.5]];
const PUMPKINS = [[1.8, -9], [-1.9, -3.5], [1.7, 2.5], [-1.8, 8.5], [2.6, 12.4], [-2.6, 12.4], [-7.2, -5], [8.3, 5.1], [12, -9]];
const COLLIDERS = [
  ...TREES.map(([x, z]) => [x, z, 0.75]),
  ...PUMPKINS.map(([x, z]) => [x, z, 0.55]),
];

export class Camera {
  // default start: off the path, facing the moon, a dead tree, a pumpkin and a wisp
  // straddling the split seam so both halves show the same objects
  constructor(x = -1.8, z = -0.1, yaw = Math.PI / 4 + 0.07, pitch = 0.05) {
    this.pos = [x, groundH(x, z) + EYE, z];
    this.yaw = yaw; this.pitch = pitch;
    this._m = new Float32Array(9);
  }
  forward() {
    const cp = Math.cos(this.pitch);
    return [-Math.sin(this.yaw) * cp, Math.sin(this.pitch), -Math.cos(this.yaw) * cp];
  }
  /** column-major mat3: right, up, back (matches uCamRot) */
  basis() {
    const f = this.forward();
    let r = [-f[2], 0, f[0]];                        // f x (0,1,0)
    const rl = Math.hypot(r[0], r[2]) || 1; r = [r[0] / rl, 0, r[2] / rl];
    const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
    this._m.set([...r, ...u, -f[0], -f[1], -f[2]]);
    return this._m;
  }
}

function insideCrypt(x, z) { return Math.abs(x) < 3.0 && z > 13.6 && z < 19.4; }

export class Player {
  constructor(canvas) {
    this.cam = new Camera();
    this.keys = new Set();
    this.bob = 0;
    this.tour = null;
    window.addEventListener('keydown', e => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      this.keys.add(e.code);
      if (['KeyW', 'KeyA', 'KeyS', 'KeyD', 'Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(e.code)) e.preventDefault();
      if (this.tour && /Key[WASD]|Arrow/.test(e.code)) this.tour = null;   // grab the controls back
    });
    window.addEventListener('keyup', e => this.keys.delete(e.code));
    window.addEventListener('blur', () => this.keys.clear());
    // drag to look (pointer lock is optional: click-and-drag works everywhere)
    let dragging = false;
    canvas.addEventListener('pointerdown', e => { if (e.button === 0 && !e.target.dataset.noLook) { dragging = true; canvas.setPointerCapture(e.pointerId); } });
    canvas.addEventListener('pointerup', e => { dragging = false; canvas.releasePointerCapture?.(e.pointerId); });
    canvas.addEventListener('pointermove', e => {
      if (!dragging || this.onLookFilter?.(e) === false) return;
      this.tour = null;
      this.cam.yaw -= e.movementX * 0.0045;
      this.cam.pitch = Math.max(-1.1, Math.min(1.1, this.cam.pitch - e.movementY * 0.0045));
    });
  }

  startTour() { this.tour = { t: 0 }; }

  update(dt) {
    dt = Math.min(dt, 0.1);
    const c = this.cam;
    if (this.tour) return this._tour(dt);
    const k = this.keys;
    const turn = (k.has('ArrowLeft') ? 1 : 0) - (k.has('ArrowRight') ? 1 : 0);
    c.yaw += turn * 1.8 * dt;
    const fwd = (k.has('KeyW') || k.has('ArrowUp') ? 1 : 0) - (k.has('KeyS') || k.has('ArrowDown') ? 1 : 0);
    const side = (k.has('KeyD') ? 1 : 0) - (k.has('KeyA') ? 1 : 0);
    const speed = (k.has('ShiftLeft') || k.has('ShiftRight') ? 5.5 : 2.6) * dt;
    const fx = -Math.sin(c.yaw), fz = -Math.cos(c.yaw);
    let nx = c.pos[0] + (fx * fwd - fz * side) * speed;
    let nz = c.pos[2] + (fz * fwd + fx * side) * speed;
    // fence + crypt + prop colliders
    nx = Math.max(-19.3, Math.min(19.3, nx));
    nz = Math.max(-19.6, Math.min(19.3, nz));
    if (insideCrypt(nx, nz)) { nx = c.pos[0]; nz = c.pos[2]; }
    for (const [cx, cz, r] of COLLIDERS) {
      const dx = nx - cx, dz = nz - cz, d = Math.hypot(dx, dz);
      if (d < r) { nx = cx + dx / d * r; nz = cz + dz / d * r; }
    }
    const moving = fwd !== 0 || side !== 0;
    this.bob += moving ? dt * (speed / dt) * 2.2 : 0;
    c.pos[0] = nx; c.pos[2] = nz;
    c.pos[1] = groundH(nx, nz) + EYE + (moving ? Math.sin(this.bob) * 0.035 : 0);
  }

  // A slow Catmull-Rom glide past the interesting bits (for the demo video).
  _tour(dt) {
    const P = [
      [0, 1.7, -19.0, Math.PI, 0.0], [0.2, 1.7, -12, Math.PI, -0.05], [-3.5, 1.6, -7.5, Math.PI + 0.9, -0.12],
      [-5.5, 2.4, -2, Math.PI + 2.2, -0.15], [-3, 1.6, 4, Math.PI - 0.2, 0.08], [3.5, 1.5, 7, Math.PI - 1.4, -0.08],
      [5.5, 3.5, 3, Math.PI + 0.6, -0.3], [0.5, 1.6, 10.5, Math.PI, 0.12], [0, 1.6, 12.2, Math.PI, 0.2],
    ];
    const tr = this.tour; tr.t += dt * 0.11;
    const n = P.length - 1;
    if (tr.t >= n) { this.tour = null; return; }
    const i = Math.floor(tr.t), f = tr.t - i;
    const p0 = P[Math.max(i - 1, 0)], p1 = P[i], p2 = P[Math.min(i + 1, n)], p3 = P[Math.min(i + 2, n)];
    const cr = (a, b, c, d) => 0.5 * ((2 * b) + (-a + c) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (-a + 3 * b - 3 * c + d) * f * f * f);
    const v = [0, 1, 2, 3, 4].map(j => cr(p0[j], p1[j], p2[j], p3[j]));
    this.cam.pos = [v[0], groundH(v[0], v[2]) + v[1], v[2]];
    this.cam.yaw = v[3]; this.cam.pitch = v[4];
  }
}

// ------------------------------------------------------------------ wisps ---
// The will-o'-wisps drift on slow Lissajous paths around their home positions.
// Their positions are world state: the engine draws them and uploads them as uWisps,
// and the painter has to light the scene correctly wherever they are.
const WISP_HOME = [[-5.6, 1.55, -2.6], [4.6, 1.90, -10.4], [9.6, 1.35, 8.2],
                   [-10.8, 2.20, 11.6], [-3.2, 2.40, 13.0], [6.5, 1.25, -1.0]];

export class Wisps {
  constructor() {
    this.t = 0;
    this.params = WISP_HOME.map((_, i) => ({
      ax: 2.0 + 1.2 * Math.sin(i * 2.1), az: 2.0 + 1.2 * Math.cos(i * 1.7), ay: 0.35,
      fx: 0.05 + 0.017 * i, fz: 0.043 + 0.011 * ((i * 3) % 5), fy: 0.11 + 0.02 * i, ph: i * 1.3,
    }));
    this.positions = WISP_HOME.map(p => [...p]);
  }
  update(dt, frozen) {
    if (!frozen) this.t += dt;
    const t = this.t;
    this.positions = WISP_HOME.map(([hx, hy, hz], i) => {
      const q = this.params[i];
      const x = Math.max(-19, Math.min(19, hx + q.ax * Math.sin(2 * Math.PI * q.fx * t + q.ph)));
      const z = Math.max(-19, Math.min(19, hz + q.az * Math.sin(2 * Math.PI * q.fz * t + 2 * q.ph)));
      const y = groundH(x, z) + Math.max(0.6, hy + q.ay * Math.sin(2 * Math.PI * q.fy * t + q.ph));
      return [x, y, z];
    });
    return this.positions;
  }
}
