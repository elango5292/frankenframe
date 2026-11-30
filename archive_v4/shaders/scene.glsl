// =============================================================================
// scene.glsl — the shared world of FrankenFrame.
//
// One signed-distance-field graveyard, used by every pass:
//   * gbuffer.frag  — the cheap "raw" pass (geometry, shades, tags). No textures.
//   * ref_haunt_*.frag — the expensive multi-pass reference "beauty" render the
//     painter models are trained to imitate.
//
// This file is compiled by two different GL stacks: desktop GLSL 4.10 core
// (Python / moderngl, for dataset generation) and GLSL ES 3.00 (WebGL2, for the
// live game). Keep it in the common subset: explicit float literals, no implicit
// int->float conversions, no extensions.
// =============================================================================

#define MAT_SKY     0.0
#define MAT_GRASS   1.0
#define MAT_DIRT    2.0
#define MAT_STONE   3.0
#define MAT_BARK    4.0
#define MAT_PUMPKIN 5.0
#define MAT_IRON    6.0
#define MAT_MARBLE  7.0
#define NUM_MATS    8.0

#define FAR 60.0
#define NUM_PUMPKINS 9

uniform vec2  uRes;      // render target size in pixels
uniform vec3  uCamPos;   // eye position, world space (metres)
uniform mat3  uCamRot;   // camera basis: columns = right, up, back
uniform float uFov;      // vertical field of view, radians

const vec3 MOON_DIR = vec3(-0.38, 0.46, -0.80); // normalised below where used

const vec3 PUMPKINS[NUM_PUMPKINS] = vec3[NUM_PUMPKINS](
    vec3( 1.8, 0.0,  -9.0),
    vec3(-1.9, 0.0,  -3.5),
    vec3( 1.7, 0.0,   2.5),
    vec3(-1.8, 0.0,   8.5),
    vec3( 2.6, 0.0,  12.4),
    vec3(-2.6, 0.0,  12.4),
    vec3(-7.2, 0.0,  -5.0),
    vec3( 8.3, 0.0,   5.1),
    vec3(12.0, 0.0,  -9.0)
);

const vec2 TREES[4] = vec2[4](
    vec2(-8.0, -6.5), vec2(9.5, 4.0), vec2(-12.5, 8.0), vec2(13.0, -10.5)
);

// ----------------------------------------------------------------- hashing ---
float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash21(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
vec2  hash22(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.xx + p3.yz) * p3.zy); }
float hash31(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }

// --------------------------------------------------------------- primitives ---
float sdBox(vec3 p, vec3 b) { vec3 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }
float sdCapsule(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0); return length(pa - ba * h) - r; }
float sdCone(vec3 p, vec3 a, vec3 b, float ra, float rb) {
    // capsule with linearly varying radius (cheap, slightly non-exact — fine for marching)
    vec3 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h) - mix(ra, rb, h);
}
float sdEllipsoid(vec3 p, vec3 r) { float k0 = length(p / r); float k1 = length(p / (r * r)); return k0 * (k0 - 1.0) / k1; }
float sdTriPrism(vec3 p, vec2 h) { vec3 q = abs(p); return max(q.z - h.y, max(q.x * 0.866025 + p.y * 0.5, -p.y) - h.x * 0.5); }
mat2  rot(float a) { float c = cos(a), s = sin(a); return mat2(c, -s, s, c); }

// ------------------------------------------------------------------ terrain ---
float groundH(vec2 xz) {
    return 0.18 * sin(0.31 * xz.x) * cos(0.23 * xz.y) + 0.06 * sin(1.13 * xz.x + 0.71 * xz.y);
}
float pathMask(vec2 xz) {
    // the dirt path runs down the middle (x≈0) from the gate to the crypt
    float w = 1.15 + 0.25 * sin(xz.y * 0.43);
    return (abs(xz.x - 0.35 * sin(xz.y * 0.21)) < w && xz.y < 13.0) ? 1.0 : 0.0;
}

// --------------------------------------------------------------- tombstones ---
// x: distance, y: material, z: instance hash
vec3 tombstones(vec3 p) {
    const float CELL = 3.0;
    vec2 c = clamp(floor(p.xz / CELL), vec2(-6.0, -6.0), vec2(5.0, 3.0));
    float h = hash21(c + 17.0);
    // keep the path columns clear, and leave some gaps
    if (c.x == -1.0 || c.x == 0.0 || h < 0.18) return vec3(1e5, MAT_STONE, 0.0);
    vec2 centre = (c + 0.5) * CELL + (hash22(c) - 0.5) * 1.0;
    vec3 q = p - vec3(centre.x, groundH(centre) - 0.05, centre.y);
    q.xz = rot((h - 0.5) * 0.7) * q.xz;
    q.xy = rot((hash11(h * 91.0) - 0.5) * 0.25) * q.xy; // a little drunken tilt
    float kind = floor(hash11(h * 47.0) * 3.0);
    float s = 0.85 + 0.35 * hash11(h * 13.0);
    q /= s;
    float d;
    if (kind < 1.0) {               // arched slab
        float body = sdBox(q - vec3(0.0, 0.45, 0.0), vec3(0.40, 0.45, 0.08));
        float arch = max(length(q.xy - vec2(0.0, 0.90)) - 0.40, abs(q.z) - 0.08);
        d = min(body, arch) - 0.02;
    } else if (kind < 2.0) {        // celtic-ish cross on a plinth
        float v = sdBox(q - vec3(0.0, 0.80, 0.0), vec3(0.07, 0.62, 0.07));
        float hb = sdBox(q - vec3(0.0, 1.05, 0.0), vec3(0.34, 0.07, 0.07));
        float base = sdBox(q - vec3(0.0, 0.12, 0.0), vec3(0.30, 0.14, 0.22));
        d = min(min(v, hb), base) - 0.015;
    } else {                        // squat block with a cap
        float b = sdBox(q - vec3(0.0, 0.33, 0.0), vec3(0.34, 0.33, 0.24)) - 0.04;
        float cap = sdBox(q - vec3(0.0, 0.72, 0.0), vec3(0.40, 0.05, 0.30));
        d = min(b, cap);
    }
    return vec3(d * s, MAT_STONE, h);
}

// -------------------------------------------------------------------- trees ---
vec3 trees(vec3 p) {
    float best = 1e5; float inst = 0.0;
    for (int i = 0; i < 4; i++) {
        vec2 t = TREES[i];
        float bound = length(p.xz - t) - 4.2;
        if (bound > best) continue;
        float hi = hash11(float(i) * 7.3 + 1.0);
        vec3 base = vec3(t.x, groundH(t) - 0.3, t.y);
        vec3 top = base + vec3(0.3 * (hi - 0.5), 4.6 + hi, 0.25);
        float d = sdCone(p, base, top, 0.42, 0.07);
        // four crooked branches
        for (int j = 0; j < 4; j++) {
            float fj = float(j);
            float a = hi * 6.28 + fj * 1.9;
            float y = 1.8 + fj * 0.7;
            vec3 b0 = mix(base, top, y / 5.0);
            vec3 b1 = b0 + vec3(cos(a), 0.55 + 0.25 * sin(fj * 3.1), sin(a)) * (2.0 - fj * 0.3);
            vec3 b2 = b1 + vec3(cos(a + 0.9), 0.4, sin(a + 0.9)) * 0.9;
            d = min(d, sdCone(p, b0, b1, 0.12, 0.05));
            d = min(d, sdCone(p, b1, b2, 0.05, 0.02));
        }
        if (d < best) { best = d; inst = hi; }
    }
    return vec3(best, MAT_BARK, inst);
}

// ----------------------------------------------------------------- pumpkins ---
vec3 pumpkins(vec3 p) {
    float best = 1e5; float inst = 0.0;
    for (int i = 0; i < NUM_PUMPKINS; i++) {
        vec3 c = PUMPKINS[i];
        float s = 0.85 + 0.4 * hash11(float(i) + 3.0);
        c.y = groundH(c.xz) + 0.24 * s;
        vec3 q = (p - c) / s;
        float bound = length(q) - 0.5;
        if (bound * s > best) continue;
        float d;
        if (bound > 0.1) {
            d = bound;
        } else {
            float a = atan(q.z, q.x);
            d = sdEllipsoid(q, vec3(0.38, 0.28, 0.38)) + 0.018 * abs(sin(a * 4.0));
            d = min(d * 0.85, sdCapsule(q, vec3(0.0, 0.2, 0.0), vec3(0.04, 0.36, 0.02), 0.035));
        }
        d *= s;
        if (d < best) { best = d; inst = (float(i) + 0.5) / float(NUM_PUMPKINS); }
    }
    return vec3(best, MAT_PUMPKIN, inst);
}

// -------------------------------------------------------------------- fence ---
vec3 fence(vec3 p) {
    const float R = 20.0;
    vec2 a = abs(p.xz);
    // nearest side: run along it with repetition
    float along = (a.x > a.y) ? p.z : p.x;
    float across = max(a.x, a.y) - R;
    // the gate gap at the front (z = -R, |x| < 1.6)
    float gate = (p.z < -R + 1.0 && abs(p.x) < 1.6) ? 1.0 : 0.0;
    float y0 = groundH(p.xz);
    float cellx = mod(along + 0.15, 0.3) - 0.15;
    vec3 q = vec3(cellx, p.y - y0, across);
    float bar = sdBox(q - vec3(0.0, 0.85, 0.0), vec3(0.018, 0.85, 0.018));
    float spike = length(q - vec3(0.0, 1.76, 0.0)) - 0.045;
    float rail = min(sdBox(vec3(0.0, q.y - 0.35, q.z), vec3(1e3, 0.025, 0.02)),
                     sdBox(vec3(0.0, q.y - 1.50, q.z), vec3(1e3, 0.025, 0.02)));
    float d = min(min(bar, spike), rail);
    if (gate > 0.5) d = max(d, 1.6 - abs(p.x));
    return vec3(d, MAT_IRON, 0.0);
}

// -------------------------------------------------------------------- crypt ---
vec3 crypt(vec3 p) {
    vec3 q = p - vec3(0.0, 0.0, 16.5);
    float bound = sdBox(q - vec3(0.0, 2.5, 0.0), vec3(3.6, 3.2, 3.2));
    if (bound > 0.5) return vec3(bound, MAT_MARBLE, 0.0);
    float body = sdBox(q - vec3(0.0, 2.0, 0.4), vec3(2.6, 2.0, 2.3));
    float door = sdBox(q - vec3(0.0, 1.2, -1.9), vec3(0.75, 1.2, 0.3));
    body = max(body, -door);
    float roof = sdTriPrism((q - vec3(0.0, 4.55, 0.3)).xyz, vec2(2.0, 2.7));
    roof = min(roof, sdBox(q - vec3(0.0, 4.05, 0.3), vec3(3.1, 0.12, 2.8)));
    float steps = min(sdBox(q - vec3(0.0, 0.08, -2.5), vec3(2.0, 0.16, 0.5)),
                      sdBox(q - vec3(0.0, 0.24, -2.1), vec3(1.8, 0.10, 0.3)));
    vec3 pq = q - vec3(0.0, 2.0, -2.45); pq.x = abs(pq.x) - 2.05;
    float pillars = length(pq.xz) - 0.22;
    pillars = max(pillars, abs(pq.y) - 2.0);
    float d = min(min(body, roof), min(steps, pillars));
    return vec3(d, MAT_MARBLE, 0.5);
}

// ---------------------------------------------------------------------- map ---
vec3 opU(vec3 a, vec3 b) { return (a.x < b.x) ? a : b; }

vec3 map(vec3 p) {
    vec3 res = vec3((p.y - groundH(p.xz)) * 0.9, (pathMask(p.xz) > 0.5) ? MAT_DIRT : MAT_GRASS, 0.0);
    res = opU(res, tombstones(p));
    res = opU(res, trees(p));
    res = opU(res, pumpkins(p));
    res = opU(res, fence(p));
    res = opU(res, crypt(p));
    return res;
}

float mapD(vec3 p) { return map(p).x; }

vec3 calcNormal(vec3 p, float t) {
    float e = 0.0006 * max(1.0, t * 0.5);
    const vec2 k = vec2(1.0, -1.0);
    return normalize(k.xyy * mapD(p + k.xyy * e) + k.yyx * mapD(p + k.yyx * e) +
                     k.yxy * mapD(p + k.yxy * e) + k.xxx * mapD(p + k.xxx * e));
}

// x: t (or -1 for sky), y: material, z: instance
vec3 march(vec3 ro, vec3 rd) {
    float t = 0.02;
    for (int i = 0; i < 160; i++) {
        vec3 h = map(ro + rd * t);
        if (abs(h.x) < 0.0008 * t) return vec3(t, h.y, h.z);
        t += h.x * 0.85;
        if (t > FAR) break;
    }
    return vec3(-1.0, MAT_SKY, 0.0);
}

vec3 cameraRay(vec2 fragCoord) {
    vec2 uv = (2.0 * fragCoord - uRes) / uRes.y;
    float f = tan(0.5 * uFov);
    return normalize(uCamRot * vec3(uv * f, -1.0));
}

// pumpkin centre (with its ground placement), used for lights
vec3 pumpkinLightPos(int i) {
    vec3 c = PUMPKINS[i];
    float s = 0.85 + 0.4 * hash11(float(i) + 3.0);
    return vec3(c.x, groundH(c.xz) + 0.30 * s, c.z);
}

float hardShadow(vec3 ro, vec3 rd, float tmax) {
    float t = 0.03;
    for (int i = 0; i < 40; i++) {
        float h = mapD(ro + rd * t);
        if (h < 0.001) return 0.0;
        t += max(h, 0.02);
        if (t > tmax) break;
    }
    return 1.0;
}
