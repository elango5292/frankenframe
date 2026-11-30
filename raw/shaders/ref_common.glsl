// =============================================================================
// ref_common.glsl — the expensive toolbox used only by the REFERENCE renderers.
// Everything here is what the raw pass deliberately does NOT pay for:
// multi-octave procedural texture, bump mapping, soft shadows, AO, fog, sky.
//
// uQuality (0..1) scales the cost so the demo can chart "reference cost vs.
// scene complexity". Training targets are always rendered at uQuality = 1.
// =============================================================================

uniform float uQuality;

int qSteps(int lo, int hi) { return lo + int(float(hi - lo) * uQuality + 0.5); }

float vnoise(vec3 x) {
    vec3 i = floor(x); vec3 f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash31(i + vec3(0.0, 0.0, 0.0)), hash31(i + vec3(1.0, 0.0, 0.0)), f.x),
                   mix(hash31(i + vec3(0.0, 1.0, 0.0)), hash31(i + vec3(1.0, 1.0, 0.0)), f.x), f.y),
               mix(mix(hash31(i + vec3(0.0, 0.0, 1.0)), hash31(i + vec3(1.0, 0.0, 1.0)), f.x),
                   mix(hash31(i + vec3(0.0, 1.0, 1.0)), hash31(i + vec3(1.0, 1.0, 1.0)), f.x), f.y), f.z);
}

float fbm(vec3 p, int oct) {
    float a = 0.5, s = 0.0, norm = 0.0;
    for (int i = 0; i < 8; i++) {
        if (i >= oct) break;
        s += a * vnoise(p); norm += a;
        p = p * 2.03 + vec3(1.7, 9.2, 3.1);
        a *= 0.5;
    }
    return s / norm;
}

float softShadow(vec3 ro, vec3 rd, float tmax, float k, int steps) {
    float res = 1.0, t = 0.03;
    for (int i = 0; i < 128; i++) {
        if (i >= steps) break;
        float h = mapD(ro + rd * t);
        res = min(res, k * h / t);
        t += clamp(h, 0.02, 0.6);
        if (res < 0.002 || t > tmax) break;
    }
    return clamp(res, 0.0, 1.0);
}

float calcAO(vec3 p, vec3 n, int samples) {
    float occ = 0.0, sca = 1.0;
    for (int i = 0; i < 8; i++) {
        if (i >= samples) break;
        float h = 0.02 + 0.6 * float(i) / float(samples);
        occ += (h - mapD(p + n * h)) * sca;
        sca *= 0.8;
    }
    return clamp(1.0 - 1.4 * occ, 0.0, 1.0);
}

vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
