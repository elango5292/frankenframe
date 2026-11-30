// =============================================================================
// gbuffer.frag — the RAW pass. This is the whole "renderer" the game ships with.
//
// It owns the world STATE: what exists and where, what it is made of, and where the
// lights are — every grass blade (shell-textured, analytically anti-aliased), the
// moving wisps, base colours (cheap: few noise octaves, like texture maps). It does
// none of the expensive LIGHT: no soft shadows, no bounce light, no fog, no
// translucency, no supersampling. The painter does the rest.
//
// Layout (8 x RGBA32F render targets, 32 channels; mirrored in model/painter.py):
//   o0 = (normal.xyz,  depth / FAR)                       sky: (ray dir, 1)
//   o1 = (world.xyz,   moon N.L * hard shadow)            sky: (ray dir * 50, moon glow)
//   o2 = (tag / 10,    instance hash, N.V, blade alpha at the pixel centre)
//   o3 = blade alpha  at the four 2x output pixels inside this pixel: (x-,y-) (x+,y-) (x-,y+) (x+,y+)
//   o4 = blade height fraction at the same four 2x pixels (0 where there is no blade)
//   o5 = (base colour rgb, emissive strength)              of what the pixel shows
//   o6 = (unshadowed local light rgb from pumpkins + wisps, 0)
//   o7 = (fog glow rgb, 0)
//
// o0..o6 are the v6 layout, unchanged. Fog glow = wispGlow(): the closed-form, unshadowed integral of
// the wisp kernel along the view ray to the visible surface / blade / sky (scene.glsl). It is its own
// target so that the painter can take it as a separate input (no wider Concat on the WebGPU path).
// =============================================================================

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;

const int RAW_OCTAVES = 3;   // base colour detail the engine pays for (the reference uses 7)

// blade layer of one 2x sub-pixel. Reuses the centre ray's hit distance: only the cheap
// shell layers are traced per sub-pixel, never the full scene.
vec2 bladeSample(vec3 ro, vec2 frag, float tHit, float pixAngle) {
    vec3 rd = cameraRay(frag);
    vec3 bn; float bs, bid, alpha;
    float t = shellGrass(ro, rd, tHit, pixAngle, bn, bs, bid, alpha);
    return (t > 0.0) ? vec2(alpha, bs) : vec2(0.0);
}

void main() {
    vec3 ro = uCamPos;
    vec3 rd = cameraRay(gl_FragCoord.xy);
    vec3 h = march(ro, rd);
    float tHit = (h.x < 0.0) ? FAR : h.x;
    float pa = pixelAngle();

    vec2 b0 = bladeSample(ro, gl_FragCoord.xy + vec2(-0.25, -0.25), tHit, 0.5 * pa);
    vec2 b1 = bladeSample(ro, gl_FragCoord.xy + vec2( 0.25, -0.25), tHit, 0.5 * pa);
    vec2 b2 = bladeSample(ro, gl_FragCoord.xy + vec2(-0.25,  0.25), tHit, 0.5 * pa);
    vec2 b3 = bladeSample(ro, gl_FragCoord.xy + vec2( 0.25,  0.25), tHit, 0.5 * pa);
    o3 = vec4(b0.x, b1.x, b2.x, b3.x);
    o4 = vec4(b0.y, b1.y, b2.y, b3.y);

    vec3 bn; float bs, bid, alpha;
    float tB = shellGrass(ro, rd, tHit, pa, bn, bs, bid, alpha);
    bool blade = tB > 0.0 && alpha > 0.5;          // the centre sample's dominant surface

    // unshadowed fog glow of the wisps up to what this pixel shows (blade, surface, wisp sphere or sky)
    o7 = vec4(wispGlow(ro, rd, blade ? tB : tHit), 0.0);

    if (h.x < 0.0 && !blade) {
        o0 = vec4(rd, 1.0);
        // sky "shade": a cheap moon-glow term so the painter knows where the moon is
        o1 = vec4(rd * 50.0, pow(max(dot(rd, normalize(MOON_DIR)), 0.0), 256.0));
        o2 = vec4(0.0, 0.0, 0.0, alpha);
        o5 = vec4(0.0);
        o6 = vec4(0.0);
        return;
    }
    vec3 p, n, albedo; float tag, inst, t, emit = 0.0;
    if (blade) {
        t = tB; p = ro + rd * t; n = bn; tag = MAT_BLADE; inst = bid;
        albedo = bladeAlbedo(bs, bid);
    } else {
        t = h.x; p = ro + rd * t; n = calcNormal(p, t); tag = h.y; inst = h.z;
        if (tag == MAT_WISP) {
            albedo = WISP_COLS[int(inst * float(NUM_WISPS))]; emit = 1.0;
        } else {
            vec3 em; float spec, bump;
            material(p, n, tag, inst, RAW_OCTAVES, albedo, spec, bump, em);
            if (tag == MAT_GRASS && grassAllowed(p.xz) > 0.5) albedo *= 0.55;   // soil under the blades
            emit = dot(em, vec3(0.3, 0.5, 0.2));
        }
    }
    vec3 L = normalize(MOON_DIR);
    float moon = max(dot(n, L), 0.0);
    if (moon > 0.0) moon *= hardShadow(p + n * 0.01, L, 25.0);

    o0 = vec4(n, t / FAR);
    o1 = vec4(p, moon);
    o2 = vec4(tag / NUM_MATS, inst, max(dot(n, -rd), 0.0), alpha);
    o5 = vec4(albedo, emit);
    o6 = vec4(cheapLight(p, n), 0.0);
}
