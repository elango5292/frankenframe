// =============================================================================
// gbuffer.frag — the RAW pass. This is the whole "renderer" the game ships with.
//
// It owns the world STATE: what exists and where, including every grass blade
// (shell-textured) and the floating wisps. It does none of the expensive LIGHT:
// no soft shadows, no fog, no bounce light, no translucency, no anti-aliasing,
// no textures. One ray per pixel plus a few cheap scalars. The painter does the rest.
//
// Layout (4 x RGBA32F render targets, 16 channels; mirrored in model/painter.py):
//   o0 = (normal.xyz,  depth / FAR)                         sky: (ray dir, 1)
//   o1 = (world.xyz,   moon N.L * hard shadow)              sky: (ray dir * 50, moon glow)
//   o2 = (tag / 10,    pumpkin+wisp lamp N.L / d^2, instance hash, N.V)
//   o3 = blade coverage at the four 2x output pixels inside this pixel
//        (x-,y-), (x+,y-), (x-,y+), (x+,y+): 0 = no blade, else 0.1 + 0.9 * height fraction
// =============================================================================

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

// blade coverage of one sub-pixel ray. Reuses the centre ray's hit distance: only
// the cheap blade layer is traced per sub-pixel, never the full scene.
float bladeSample(vec3 ro, vec2 frag, float tHit) {
    vec3 rd = cameraRay(frag);
    vec3 bn; float bs, bid;
    return (shellGrass(ro, rd, tHit, bn, bs, bid) > 0.0) ? 0.1 + 0.9 * bs : 0.0;
}

void main() {
    vec3 ro = uCamPos;
    vec3 rd = cameraRay(gl_FragCoord.xy);
    vec3 h = march(ro, rd);
    float tHit = (h.x < 0.0) ? FAR : h.x;
    o3 = vec4(bladeSample(ro, gl_FragCoord.xy + vec2(-0.25, -0.25), tHit),
              bladeSample(ro, gl_FragCoord.xy + vec2( 0.25, -0.25), tHit),
              bladeSample(ro, gl_FragCoord.xy + vec2(-0.25,  0.25), tHit),
              bladeSample(ro, gl_FragCoord.xy + vec2( 0.25,  0.25), tHit));

    vec3 bn; float bs, bid;
    float tB = shellGrass(ro, rd, tHit, bn, bs, bid);
    if (h.x < 0.0 && tB < 0.0) {
        o0 = vec4(rd, 1.0);
        // sky "shade": a cheap moon-glow term so the painter knows where the moon is
        o1 = vec4(rd * 50.0, pow(max(dot(rd, normalize(MOON_DIR)), 0.0), 256.0));
        o2 = vec4(0.0);
        return;
    }
    vec3 p, n; float tag, inst, t;
    if (tB > 0.0) { t = tB; p = ro + rd * t; n = bn; tag = MAT_BLADE; inst = bid; }
    else          { t = h.x; p = ro + rd * t; n = calcNormal(p, t); tag = h.y; inst = h.z; }
    vec3 L = normalize(MOON_DIR);

    float moon = max(dot(n, L), 0.0);
    if (moon > 0.0) moon *= hardShadow(p + n * 0.01, L, 25.0);

    o0 = vec4(n, t / FAR);
    o1 = vec4(p, moon);
    o2 = vec4(tag / NUM_MATS, cheapLamp(p, n), inst, max(dot(n, -rd), 0.0));
}
