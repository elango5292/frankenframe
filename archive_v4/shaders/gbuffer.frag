// =============================================================================
// gbuffer.frag — the RAW pass. This is the whole "renderer" the game ships with.
//
// No textures, no materials, no soft shadows, no fog, no ambient occlusion.
// Just one ray per pixel and a handful of cheap scalars that describe *what* is
// there and *how light roughly falls on it*. The painter model does the rest.
//
// Layout (3 x RGBA32F render targets, 12 channels; mirrored in model/painter.py):
//   o0 = (normal.xyz,  depth / FAR)          sky: (ray dir, 1)
//   o1 = (world.xyz,   moon N.L * hard shadow) sky: (ray dir * 50, moon glow)
//   o2 = (tag / 8,     pumpkin-lamp N.L / d^2,  instance hash,  N.V)
// =============================================================================

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;

void main() {
    vec3 ro = uCamPos;
    vec3 rd = cameraRay(gl_FragCoord.xy);
    vec3 h = march(ro, rd);
    if (h.x < 0.0) {
        o0 = vec4(rd, 1.0);
        // sky "shade": a cheap moon-glow term so the painter knows where the moon is
        o1 = vec4(rd * 50.0, pow(max(dot(rd, normalize(MOON_DIR)), 0.0), 256.0));
        o2 = vec4(0.0);
        return;
    }
    vec3 p = ro + rd * h.x;
    vec3 n = calcNormal(p, h.x);
    vec3 L = normalize(MOON_DIR);

    float moon = max(dot(n, L), 0.0);
    if (moon > 0.0) moon *= hardShadow(p + n * 0.01, L, 25.0);

    float lamp = 0.0;
    for (int i = 0; i < NUM_PUMPKINS; i++) {
        vec3 dl = pumpkinLightPos(i) - p;
        float d2 = dot(dl, dl);
        if (d2 > 144.0) continue;
        lamp += max(dot(n, dl * inversesqrt(d2)), 0.0) / (1.0 + 1.5 * d2);
    }

    o0 = vec4(n, h.x / FAR);
    o1 = vec4(p, moon);
    o2 = vec4(h.y / NUM_MATS, lamp, h.z, max(dot(n, -rd), 0.0));
}
