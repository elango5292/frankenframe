// =============================================================================
// taa.frag — temporal anti-aliasing (engine-side, browser only).
//
// Each frame the raw camera is jittered by a sub-pixel offset (Halton 2,3). This pass
// blends the new frame with the previous result, reprojected through the world
// positions the engine already has in the G-buffer, and clamps the history to the
// current frame's 3x3 neighbourhood so moving lights and disocclusions never ghost.
// Over a few frames edges converge to a supersampled look and stop crawling.
// =============================================================================

uniform sampler2D uCurrent;   // this frame's colour (output resolution)
uniform sampler2D uHistory;   // previous TAA result (output resolution, linear filtering)
uniform sampler2D uG0, uG1;   // raw G-buffer (depth flag, world position)
uniform vec3  uPrevPos;       // previous frame's camera position
uniform mat3  uPrevRot;       // previous frame's camera basis (right, up, back)
uniform float uTanHalfFov;
uniform float uAspect;
uniform float uBlend;         // weight of the new frame (e.g. 0.12)
uniform int   uReset;         // 1: no valid history
out vec4 fragColor;

void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(uCurrent, 0);
    vec3 c = texelFetch(uCurrent, px, 0).rgb;
    vec3 mn = c, mx = c;
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec3 s = texelFetch(uCurrent, clamp(px + ivec2(x, y), ivec2(0), size - 1), 0).rgb;
            mn = min(mn, s); mx = max(mx, s);
        }
    }
    if (uReset == 1) { fragColor = vec4(c, 1.0); return; }

    ivec2 gsize = textureSize(uG0, 0);
    ivec2 gp = clamp(px * gsize / size, ivec2(0), gsize - 1);
    vec4 g0 = texelFetch(uG0, gp, 0), g1 = texelFetch(uG1, gp, 0);
    // camera-space position in the previous frame (sky: direction only, g1.xyz = dir * 50)
    vec3 v = (g0.w >= 1.0) ? transpose(uPrevRot) * g1.xyz : transpose(uPrevRot) * (g1.xyz - uPrevPos);
    if (v.z >= -1e-4) { fragColor = vec4(c, 1.0); return; }
    vec2 ndc = v.xy / (-v.z) / uTanHalfFov;            // y in [-1, 1], x in [-aspect, aspect]
    vec2 uvp = vec2(ndc.x / uAspect, ndc.y) * 0.5 + 0.5;
    if (any(lessThan(uvp, vec2(0.0))) || any(greaterThan(uvp, vec2(1.0)))) { fragColor = vec4(c, 1.0); return; }
    vec3 h = clamp(texture(uHistory, uvp).rgb, mn, mx);
    fragColor = vec4(mix(h, c, uBlend), 1.0);
}
