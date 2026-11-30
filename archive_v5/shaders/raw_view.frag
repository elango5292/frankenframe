// =============================================================================
// raw_view.frag — visualise the raw G-buffer (browser only).
// mode 0: the "raw frame": flat tag colours x cheap shading + Sobel outlines (tags / 10)
// mode 1: normals   mode 2: depth   mode 3: tags   mode 4: shades (moon, lamp, N.V)
// mode 5: world-position contours   mode 6: grass blades at 2x (the engine's blade layer)
// =============================================================================

uniform sampler2D uG0, uG1, uG2, uG3;
uniform int uMode;
uniform vec4 uViewport;   // x, y, w, h of the destination rectangle in canvas pixels
in vec2 vUv;
out vec4 fragColor;

vec3 tagColor(float t) {
    int i = int(t * 10.0 + 0.5);
    if (i == 8) return vec3(0.55, 0.85, 0.35);  // grass blade
    if (i == 9) return vec3(0.40, 1.00, 0.95);  // wisp
    if (i == 0) return vec3(0.10, 0.11, 0.20);   // sky
    if (i == 1) return vec3(0.36, 0.55, 0.30);   // grass
    if (i == 2) return vec3(0.62, 0.46, 0.30);   // dirt
    if (i == 3) return vec3(0.62, 0.64, 0.70);   // stone
    if (i == 4) return vec3(0.45, 0.32, 0.24);   // bark
    if (i == 5) return vec3(1.00, 0.52, 0.10);   // pumpkin
    if (i == 6) return vec3(0.30, 0.30, 0.38);   // iron
    return vec3(0.90, 0.88, 0.84);               // marble
}

void main() {
    vec2 uv = (gl_FragCoord.xy - uViewport.xy) / uViewport.zw;
    vec2 res = vec2(textureSize(uG0, 0));
    ivec2 px = ivec2(clamp(uv * res, vec2(0.0), res - 1.0));
    vec4 g0 = texelFetch(uG0, px, 0), g1 = texelFetch(uG1, px, 0), g2 = texelFetch(uG2, px, 0);
    vec3 col;
    if (uMode == 6) {
        // unpack the 2x blade coverage stored as 4 samples per G-buffer texel
        ivec2 px2 = ivec2(clamp(uv * res * 2.0, vec2(0.0), res * 2.0 - 1.0));
        vec4 b = texelFetch(uG3, px2 / 2, 0);
        ivec2 sub = px2 - (px2 / 2) * 2;
        float v = (sub.y == 0) ? ((sub.x == 0) ? b.x : b.y) : ((sub.x == 0) ? b.z : b.w);
        fragColor = vec4(v > 0.0 ? mix(vec3(0.15, 0.35, 0.12), vec3(0.75, 0.95, 0.45), v) : vec3(0.02, 0.03, 0.02), 1.0);
        return;
    }
    if (uMode == 1) {
        col = g0.w >= 1.0 ? vec3(0.0) : g0.xyz * 0.5 + 0.5;
    } else if (uMode == 2) {
        col = vec3(1.0 - pow(g0.w, 0.45));
    } else if (uMode == 3) {
        col = tagColor(g2.x);
    } else if (uMode == 4) {
        col = vec3(g1.w, clamp(g2.y * 3.0, 0.0, 1.0), g2.w * 0.6);
    } else if (uMode == 5) {
        vec3 f = abs(fract(g1.xyz) - 0.5);
        col = g0.w >= 1.0 ? vec3(0.0) : vec3(smoothstep(0.46, 0.5, max(max(f.x, f.y), f.z))) * 0.8 + 0.1 * (g0.xyz * 0.5 + 0.5);
    } else {
        float shade = g0.w >= 1.0 ? 1.0 : 0.28 + 0.72 * g1.w + clamp(g2.y * 2.5, 0.0, 1.2);
        col = tagColor(g2.x) * shade;
        // outlines from depth / normal / tag discontinuities (3x3 neighbourhood)
        float e = 0.0;
        for (int k = 0; k < 4; k++) {
            ivec2 o = (k == 0) ? ivec2(1, 0) : (k == 1) ? ivec2(-1, 0) : (k == 2) ? ivec2(0, 1) : ivec2(0, -1);
            ivec2 q = clamp(px + o, ivec2(0), ivec2(res) - 1);
            vec4 n0 = texelFetch(uG0, q, 0), n2 = texelFetch(uG2, q, 0);
            if (abs(n2.x - g2.x) > 0.01) e = 1.0;
            if (abs(n0.w - g0.w) / max(g0.w, 1e-3) > 0.04) e = 1.0;
            if (g0.w < 1.0 && n0.w < 1.0 && dot(n0.xyz, g0.xyz) < 0.75) e = max(e, 0.6);
        }
        col = mix(col, vec3(0.02), e);
    }
    fragColor = vec4(col, 1.0);
}
