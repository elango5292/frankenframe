// =============================================================================
// raw_view.frag — visualise the raw G-buffer (browser only).
// mode 0: the "raw frame": base colour x cheap light (moon N.L + unshadowed local light)
//         + Sobel outlines                       mode 1: normals    mode 2: depth
// mode 3: tags    mode 4: shades (moon, local light, N.V)    mode 5: world-position contours
// mode 6: grass blades at 2x (the engine's blade layer)      mode 7: base colour
// mode 8: unshadowed local light (pumpkins + moving wisps)
// mode 9: fog glow (unshadowed wisp in-scattering along the view ray: the 8th target, rgb)
// =============================================================================

uniform sampler2D uG0, uG1, uG2, uG3, uG4, uG5, uG6, uG7;
uniform int uMode;
uniform vec4 uViewport;   // x, y, w, h of the destination rectangle in canvas pixels
in vec2 vUv;
out vec4 fragColor;

vec3 tagColor(float t) {
    int i = int(t * 10.0 + 0.5);
    if (i == 8) return vec3(0.55, 0.85, 0.35);   // grass blade
    if (i == 9) return vec3(0.40, 1.00, 0.95);   // wisp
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
    vec4 g5 = texelFetch(uG5, px, 0), g6 = texelFetch(uG6, px, 0);
    float light = dot(g6.rgb, vec3(0.3, 0.5, 0.2));
    vec3 col;
    if (uMode == 6) {
        // unpack the 2x blade layer stored as 4 samples per G-buffer texel
        ivec2 px2 = ivec2(clamp(uv * res * 2.0, vec2(0.0), res * 2.0 - 1.0));
        ivec2 q = px2 / 2, sub = px2 - q * 2;
        vec4 a = texelFetch(uG3, q, 0), hgt = texelFetch(uG4, q, 0);
        int k = sub.y * 2 + sub.x;
        float al = (k == 0) ? a.x : (k == 1) ? a.y : (k == 2) ? a.z : a.w;
        float hf = (k == 0) ? hgt.x : (k == 1) ? hgt.y : (k == 2) ? hgt.z : hgt.w;
        col = mix(vec3(0.02, 0.03, 0.02), mix(vec3(0.15, 0.35, 0.12), vec3(0.75, 0.95, 0.45), hf), al);
    } else if (uMode == 1) {
        col = g0.w >= 1.0 ? vec3(0.0) : g0.xyz * 0.5 + 0.5;
    } else if (uMode == 2) {
        col = vec3(1.0 - pow(g0.w, 0.45));
    } else if (uMode == 3) {
        col = tagColor(g2.x);
    } else if (uMode == 4) {
        col = vec3(g1.w, clamp(light * 3.0, 0.0, 1.0), g2.z * 0.6);
    } else if (uMode == 5) {
        vec3 f = abs(fract(g1.xyz) - 0.5);
        col = g0.w >= 1.0 ? vec3(0.0) : vec3(smoothstep(0.46, 0.5, max(max(f.x, f.y), f.z))) * 0.8 + 0.1 * (g0.xyz * 0.5 + 0.5);
    } else if (uMode == 7) {
        col = g0.w >= 1.0 ? vec3(0.08, 0.09, 0.16) : min(g5.rgb * 1.6, vec3(1.0));
    } else if (uMode == 8) {
        col = min(g6.rgb * 2.0, vec3(1.0));
    } else if (uMode == 9) {
        vec3 glow = texelFetch(uG7, px, 0).rgb;      // values reach about 2.7: soft-clip for display
        col = vec3(1.0) - exp(-1.5 * glow);
    } else {
        if (g0.w >= 1.0) {
            col = vec3(0.10, 0.11, 0.20) + vec3(0.6) * g1.w;
        } else {
            col = g5.rgb * (0.35 + 1.1 * g1.w + 2.5 * g6.rgb) + g5.rgb * g5.w * 1.5;
            col = col * 1.4;
        }
        // outlines from depth / normal / tag discontinuities (4-neighbourhood)
        float e = 0.0;
        for (int k = 0; k < 4; k++) {
            ivec2 o = (k == 0) ? ivec2(1, 0) : (k == 1) ? ivec2(-1, 0) : (k == 2) ? ivec2(0, 1) : ivec2(0, -1);
            ivec2 qq = clamp(px + o, ivec2(0), ivec2(res) - 1);
            vec4 n0 = texelFetch(uG0, qq, 0), n2 = texelFetch(uG2, qq, 0);
            bool bladeEdge = (abs(n2.x - 0.8) < 0.01) != (abs(g2.x - 0.8) < 0.01);
            if (abs(n2.x - g2.x) > 0.01 && !bladeEdge) e = 1.0;      // no outlines inside grass
            if (abs(n0.w - g0.w) / max(g0.w, 1e-3) > 0.04) e = max(e, 0.8);
            if (g0.w < 1.0 && n0.w < 1.0 && dot(n0.xyz, g0.xyz) < 0.75 && abs(g2.x - 0.8) > 0.01) e = max(e, 0.5);
        }
        col = mix(col, vec3(0.02), e);
        if (abs(g2.x - 0.9) < 0.01) col = g5.rgb * 1.6;   // wisps: drawn as flat glowing dots, no outline
    }
    fragColor = vec4(col, 1.0);
}
