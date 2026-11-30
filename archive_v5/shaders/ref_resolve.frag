// Pass 3: average uFactor x uFactor samples per output pixel (box filter in tone-mapped
// linear space), then encode sRGB-ish gamma. uFactor = 1 is a plain gamma encode.
uniform sampler2D uSrc;
uniform int uFactor;
layout(location = 0) out vec4 fragColor;

void main() {
    ivec2 o = ivec2(gl_FragCoord.xy) * uFactor;
    vec3 acc = vec3(0.0);
    for (int y = 0; y < 4; y++) {
        if (y >= uFactor) break;
        for (int x = 0; x < 4; x++) {
            if (x >= uFactor) break;
            acc += texelFetch(uSrc, o + ivec2(x, y), 0).rgb;
        }
    }
    acc /= float(uFactor * uFactor);
    fragColor = vec4(pow(max(acc, 0.0), vec3(1.0 / 2.2)), 1.0);
}
