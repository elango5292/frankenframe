// present.frag — show a finished colour frame (painted or reference) with the
// screen-space finishing touches that are NOT part of what the painter learns:
// vignette and a whisper of film grain. Applied identically to both, so a
// painted frame and its reference stay directly comparable.
uniform sampler2D uColor;
uniform vec4 uViewport;
uniform float uTime;
uniform float uFinish;   // 0 = raw pixels (for honest comparisons), 1 = finished
in vec2 vUv;
out vec4 fragColor;

void main() {
    vec2 uv = (gl_FragCoord.xy - uViewport.xy) / uViewport.zw;
    vec3 col = texture(uColor, uv).rgb;
    float v = 0.55 + 0.45 * pow(16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y), 0.25);
    float grain = fract(sin(dot(gl_FragCoord.xy + uTime * 61.0, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    col = mix(col, col * v + grain * 0.025, uFinish);
    fragColor = vec4(col, 1.0);
}
