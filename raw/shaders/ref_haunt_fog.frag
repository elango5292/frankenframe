// Pass 2 of the Haunt reference: volumetric moonlight over the surface pass, then tone map.
uniform sampler2D uSurface;
layout(location = 0) out vec4 fragColor;     // tone-mapped linear colour (gamma comes in the resolve)

void main() {
    vec4 s = texelFetch(uSurface, ivec2(gl_FragCoord.xy), 0);
    vec3 rd = cameraRay(gl_FragCoord.xy);
    float T;
    vec3 inscatter = volumetrics(uCamPos, rd, s.a, gl_FragCoord.xy, T);
    fragColor = vec4(aces((s.rgb * T + inscatter) * 1.25), 1.0);
}
