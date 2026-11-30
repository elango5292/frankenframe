// Pass 1 of the Haunt reference: primary ray, grass blades, materials, lighting.
// Renders at 2x the output resolution (2x2 supersampling is resolved in ref_resolve.frag).
layout(location = 0) out vec4 outSurface;   // linear colour before fog, distance for the fog pass

void main() {
    outSurface = renderSurface(gl_FragCoord.xy);
}
