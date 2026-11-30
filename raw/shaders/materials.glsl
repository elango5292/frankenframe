// =============================================================================
// materials.glsl — what every surface is made of: base colour, pattern, gloss.
// Shared by the raw pass (cheap: few noise octaves, no bump mapping, output as the
// base-colour channel, like a game's texture maps) and the film reference (full
// octaves + bump mapping). Surface patterns are world STATE: the engine supplies
// them; the painter only lights them.
// =============================================================================

// scalar height field per material, used for bump mapping
float heightField(vec3 p, float mat, int oct) {
    if (mat == MAT_GRASS)   return fbm(p * vec3(14.0, 3.0, 14.0), oct);
    if (mat == MAT_DIRT)    return fbm(p * 6.0, oct);
    if (mat == MAT_STONE)   return fbm(p * 7.0, oct) - 0.6 * smoothstep(0.47, 0.5, vnoise(p * 3.0)) * (1.0 - smoothstep(0.5, 0.53, vnoise(p * 3.0)));
    if (mat == MAT_BARK)    return fbm(vec3(p.x * 16.0, p.y * 1.8, p.z * 16.0), oct);
    if (mat == MAT_IRON)    return fbm(p * 22.0, oct);
    if (mat == MAT_MARBLE)  return fbm(p * 4.0, oct);
    return 0.0;
}

vec3 bumpNormal(vec3 p, vec3 n, float mat, float strength, int oct) {
    float e = 0.004;
    float h0 = heightField(p, mat, oct);
    vec3 g = vec3(heightField(p + vec3(e, 0.0, 0.0), mat, oct),
                  heightField(p + vec3(0.0, e, 0.0), mat, oct),
                  heightField(p + vec3(0.0, 0.0, e), mat, oct)) - h0;
    g /= e;
    return normalize(n - strength * (g - n * dot(g, n)));
}

void material(vec3 p, vec3 n, float mat, float inst, int oct,
              out vec3 albedo, out float spec, out float bump, out vec3 emissive) {
    emissive = vec3(0.0); spec = 0.05; bump = 0.0;
    if (mat == MAT_GRASS) {
        float patchy = fbm(p * 0.35, oct);
        float blades = fbm(p * vec3(14.0, 3.0, 14.0), oct);
        vec3 live = vec3(0.10, 0.16, 0.06), dead = vec3(0.20, 0.16, 0.08);
        albedo = mix(live, dead, smoothstep(0.35, 0.7, patchy)) * (0.55 + 0.9 * blades);
        bump = 0.012;
    } else if (mat == MAT_DIRT) {
        float f = fbm(p * 2.0, oct);
        float peb = smoothstep(0.72, 0.78, vnoise(p * 9.0));
        albedo = mix(vec3(0.20, 0.14, 0.09), vec3(0.32, 0.25, 0.18), f) + peb * 0.12;
        bump = 0.02;
    } else if (mat == MAT_STONE) {
        float f = fbm(p * 2.5, oct);
        vec3 base = mix(vec3(0.34, 0.34, 0.36), vec3(0.42, 0.40, 0.36), inst);
        albedo = base * (0.65 + 0.6 * f);
        float lichen = smoothstep(0.45, 0.75, fbm(p * 3.1 + inst * 10.0, oct)) * smoothstep(0.2, 0.9, n.y + 0.4 * f);
        albedo = mix(albedo, vec3(0.16, 0.22, 0.10), lichen * 0.85);
        float streak = fbm(vec3(p.x * 9.0, p.y * 0.8, p.z * 9.0), oct);
        albedo *= 1.0 - 0.35 * smoothstep(0.5, 0.8, streak) * (1.0 - n.y);
        spec = 0.08; bump = 0.018;
    } else if (mat == MAT_BARK) {
        float g = fbm(vec3(p.x * 16.0, p.y * 1.8, p.z * 16.0), oct);
        albedo = vec3(0.12, 0.085, 0.06) * (0.45 + 0.9 * g);
        bump = 0.03;
    } else if (mat == MAT_PUMPKIN) {
        int idx = int(inst * float(NUM_PUMPKINS));
        vec3 c = pumpkinLightPos(idx);
        vec3 q = p - c;
        float a = atan(q.z, q.x);
        float groove = abs(sin(a * 4.0));
        float stem = smoothstep(0.12, 0.2, q.y);
        albedo = mix(vec3(0.85, 0.32, 0.03) * (0.55 + 0.45 * groove), vec3(0.18, 0.20, 0.06), stem);
        albedo *= 0.8 + 0.4 * fbm(p * 12.0, oct);
        // carved face: glowing slits facing outward (away from the path)
        float face = 0.0;
        vec2 fq = vec2(a * 0.35, q.y * 2.4);
        float eyes = step(abs(abs(fq.x - 0.0) - 0.12), 0.05) * step(abs(fq.y - 0.15), 0.07);
        float mouth = step(abs(fq.x), 0.22) * step(abs(fq.y + 0.12 + 0.12 * cos(fq.x * 9.0) * 0.4), 0.035);
        face = max(eyes, mouth) * (1.0 - stem);
        emissive = vec3(1.0, 0.55, 0.12) * (0.25 + 3.5 * face);
        spec = 0.25;
    } else if (mat == MAT_IRON) {
        float rust = fbm(p * 5.0, oct);
        albedo = mix(vec3(0.03, 0.03, 0.035), vec3(0.16, 0.07, 0.03), smoothstep(0.5, 0.8, rust));
        spec = 0.6; bump = 0.004;
    } else { // MAT_MARBLE
        float v = fbm(p * 1.3, oct);
        float vein = 1.0 - smoothstep(0.0, 0.08, abs(sin(p.x * 2.1 + p.y * 1.3 + v * 7.0)));
        albedo = vec3(0.58, 0.57, 0.55) * (0.75 + 0.35 * v) - vein * 0.18;
        albedo *= mix(0.55, 1.0, smoothstep(0.0, 1.5, p.y)); // grime near the ground
        spec = 0.3; bump = 0.008;
    }
}


vec3 bladeAlbedo(float s, float bid) {
    vec3 albedo = mix(vec3(0.035, 0.075, 0.025), vec3(0.17, 0.22, 0.07), s);
    if (bid < 0.18) albedo = mix(vec3(0.10, 0.08, 0.04), vec3(0.30, 0.24, 0.11), s);   // dead blades
    return albedo * (0.75 + 0.5 * fract(bid * 13.7));
}
