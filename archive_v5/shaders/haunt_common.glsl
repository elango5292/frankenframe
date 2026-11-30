// =============================================================================
// haunt_common.glsl — the REFERENCE look: "Haunt", film grade (shared by its passes).
// This is the frame that is too expensive to render live. The painter learns to
// produce it from the raw G-buffer alone, at a fixed cost. Per output pixel it pays for:
//   * 2x2 supersampling: everything below runs 4 times
//   * the SAME shell-textured grass blades as the raw pass (world state), but lit:
//     soft moon shadow, translucency, every local light with wrap lighting
//   * ONE-BOUNCE GLOBAL ILLUMINATION: 3 cosine-distributed bounce rays per sample,
//     each shading its hit with direct moon + all 15 local lights (colour bleeding)
//   * 15 soft-shadowed local lights: 9 warm pumpkins + 6 coloured will-o'-wisps
//   * volumetric moon shafts: 48 fog samples, each with its own 16-step shadow ray,
//     plus coloured in-scattering around every wisp (glowing halos in the mist)
//   * ~7-octave procedural albedo + bump mapping, 96-step soft moon shadow, 6-tap AO,
//     9 soft-shadowed pumpkin lights, procedural night sky
// Rendered at 2x the raw resolution (the painter has a 2x upscaling head).
// =============================================================================


// Split into passes (ref_haunt_surface.frag -> ref_haunt_fog.frag -> ref_resolve.frag):
// one monolithic shader made Apple's GL-on-Metal compiler return NaN for whole SIMD
// groups (16/32-pixel blocks), and smaller shaders are kinder to every GPU driver.


const vec3 MOON_COL = vec3(0.50, 0.62, 1.00) * 0.75;   // dimmer moon: let the coloured lights carry the scene
const vec3 LAMP_COL = vec3(1.00, 0.45, 0.10) * 3.2;
const vec3 AMB_COL  = vec3(0.020, 0.026, 0.055);
const float WISP_POWER = 9.0;   // surface lighting from each wisp
const float WISP_FOG = 2.2;     // wisp light scattered by the mist (coloured halos)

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

vec3 sky(vec3 rd, int oct) {
    vec3 L = normalize(MOON_DIR);
    float y = max(rd.y, 0.0);
    vec3 col = mix(vec3(0.05, 0.035, 0.08), vec3(0.006, 0.008, 0.022), pow(y, 0.5));
    float md = dot(rd, L);
    col += vec3(0.35, 0.40, 0.55) * pow(max(md, 0.0), 64.0) * 0.5;   // halo
    col += vec3(0.18, 0.20, 0.30) * pow(max(md, 0.0), 8.0) * 0.10;
    if (md > 0.9985) {                                             // moon disk with maria
        vec3 mp = rd * 300.0;
        float maria = fbm(mp * 0.6, oct);
        col = mix(col, vec3(1.0, 0.97, 0.88) * (0.75 + 0.35 * maria), smoothstep(0.9985, 0.9988, md));
    }
    // stars
    vec3 sd = rd * 160.0;
    vec3 cell = floor(sd);
    float s = hash31(cell);
    float star = step(0.985, s) * smoothstep(0.35, 0.0, length(fract(sd) - 0.5));
    col += star * (0.4 + 0.6 * hash31(cell + 3.0)) * smoothstep(0.02, 0.2, rd.y) * 0.8;
    // ragged clouds lit by the moon
    if (rd.y > 0.0) {
        vec2 cuv = rd.xz / (rd.y + 0.15) * 1.3;
        float c = fbm(vec3(cuv, 0.0) + vec3(0.0, 0.0, 3.0), oct);
        float cover = smoothstep(0.5, 0.75, c);
        vec3 ccol = mix(vec3(0.05, 0.05, 0.08), vec3(0.30, 0.32, 0.42), pow(max(md, 0.0), 4.0));
        col = mix(col, ccol, cover * 0.8 * smoothstep(0.0, 0.15, rd.y));
    }
    return col;
}

vec3 applyFog(vec3 col, vec3 ro, vec3 rd, float t) {
    vec3 L = normalize(MOON_DIR);
    float b = 0.9;
    float mist = 0.06 * exp(-ro.y * b) * (1.0 - exp(-t * rd.y * b)) / max(rd.y * b, 1e-3);
    if (abs(rd.y) < 1e-3) mist = 0.06 * exp(-ro.y * b) * t;
    float haze = 1.0 - exp(-t * 0.022);
    float amt = clamp(haze + mist * 0.55, 0.0, 1.0);
    vec3 fogCol = vec3(0.030, 0.036, 0.062) + vec3(0.10, 0.12, 0.17) * pow(max(dot(rd, L), 0.0), 8.0);
    return mix(col, fogCol, amt);
}

float shadowVis(vec3 ro, vec3 rd, float tmax, int steps) {
    float t = 0.05;
    for (int i = 0; i < 32; i++) {
        if (i >= steps) break;
        float h = mapD(ro + rd * t);
        if (h < 0.002) return 0.0;
        t += max(h, 0.05);
        if (t > tmax) break;
    }
    return 1.0;
}

// ------------------------------------------------------------------ lights ---
// Every light the reference integrates: 9 warm pumpkins and 6 coloured wisps, each with
// its own soft shadow ray at full quality. (The raw pass has ONE unshadowed scalar.)
vec3 localLights(vec3 p, vec3 n, float wrap, int shadowSteps) {
    vec3 acc = vec3(0.0);
    for (int i = 0; i < NUM_PUMPKINS; i++) {
        vec3 dl = pumpkinLightPos(i) - p;
        float d2 = dot(dl, dl);
        if (d2 > 144.0) continue;
        vec3 l = dl * inversesqrt(d2);
        float nl = clamp((dot(n, l) + wrap) / (1.0 + wrap), 0.0, 1.0);
        if (nl <= 0.0) continue;
        float ls = (shadowSteps > 0) ? softShadow(p + n * 0.01, l, sqrt(d2) - 0.45, 16.0, shadowSteps) : 1.0;
        acc += LAMP_COL * nl * ls / (1.0 + 1.5 * d2);
    }
    for (int i = 0; i < NUM_WISPS; i++) {
        vec3 dl = WISPS[i] - p;
        float d2 = dot(dl, dl);
        vec3 l = dl * inversesqrt(d2);
        float nl = clamp((dot(n, l) + wrap) / (1.0 + wrap), 0.0, 1.0);
        if (nl <= 0.0) continue;
        float ls = (shadowSteps > 0) ? softShadow(p + n * 0.01, l, sqrt(d2) - WISP_R - 0.03, 24.0, shadowSteps) : 1.0;
        acc += WISP_COLS[i] * WISP_POWER * nl * ls / (1.0 + 2.0 * d2);
    }
    return acc;
}

// ---------------------------------------------------- one-bounce global illum ---
vec3 marchShort(vec3 ro, vec3 rd, float tmax, int steps) {
    float t = 0.02;
    for (int i = 0; i < 64; i++) {
        if (i >= steps) break;
        vec3 h = map(ro + rd * t);
        if (h.x < 0.0015 * t + 0.001) return vec3(t, h.y, h.z);
        t += h.x * 0.9;
        if (t > tmax) break;
    }
    return vec3(-1.0, MAT_SKY, 0.0);
}

// Light arriving at p from the scene around it (cosine-weighted, Monte Carlo).
// Each bounce hit is shaded with its own albedo, direct moon (hard shadow) and all
// 15 local lights: this is where pumpkin-orange and wisp-teal bleed onto stones.
vec3 indirect(vec3 p, vec3 n, vec2 frag, int rays) {
    vec3 L = normalize(MOON_DIR);
    vec3 up = abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 tx = normalize(cross(up, n)), ty = cross(n, tx);
    vec3 acc = vec3(0.0);
    for (int k = 0; k < 4; k++) {
        if (k >= rays) break;
        vec2 u = hash22(frag * 1.37 + vec2(17.13, 9.71) * float(k + 1) + p.xz * 3.1);
        float r = sqrt(u.x), a = 6.2831853 * u.y;
        vec3 dir = normalize(tx * (r * cos(a)) + ty * (r * sin(a)) + n * sqrt(max(1.0 - u.x, 0.0)));
        vec3 hb = marchShort(p + n * 0.02, dir, 7.0, 48);
        if (hb.x < 0.0) {
            acc += mix(AMB_COL * 1.5, vec3(0.05, 0.06, 0.11), clamp(dir.y, 0.0, 1.0));
            continue;
        }
        vec3 q = p + n * 0.02 + dir * hb.x;
        if (hb.y == MAT_WISP) { acc += WISP_COLS[int(hb.z * float(NUM_WISPS))] * 2.2; continue; }
        vec3 nq = calcNormal(q, hb.x);
        vec3 albedo, emissive; float spec, bump;
        material(q, nq, hb.y, hb.z, 2, albedo, spec, bump, emissive);
        float diff = max(dot(nq, L), 0.0);
        float sh = (diff > 0.0) ? hardShadow(q + nq * 0.01, L, 20.0) : 0.0;
        acc += albedo * (MOON_COL * diff * sh + localLights(q, nq, 0.0, 0) + AMB_COL) + emissive;
    }
    return acc / float(rays);
}

// ------------------------------------------------------------- grass blades ---
vec3 shadeBlade(vec3 p, vec3 bn, float s, float bid, vec3 rd) {
    vec3 L = normalize(MOON_DIR);
    vec3 albedo = mix(vec3(0.035, 0.075, 0.025), vec3(0.17, 0.22, 0.07), s);
    if (bid < 0.18) albedo = mix(vec3(0.10, 0.08, 0.04), vec3(0.30, 0.24, 0.11), s);   // dead blades
    albedo *= 0.75 + 0.5 * fract(bid * 13.7);
    float sh = softShadow(p + vec3(0.0, 0.01, 0.0), L, 30.0, 10.0, qSteps(8, 32));
    float wrap = clamp(dot(bn, L) * 0.5 + 0.5, 0.0, 1.0);
    float trans = pow(max(dot(rd, L), 0.0), 3.0) * 0.8;              // moonlight through the blade
    float ao = mix(0.12, 1.0, s * s);
    vec3 lit = MOON_COL * (wrap * 0.8 + trans) * sh + AMB_COL * ao * 1.4;
    // local lights wrap round thin blades (translucency), with soft shadows
    vec3 local = localLights(p + vec3(0.0, 0.01, 0.0), bn, 0.8, qSteps(0, 12)) * (0.45 + 0.55 * s);
    return albedo * (lit * ao + local);
}

// ------------------------------------------------------ volumetric moonlight ---
vec3 volumetrics(vec3 ro, vec3 rd, float tEnd, vec2 frag, out float trans) {
    vec3 L = normalize(MOON_DIR);
    int N = qSteps(8, 48);
    float tMax = min(tEnd, 40.0);
    float dt = tMax / float(N);
    float jitter = fract(52.9829189 * fract(dot(frag, vec2(0.06711056, 0.00583715))));
    float mu = dot(rd, L);
    const float g = 0.55;
    float phase = (1.0 - g * g) / (12.566 * pow(1.0 + g * g - 2.0 * g * mu, 1.5));
    vec3 acc = vec3(0.0);
    trans = 1.0;
    vec3 lampPos[NUM_PUMPKINS];                       // hoisted out of the march loop
    for (int k = 0; k < NUM_PUMPKINS; k++) lampPos[k] = pumpkinLightPos(k);
    for (int i = 0; i < 64; i++) {
        if (i >= N) break;
        float t = (float(i) + jitter) * dt;
        vec3 q = ro + rd * t;
        float hgt = q.y - groundH(q.xz);
        float dens = 0.016 + 0.13 * exp(-max(hgt, 0.0) * 1.5) * (0.5 + vnoise(q * 0.45));
        float vis = shadowVis(q, L, 22.0, qSteps(4, 16));
        vec3 local = vec3(0.0);
        for (int k = 0; k < NUM_PUMPKINS; k++) {
            vec3 dl = lampPos[k] - q;
            local += LAMP_COL * 0.35 / (1.0 + 5.0 * dot(dl, dl));
        }
        for (int k = 0; k < NUM_WISPS; k++) {          // coloured halos in the mist
            vec3 dl = WISPS[k] - q;
            local += WISP_COLS[k] * WISP_FOG / (1.0 + 6.0 * dot(dl, dl));
        }
        vec3 S = (MOON_COL * vis * phase * 1.6 + AMB_COL * 1.2 + local) * dens;
        acc += trans * S * dt;
        trans *= exp(-dens * dt);
    }
    // beyond the marched range: cheap analytic haze
    if (tEnd > tMax) {
        float rest = 1.0 - exp(-(tEnd - tMax) * 0.02);
        vec3 fogCol = vec3(0.030, 0.036, 0.062) + vec3(0.10, 0.12, 0.17) * pow(max(mu, 0.0), 8.0);
        acc += trans * fogCol * rest;
        trans *= 1.0 - rest;
    }
    return acc;
}

// ----------------------------------------------------------- surface pass ---
// colour of whatever the primary ray sees (blade, surface, wisp or sky), before fog;
// .a = distance the fog pass must integrate over
vec4 renderSurface(vec2 frag) {
    int oct = qSteps(2, 7);
    vec3 ro = uCamPos;
    vec3 rd = cameraRay(frag);
    vec3 h = march(ro, rd);
    vec3 L = normalize(MOON_DIR);
    float tHit = (h.x < 0.0) ? FAR : h.x;
    vec3 col;

    // the engine's grass blades (same function as the raw pass), in front of the hit
    vec3 bn; float bs, bid;
    float tB = shellGrass(ro, rd, tHit, bn, bs, bid);

    float tEnd;
    if (tB > 0.0) {
        col = shadeBlade(ro + rd * tB, bn, bs, bid, rd);
        tEnd = tB;
    } else if (h.x < 0.0) {
        col = sky(rd, oct);
        tEnd = FAR;
    } else if (h.y == MAT_WISP) {
        col = WISP_COLS[int(h.z * float(NUM_WISPS))] * 2.2;   // stays coloured through the tone map
        tEnd = h.x;
    } else {
        vec3 p = ro + rd * h.x;
        vec3 n = calcNormal(p, h.x);
        vec3 albedo, emissive; float spec, bump;
        material(p, n, h.y, h.z, oct, albedo, spec, bump, emissive);
        if (bump > 0.0) n = bumpNormal(p, n, h.y, bump, oct);
        if (h.y == MAT_GRASS && grassAllowed(p.xz) > 0.5) albedo *= 0.55;   // soil under the blades
        float ao = calcAO(p, n, qSteps(2, 6));
        float diff = max(dot(n, L), 0.0);
        float sh = (diff > 0.0) ? softShadow(p + n * 0.01, L, 30.0, 10.0, qSteps(16, 96)) : 0.0;
        vec3 hv = normalize(L - rd);
        float sp = pow(max(dot(n, hv), 0.0), 48.0) * spec * sh;
        vec3 direct = MOON_COL * diff * sh
                    + ((h.y == MAT_PUMPKIN) ? vec3(0.0) : localLights(p, n, 0.0, qSteps(0, 40)));
        vec3 gi = indirect(p, n, frag, qSteps(1, 3));
        col = albedo * (direct + gi * ao) + MOON_COL * sp + emissive;
        col += vec3(0.05, 0.06, 0.10) * pow(1.0 - max(dot(n, -rd), 0.0), 4.0) * ao;
        tEnd = h.x;
    }
    return vec4(col, tEnd);
}
