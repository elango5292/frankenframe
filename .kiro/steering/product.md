# Product — FrankenFrame

## What it is

FrankenFrame is a real-time game renderer that splits the frame along a strict line:

- **The engine** (`raw/`) owns all world state and produces a cheap, flat image.
- **The painter** (`model/`) adds expensive lighting and nothing else.

The engine renders a 28-channel G-buffer at 320×192 (seven RGBA32F render targets). The painter reads that G-buffer and outputs a finished 640×384 RGBA frame at a fixed cost of ~23 ms on WebGPU. Everything runs in the visitor's browser — there is no backend.

The demo was built for Kiroween 2026 (Frankenstein category). It shows a haunted graveyard lit by nine pumpkins and six moving will-o'-wisps, with global illumination, volumetric fog and anti-aliased grass blades.

## Who it is for

The demo is a proof of concept aimed at people interested in hybrid AI/real-time rendering. The audience is technical: game developers, graphics programmers, and ML practitioners who want to see how a small network can substitute for expensive lighting without touching world state.

## The core rule: the split

**The engine owns what exists. The painter decides how light behaves on what the engine drew. It never invents content.**

This is not just a design preference — it is what makes the system work:

- A model that invents content (grass blades, geometry) produces plausible but inconsistent output: the same scene looks different every frame, and moving the camera reveals invented detail that doesn't match the world.
- The engine knows every grass blade, every wisp position, every surface material, and the moon direction. It encodes all of that into the G-buffer. The painter reads state it did not create and lights it.

Earlier versions (v1–v4) asked the painter to invent or blur grass blades rather than drawing them in the engine. v5 moved the grass blades into the engine but kept the six wisps at fixed positions, so the painter memorised one lit scene rather than learning to light any arrangement. v6 randomised wisp positions at training time and made the wisps move in the game, so the painter generalises to any wisp layout it has never seen.

### What the engine owns

- Geometry: the signed-distance-field graveyard, every grass blade (shell-textured, analytically anti-aliased at 2× resolution).
- Base colour (cheap, 3-octave materials — equivalent to texture maps).
- Instance identity and material tags for every pixel.
- The positions of all 15 lights: 9 fixed pumpkins + 6 moving will-o'-wisps.
- An unshadowed local-light term per pixel (cheaply computed, no ray marching).
- A hard moon shadow.

### What the painter adds

- Soft shadows from the moon and all 15 local lights.
- One-bounce global illumination (coloured light bleeding between surfaces).
- Coloured volumetric fog and mist halos around the wisps.
- Grass-blade translucency and wrap lighting at 2× resolution.
- Supersampled appearance (the network was trained on a 2×2 supersampled reference).

### What the painter must never do

- Invent geometry, grass blades, or any surface that is not in the G-buffer.
- Decide where the lights are (the engine owns that).
- Apply screen-space effects that require knowing the screen edge (vignette and grain are composited after the network, not learned).

## Quality targets

Measured on an Apple M6 Mac (Nov 2026), against the film-grade reference renderer:

| Path | Latency | PSNR |
|---|---|---|
| Browser (WebGL + ONNX on WebGPU) | ~38 ms (~26 fps) | 29.3 dB |
| Native (GL + PyTorch MPS) | ~34 ms | 29.35 dB |

Speed-up over the film reference: ~17–25×. ONNX output matches PyTorch to within 1e-6.
