Work in /app.

Implement a deterministic CPU ray tracer in /app/raytrace.py. The goal is to replace the current placeholder with a reusable scientific rendering tool for small analytic scene fixtures. It must render any scene JSON matching /app/docs/scene_schema.md, not just the bundled example.

Required CLI:

  python raytrace.py --scene /app/scenes/calibration.json --out /app/out/calibration.ppm

Requirements:
- Read the scene JSON path from --scene and write an ASCII PPM P3 image to --out, creating parent directories when needed.
- Implement both camera projections described in /app/docs/scene_schema.md: perspective and orthographic.
- Implement nearest positive ray intersections for all listed primitives: sphere, plane, and finite capped cylinder with arbitrary axis.
- Implement the material and lighting model exactly as specified in /app/docs/scene_schema.md: solid and world-checker materials, ambient plus directional diffuse lighting, hard shadows, linear RGB clamping, and integer quantization.
- The renderer must be deterministic and must not depend on graphics libraries or external rendering tools.
- Keep the program reusable: hidden validation scenes may use different resolutions, camera poses, primitive orderings, material parameters, and cylinder orientations while using the same schema.

The bundled /app/scenes/calibration.json is an input fixture for manual inspection, but the deliverable is the general renderer /app/raytrace.py.
