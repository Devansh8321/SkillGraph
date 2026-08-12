Work in /app. The starter file /app/render_scene.py is a broken command-line CPU renderer for small analytic scenes. Repair it so it renders the JSON scene format described below into an ASCII PPM image without using graphics or image libraries.

Objective: implement a deterministic pinhole ray tracer with nearest-hit intersections, procedural materials, Lambertian directional lighting, and hard shadows.

Required command line:

  python render_scene.py --scene /app/scenes/calibration_scene.json --out /app/out.ppm

The renderer must also work for other scene JSON files with the same schema, not just the bundled scene.

Scene schema:
- Top-level keys: width, height, camera, background, ambient, light, objects.
- RGB colors are lists of three floats in [0, 1].
- camera contains eye, target, up, and fov_degrees. Use a pinhole camera.
- light contains direction and color. The direction vector points from the shaded surface point toward the directional light source.
- objects is a list of spheres and planes.
  - Sphere: {"type":"sphere", "center":[x,y,z], "radius":r, "material":...}
  - Plane: {"type":"plane", "point":[x,y,z], "normal":[nx,ny,nz], "material":...}
- Materials:
  - {"kind":"matte", "color":[r,g,b]}
  - {"kind":"checker", "color1":[r,g,b], "color2":[r,g,b], "scale":s}
    For checker materials, evaluate at the world-space hit point p. Use color1 when floor(p.x * scale) + floor(p.z * scale) is even, otherwise color2.

Camera ray convention:
- Let forward = normalize(target - eye).
- Let right = normalize(cross(forward, up)).
- Let true_up = cross(right, forward).
- For pixel column i and row j, use the pixel center. With image width W and height H:
  - aspect = W / H
  - half_height = tan(fov_degrees / 2 in radians)
  - x = (2 * (i + 0.5) / W - 1) * aspect * half_height
  - y = (1 - 2 * (j + 0.5) / H) * half_height
  - ray direction = normalize(forward + x * right + y * true_up)

Intersection and shading requirements:
- Use the nearest positive hit with t > 1e-6.
- Sphere normals are outward normals at the hit point.
- Plane normals must be normalized; if a plane normal points in the same general direction as the incoming ray, flip it for shading so the visible side lights correctly.
- Background pixels use the scene background color.
- Base color comes from the material at the hit point.
- Lighting is ambient plus diffuse: shaded_color = base_color * (ambient + visible_diffuse * light.color), applied per channel, where visible_diffuse is max(0, dot(normal, normalize(light.direction))) unless the point is in shadow, in which case visible_diffuse is 0.
- Cast a shadow ray from hit_point + normal * 1e-4 in the normalized light direction. If it intersects any object at t > 1e-6, the point is shadowed.
- Clamp final channels to [0, 1] and write integer samples 0..255 using nearest-integer rounding.

Output format:
- Write an ASCII PPM P3 file.
- Header must contain P3, then width height, then 255.
- Then write exactly width * height RGB triples in row-major order from top row to bottom row.

The existing /app/scenes/calibration_scene.json is a visible calibration input. You may add helper functions or reorganize /app/render_scene.py, but keep the documented CLI working.
