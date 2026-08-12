Work in /app. Implement the missing parts of /app/render.py so it is a reusable deterministic CPU ray-scene renderer for small scientific visualization fixtures.

Objective: render analytic JSON scene descriptions to a binary PPM image without using graphics or ray-tracing libraries. The renderer must be general for scenes following the documented schema, not special-cased to the bundled examples.

Command line contract:

  python /app/render.py --scene /app/scenes/public_scene.json --out /app/public.ppm

Required output format: binary PPM P6, header `P6\n<width> <height>\n255\n`, followed by width*height*3 bytes.

Scene schema:
- `width`, `height`: positive integer image dimensions.
- `background`: linear RGB list in [0, 1].
- `ambient`: linear RGB list in [0, 1].
- `camera`: object with `eye`, `look_at`, `up`, and `fov_y_deg`.
- `lights`: list of directional lights, each with:
  - `direction`: vector from the shaded point toward the light source. Normalize it before use.
  - `color`: linear RGB multiplier.
- `objects`: list of analytic primitives. Supported types:
  1. `sphere`: `center`, `radius`, `material`.
  2. `plane`: `point`, `normal`, `material`.
  3. `capped_cylinder`: `base`, `axis`, `height`, `radius`, `material`. `axis` is not guaranteed normalized. Include the curved side and both circular end caps.

Camera model:
- Perspective camera with square pixels and vertical field of view `fov_y_deg`.
- Let `forward = normalize(look_at - eye)`, `right = normalize(cross(forward, up))`, and `true_up = cross(right, forward)`.
- Ray directions pass through pixel centers. For pixel column i and row j: horizontal normalized coordinate is `2*(i+0.5)/width - 1`; vertical normalized coordinate is `1 - 2*(j+0.5)/height`. Scale by `tan(fov_y/2)` and aspect ratio in the usual pinhole-camera way.

Intersection and normal rules:
- Use the nearest positive hit with `t > 1e-5`.
- Sphere normals point outward.
- Plane normals should be normalized as supplied; flip nothing for visibility.
- Capped-cylinder body normal is radial from the cylinder axis. Bottom cap normal is `-axis`, top cap normal is `+axis`, after normalizing the axis.
- If a ray starts inside an object, still report the nearest positive exit hit.

Materials:
- A material may specify a constant `color`: linear RGB in [0, 1].
- Or it may specify `checker` with `color_a`, `color_b`, `u_axis`, `v_axis`, and `cell_size`. Compute `q = floor(dot(point, u_axis)/cell_size) + floor(dot(point, v_axis)/cell_size)`. Use `color_a` when q is even, otherwise `color_b`. This must work correctly for negative coordinates.

Shading:
- Matte ambient + Lambertian directional diffuse only.
- Start with `ambient * base_color`.
- For each light, if `dot(normal, light_dir) > 0` and the point is not shadowed, add `base_color * light.color * dot(normal, light_dir)`.
- Cast hard shadow rays from `hit_point + normal*1e-4` along the normalized light direction. Any object hit with `t > 1e-5` blocks that directional light.
- Clamp final linear RGB to [0, 1]. Convert to output bytes with gamma encoding `round(255 * value ** (1/2.2))`.
- Background color is encoded with the same gamma rule.

The starter /app/render.py currently writes only a placeholder image. Replace it with a correct implementation while keeping the CLI contract above. The bundled /app/scenes/public_scene.json and /app/scenes/cylinder_edge_scene.json are inputs for local validation; do not create fixed-output shortcuts for them.
