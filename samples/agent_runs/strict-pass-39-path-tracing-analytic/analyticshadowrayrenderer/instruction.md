Work in /app. Complete the reusable CPU ray renderer in /app/render_scene.py.

Objective: implement a deterministic analytic renderer for small scientific visualization scene files. The renderer must read a JSON scene, trace one primary ray per pixel, shade analytic primitives, cast hard shadow rays, and write an ASCII PPM image. A starter script and one example scene are already present at /app/render_scene.py and /app/scenes/lab_scene.json.

Required command line interface:

    python render_scene.py SCENE_JSON OUTPUT_PPM [--width W --height H]

If --width or --height is omitted, use the corresponding values from the scene JSON field `image.width` and `image.height`. If one override is supplied, the other unspecified dimension still comes from the scene file. The program should exit nonzero for malformed scenes or unsupported primitive/material types.

Scene format to support:
- `image`: `{ "width": int, "height": int }`
- `camera`: `{ "eye": [x,y,z], "look_at": [x,y,z], "up": [x,y,z], "fov_y_degrees": float }`
- `background`: RGB float triple in [0,1]
- `ambient`: RGB float triple in [0,1]
- `lights`: list of directional lights, each `{ "direction": [x,y,z], "color": [r,g,b], "intensity": float }`. The direction vector points from the shaded surface toward the light.
- `objects`: list of analytic primitives:
  - sphere: `{ "type": "sphere", "center": [x,y,z], "radius": float, "material": ... }`
  - plane: `{ "type": "plane", "point": [x,y,z], "normal": [x,y,z], "material": ... }`
- Materials:
  - matte: `{ "type": "matte", "color": [r,g,b] }`
  - checker: `{ "type": "checker", "color_a": [r,g,b], "color_b": [r,g,b], "scale": float, "axes": ["x","z"] }`. Evaluate in world space at the hit point. For the listed axes, compute `sum(floor(coord * scale))`; use `color_a` when the sum is even, otherwise `color_b`. The axes list may contain any two or three of `x`, `y`, `z`.

Camera and ray requirements:
- Use a pinhole perspective camera.
- Let `forward = normalize(look_at - eye)`, `right = normalize(cross(forward, up))`, and `true_up = cross(right, forward)`.
- For pixel column `i` and row `j`, use the pixel center. With image width W and height H:
  - `aspect = W / H`
  - `tan_half = tan(fov_y_degrees / 2)`
  - `px = (2*(i+0.5)/W - 1) * aspect * tan_half`
  - `py = (1 - 2*(j+0.5)/H) * tan_half`
  - ray direction is `normalize(forward + px*right + py*true_up)`.

Intersection and shading requirements:
- Choose the nearest positive intersection with `t > 1e-6`.
- Sphere normals point outward from the center. Plane normals are the normalized scene normal as supplied.
- If a ray misses all objects, use the background color.
- For a hit point, compute base material color, then:
  - start with componentwise `ambient * base_color`
  - for each directional light, cast a shadow ray from a small offset along the surface normal toward the normalized light direction
  - if no object blocks that shadow ray at positive distance, add `base_color * light.color * light.intensity * max(0, dot(normal, light_direction))`
- Clamp final linear RGB values to [0,1]. No gamma correction is needed.

PPM output requirements:
- Write ASCII PPM/P3 only.
- Header must contain width, height, and max value 255.
- Convert each channel from [0,1] to integer 0..255 by rounding to the nearest integer after clamping.
- The renderer must not use graphics libraries or external ray-tracing packages. Standard Python and numerical helpers such as `math` are sufficient.

The implementation should be general for any scene following the documented format, not just /app/scenes/lab_scene.json.
