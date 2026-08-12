Work in /app. Implement a reusable deterministic CPU ray renderer in /app/render_scene.py. The existing script is only a placeholder.

Your program must be runnable as:

python render_scene.py /app/scenes/lab_scene.json /app/out.ppm

It must also work for other scene JSON files with the same schema, not only the bundled scene.

Scene format and required rendering behavior:
- Camera:
  - position, look_at, and up are 3-element vectors.
  - fov_y_degrees is the vertical field of view.
  - resolution is [width, height].
  - Use a pinhole camera with pixel-center sampling.
  - Let forward = normalize(look_at - position), right = normalize(cross(forward, up)), and true_up = cross(right, forward).
  - For pixel column i and row j, with row 0 at the top: x = (2*(i+0.5)/width - 1) * tan(fov_y/2) * width/height; y = (1 - 2*(j+0.5)/height) * tan(fov_y/2). Ray direction is normalize(forward + x*right + y*true_up).
- Objects:
  - sphere: center, radius, material.
  - plane: point, normal, material. Plane intersections are two-sided, but the geometric normal used for shading is the normalized normal from the scene file.
  - Use the nearest positive ray hit with t > 1e-6.
- Materials:
  - solid: {"kind":"solid", "color":[r,g,b]}.
  - checker: {"kind":"checker", "color_a":[r,g,b], "color_b":[r,g,b], "scale":number, "u":[...], "v":[...]}. Evaluate in world space at the hit point: q = floor(dot(point,u)/scale) + floor(dot(point,v)/scale). Use color_a when q is even, color_b when q is odd.
- Lighting:
  - Scene light has ambient, diffuse, and direction_to_light.
  - Normalize direction_to_light to get L.
  - Shaded color = material_color * (ambient + diffuse * max(dot(normal,L), 0)) unless the point is shadowed.
  - Hard shadows: cast a shadow ray from hit_point + normal*1e-4 in direction L. If any object is hit at t > 1e-6, remove the diffuse term but keep ambient.
  - Background pixels use scene.background directly, with no lighting.
- Output:
  - Write an ASCII PPM P3 file.
  - Header must include P3, width height, and max value 255.
  - Clamp final linear RGB channels to [0,1] and convert to integer using round(channel*255).

Keep the implementation deterministic and avoid using image/graphics libraries. Standard Python and numerical helpers such as math or numpy are acceptable.
