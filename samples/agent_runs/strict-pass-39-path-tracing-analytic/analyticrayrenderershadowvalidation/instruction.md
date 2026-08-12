Work in /app. Implement a deterministic analytic CPU ray renderer in /app/render.py.

Objective: render small JSON-described scenes to an ASCII PPM image without using graphics/rendering libraries. The bundled /app/scenes/calibration_scene.json is a calibration input, but your program must be reusable for any scene following the same schema.

Command line contract:

  python /app/render.py SCENE_JSON OUTPUT_PPM [--width W --height H]

If --width/--height are omitted, use scene["image"]["width"] and scene["image"]["height"]. Write a valid P3 PPM file with max value 255. Pixel values must be integers 0..255.

Scene schema and rendering rules:

1. Camera
- scene["camera"] contains eye, look_at, up, and fov_y_degrees.
- Use a pinhole camera and pixel centers.
- forward = normalize(look_at - eye)
- right = normalize(cross(forward, up))
- true_up = cross(right, forward)
- aspect = width / height
- For pixel column i and row j, with row 0 at the top:
  x = (2*(i+0.5)/width - 1) * tan(fov_y/2) * aspect
  y = (1 - 2*(j+0.5)/height) * tan(fov_y/2)
  ray_dir = normalize(forward + x*right + y*true_up)

2. Geometry
Find the closest strictly positive intersection with t > 1e-6. Supported objects:
- sphere: {"type":"sphere", "center":[x,y,z], "radius":r, "material":name}
- plane: {"type":"plane", "point":[x,y,z], "normal":[x,y,z], "material":name}; infinite plane
- cylinder: {"type":"cylinder", "a":[x,y,z], "b":[x,y,z], "radius":r, "caps":true/false, "material":name}; finite cylinder between endpoints a and b. When caps is true, include circular end caps. Side normals point radially outward; cap normals point outward along the cylinder axis.

3. Materials
scene["materials"] maps names to material definitions. Supported material kinds:
- solid: {"kind":"solid", "color":[r,g,b]}
- checker: {"kind":"checker", "color_a":[r,g,b], "color_b":[r,g,b], "scale":s, "axes":["x","z"]}
For checker materials, evaluate in world space at the hit point. Let u and v be the named hit-point coordinates. Use color_a when floor(u*scale)+floor(v*scale) is even, otherwise color_b. Colors in JSON are floats in 0..1.

4. Lighting and shadows
- scene["lighting"]["ambient"] is an RGB ambient multiplier.
- scene["lighting"]["directional"] is a list of lights, each with direction, color, and intensity.
- A directional light direction is the direction from the shaded point toward the light. Normalize it before use.
- Lambertian shading only:
  shaded_rgb = base_rgb * ambient_rgb + sum_over_unshadowed_lights(base_rgb * light_rgb * intensity * max(0, dot(normal, light_dir)))
- Cast hard shadow rays from hit_point + normal*1e-4 in the light direction. If any object is intersected at t > 1e-6, that light is blocked.
- Clamp final linear RGB to [0,1] and convert to PPM using round(value*255) or an equivalent nearest-integer rule.

5. Background
If no object is hit, use a vertical ray-direction gradient:
  t = 0.5*(ray_dir.y + 1)
  color = (1-t)*scene["background"]["bottom"] + t*scene["background"]["top"]

Do not read, copy, or embed reference images. The implementation should compute the image from the scene description at runtime.
