# NewDark 1.29: the graphics upgrade, and what it means for `.bin` and textures

Read on 2026-12-26. Nothing here is tested in the game.

## Sources

NewDark ships text documents. We read a third-party copy of them in the public repository
[JarrodDoyle/rogue-patcher](https://github.com/JarrodDoyle/rogue-patcher/tree/0e355105dd7d520d0364c5f96d03ae7f9d437353/Resources)
(commit `0e35510`). We did not compare it with the original download. The documents used are
`hwtl_variant.txt`, `material-format.txt`, `modders_notes.txt`, `new_config_vars.txt` and `release_notes.txt`.

**Document** below means those files say it. **Inferred** means we conclude it.

## What is new

1.29 adds a second renderer, HWTL (hardware transform and lighting). The older path (SWTL) stays for the sky
and for inventory models. `toggle_hwtl_enable` switches at run time. **Document.**

New effects: soft shadows, normal mapping, parallax occlusion mapping, screen space ambient occlusion,
environment reflections, specular and glow maps, reflecting water, volumetric fog and light, soft particles.
**Document.**

"Only dynamic lights and anim lights are supported as HWTL lights." Missions need selected lights to get the
*AnimLight* property and a relight. **Document.**

The 1.29 change list has no entry about object models. **Document.**

## `.bin` models

- We found no change to the `.bin` format. The new maps are named in a material file beside the texture, not
  in the model. **Document** for the material file, **inferred** for "no change".
- "Polygon limits for objects have NOT changed", because of 16-bit offsets. **Document.** Our byte budget stays.
  Detail from a normal map costs no polygons.
- The extension of a texture name in the `.bin` is ignored. For `ARROW.GIF` the game takes the first of
  `.dds .png .tga .bmp .pcx .gif .cel` that exists. **Document.** A texture can be upgraded without a new export.

## Textures (these also hold before 1.29)

- PNG, DDS, TGA (also compressed), BMP and PCX (also 32-bit). Sizes are powers of two up to 4096.
  **Document.** View.exe reads only uncompressed TGA and PCX.
- File names are at most 30 characters without the extension. **Document.** The name field in a `.bin` holds 16, with the extension.
- DXT textures do not work where software draws them (menus, loadout screen) and need their own mipmaps.
  **Document.**
- Alpha that is only 0 or 255 is alpha test. Such objects count as opaque by default and need no depth
  sorting. Smooth alpha is blended. **Document.**

## Material files

A texture `name.png` gets a `name.mtl` in the same relative path. "Terrain and object textures can have a
material file". **Document.** The new parameters are these (**document**):

| Line | Map |
|---|---|
| `shader map normal <texture>` | RGB: normal, "DX normal format (green or (128, 255, 128) points up)". A: height for parallax |
| `shader map specular <texture>` | R: specular strength, G: gloss, B: reflection, A: glow |
| `shader map environment <texture>` | a cube map for the reflection, see [Reflections](#reflections) |
| `shader normal`, `height`, `specular`, `gloss`, `environment`, `illumination`, `diffuse` | strengths of the above |

Syntax of the file (**document**, `material-format.txt`): comment lines start with `#` or `//`. The preprocessor commands are
`.ifdef`, `.ifndef`, `.else` and `.endif`; no other one is described. A comment after `;` in the same line is not described,
but the document's own examples have it: `texture * 3 "tex\blink00" ; will only load ...`. That it works for every line is
**inferred**.

One material cannot use both these and the older material layers (`render_pass`, `env_map`, `illum_map`).
**Document.**

For an object texture it would look like this. **Inferred** from the general rules and the water example
(`shader map normal fam/water-n`); not tried:

```
# obj/txt16/stones.mtl
.ifdef HWTL
shader map normal obj/txt16/stones_n
shader normal 1
.endif
```

## Reflections

Added on 2026-12-28 from the same documents. There are two generations, and one material cannot mix them.

| Way | Written as | Picture comes from | Renderer | Since |
|---|---|---|---|---|
| Material layer | `env_map <alpha> <scale> <texture>`, short for a `render_pass` with `uv_source ENVIRONMENT` | a 2D picture or a cube map | DX6: 2D only. DX9: both | before 1.29, version not stated |
| Layer with the mission's map | `env_map <alpha> <scale> * [<texture>]`, or `use_location_envtex` in the pass | *Mission Variables > Environment Maps*: one global map and up to 63 zones, chosen in *Room > Render Options* | same | 1.20 |
| Shader, own surroundings | `shader environment <intensity> <tex_factor> <incidence> <blur>` | **the engine renders the surroundings itself** | HWTL | 1.29 |
| Shader, fixed cube map | the same line and `shader map environment <texture>` | the cube map named, "instead of the dynamically generated one" | HWTL | 1.29 |
| Shader with the mission's map | the same line and `shader use_location_envtex [0-2]` | the mission's map, as above | HWTL | 1.29 |
| Water | `shader water in ...` and `shader water out ...` | not described | HWTL | 1.29 |

**Document**, except "Since" for the HWTL rows: the documents say that 1.29 introduces HWTL, so its lines are
new too (**inferred**).

So cube maps as such are old. New in 1.29 are the `shader` lines and the surroundings drawn live.

- **Live surroundings:** "Dynamic environment mapping" is in the feature list. `env_enable` is 1 by default; 1, 2, 3 or 6 is
  the number of frames it takes to update all six cube map faces, 0 is off. `env_size` is 256, `env_obj_size` leaves out small
  objects, `env_mtl_enable` draws material layers in it. `toggle_env_enable` switches at run time. **Document.**
- **Strength** is `intensity * lerp(1, B, tex_factor)`, with B the blue channel of the specular map, times
  `lerp(1, 1 - dot(N, V), incidence)`. The *metal* number of `shader specular` tints it like the highlights. Gloss
  and `blur` make it soft. **Document.**
- **`use_location_envtex`:** 0 off; 1 the mission's map if there is one, otherwise the texture named; 2 the mission's map,
  otherwise the pass is skipped. What 2 does without a map in a `shader` material is not described. **Document.**
- **Cube map file:** a DDS. In DX6 the game loads only the X+ face, as a 2D picture. The game makes no smaller copies (mipmaps), so
  the file must hold them. The documents advise at most 512 for cube maps with specially blurred mipmaps. **Document.**
- **Making one:** `envbox` in DromEd's game mode saves six pictures from where the player stands; switch
  `d3d_disp_scaled_2d_overlay` off first. Faces: X+ west, X- east, Y+ top (turned 90 clockwise), Y- bottom (90
  counter-clockwise), Z+ south, Z- north. **Document.**

One file for both renderers. **Inferred** from the rules above; not tried:

```
.ifdef HWTL
shader map specular obj/txt16/stones_s
shader environment 0.5 1 0.5 0.2
// without the next line the game uses the live surroundings
shader map environment tex/envmaps/hall
.else
env_map 0.3 1 tex/envmaps/hall
.endif
```

**For Viewer2** (nothing is built): a cube map named by `shader map environment` could be drawn as it is. Live surroundings and
the mission's maps exist only in a running mission, so a viewer can only put a stand-in there, such as a plain sky and floor, and
must say so.

## For our tool

- The exporter needs no change for this. A normal map is a texture plus a `.mtl` file beside it.
- Experimental: `material_files.py` writes `.mtl` files and maps ([material files](../dev/material-files.md)).
- Our light normal tricks (`tools/viewer/showcase.py`) still set the corner lighting. Whether HWTL bends those
  corner normals with the map is open.
- The importer already looks for a texture with the same name and another extension.

## Open

- What does `shader environment` show when `env_enable` is 0 and the material names no cube map?
- Do several reflecting objects share one live cube map, and from which point is it drawn?
- Do the `shader` maps work on object textures? The general rules say objects have materials; the HWTL notes
  do not name objects. A
  [news article](https://www.generationamiga.com/2026/09/19/thief-gold-and-thief-ii-get-major-graphics-upgrade-and-guards-can-now-spot-your-shadow/)
  says objects can use them.
- Characters (MESH models)? Material layers do not work on them.
- How does the engine get tangents? A `.bin` stores none.
- What does a normal map look like under static light only?
- Which green direction Blender's bake needs for "DX format".
- Is the `bright` material flag the same as the "self-illuminating object polygons" of `selfillum_mult`?

The [test package](../dev/material-files.md#test-package-for-dromed) has a model for most of these points.
