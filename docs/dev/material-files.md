# Material files (.mtl) and maps: experimental

NewDark 1.29 can draw normal and specular maps. They are named in a text file `wood.mtl` beside the texture
`wood.png` ([research](../research/newdark-hwtl.md)). The module `addon/dark_bin/material_files.py` writes such files
from Blender materials.

**Nothing here was tried in the game.** The add-on has no button for it yet, and the `.bin` export does not use it.
In this page **Document** means NewDark's text files say it, **Inferred** means we conclude it, **Untested** means
nobody knows yet.

## Try it

```bash
blender -b MODEL.blend --python-exit-code 1 --python tools/materials/write_mtl.py -- \
    --out PATH/obj/txt16 --set maps=BAKE            # prints what it would write
    # add --write to write it
```

The `.blend` is not saved or changed.

## What you can write

| `maps` | What happens |
|---|---|
| `FLAGS` | Only the flags below, no pictures. They work without HWTL (**Document**) |
| `IMAGES` (default) | Copies images that are linked straight to the Principled BSDF; the normal map through a *Normal Map* node. The bytes stay the same |
| `BAKE` | Bakes whatever is linked to these inputs, with Cycles |

An input without a link becomes a number in the `.mtl`; it needs no picture.

| Principled input | `.mtl` | Map |
|---|---|---|
| Normal | `shader normal` | `wood_n.png`, RGB |
| Specular IOR Level | `shader specular` | `wood_s.png`, R |
| Roughness | `shader gloss`, 1 − roughness | G |
| Metallic | `shader environment`, and the metal value of `shader specular` | B |
| Emission Color | `shader illumination`, times the emission strength; only if linked | A |

- 1 − roughness fits better than expected. NewDark's exponent is 2/(1−gloss)⁴ − 2 (**Document**). The usual
  conversion of Blender's roughness is 2/roughness⁴ − 2. The shape of the highlight still differs. **Inferred.**
- How strong *Specular IOR Level* must be to look as in Blender is **untested**. `specular_scale` multiplies it.
- Glow keeps the picture's own values (sRGB), and only the brightest of R, G, B. **Inferred**: the game takes the
  colour from the texture.
- A glow map has alpha 0 where nothing glows. We keep the RGB there. The game may change it: `tex_edge_padding 2`
  processes all alpha textures up to 256 pixels (**Document**). Whether that includes these maps is **untested**.
- Not written: height (parallax), cube maps, the old `render_pass` layers.

Other options (`--set NAME=VALUE`; the full list is `OPTIONS` in the module):

| Option | Default | Meaning |
|---|---|---|
| `green` | `UP` | Green above 128 leans to the top of the image (`UP`, Blender's own way) or to the bottom (`DOWN`). NewDark's text says "DX normal format (green … points up)". Most programs call the opposite "DX". **Untested**, so every normal map gets a note |
| `size` | 0 | Size of the maps, a power of two. 0: as the images; for `BAKE` as the Base Color image |
| `alpha`, `uv_clamp`, `no_mipmap`, `ani_rate`, `ani_mode`, `tile_factor` | not written | The flags. They go to every material of the call |

## The bake

- It uses a flat square with UV 0 to 1, not your object. A map belongs to a texture, and a texture may repeat or
  overlap on the object. A bake on the object would lose everything outside 0 to 1.
- The square gets the size that the texture has on the object, because the slope of a *Bump* node depends on it.
- Nodes that depend on the object (Object coordinates, Ambient Occlusion, a noise without UV) can come out
  different. The plan has a note then.
- Everything happens in a scene of its own with a copy of the material. Your scene, selection, mode and render engine
  are not touched. Tested in Blender 4.5.18 and 5.3.1, headless and with a window, also from Edit Mode.
- Blender does not respond during a bake. Time for all maps of a noise material (one PC, two Blenders at once):
  512: 0.6 s, 1024: 2 s, 2048: 12 s. Packing without NumPy: reading an image and writing the PNG takes 0.3 s at 1024,
  about 1.5 s at 2048 and 5 to 6 s at 4096.
- One sample per pixel. Detail finer than a pixel of the map gets rough edges.

## Names

- The `.mtl` belongs to a texture name. Two materials with the same texture share one file; the second is refused with
  a message.
- The name is the one the `.bin` holds: 16 characters with the extension.
- Known limit: two long names that are equal in these 16 characters are refused as the same texture. The `.bin` export
  gives the second one a number instead.
- A map is refused if its name is the texture of another material (`wood_n`).
- The path of the maps in the `.mtl` starts at the folder `obj`. Outside an `obj` folder it is `obj/txt16`.

## Files that are already there

You may edit an `.mtl` by hand. Such a file is never replaced unless you name it. Every file we write carries a
checksum: in the first line of a `.mtl`, in a text chunk of a PNG.

| State | Meaning | `write()` |
|---|---|---|
| `NEW` | not there | writes |
| `IDENTICAL` | the same bytes | leaves it |
| `OURS` | we wrote it and nobody changed it | replaces it |
| `FOREIGN` | edited by hand, from somebody else, or the same map with another extension | keeps it. If named in `backup`: renames it to `.bak1`, `.bak2` … and writes the new one |

- The decision is per file. A hand-tuned `.mtl` stays while its maps are renewed. If the kept `.mtl` does not name a
  new map, a warning says so.
- Maps have the checksum too, so a map only asks if somebody changed it.
- `wood_n.dds` counts as `FOREIGN` for `wood_n.png`: the game takes the first extension in its list
  (**Document**), so our map would be hidden.
- Not checked: other mod folders. An `.mtl` in a folder of lower priority than the texture is ignored (**Document**).

## For developers

```python
from dark_bin import material_files as mf
textures = mf.plan(directory, materials, objs, maps="BAKE", green="UP")  # writes nothing
for t in textures:
    t.material, t.base, t.error, t.notes          # error: why there are no files
    for f in t.files:
        f.name, f.state, f.old, f.data            # old: existing files in its way
lines = mf.write(directory, textures, backup={"wood.mtl"})  # report lines
```

- No `.bin` export is needed. `materials` can come from `export_bin.gather_materials(objs)`.
- A dialog shows all files, asks about each `FOREIGN` one (Keep / Overwrite with backup), passes the chosen names in
  `backup`, or does not call `write()` for Cancel.
- `plan()` makes the maps, so it can take seconds. Do not call it from `draw()`. For a quick list use `maps="FLAGS"`.
- `write()` looks at the folder again. A file edited since `plan()` is kept.
- To leave out a file that is `OURS`, remove it from `t.files` before `write()`.
- An `OSError` (disk full, no rights) comes through. Files written before it stay.
- Use the same `node_texture` value as the export, or the names do not match.
- Test: `tests/blender/test_materials.py`.

## Maps and our shading

The `.bin` stores a light normal per face corner, chosen by the option *Shading* and the material's own setting
([shading](shading.md)).

| Topic | Document | Inferred | Untested |
|---|---|---|---|
| Light normals and normal map | The map's vector is mixed with (0, 0, 1), so it is relative to the surface | The base is the light normal of the `.bin`: *Smooth* gives a round and bumpy surface, *Flat* bumps on flat faces | Whether HWTL uses our light normals or the face normal. `mt_round`, `mt_round_fl` |
| Our maps and *Shading* | | `IMAGES` and `BAKE` never see the mesh normals. One map fits every *Shading* | |
| Tangents | | The `.bin` stores none, so the engine must work them out from the UVs | Mirrored and turned UVs, pieces of cut faces. `mt_uv`, `mt_cut` |
| Static light | HWTL lights are only dynamic lights and AnimLights | Static light stays per corner; bumps may not show in it | The test's second column |
| Unlit faces (`bright`) | | These faces ignore light, so normal and specular maps cannot show. The plan has a note | Whether HWTL lights them after all. `mt_bright` |
| Glow | `shader illumination` × map A | The `.bin` also holds one glow value for the whole material. With a glow map and strength 1 the whole face may glow. Then export without *Use Emission* | `mt_glow` against `mt_glow_map` |
| See-through materials (`.bin` alpha) | | A separate value; no `shader` line changes it | Highlights on glass |
| Texture alpha | Only 0 and 255: alpha test, treated as opaque, "will always render with correct z-sorting". Other values: blended. `force_alpha_key`, `force_full_alpha`, `force_opaque` choose | `force_opaque` makes holes solid | See below |

### Does the order of faces still matter?

- **Document:** `alpha_test_as_opaque` (on by default) avoids errors "where other parts or objects get incorrectly
  drawn on top", and alpha test helps "vegetation that has a lot of intersecting polygons". That sounds like a depth
  test inside one object.
- **DromEd test by the user (2026-12-24):** faces of one object are not depth-tested against each other.
- These two do not fit together. The test may have used another case or renderer. `mt_ord_opq`, `mt_ord_key` and
  `mt_ord_full` have two panels in the wrong order to settle it, with HWTL on and off.
- Until then keep the BSP tree with mode *Full*, also for `force_alpha_key`.
- Mode *Partial* orders only faces whose *material* alpha is between 0 and 1. It does not know a texture with smooth
  alpha or `force_full_alpha`. **Inferred** from our code: do not use *Partial* for these.

## Later: bake from a detailed model

Not built. It is the one bake that depends on mesh normals. Blender bakes the difference between the detailed surface
and the normals of the low model, so these must be the ones the `.bin` gets, not what the viewport shows:

1. Copy the evaluated low model into the bake scene.
2. Take the corner normals from `export_bin.get_mesh(..., shading=...)` (layer `LIGHT_LAYER`; `light_normals` has
   applied *Shading* and the material's setting) and set them on the copy with `normals_split_custom_set`.
3. Bake with *Selected to Active*, a cage distance and a margin.

It also needs a UV map without overlaps, inside 0 to 1. The map then fits only this model and this *Shading*:
changing *Shading* means a new bake. Corners made by a cut are interpolated by the exporter, so cuts should not
break it (**Inferred**). Blender's tangents (MikkTSpace) and the engine's may differ (**Untested**), so do this after
the test package has answers.

## Test package for DromEd

```bash
blender -b --factory-startup --python-exit-code 1 --python tools/materials/test_package.py -- \
    --out FOLDER --core PATH/core/python
```

It writes `FOLDER/mtl_test.zip`: 17 small models, their textures and a README with the steps, the questions and a
table for the answers. The first models are controls: `mt_flag` shows whether the `.mtl` files are found at all,
`mt_num` whether `shader` lines work on objects.
