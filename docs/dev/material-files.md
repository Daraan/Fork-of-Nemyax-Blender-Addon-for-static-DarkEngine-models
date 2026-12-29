# Material files (.mtl) and maps: experimental

NewDark 1.29 can draw normal and specular maps. They are named in a text file `wood.mtl` beside the texture
`wood.png` ([research](../research/newdark-hwtl.md)). The module `addon/dark_bin/material_files.py` writes such files
from Blender materials. `addon/dark_bin/material_import.py` reads them back when a `.bin` is imported ([Import](#import)).
A user can also build the `.mtl` of a material by hand ([Material builder](#material-builder)).

**Nothing here was tried in the game.** The `.mtl` export is separate from the `.bin` export; the `.bin` export writes
only the `.mtl` files that were built by hand ([The .bin export](#the-bin-export)).
How to use it is in the [user guide](../guide/materials.md). This page is the reference, and for people and agents who
change the code: start at [For developers](#for-developers).

In this page **Document** means NewDark's text files say it, **Inferred** means we conclude it, **Untested** means
nobody knows yet.

## Try it

```bash
blender -b MODEL.blend --python-exit-code 1 --python tools/materials/write_mtl.py -- \
    --out PATH/obj/txt16 --set maps=BAKE            # prints what it would write
    # add --write to write it
```

The `.blend` is not saved or changed. The script ends with exit code 1 if something could not be written.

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
| Roughness | `shader gloss`, 1 − roughness, at most 0.99 | G |
| Metallic | `shader environment`, and the metal value of `shader specular` | B |
| Emission Color | `shader illumination`, times the emission strength; only if linked | A |

- 1 − roughness fits better than expected. NewDark's exponent is 2/(1−gloss)⁴ − 2 (**Document**). The usual
  conversion of Blender's roughness is 2/roughness⁴ − 2. The shape of the highlight still differs. **Inferred.**
- Gloss stays below 1: NewDark's formula divides by zero there.
- How strong *Specular IOR Level* must be to look as in Blender is **untested**. `specular_scale` multiplies it.
- Glow keeps the picture's own values (sRGB), and only the brightest of R, G, B. **Inferred**: the game takes the
  colour from the texture.
- A glow map has alpha 0 where nothing glows. We keep the RGB there. The game may change it: `tex_edge_padding 2`
  processes all alpha textures up to 256 pixels (**Document**). Whether that includes these maps is **untested**.
- A glow image with alpha: `IMAGES` copies its colours and ignores the alpha. Blender shows less glow where alpha is
  low, and `BAKE` gives what Blender shows. A note says so. In a 16-bit image the colour is lost where alpha is 0.
- Images with more than 8 bits are written with 8. Images of different sizes are scaled to the largest one.
- A muted link counts as no link, as in Blender. `IMAGES` leaves out an input it cannot copy (box projection, nodes in
  between, wrong Color Space) and says so; use `BAKE`.
- Not written: height (parallax), cube maps, the old `render_pass` layers.

Other options (`--set NAME=VALUE`; the full list is `OPTIONS` in the module):

| Option | Default | Meaning |
|---|---|---|
| `green` | `UP` | Green above 128 leans to the top of the image (`UP`, Blender's own way) or to the bottom (`DOWN`). NewDark's text says "DX normal format (green … points up)". Most programs call the opposite "DX". **Untested**, so every normal map gets a note |
| `size` | 0 | Size of the maps, a power of two. 0: as the images; for `BAKE` as the Base Color image |
| `alpha`, `uv_clamp`, `no_mipmap`, `ani_rate`, `ani_mode`, `tile_factor` | not written | The flags. They go to every material of the call; from Python `per_material` sets them for one |

## The bake

- It uses a flat square with UV 0 to 1, not your object. A map belongs to a texture, and a texture may repeat or
  overlap on the object. A bake on the object would lose everything outside 0 to 1.
- The square gets the size that the texture has on the object, because the slope of a *Bump* node depends on it.
- Nodes that depend on the object (Object coordinates, Ambient Occlusion, a noise without UV) can come out
  different. The plan has a note then.
- Everything happens in a scene of its own with a copy of the material. Your scene, selection, mode and render engine
  are not touched. Tested in Blender 4.5.18 and 5.3.1, headless, also from Edit Mode. With a
  window, and with an undo between list and bake, it was tried by hand only.
- Blender does not respond during a bake. Time for all maps of a noise material (one PC, two Blenders at once):
  512: 0.6 s, 1024: 2 s, 2048: 12 s. Packing without NumPy: reading an image and writing the PNG takes 0.3 to 0.7 s
  at 1024, 1.5 to 3 s at 2048 and 5 to 11 s at 4096 (the same PC on different runs).
- One sample per pixel. Detail finer than a pixel of the map gets rough edges.

## Names

- The `.mtl` belongs to a texture, not to a material: the game looks for `<texture name>.mtl`.
- The texture name is the one the `.bin` holds. `node_texture` is the export's option *Texture name from image* and must have the same value: on, the Base Color image's name; off, the material's name. The test exports a
  `.bin` with both values and compares.
- The texture must be there too, in the same path of the game or a mod. If the output folder has no image with that
  name, a note says so.
- Two materials with the same texture share one `.mtl`. If they need the same files, one set is written. If not, the
  first material makes the file, the second gets an error that names the difference, and the first gets a warning. A
  material of the `.blend` that is not part of the call gives the same warning, also if it could not have a `.mtl` of
  its own.
- "The same files" means: the same `.mtl` lines, the same size of the maps, and the same images or nodes behind them.
  For `BAKE` the node trees are compared (types, values, links), so a copied material counts as the same. An image
  that was loaded twice (`wood.png.001`) counts as one. Not compared: how large the texture is on the objects of each material.
  The strength of a *Bump* follows the first material.
- If two `.blend` files use the same texture with different settings, the last one written counts. The list and the
  report then say "last written for material X". That is information, not a question. If both materials have the same
  name, such as `Material`, the line is missing: we cannot tell them apart.
- A material name such as `wood.001` as texture name: the game ignores extensions (**Document**), so `.001` probably
  does not count (**Inferred**) and the files are `wood.mtl` and `wood.png`. A note says so.
- The name in the `.bin` has at most 16 characters, with the extension. Two longer names that are equal then get a
  number, and so do their `.mtl` files. The numbers depend on the order: plan with the materials of one model, from
  `export_bin.gather_materials`.
- A material is refused if one of its maps would have the name of another material's texture (`wood_n`).
- The path of the maps in the `.mtl` starts at the folder `obj`. Outside an `obj` folder it is `obj/txt16`.

## Files that are already there

You may edit an `.mtl` by hand. Such a file is never replaced unless you name it, or a material's text was opened from
it ([Material builder](#header-and-file-states)). Every file we write carries a
checksum and the texture name: in the first two lines of a `.mtl`, in a text chunk of a PNG.

| State | Meaning | `write()` |
|---|---|---|
| `NEW` | not there | writes |
| `IDENTICAL` | the same bytes | leaves it |
| `OURS` | we wrote it for this texture and nobody changed it | replaces it |
| `OPENED` | the `.mtl` without our header that the material's text was opened from, unchanged since | renames it to `.bak1` … and writes the new one |
| `FOREIGN` | edited by hand, from somebody else, built from another text, written for another texture, the same map with another extension, a picture that a material in Blender uses, or see [Export after an import](#export-after-an-import) | keeps it. If named in `backup`: renames it to `.bak1`, `.bak2` … and writes the new one |

- The decision is per file. A hand-tuned `.mtl` stays while its maps are renewed. If the kept `.mtl` does not name a
  new map, a warning says so. The other way round too: a new `.mtl` that uses a map we did not make.
- A file is written completely or not at all. If a write fails, the old file is put back, the `.mtl` is not written
  without its maps, and the other materials go on.
- If you copy our `wood.mtl` to `brick.mtl`, the copy is yours: exporting brick asks (`f.why`: "written for texture
  wood"). Files from before the texture name was noted have none. They count as ours, as before.
- Maps have the checksum too, so a map only asks if somebody changed it.
- `wood_n.dds` counts as `FOREIGN` for `wood_n.png`: the game takes the first extension in its list
  (**Document**), so our map would be hidden.
- Not checked: other mod folders. An `.mtl` in a folder of lower priority than the texture is ignored (**Document**).

## A source image where the map would go

Your own normal map may already be `txt16/brick_n.png`. Our map has the same name. It would replace your source, and
the next run would read our map as the source.

- A finished normal map with the right green direction is used as it is: only the `.mtl` is written (`IMAGES`).
  It must be saved: the game reads the file, not what Blender holds.
- In all other cases (a roughness image `brick_s.png`, another green direction, `BAKE`) the file counts as `FOREIGN`: the
  window asks, and a script keeps it (user decision: warn and ask, do not refuse).
- **Keep** keeps all files of that material, also the `.mtl`: a new `.mtl` would not fit the old map.
- **Overwrite with backup** renames the source to `.bak1`. The material in Blender still points to the old name, so it shows
  our map after a reload, and the next export would take that as the source. The window says so.
- This counts for every material of the `.blend` that shows the picture (`used_files()`), and also if this export leaves the
  picture out, for example for its Color Space.
- The window comes before the maps are made, so it asks for each such file. `write()` leaves a file alone whose pixels are
  the same, whatever the answer.

## Import

The `.bin` importer looks for `<texture name>.mtl` in `txt16` and `txt` beside the model, first in the folder of the
texture. Its maps must lie in these two folders as well. The import writes no file.

| `.mtl` | In Blender |
|---|---|
| `shader map normal`, `shader normal` | *Normal Map* node, *Strength* |
| `shader specular` | *Specular IOR Level*: number, or R of the map |
| `shader gloss` | *Roughness* = 1 − gloss: number, or G |
| `shader environment` | *Metallic*: number, or B |
| `shader illumination` with a map | *Emission Color* = texture × A^2.2, *Emission Strength*. The colour from the texture is **inferred** |
| `force_opaque`, `force_alpha_key`, `force_full_alpha` | *Alpha in .mtl* |
| `uv_clamp`, `no_mipmap`, `ani_*`, `tile_factor`, `terrain_scale`, `edge_padding` and other simple flags, `shader height`, `shader diffuse`, `shader illumination` without a map | Not shown. Kept in the material property `dark_mtl_lines`, and every `.mtl` export writes them again. You can edit or delete it |
| `render_pass`, `env_map`, `illum_map`, `shader water`, cube maps, unknown lines, the part that is not for HWTL | Not used. The report names them |

- Missing numbers are 0, NewDark's default (**Document**). A `.mtl` without any `shader` line leaves these inputs alone.
  A normal map without `shader normal` therefore does not show; the report says so.
- **Lines that were missing:** the material property `dark_mtl_absent` names them. An export leaves such a line out as long
  as its value is unchanged. `all`: the file had no `shader` line.
- **Green:** we write the direction as a comment (`# green 255 = towards the top of the image`), because the format has
  no place for it. The importer reads that comment. Without it, it takes *up* and the report says so. *Down* becomes
  *Convention: DirectX* in Blender 5, and three nodes that turn green in 4.5.
- **Glow of the `.bin`:** the `.bin` has its own glow value, which can differ from the map's strength (export without *Use
  Emission*). Then the material property `ILLUM` keeps the value of the `.bin`, and the `.bin` export uses it as long as
  the *Mix* node of the import is somewhere behind *Emission Color*. With other nodes *Emission Strength* counts. The `.mtl`
  export takes *Emission Strength*. A `.mtl` has four digits; if both give the same four, Blender gets the number of the `.bin`.
- `.ifdef HWTL` is true, `DX6`, `0` and settings of the game (`$name`) count as not set; the report names the last ones.
  `include` works for files of the same folder. Text behind a `;` is a comment ([source](../research/newdark-hwtl.md#material-files)).
- **Brackets** count only after `render_pass`: in the same line, or in the next one that is no comment and no `.ifdef`. If its bracket is never closed, the rest of the file is not used, and the
  report says so.
- Of a line that is there twice the last one counts; the report names the others. It names 8 unused lines, the system
  console up to 500.
- **Import again:** a map that is already loaded is read again from its file, unless you painted on it and did not save.
  A material with maps is only used again for a `.bin` that has the same `.mtl`. Without one, or with the option off, you get
  a material without maps.
- **Files of others:** paths are only compared with the names in `txt16` and `txt`, so nothing outside can be opened, not even
  through a link. Limits: 256 KB for a `.mtl` with all its includes, 5000 lines each, 32 includes, 4096 pixels for a map (read from its header before
  Blender loads it). What is broken gives a line in the report.
- Blender cannot read PCX and CEL maps. GIF maps are read by `gifread.py` and packed into the `.blend`. An export
  writes such a map as PNG. In its own folder a GIF map is used as it is, like a PNG map (`gif_of`); once it is painted on,
  the window asks, because the `.gif` is the same map with another extension.

### Export after an import

The importer marks its nodes (`dark_mtl`). The exporter knows such maps and copies them, in *Copy images* **and** in *Bake*:
same size, all four channels, also those that no line uses and the height in a normal map. If you change nodes in between or
put another picture on one input, that input is exported as always and the other channels still come from the map. For the
glow that means every change of the *Mix* and *Power* nodes. A *UV Map* node changes nothing
if it names the map that is used anyway. Another UV map or a *Mapping* node does.

An export into the folder where the maps lie leaves them alone and writes only the `.mtl`. If a map would have to change there
(other green direction, another picture on one input), the window asks, as for any
[source image](#a-source-image-where-the-map-would-go).

It also asks if no material shows the imported map any more, because its file may be the only copy. The import marks the image
and gives it a *Fake User* for that. To end the questions, delete the image in Blender. The protection needs the image at its place: it ends if the image is packed (then the pixels are in the
`.blend`) or gets another path, and there is none for a map that was missing at the import.

**A map that cannot be read:** if the file behind an *Image Texture* node is gone, the material is refused and the file is
named. *Bake* checks every node that it bakes, and both ways check the imported maps. Otherwise Cycles would bake its
magenta. The texture itself may be missing if nothing is baked from it. Nodes behind a muted link, or a glow with *Emission Strength* 0, do not count.

**Lines that would get lost:** if the export of an imported material would drop the `shader map` lines or all `shader` lines
of our `.mtl` in the folder, that `.mtl` counts as `FOREIGN`: the window asks, and *Keep* is the default. This happens after
an import that did not find a map, and with *No maps*.

Tested in 4.5.18 and 5.3.1 (`tests/blender/test_material_import.py`): scene, export A, import, export B gives the same `.mtl`
lines and the same pixels, for the chest and for every line and channel the exporter writes, with both modes on both sides.

What does **not** come back:

| What | Why |
|---|---|
| The first two lines of a `.mtl`, the text chunk in a PNG | They name the material. After an import it is called like the texture: `oak.png`, not `oak` |
| Numbers below 0.00005, and the lines or the map that only they use | A `.mtl` has four digits, so they are 0. The import report names a map that no line uses |
| Images and nodes behind the maps (*Bump*, *Noise*, separate pictures) | The files hold only the result |
| Colour of the glow | A map holds one value for the glow |
| The options *green*, *size*, `specular_scale` | Each export uses its own. With another *green* the map is turned, with *size* it is scaled. `specular_scale` is already in the numbers |

Files of others, in addition:

| What | Why |
|---|---|
| Lines the report calls "not used" | No place in Blender |
| Flags inside `.ifdef HWTL` come back outside of it, so they also count without HWTL | The import keeps the line, not the place |
| Comments, order of the lines, `include`, upper case | The export writes its own form |
| Names of maps | In another folder they become `<texture>_n` and `<texture>_s` |
| Metal and reflection with different numbers; incidence and blur of `shader environment` | Blender has one *Metallic*. The export writes 0 and 1. The report says so |
| `shader gloss` above 0.99 as a plain number | The export stays below 1 |
| More than four digits behind the point | The export rounds |
| DDS, TGA, BMP, GIF, 16-bit maps | Become PNG with 8 bits |
| Maps whose size is not a power of two | The export into another folder refuses the material, as for any map. Choose a *Map size* |

## Material builder

*Material Properties > Dark BIN > Material file (.mtl)*, and the same panel in the Shader Editor's sidebar, tab
*Dark BIN*. It edits the `.mtl` itself, as [Viewer2's builder](viewer2.md#material-builder) does. Design and reasons:
[plan](../plans/mtl-builder-blender.md); where the two differ, the code counts.

| Module | Job |
|---|---|
| `core/crates/newdark-mtl` | The rules, no window: `matdoc.rs` (table of parameters, lines, edits, checks, presets) and `mtl.rs` (what a renderer reads). Viewer2 uses the same crate |
| `core/crates/darkbsp-py/src/mtl.rs` | `darkbsp._native.mtl`: table and reading as JSON, edits as text in, text out |
| `core/python/darkbsp/mtl.py` | `darkbsp.mtl`: `TABLE`, `read()` and the edits. Raises `ImportError` without the native core |
| `addon/dark_bin/material_text.py` | The text of a material: header, open, save, pictures, its recipe for the export, the `.bin` hook. No UI |
| `addon/dark_bin/material_builder.py` | Properties made from the table, panel, operators, file drop, small pictures |
| `addon/dark_bin/material_preview.py` | The nodes that show the text in the viewport |

Without the core the panel says so, and the text can still be edited in the Text Editor. An export of a material with
a text is then an error.

### Who owns the .mtl

`Material.dark_mtl_text` points to a Text data-block.

- **No text:** the exporters write the `.mtl` from the nodes, as described above.
- **With a text:** the text is written as it is. The nodes only give the maps that it names (`<texture>_n`,
  `<texture>_s`). The flag options (`alpha`, `uv_clamp` ...) do not reach it, and *Alpha in .mtl* is grey. If a
  normal map is made, the comment that names the green direction is rewritten to fit it.
- Materials with the same texture: the one with a text counts, and the others get a note.
- Unlinking the text goes back to the nodes. Two materials can share a text.

### Header and file states

A file written from a text starts with the checksum line of every `.mtl` we write, and a second line with `BUILT`
instead of `WRITTEN`: `# <material>: built by hand in the Blender add-on dark_bin (experimental) for texture <base>`.
The text holds no header: it is taken off on opening and put on when writing. A file must be UTF-8, at most 256 KB and
2000 lines. A byte order mark is dropped; CRLF becomes LF in the text and CRLF again in the file.

`known()` says which files a text may replace without a question: `{checksum: OPENED or OURS}`. `OPENED` is the file it was
opened from, `OURS` what was written from it: the last 21 checksums on the text, and those of this session in `WROTE`,
because an undo takes back the text's property, but not a file. The states are those of
[Files that are already there](#files-that-are-already-there):

- `OPENED`: replaced without a question, and kept as `.bak1`. Also a built file, because it is somebody's work.
- A built file that is not in `known()` is `FOREIGN` ("built by hand from another .mtl text"): for an export from nodes,
  from another text, or after the text was unlinked or deleted.
- A built file that was written from this text is `OURS`.

A text is known by `dark_mtl_id`, not by its name: a new text of the same name must not take over the files of the old
one. Blender's own copy of a text has the same id. Then neither of the two replaces a file without a question, until one
of them is written and gets a new id. Loading a `.blend` empties `WROTE`, so an older state of a file asks before it
replaces later work. *Save* is a step of undo, else an undo after *Save as* would lead the next *Save* to the old file.

### Custom properties

| On | Name | Meaning |
|---|---|---|
| Text | `dark_mtl_file` | The file it was opened from or saved to. No `Text.filepath`: the Text Editor's own Save would write without a backup |
| Text | `dark_mtl_disk` | Checksum of the file that was opened |
| Text | `dark_mtl_id`, `dark_mtl_saved` | Which text it is, also after a rename; checksums of the last files written from it |
| Text | `dark_mtl_crlf` | Its line ends are CRLF |
| Text | `dark_mtl_pictures` | `{name in the .mtl, lower case: path}` of chosen pictures that are not beside the `.mtl` yet. They are copied there when it is written, never over a file |
| Text | `dark_mtl` | Registered group: `part` (the tab) and `l0` to `l399`, the controls of the lines |
| Material | `dark_mtl_text` | The text that owns the `.mtl` |
| Material | `dark_mtl_preview` | The preview is on |
| Material | `dark_mtl_file` | Set by the importer: the `.mtl` it was imported with. The panel offers it. Not the property of the same name on a text |
| Node, node group, image | `dark_mtl_preview_of` | Of the preview. Nodes: `True`. Group: its version. Image (also one that the user had loaded): the file's time last seen |
| The user's Material Output | `dark_mtl_output_before` | It was active before the preview. The exporters follow it |
| Our Material Output | `built`, `no_nodes` | What the nodes were made for; the material had *Use Nodes* off |

### The controls

- `make_classes()` turns the table into properties at `register()`: `p<n>_<k>` is argument `k` of parameter `n`,
  `c<n>` a colour field for `r g b`, `raw` a whole line.
- They store no value. `get` reads a word of the text, `set` writes it through `darkbsp.mtl`, so typing in the Text
  Editor and the controls cannot disagree. A control finds its line number in `path_from_id()` (`dark_mtl.l12`).
- A `set` that would write the same number changes no byte. A line that is unknown, or has a word where a number
  belongs, shows as raw text.
- The first 400 lines have controls (`ROWS`). Over 2000 lines the panel shows none.
- *Save* writes without a file dialog only if the name of the text's file is the texture's name (`saved_as`).
- The panel takes the texture's name from the Base Color image (`SAME_IMAGE`), as *Texture name from image* on. With
  that option off, the texture name is the material's, so an export writes `<material>.mtl`. Maps that the text
  names after the image are then not made from the nodes, and a warning says so.
- Folder of the `.mtl` (`home()`): where the text was opened or saved, else the folder of the Base Color image.
  Without either, files are "not checked".

### Preview

*Show in viewport* (`material_preview.py`):

- It adds marked nodes in a frame: image nodes, one group (*NewDark HWTL* for `shader` lines, else *NewDark layers*)
  and a Material Output of its own, which becomes the active one. The user's nodes and links stay. Off removes all of
  it and gives the old output back its place. A user output with a target of its own still wins in that engine, and the
  panel says so.
- The tab *Without HWTL* shows what the older renderers read; the other tabs show HWTL.
- A changed number only sets a socket. The nodes are built again if the group, the clamp or a picture changes, also
  when a map file was written again.
- `sync()` runs when the text is given to a material, after each edit by the panel, after a tab change and on the
  switch. A timer (`tick()`, every 0.5 s, not in background mode, not during an export or a render) follows typing and
  new or lost maps, for about 10 ms, and goes on with the other materials the next time. `sync()` writes only what
  differs, so an idle timer makes Blender evaluate nothing. `read()` keeps its result until the text or one of the
  folders and files that it looked at changes.
- The exporters look past it: `_surface_shader()` follows the output that was active before, and `used_files()` does
  not count the preview's images as users of a file.

### The .bin export

With *Built .mtl files* (`mtl_files`, expert, on) `export_steps()` calls `material_text.write_beside()`. For materials
with a text it writes the `.mtl` into `txt16` beside the `.bin` (made if missing), with the maps that are missing there
and can be copied. It never bakes and never replaces a map. A map that would need a bake for one of its channels is not
made at all, and the report says so each time. If the normal map is not written, the comment on green stays as it is. A `FOREIGN` `.mtl` stays, with a warning; an `OPENED` one is replaced
with a backup. Without a text nothing happens. From a script, pass `mtl_files` to `export_bin.do_export`.

## For developers

### How it fits together

```
plan()   names, states, .mtl text      quick: no pixels, no bake, safe for a popup
  recipe()        what one material needs: linked inputs, numbers, map names, size
  state()         what lies in the folder: NEW, IDENTICAL, OURS, FOREIGN
make()   pixels, one material per step
  copied_maps()   IMAGES: bytes of the linked images
  baked_maps()    BAKE: Cycles, flat square, a scene of its own
  map_files()     channels packed, green turned, PNG with checksum
write()  looks at the folder again, then writes. The .mtl comes last
```

`make()` calls `recipe()` again and compares `needs()`: the user may have changed the material since `plan()`. That
includes materials that only share the files of another one.

| File | Job |
|---|---|
| `addon/dark_bin/material_files.py` | The export from nodes, file states, writing. `recipe()` hands a material with a text to `material_text`. No operator, no `bpy.ops` but the bake, no dialog text |
| `addon/dark_bin/material_import.py` | `load()` reads a `.mtl`, `apply()` builds the nodes. `packed()` and `packed_normal()` in `material_files.py` read them back: change both together |
| `addon/dark_bin/material_ui.py` | The export dialog, the question before a file is replaced, progress, report |
| `tools/materials/write_mtl.py` | Command line for it |
| `tools/materials/test_package.py` | Models and questions for DromEd |
| `tests/blender/test_materials.py` | Its tests |
| `tests/blender/test_material_import.py` | Import, and the full cycle export, import, export |
| `tests/blender/test_material_ui.py`, `gui_material_ui.py` | Tests of the dialog, without and with a window |
| `tools/docs_media/make_examples.py`, `mtl_pictures.py` | The chest of the user guide and its pictures |
| `tests/wrapper/test_mtl.py` | `darkbsp.mtl`, plain Python |
| `tests/blender/test_material_builder.py`, `gui_material_builder.py` | The builder, without and with a window |

The builder's modules are listed under [Material builder](#material-builder).

### Rules that must not break

Each has a test. If you change one of these on purpose, ask the user first.

| Rule | Why | Test (text of the `check`) |
|---|---|---|
| A file that is not ours, or was edited, is never replaced without a backup | Users tune `.mtl` files by hand | "hand-edited .mtl: FOREIGN", "a .dds that would hide the map: FOREIGN" |
| `write()` looks at the folder again | A file can be edited while the popup is open | block "states, and what write() keeps" |
| A file is whole or not there, the `.mtl` comes last | A `.mtl` must not name a map that is missing | block "failed writes" |
| The user's scene, selection, mode and `bpy.data` stay as they are | The export runs in the middle of their work | "scene, mode, selection, node trees and bpy.data as before" |
| The names are those of a real `.bin` export | The game looks for `<texture name>.mtl` | block "the names in a real .bin" |
| A source image of any material is never overwritten by our map without a question, and *Keep* keeps the `.mtl` with it | The next run would read our map as its source | blocks "a source image that lies where our map goes" and "a source is safe also where" |
| "The same files" is only said if it is true | The second material would silently get the wrong maps | block "two materials with one texture" |
| The green direction is named in the `.mtl` and noted in the report | It is **untested** | "a DirectX image is turned for UP" |
| What a user can get wrong comes back as text | An exception would hide the report of the other materials | checks on `error` |
| An import writes nothing and opens nothing outside `txt16` and `txt` | `.mtl` files come from anybody | `test_material_import.py`, `test_hostile`, and every `load()` there |
| Export, import, export: same `.mtl` lines, same pixels | An import must not wear a model down | `test_material_import.py`, `test_cycle`, `test_chest` |
| The `.bin` does not depend on the option *Material files (.mtl)*. It is **not** the same as before the import: vertices, lights and polygons can differ, also without the option | A material must not change the model | `test_cycle`, `test_glow_digits` |
| An imported map that the `.blend` still links at its place is never replaced without a question. It is never baked from a missing file, or left out without a note | The file may be the only copy | `test_own_folder`, `test_check_import`, `test_missing`, `test_changed_nodes` |
| No NumPy in `material_files.py`, and no packages that Blender does not ship | The module needs nothing else. `material_import.py` (GIF pixels) and `material_builder.py` (small pictures) use Blender's NumPy | none: look at the imports |
| No claim about the game without a test in the game | NewDark's text and a DromEd test already disagree once: [the order of faces](#does-the-order-of-faces-still-matter) | none |
| A built file is not replaced by an export from nodes or from another text without a question | It was made by hand | `test_material_builder.py`: "the export asks", "kept" |
| An edit changes only its line; the same value changes no byte | Comments and unknown lines belong to the user | "the same value changes no byte"; Rust: `text_keeps_every_byte_and_an_edit_changes_only_its_line` |
| The `.bin` and the export plan are the same with the preview on, and off leaves the nodes as they were | A preview must not change the model | ".bin, .mtl plan and values are equal with the preview on", "off leaves the nodes as they were" |
| The `.bin` export makes no half map and replaces no map | The next export would take it for finished | "no half map, said each time", "a map that is there stays" |
| Drawing the panel adds no data to the `.blend` | Blender does not allow it in `draw()` | `gui_material_builder.py`: "and no image stays in the file" |

### Change something

| Task | Where |
|---|---|
| A new flag from NewDark's `material-format.txt` | `OPTIONS`, `FLAGS`, `flag_lines()`, the table above, block "flags and numbers" of the test |
| Another Principled input in the specular map | `CHANNELS` (position = channel), `shader_lines()`, `values` in `recipe()`, the 0 to 1 direction in `map_files()` |
| A third map, for example height | `recipe()` (names in `r.maps`, `lies_at`, `taken` in `plan()`), `map_files()`, `shader_lines()` |
| A map with another ending than `_n` and `_s` | The same places; search for `"_n"` and `"_s"` |
| The wording of a note or error | The module, then "If something is wrong" in the [user guide](../guide/materials.md#if-something-is-wrong) |
| A parameter of a `.mtl` | An entry in `PARAMS` (`core/crates/newdark-mtl/src/matdoc.rs`): Viewer2 and Blender both get its controls, add list and checks. Then build the wheel again. The controls are named by position (`p25_0`): find them by the key, as `row()` in `test_material_builder.py` does. If Blender's preview is to show it: `wanted()` and `SHOWN` |
| A new type of argument | Also `check` in `matdoc.rs`, `Builder::arguments` in Viewer2, `kind()` in `darkbsp-py/src/mtl.rs`, `control()` in `material_builder.py`, the set of kinds in `test_mtl.py`, and `pictures()` in `material_text.py` if it names a file |

`needs()` compares two materials with one texture by the `.mtl` text, the size, and the images or the `signature()` of
the nodes behind the maps. If a new option changes a map but none of these, add it there.

### What Blender does that you may not expect

- In Edit Mode the object's mesh has no UV data. Use `evaluated_get().to_mesh()`, as `uv_size()` does.
- After an undo, references to materials are dead. A plan keeps names (`key()`).
- `Image.save()` can change the RGB where alpha is 0. So `png()` writes the bytes itself.
- sRGB images with more than 8 bits are linear in `Image.pixels`; 8-bit ones are not. See `planes()`.
- `Image.pixels` starts at the bottom row, a PNG at the top row.
- `Image.pixels` of an sRGB image with more than 8 bits is multiplied by alpha, except with *Channel Packed*.
- The *Image Texture* node also multiplies by alpha if its Alpha output is not linked.
- `Image.scale()` weighs colours with alpha. `scaled()` uses an opaque copy.
- Cycles has no *Shader to RGB*. The importer builds that node for glow, so `source()` looks through it.
- A bake in another Blender version can differ in some bytes. Then the state is `OURS`, not `IDENTICAL`.
- A bake writes to the image of the *active* node of the material copy, and needs `temp_override` with the scene.
- Blender 5 has *Convention* on the Normal Map node; 4.5 does not (`points_down()`).
- Drawing a panel must not add data. So a timer reads the small pictures (`make_thumbs()`): it loads an image, copies
  its pixels and removes it.
- Blender's own previews multiply by alpha, and a specular map's alpha is often 0. The builder makes its own.
- An undo can leave a reference to a Text dead. Keep its `key()` and look it up (`written()`).
- The button of `template_ID` calls an operator's `description()` without our properties: read them with `getattr`.
- Blender does not keep the strings of a dynamic menu (`ITEMS`).
- A timer that raises is gone for the session (`tick()`).
- A picked picture name has at most 60 bytes: it is the key of a custom property, and Blender's limit is 63.

### Test it

```bash
"$B45" -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py
"$B53" -b --factory-startup --python-exit-code 1 --python tests/blender/test_materials.py
# the same for tests/blender/test_material_import.py; `-- cycle`, `changed`, `text` or `files` runs one part
# the builder: tests/blender/test_material_builder.py (needs the native core, bash core/build_wheel.sh)

# the builder's rules, without Blender
(cd core && cargo test --release --locked -p newdark-mtl)
python tests/wrapper/test_mtl.py

# the builder's panel in a real window; OUTDIR/result.txt holds the number of failures; 4.5 also needs --gpu-backend vulkan
"$B53" --factory-startup --enable-event-simulate --window-geometry 60 40 1280 800 \
    --python tests/blender/gui_material_builder.py -- OUTDIR
```

- Set `B45`, `B53` and `BLENDER_USER_RESOURCES` as in [Build and test](build-and-test.md#what-you-need). Run both
  versions; they behave differently in the bake and the Normal Map node.
- A change that affects names, shading or `export_bin.py` also needs `tests/blender/test_light.py` and
  `tests/test_regression.py`.
- Check that a new test can fail: break the code on purpose once. For pixels, use values that differ in every channel
  and are not symmetric, or a swapped channel or a turned image goes unnoticed.
- The suite runs without a window. `gui_material_ui.py` clicks through popup, backup and Esc in a real one. For new
  click positions see the skill `.claude/skills/blender-ui-video`.
- To see the result, render the chest again ([pictures](docs-media.md)). `mtl_pictures.py` reads the written `.mtl`
  files, so a wrong channel or green direction shows as wrong light.

### Use it from Python

```python
from dark_bin import material_files as mf

p = mf.plan(directory, materials, objs, maps="BAKE", green="UP",      # quick: no pixels, no bake
            per_material={"Glass": {"alpha": "FULL_ALPHA"}})          # flags for one material
p.error                                  # why nothing can be planned (folder, option), else ""
for t in p.textures:
    t.material, t.base, t.error, t.notes # error: why this material gets no files
    t.skipped                            # no files and nothing wrong: FLAGS, and no flag is set
    for f in t.files:
        f.name, f.state, f.why, f.old    # why: about a FOREIGN file, or who had an OURS file written; old: files in its way

for done, total, name in mf.make(p):     # slow: one material per step
    ...                                  # progress. To cancel, stop here and do not call write()

lines = mf.write(p, backup={"wood.mtl"}) # report lines
```

- No `.bin` export is needed. `materials` can come from `export_bin.gather_materials(objs)`.
- **Popup:** show the files of `plan()`, ask about each `FOREIGN` one (Keep / Overwrite with backup) with `f.why` and
  `f.old`, and pass the chosen names in `backup`. `f.old` matters: naming `wood_s.png` can rename a `WOOD_S.DDS`.
- **Speed:** `plan()` took 5 to 20 ms for three materials. It still reads the existing files, so call it once, not in
  `draw()`.
- Before `make()` a map of ours has the state `OURS`; `make()` finds out if it is `IDENTICAL`.
- **Progress:** `make()` is a generator. A modal operator can take one step per timer event. Blender does not respond
  within a step. It yields *before* each material, so the last one is done only when the generator ends
  (`StopIteration`): do not stop at `done + 1 == total`.
- **Cancel:** drop the plan. `make()` has written nothing and leaves nothing in Blender. Do not call `write()` then: it
  writes the materials that are already finished.
- Names in `per_material` that are not in `materials` are ignored.
- **Undo:** a plan holds text and bytes, no Blender data. It survives an undo. A material that was changed or renamed
  since `plan()` so that its files differ gets an error.
- **Errors:** the three functions return text for everything a user can get wrong: folder, options, missing Cycles, a
  failed bake, a full disk. Lines of `write()` start with `error: ` or `warning: ` if there is a problem.
- `write()` looks at the folder again. A file edited since `plan()` is kept.
- A popup asks only about `FOREIGN` files. `OPENED` is written with its backup.
- A material with a text is planned from the text, if the add-on is registered (`dark_mtl_text`).
- To leave out a file that is `OURS`, remove it from `t.files` before `write()`.
- Pass the export's `node_texture` value, or the names do not match.
- A second material with the same needs has no files, no error, and a note. Notes that start with `warning: ` belong in
  the popup.
- A material with `FLAGS` and no flag has `skipped`, no error; `write()` lists it without a prefix. If another material
  with the same texture sets a flag, that one gets a `warning: ` note, because the flag applies to both.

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
- **DromEd test of 2026-12-29 (NewDark 1.27, without HWTL):** they are, unless the object has the property Transparency (alpha).
  Glass, and textures with any alpha between 0 and 255, need the order even then. That fits the document. With HWTL it is not tested. `mt_ord_opq`, `mt_ord_key` and
  `mt_ord_full` have two panels in the wrong order to settle it, with HWTL on and off.
- **DromEd test of 2026-12-29 with `dds`:** with `force_alpha_key` an unsorted tree looked right (1.27, ordinary object).
- With HWTL or Transparency (alpha) keep the BSP tree with mode *Full*, also for `force_alpha_key`.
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
