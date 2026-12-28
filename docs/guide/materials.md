# Bumps, highlights and glow: material files (.mtl)

**Experimental.** NewDark 1.29 can draw bumps, highlights and glow on a texture. It reads them from extra pictures
(*maps*) and a small text file, for example `oak.mtl` beside `oak.png`. The add-on writes these files from your Blender
materials.

![The example chest without and with the files](media/mtl_look.png)

*Both rendered in Blender. **We have not seen the files in the game yet.** What we know comes from NewDark's own text
files. See [Not checked yet](#not-checked-yet).*

**[Video: write the files (25 s)](media/mtl_export.mp4)** ·
**[Video: what is in the files, and what happens to a file you changed (54 s)](media/mtl_files.mp4)**

*Made from screenshots of Blender 5.3.1. The mouse pointer and the captions are painted in.*

Contents: [Quick start](#quick-start) · [What to set in Blender](#what-to-set-in-blender) ·
[The export options](#the-export-options) · [Holes and see-through textures](#holes-and-see-through-textures) ·
[Files already there](#files-already-there) · [Import them again](#import-them-again) ·
[The full cycle](#the-full-cycle) · [Names](#names) · [In the game](#in-the-game) ·
[Change a file by hand](#change-a-file-by-hand) · [If something is wrong](#if-something-is-wrong)

## Quick start

Try it with the [chest](examples/chest/). Copy its folder first, so that you can change things.

1. Open `chest.blend`.
2. *File > Export > Dark Engine material files (.mtl, experimental)*.
3. Go to the folder with the textures: `txt16` beside the model. The browser lists only folders, so it says *No items*
   there.
4. Set **Maps** to **Bake**.
5. *Write material files*. The status bar shows the progress, for example "Baking oak (1/3). Esc cancels after this
   material". Esc cancels, and nothing is written. At the end the status bar says what was written.
6. Read the report: press N in the 3D view, tab *Dark BIN*. The `.mtl` export has its own box there.

![The export options, ready to write](media/mtl_dialog.png)

This export writes no `.bin`. Export the model as before, with *Dark Engine Static Model (.bin)*. The `.bin` needs
nothing special for the maps. The one exception is [glow](#glow).

These are the files of the chest:

![Textures and maps of the chest](media/mtl_maps.png)

| Material | In Blender | Files |
|---|---|---|
| oak | The picture drives a *Bump* node and the roughness | `oak.mtl`, `oak_n.png`, `oak_s.png` |
| iron | A finished normal map. Metallic and roughness are plain numbers | `iron.mtl`, `iron_n.png` |
| rune | A picture on *Emission Color* | `rune.mtl`, `rune_s.png` |

`_n` is the normal map (bumps). `_s` is the specular map. It holds four grey pictures in one file: highlight strength
(red), gloss (green), metal (blue: where the surface reflects) and glow (alpha).

## What to set in Blender

Use a *Principled BSDF*. The export reads these inputs (to write the `.mtl` line by line instead, see the
[material builder](material-builder.md)):

| You want | Input | A picture or nodes on it | Only a number |
|---|---|---|---|
| Bumps | *Normal*, with a *Normal Map* or *Bump* node | `_n.png` | |
| Strong or weak highlights | *Specular IOR Level* | `_s.png`, red | in the `.mtl` |
| Sharp or soft highlights | *Roughness* (low is sharp) | `_s.png`, green | in the `.mtl` |
| Metal, with reflections | *Metallic* | `_s.png`, blue | in the `.mtl` |
| Glow in some places | *Emission Color* | `_s.png`, alpha | not needed, the `.bin` has it |

- A picture for bumps, roughness, metal or highlights needs *Color Space: Non-Color*. A glow picture needs *sRGB*.
- **Keep your source pictures in another folder** than `txt16`. The chest has them in `source`. A source named
  `oak_n.png` in `txt16` would be in the way of our map.
- A *Bump* node starts with a *Distance* of 0.001. That is often too small to see. The chest uses 0.035.
- Maps have the size of a texture: 64, 128, 256 and so on, up to 4096.

### Glow

The `.bin` can hold one glow value for the whole material. With a glow map you want only some places to glow. So export
the `.bin` **without** *Use Emission* (in the `.bin` export dialog, under *Expert options*). This also switches off the
glow of all other materials of the model. We conclude this from the file format; it is not tested.

## The export options

| Option | Default | What it does |
|---|---|---|
| Maps: *Copy images* | yes | Copies pictures that are linked straight to an input, or through a *Normal Map* node. Fast. It leaves out everything else and tells you |
| Maps: *Bake* | | Works with any nodes: *Bump*, *Color Ramp*, *Noise* and so on. Slower. Needs Cycles, which comes with Blender |
| Maps: *No maps* | | Writes only the [alpha setting](#holes-and-see-through-textures), or a [built text](material-builder.md) as it is |
| Map size | *Like the images* | The size of the maps. By default *Copy images* takes the largest linked picture, *Bake* the size of the texture, or 512 without one |
| Bump direction | *As in Blender* | *Inverted* turns the bumps the other way round in the up-down direction (normal map green down). Try it if bumps look like dents in the game |
| Texture name from image | on | Must be the same as in the `.bin` export. See [Names](#names) |
| Materials of | *Visible* | Which objects count |

**Which one for Maps?** *Bake* is right for almost everything. Take *Copy images* if you have finished maps and want
exactly their pixels.

*Bake* takes about a second per material for maps of 512, and about 15 seconds for 2048. Blender does not react while
it works on one material. Your scene is not changed.

The bake looks at the texture, not at your object. Effects that depend on the object can come out different, for
example *Ambient Occlusion*, *Object* coordinates or a *Noise* node without a UV map. The report names them.

## Holes and see-through textures

If a texture has alpha, NewDark decides itself how to draw it. You can set it for each material in
*Material Properties > Dark BIN > Alpha in .mtl*. It works with every choice of *Maps*. It is greyed out for a
material with a [`.mtl` text](material-builder.md#who-owns-the-mtl): then write the line into the text.

![Alpha in .mtl in the Material Properties](media/mtl_alpha.png)

| Choice | Meaning | Use it for |
|---|---|---|
| Auto | Nothing is written. Alpha of only 0 and 255 gives holes, other values are blended | Most textures |
| Opaque | Alpha is ignored | A texture with alpha that should be solid |
| Alpha test | Each pixel is solid or a hole | Leaves, grates |
| Blended | Smooth see-through | Glass, smoke |

This works without the new renderer too. Then you still need the right order of faces: export the `.bin` with
[*BSP tree*](README.md#export).

## Files already there

The export never replaces a file that you changed. A `.mtl` from the [material builder](material-builder.md#files-already-there)
counts as changed for an export from nodes.

| The file in the folder | What happens |
|---|---|
| None | It is written |
| Ours, made from nodes, and nobody changed it | It is replaced. The report says so if it came from another material |
| Changed by hand, written from a `.mtl` text of the builder that the material does not have, not made by this add-on, copied from another texture, used by a material in Blender, or an [imported map](#import-them-again) | The window *Write material files?* asks: **Keep** or **Overwrite with backup** |

![The question before a changed file is replaced](media/mtl_question.png)

- *Keep* is the default. With a single file a line below says what it means: *Keep: oak.mtl is not updated.*
- *Overwrite with backup* renames the old file to `oak.mtl.bak1` (then `.bak2` and so on) and writes the new one.
- The first line of the window is the folder. *OK* writes the new files and those set to *Overwrite with backup*.
  *Cancel* or Esc writes nothing at all; the status bar says so.
- A map that a material in Blender uses, or an imported one: *Keep* also keeps the `.mtl`, because both belong together. After
  *Overwrite with backup* the material in Blender shows the new map. If the pixels are the same, nothing changes either way.
- With more than 8 such files there is one choice for all of them.
- The window also comes up if two materials [share a texture](#names) but need different files.
- An `oak_n.dds` counts as the same map as our `oak_n.png`, because the game would take the `.dds`.

## Import them again

*File > Import > Dark Engine Static Model (.bin)* also reads the `.mtl` files and maps in `txt16` and `txt` beside the model, ours
and those of others. The option *Material files (.mtl)* switches that off. No file is changed.

![The chest after the import, with the report on the right](media/mtl_import.png)

*The example chest, imported from `chest.bin` in Material Preview. The report names every file it used.*

![The nodes that the import made for the oak](media/mtl_import_oak.png)

*Oak: the normal map goes to Normal, the green channel of `oak_s.png` to Roughness.*

![The nodes that the import made for the rune](media/mtl_import_rune.png)

*Rune: the alpha channel of `rune_s.png` says where the texture glows.*

- You get the maps on the *Principled BSDF*, and *Alpha in .mtl*. The import report names every file and what was not used.
- Lines that Blender cannot show, such as `uv_clamp` or a height, stay in the material property `dark_mtl_lines`. The next
  export writes them again. To see and edit all lines, start the [material builder](material-builder.md#start) with
  the imported file.
- An export copies imported maps unchanged, also with *Bake*. Into their own folder it writes only the `.mtl`.
- If you change a picture or node of an imported material, better export to **another folder**. In the folder of the maps the
  window [*Write material files?*](#files-already-there) asks before it replaces one.
- You imported your own export only to look at it? You can export the original again. The window asks about the maps, because
  Blender still has their images. To end these questions, delete the images (*Outliner > Blender File > Images*).
- The `.bin` has its own glow. If it differs from the map's, the material property `ILLUM` keeps it: change `ILLUM` for the
  `.bin` and *Emission Strength* for the `.mtl`. If you link your own nodes to *Emission Color*, *Emission Strength* counts for both.
- Keep the maps where they are. Blender only links them. A map that is a GIF is packed into the `.blend` instead.
- The nodes and pictures you once made the maps from do not come back. Keep your `.blend`.
- "It does not say which way green points": the file is not from this add-on. If bumps look like dents, set *Convention* of the
  *Normal Map* node to *DirectX* (Blender 5).

## The full cycle

Export, import and export again, with the chest:

1. Export the model twice from your `.blend`: the `.bin` ([steps](README.md#export)) and the material files
   ([steps](#quick-start)). The textures, `.mtl` files and maps lie together in `txt16` beside the `.bin`.
2. Import that `.bin` into an empty scene, with *Material files (.mtl)* on.
3. Change what you like.
4. Export the `.bin` into a **new folder**, and the material files into a folder `txt16` in it. *Copy images* is enough: it copies
   the imported maps as they are. The `.bin` export
   copies the textures (`oak.png`, `iron.png`, `rune.png`) there too ([Copy textures](README.md#textures-beside-the-bin)).

If you change nothing in step 3, the maps have the same pixels and the `.mtl` files the same lines. We checked this in Blender
with the chest, not in the game.

What does **not** come back:

| What | What you get |
|---|---|
| The pictures and nodes behind the maps (*Bump*, *Color Ramp*, *Noise* ...) | The finished maps |
| The colour of a glow | The colour of the texture. A map holds only how strong the glow is |
| The name of a material | The name of its texture: `oak.png`, not `oak` |
| *Map size* and *Bump direction* | Set them again if you do not use the defaults |
| Very small numbers | A `.mtl` keeps four digits after the point |

With files that others made, more can get lost: comments, special lines, other picture formats. The report of the import names
what it did not use. The complete list is on the [developer page](../dev/material-files.md#export-after-an-import).

## Names

The game looks for a `.mtl` with the **name of the texture in the `.bin`**. That is why:

- Set *Texture name from image* the same in both exports. On: the name of the picture in Blender. Off: the
  name of the material. See [Texture names](README.md#texture-names).
- The texture must be in the same folder as the `.mtl`. This export does not copy it. A note tells you if it is
  missing.
- Two materials with the same texture share one `.mtl`. If they need different ones, the export writes the one of the
  first material and warns you. Give one of them another texture name.
- Copies of a material are fine: they need the same file, and it is written once.
- The same texture in two `.blend` files also has only one `.mtl`. The last export counts.
- A texture name in a `.bin` has at most 16 letters with the extension. Short names avoid surprises.

## In the game

From NewDark's text files, not tried by us:

1. Put the texture, its `.mtl` and its maps into the same folder, for example `obj\txt16` of your mission. If they are
   in different mods, the `.mtl` must not have a lower priority than the texture.
2. You need NewDark 1.29 with its new renderer (HWTL). It is on by default: `hwtl_enable 1`. The command
   `toggle_hwtl_enable` switches it, so you can compare.
3. Maps only react to dynamic lights and to lights with the *AnimLight* property. After you add that property, the
   mission needs a relight.

### Pictures from the game

These are still missing. If you make them, use the names in the table and put them into `docs/guide/media/`.

| Picture | Show | File |
|---|---|---|
| **[PLACEHOLDER: in-game picture]** | The chest next to a torch or another AnimLight, HWTL on | `mtl_game_on.png` |
| **[PLACEHOLDER: in-game picture]** | The same view after `toggle_hwtl_enable` | `mtl_game_off.png` |
| **[PLACEHOLDER: in-game picture]** | The rivets close up, light from above: *Up* and *Down* side by side | `mtl_game_green.png` |
| **[PLACEHOLDER: in-game picture]** | The rune in the dark, `.bin` with and without *Use Emission* | `mtl_game_glow.png` |

## Change a file by hand

You do not need to know the syntax: the material builder [in Blender](material-builder.md) and
[in Viewer2](viewer2.md#material-builder) offers every line with an explanation and shows the result on the model.

A `.mtl` is plain text. This is `iron.mtl` of the chest:

```
# dark_bin sha256 5109b894522606dc
# iron: written by the Blender add-on dark_bin (experimental) for texture iron
.ifdef HWTL
# green 255 = towards the top of the image
shader map normal obj/txt16/iron_n
shader normal 1
shader specular 0.5 0 0.8
shader gloss 0.6 0
shader environment 0.8 0 0 1
.endif
```

| Line | Try |
|---|---|
| `shader normal 1` | `0.5` for flatter bumps, `0` for none |
| `shader specular 0.5 ...` | The first number is the strength of the highlights |
| `shader gloss 0.6 0` | The first number: higher is sharper. Stay below 1 |

You do not have to touch the first line. The add-on uses it to see that you changed the file, and then asks before
it replaces it.

## If something is wrong

| The report or window says | What helps |
|---|---|
| "... left out: not linked straight to an image. Set Maps to Bake to include it" | Set *Maps* to *Bake* |
| After an import: "1 map not found (...)" | Copy that map into `txt16` or `txt` beside the `.bin` and import again |
| After an import: "Not everything of ... was loaded" | The report has a line for each part, with the reason: a broken or too large file, or a map in another folder |
| "... should have Color Space Non-Color" | Set it in the *Image Texture* node |
| "no .mtl: Alpha in .mtl is Auto, and Maps: No maps writes only that setting" | Nothing is wrong. Set *Alpha in .mtl*, or choose other *Maps* |
| "No maps: set Alpha in .mtl on a material (Material > Dark BIN)" | The same for all materials: nothing was written |
| "used by material ..., which would then show the new map" | *Keep* it if it is your own picture. Better save it under another name or outside of `txt16`, and link that file. *Overwrite with backup* if it is an old map |
| "... nothing written, because ... was kept" | You kept a map that is in use, so its `.mtl` stays too |
| "imported map, maybe the only copy" | *Keep* it, or *Overwrite with backup* if you want the new map |
| "its picture ... cannot be read" | The file was moved or deleted. Put it back, or choose it again in the *Image Texture* node |
| "this export would leave out its shader map ..." | The `.mtl` in the folder has more than your material, for example because a map was missing at the import. *Keep* it, or find the map and import again |
| "Emission Color left out: Emission Strength is 0" | Raise *Emission Strength* if it should glow |
| "... is used as it is, but the file is missing or older than the image in Blender" | Save the image in Blender |
| "... has alpha. The glow ignores it" | Fine if the glow should ignore it. Else use *Bake* |
| "the material was changed since the list was made" | Export again |
| "maps of ... the game needs powers of two up to 4096. Set Map size" | Choose a *Map size*, or resize the picture |
| "not enough memory. Use a smaller Map size" | Choose a smaller *Map size* |
| "no texture ... in this folder" | Copy the texture there (the `.bin` export into the folder above [does it](README.md#textures-beside-the-bin)), or check the folder and the [names](#names) |
| "the normal map is flat everywhere" | Raise *Distance* of the *Bump* node |
| "texture ... gets the .mtl of material ..." | Two materials, one texture. Give one of them another texture name |
| "Maps: Bake needs Cycles" | Switch on *Cycles Render Engine* in *Preferences > Add-ons* |
| "no Principled BSDF" | Use that shader for the material |

| In the game | Check |
|---|---|
| Nothing changed | Is HWTL on? Is there an AnimLight or dynamic light near? Does the `.mtl` have the name of the texture? |
| Bumps look like dents | Export again with *Bump direction: Inverted* |
| The whole model glows | Export the `.bin` without *Use Emission* (*Expert options*) |

## Not checked yet

- **Nothing on this page was tried in the game or in DromEd.** That includes the direction of the bumps, the strength of
  highlights, the glow, and whether maps work on objects at all.
- It was tested in Blender 4.5.18 and 5.3.1 on Windows.
- Parallax (height) and bakes from a detailed to a simple model are not supported.

More detail, and how to run the export from the command line: [developer page](../dev/material-files.md).
