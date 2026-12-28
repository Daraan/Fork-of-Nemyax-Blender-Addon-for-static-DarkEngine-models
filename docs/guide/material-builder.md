# The material builder in Blender

**Experimental.** NewDark 1.29 reads how a texture shines, bumps and glows from a small text file, the `.mtl`. The
add-on can [make this file from your Blender nodes](materials.md). With the material builder you write it yourself,
with a control for every value. It works for both renderers:

- **With the new renderer (HWTL):** bumps, highlights, reflections and glow (`shader` lines).
- **Without HWTL:** the older material layers, such as `env_map`, `illum_map` and `render_pass`.

It is the same builder as in [Viewer2](viewer2.md#material-builder), with the same lines and checks. That chapter and
the tooltips explain what each value means.

Contents: [Where it is](#where-it-is) · [Quick start](#quick-start) · [Start](#start) ·
[The three tabs](#the-three-tabs) · [Lines](#lines) · [Pictures](#pictures) · [Show in viewport](#show-in-viewport) ·
[Text Editor](#text-editor) · [Save and export](#save-and-export) · [Who owns the .mtl](#who-owns-the-mtl) ·
[Files already there](#files-already-there) · [If something is wrong](#if-something-is-wrong) ·
[Not checked yet](#not-checked-yet)

## Where it is

- *Material Properties > Dark BIN > Material file (.mtl)*
- The same panel in the Shader Editor: press N, tab *Dark BIN*.

It shows the active material. Make the editor wider to see the four pictures of a map in one row.

## Quick start

Try it with the [chest](examples/chest/). Copy its folder first.

1. Open `chest.blend` and select the chest.
2. In the Material Properties, click the material *oak* and open *Dark BIN > Material file (.mtl)*.
3. Click **This material's nodes**. You now have the lines that the export would write.
4. Click **Show in viewport**. The 3D view shows them.
5. Drag **Strength** of *shader normal*, or an **Intensity**. The view follows.
6. Click **Save**. The browser opens in `txt16` with the name `oak.mtl` filled in. The chest's `oak.mtl` is replaced.
7. Save your `.blend`. The text of the `.mtl` is stored in it.

The chest has its maps already. For your own model, make them with
[the material files export](materials.md#quick-start).

## Start

A material without a `.mtl` text shows what you can start from. The export makes its `.mtl` from the nodes, as before,
until you choose one of these.

![A material without a .mtl text: buttons to start from the nodes, empty, or a set of lines](media/mtl_builder_start.png)

| Start from | You get |
|---|---|
| *This material's nodes* | The lines the export would write today |
| *Empty* | A file without lines |
| *Bumps and highlights*, *Reflecting metal*, *Glow* | A set of lines, as [in Viewer2](viewer2.md#start-or-add) |
| *The imported oak.mtl* | Only for imported materials: the `.mtl` they came with |
| *Open* (above the list) | Any `.mtl` file. The file is only read |

You can also drop a `.mtl` file onto the Properties, the 3D view or the Shader Editor. It opens for the active
material. A file must be UTF-8 text, under 256 KB and 2000 lines.

Later, **Start from** adds a set to what you have. Lines that are there already stay as they are.

## The three tabs

| Tab | Read by | For |
|---|---|---|
| *All* | every renderer | general settings, such as `force_opaque` or `tile_factor` |
| *HWTL* | only the new renderer | `shader` lines |
| *Without HWTL* | only the older renderers | material layers |

The number on a tab counts its lines. NewDark does not support layers and `shader` lines for the same renderer. If a
file mixes them, the panel says so and offers **Split by renderer**.
[More](viewer2.md#choose-the-renderer).

![The tab Without HWTL with an env_map layer on the iron bands of the chest](media/mtl_builder_layers.png)

*"Reflecting metal" on the iron: an `env_map` layer for the older renderers.*

## Lines

Each line of the file is a box with its values. Hover over a value or click the name of a line to see what it does.

- **Add a line** lists the lines that fit the tab, in groups. Most lines can stand only once and leave the list when
  they are there.
- **x** removes a line. On a `render_pass` it removes the whole block.
- The **arrows** move a layer (`env_map`, `illum_map`, `render_pass`) up or down.
- A **+** button with a name, for example *v* of `tile_factor`, adds an optional value. The **x** beside the value
  leaves it out.
- A `render_pass` is a layer with lines of its own, such as `blend` or `alpha`. **Add to this layer** lists them.
- A line that the builder does not know, or with a word that is not a number, is shown as text. You can edit it there.

![The add menu on the HWTL tab with the groups HWTL (shader lines) and General](media/mtl_builder_add.png)

A problem is shown under its line. The file is still saved as you wrote it.

![A missing picture and a word that is not a number, each shown under its line](media/mtl_builder_problem.png)

## Pictures

Type a name into a picture field, choose an image that Blender has loaded, or click the folder button to pick a file.
Under the field you see the picture found.

A map holds several things in its colour channels. The boxes show each alone, in grey:

- **Normal map:** *RGB normal* (the bumps) and *A height*.
- **Specular map:** *R strength*, *G gloss*, *B reflect* and *A glow*.

[What the boxes mean](viewer2.md#the-boxes-under-a-map).

![The HWTL tab of the oak with a normal map and a specular map, and the chest in the viewport](media/mtl_builder_hwtl.png)

**What gets copied, and when.** Choosing a picture copies nothing. A picture from another folder is copied beside the
`.mtl` when the file is written: by *Save* or by an export. A file that is there already is never overwritten; you get a
warning if it is not the picture you chose. A picture in `tex/envmaps` is used where it is.

The game reads `dds`, `png`, `tga`, `bmp`, `pcx`, `gif` and `cel`. A cube map must be `dds`. Names with spaces do not work.
An image that was made or packed in Blender has no file: save it first.

Maps that come from your nodes (`oak_n`, `oak_s`) are not made by *Save*. Use *File > Export > Dark Engine material
files*. A picture that you chose for such a name wins over the nodes.

## Show in viewport

*Show in viewport* shows the `.mtl` in *Material Preview* and in renders. It adds a marked group of nodes and its own
*Material Output*. Your nodes and your exports stay as they are. Click it again to remove the nodes.

![The Shader Editor: the framed preview nodes, and the same panel in the sidebar](media/mtl_builder_nodes.png)

- The tab decides what you see: *Without HWTL* shows the layers, *HWTL* and *All* show the `shader` lines.
- It shows: `include`, `tile_factor`, `uv_clamp`, `force_opaque`, `force_alpha_key`, `env_map`, `illum_map`, the normal
  and specular maps, and `shader normal`, `specular`, `gloss`, `environment`, `illumination`, `diffuse`.
- It does **not** show `render_pass`, height (parallax), water or animations. Their tooltips say so. A cube map shows as
  a plain reflection of the surroundings.

**It is only an approximation.** Blender's shader and light are not the game's. It was never compared with the game.

## Text Editor

The `.mtl` is an ordinary Blender text. The button with the text icon beside *Save as* opens it in a Text Editor. Typing
there and using the controls change the same text.

![The .mtl in a Text Editor beside the panel](media/mtl_builder_text.png)

Use the panel's *Save*, not the Text Editor's: only the panel's Save keeps old files safe.

## Save and export

| Way | What it writes |
|---|---|
| **Save** | This `.mtl`, and pictures you chose elsewhere. It asks for a place if the text has no file yet, or the texture's name does not fit that file |
| **Save as** | The same, always asking for a place |
| *File > Export > Dark Engine material files* | The `.mtl` of every material. Materials with a text use it, and the maps it names come from the nodes ([options](materials.md#the-export-options)) |
| *File > Export > Dark Engine Static Model (.bin)*, expert option **Built .mtl files** (on) | Only materials with a text: their `.mtl` into `txt16` beside the `.bin`. It copies missing maps that need no bake. It never bakes and never replaces a picture |

If a bake is needed, the `.bin` report says so. Then use the material files export with *Maps: Bake*.

## Who owns the .mtl

- **No text:** the exports make the `.mtl` from the nodes.
- **A text:** the text decides. Changes to your nodes no longer change its lines. *Alpha in .mtl* is greyed out; write
  the line into the text instead.

To go back to the nodes, unlink the text with the **x** beside its name.

*Start from > Values from this material's nodes* brings the values of the nodes into a text. It sets only the `shader`
lines that the nodes give. All other lines stay.

Two materials can use one text. The number beside the name makes a copy for one of them.

## Files already there

| The file in the folder | *Save* | An export |
|---|---|---|
| Written from this text | Replaced | Replaced |
| Made from nodes by the add-on, not changed since | Replaced | Replaced |
| Anything else: changed by hand, from another program or another text | Kept as `.bak1` (then `.bak2`), new file written | Not replaced without your answer |

- If the file you work on was changed outside Blender, the panel says so. **Reload from file** reads it again. *Save*
  asks first.
- The material files export asks *Keep* or *Overwrite with backup*, as
  [described here](materials.md#files-already-there). The `.bin` export keeps the file and warns you.
- The file that you opened into a text is not "anything else": it is replaced without a question. Unless it is an
  unchanged file that the add-on made from nodes, it is kept as `.bak1` the first time.
- A built `.mtl` is never replaced by an export from nodes without a question, also after you unlink the text.
- Save your `.blend` after *Save*. It remembers which files the text wrote.

## If something is wrong

| You see | What helps |
|---|---|
| "This build has no darkbsp core ..." | Install a release zip of the add-on. The text can still be edited in the Text Editor |
| "Nothing in this part yet" | Look at the other tabs, or add a line |
| "... no file of this name found" | Check the name, or pick the file with the folder button |
| "Files are not checked: the folder of this material is not known ..." | *Save* once, or give *Base Color* an image from a folder |
| "Not saved as oak.mtl yet" | Nothing is wrong. *Save*, or export |
| "... was changed outside Blender" | **Reload from file**, or *Save* to replace it (a `.bak1` is kept) |
| "Another Material Output ... is shown there" | Your material has an output for one render engine only. It wins there |
| "... has no file. Save the image first" | Save the image in Blender, then choose it again |
| Export report: "... is there already and stays. The picture you picked is another one" | Give your picture another file name, or delete the old one yourself |
| Export report: "the .mtl names ..., which is not there" | Make the maps with the material files export, or fix the name |
| The viewport does not change | Switch to *Material Preview*. Check the tab: it decides what is shown |

## Not checked yet

- **Nothing was tried in the game or in DromEd.** The preview was not compared with them.
- The builder's tests pass in Blender 4.5.18 and 5.3.1 on Windows. Blender 5.2 was not run. The pictures, and what
  this page says about the window, are from 5.3.1.

*The pictures show the [chest](examples/chest/), with Blender's own material panels hidden.* Developers:
[material files](../dev/material-files.md).
