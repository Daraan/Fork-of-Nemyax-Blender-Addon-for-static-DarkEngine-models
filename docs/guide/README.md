# User guide

The add-on *Dark Engine Static Model* brings Thief / DromEd object models (`.bin`) into Blender and writes them again.

**[Video: import, change and export a model (42 s)](media/usage.mp4)**

*Made from screenshots of Blender 5.3.1. The mouse pointer and the captions are painted in.*

Contents: [Getting started](#getting-started) · [Install](#install) · [Import](#import) · [Export](#export) ·
[Import and export again](#import-and-export-again) · [Materials](#materials) ·
[Many models at once](#many-models-at-once) · [Textures beside the .bin](#textures-beside-the-bin) ·
[Texture names](#texture-names) · [Moving parts](#moving-parts) · [Vhots](#vhots) ·
[Split planes by hand](#split-planes-by-hand) · [Examples](#examples) · [If something is wrong](#if-something-is-wrong)

How to build a model that needs few cuts and draws right: [Building models that draw right](modelling.md).

To look at an exported `.bin` without DromEd, there is a separate program: [NewDarkViewer](ndv.md).

## Getting started

New here? These steps take you once through everything with the example vase. The video above shows the same.

1. [Install](#install) the add-on.
2. Get the [vase](examples/vase/): the whole folder, with `vase.bin` and the folder `txt16` beside it.
3. In an empty Blender scene: *File > Import > Dark Engine Static Model (.bin)*, pick `vase.bin`, *Import BIN*. To see the
   texture, switch the 3D view to *Material Preview* (the third ball at the top right).
4. Change something, as in any mesh.
5. *File > Export > Dark Engine Static Model (.bin)*. Give it a new name, for example `my_vase.bin`. Leave the options as
   they are. *Export BIN*.
6. Look at the status bar at the bottom: "Exported my_vase.bin: ...". For details press N in the 3D view and open the tab
   *Dark BIN*.

Then your own model. It needs:

- a **material** on every face, with an *Image Texture* node on *Base Color* ([more](#materials))
- a **UV map** (*Edit Mode > U* unwraps)
- the **texture file**: the `.bin` holds only its name. The export copies the picture into a folder `txt16` beside the
  `.bin` ([Textures beside the .bin](#textures-beside-the-bin)).

Save your `.blend` too. The `.bin` does [not keep everything](#import-and-export-again).

What next? [Which setting for what](#which-setting-for-what) if the file is too big,
[Moving parts](#moving-parts) for doors, [Material files](materials.md) for bumps and glow, the
[material builder](material-builder.md) to write a `.mtl` yourself,
[If something is wrong](#if-something-is-wrong) if you are stuck.

## Install

**[Video: install the add-on (29 s)](media/install.mp4)** (Blender 5.3.1, pointer and captions painted in)

You need Blender 4.2 or newer; 4.5 LTS is recommended. The zip of a release on GitHub has the BSP core for Windows, Linux x64 and Macs with
Apple Silicon. Only Windows has been tried by hand.

1. If an older version is installed, remove it first.
2. In Blender: *Edit > Preferences > Get Extensions*, open the menu in the top right corner, *Install from Disk*.
   Online access is not needed.

   ![The menu with Install from Disk](media/install_menu.png)

3. Choose the zip (`dark_bin-0.6.0-<commit>.zip`) and leave *Enable on Install* on. The add-on then shows under *Installed*.

   ![The installed add-on](media/install_done.png)

4. Check: *File > Import* and *File > Export* both list *Dark Engine Static Model (.bin)*.

### Verify your download

Releases are built by GitHub from the source code, not on somebody's computer. You can check that your file is one of
them. This is optional. The commands are for Windows PowerShell, in the folder of the download. Put your file name in.

**Is the file complete and unchanged?** Compare its sum with the line for it in the release's file `SHA256SUMS`:

```powershell
(Get-FileHash .\dark_bin-0.6.0-1234abc.zip -Algorithm SHA256).Hash.ToLower()
```

**Did GitHub build it, and from which commit?** This needs the [GitHub CLI](https://cli.github.com/) and, once,
`gh auth login` with a free account:

```powershell
gh attestation verify .\dark_bin-0.6.0-1234abc.zip --repo Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models --signer-workflow Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models/.github/workflows/release.yml --source-ref refs/tags/v0.6.0
```

It must say *Verification succeeded*. Any other answer: do not use the file. To ask for one exact commit, add
`--source-digest` with its 40 characters (the release page names it).

On Linux and macOS the same `gh` command works, with `sha256sum` or `shasum -a 256` for the sum.

The check says where the file comes from, not that the program is free of errors
([what it proves](../dev/release.md#what-the-attestation-proves)).

## Import

1. *File > Import > Dark Engine Static Model (.bin)*.
2. Pick the file. The options are on the right. The defaults are fine for most models.
3. *Import BIN*.

Put the textures into a folder `txt16` or `txt` beside the `.bin`. The importer looks for the same name with any
extension, so `wood.png` is used for `wood.gif`. GIF files are read too (the first picture of an animated one);
they are packed into the .blend. See-through pixels are those of the colour that the file itself marks as
transparent. Blender's file for such a picture is `wood.gif.png`, not the GIF, and the import warns you of it: nothing
writes over your `.gif`. *Image > Save* keeps your paint in the `.blend`, *Save As* writes a file. The `.bin` export
copies the GIF as long as you have not painted on it, and a PNG afterwards. Blender cannot read PCX files: convert those
to PNG.

![Import options](media/import_dialog.png)

| Option | Default | Use it when |
|---|---|---|
| Group in new collection | on | You want the model in its own collection |
| Undo BSP cuts | on | Always, unless you want to see the pieces in the file |
| Custom normals | on | You want the light of the file. Off gives flat shading |
| Merge flat faces | off | The model still has many small faces in one plane after *Undo BSP cuts*: triangles, or cuts of the old exporter |
| Double-sided faces to DBL | off | You want one face instead of a front and a back face. The material gets the property `DBL`, and the export adds the backs again |
| Material files (.mtl) | on | Experimental: also loads bumps, highlights and glow, if there are `.mtl` files beside the textures ([more](materials.md#import-them-again)) |
| Test pattern for replace0-3 | on | The model uses `replace0` to `replace3` as placeholder names. You see a coloured test grid. Turn it off to load your own `replace0` file |
| For 3ds + BSP.exe (old way) | off | You export to `.3ds` and convert with `BSP.exe`. See [below](#oldschool-vhots) |

### Undo BSP cuts

The game format cuts faces so that they can be drawn in the right order. The importer joins the pieces again.

![The same file with the option off and on](media/undo_cuts.png)

*`vase.bin`. Left: off, 182 faces. Right: on, the 114 faces of the original.*

- Files of this exporter: the original faces come back, apart from very rare cases.
- Files of other tools: the pieces are joined carefully. We cannot prove that every join is right, so have a look.

### Custom normals

The file stores a light direction for each corner of a face.

![The same file with the option off and on](media/custom_normals.png)

*Left: off, flat. Right: on, as in the file.*

With the option on, the shading is kept when you export the model again. More in [Shading](../dev/shading.md).

## Export

1. *File > Export > Dark Engine Static Model (.bin)*.
2. Check *Objects*. *Visible* writes everything you can see.
3. Leave **Draw order** at **Automatic (BSP tree)**, the default. By our own checks it draws the faces in the right order
   from every side; only some models were looked at in DromEd.
4. *Export BIN*. A big model takes a while: the status bar and the report show the progress. Esc cancels, and no
   file is written.
5. The status bar says what was written, for example "Exported crate.bin: 6 faces, 0 cuts, 1 % of the size limit".
   The details are in the report: press N in the 3D view, tab *Dark BIN*.

![Export options with the BSP tree](media/export_dialog.png)

The options that matter most:

| Option | What to choose |
|---|---|
| Objects | *Visible*: everything you can see |
| One file per model | On: a `.bin` for each model ([batch export](#many-models-at-once)) |
| Origin | *Bounding Box center* puts the origin in the middle of the model |
| Texture name from image | On: the texture name is the image's name (`wood.gif`). Off: the material's name, if you name textures by hand |
| Copy textures | On: missing textures are copied into `txt16` beside the `.bin` ([below](#textures-beside-the-bin)) |
| Shading | *Smooth*: everything smooth, sharp edges stay. *Flat*: every face flat. *From Blender*: as you see it in Blender |
| Double-sided materials (DBL) | On: materials with the custom property `DBL` are seen from both sides |
| Draw order | *Automatic (BSP tree)*, the default |
| Search effort | *Normal*. *Thorough* and *Maximum* run five different searches side by side and keep the best: a longer export, often fewer cuts. A model that is too big with Normal goes on as Thorough by itself. The same .blend gives the same file |
| Not quite flat faces | *Smaller file*. *Better order* orders the faces next to slightly warped faces exactly, for a bigger file (about 11 % on a rock). A model without warped faces gives the same file with both |

*Expert options* opens the rest. Leave them unless a case in [Which setting for what](#which-setting-for-what) applies.
If one differs from its default, the closed line says so, for example *Expert options (1 changed)*, and lists it.
*Reset to defaults* in the box sets them all back.

One of the expert options is **Built .mtl files** (on): materials whose `.mtl` you wrote in the
[material builder](material-builder.md#save-and-export) get it written into `txt16` beside the `.bin`.

All options are in the [add-on reference](../dev/addon.md#export-dialog).

![Report after an export](media/report.png)

*The changed vase of the video. Below the export is the last import.*

- The first line is the result: faces, cuts and how much of the size limit the file uses.
- Each problem follows in plain words. The *Select ...* button below it selects its faces. Warnings come first;
  usually harmless entries follow as information (icon *i*).
- The technical lines come last.
- "Corners made by cuts lie inside an edge of another face" (`T_JUNCTION`) and "pieces left by cuts are very thin"
  (`SLIVER`) are common after cuts and usually harmless.
- "Face pairs may be drawn in the wrong order next to warped faces" (`EPSILON_BAND`): the order is right only up to
  their warp. To reduce it, choose *Not quite flat faces* > *Better order*, or lower *Planarity tolerance* (0 = exact).
- [What the other messages mean](../dev/addon.md#report-and-warnings)

Keep the file name at 15 characters or less, without the extension. DromEd does not load longer names.

### Which setting for what

Most models need none of this. Export with the defaults first; come back if the file is too big or the export too
slow.

Each setting trades something. What it changes, measured on the test models (Search effort Normal):

| You want | Setting | Gain | Cost |
|---|---|---|---|
| Fewer cuts in a model that fits, or exact order for one just over the limit | *Search effort* Thorough or Maximum | Often fewer cuts ([measured](../dev/addon.md#search-effort)). A model that is too big gets Thorough with Normal too | A longer export: up to three minutes on the test models. You cannot work in Blender meanwhile; Esc cancels |
| A fast export while you work | *Search effort* Fast | DTrees (849 faces, a tree that is too big): about 10 s instead of over a minute | More cuts; a big model needs a larger overhang |
| A smaller file, and small spots drawn wrong are all right | *Allowed overhang* (Expert options), for example 1 % | Fewer cuts | A face is not cut if its piece across a split plane is no larger than a square of this size. Such pieces can be drawn in the wrong order |
| No wrong order next to slightly warped faces | *Not quite flat faces* Better order, or *Planarity tolerance* lower (0 = exact) | A rock: 156 instead of 1251 doubtful face pairs | About 11 % bigger file there; tolerance 0 splits every warped face into triangles |
| Fewer faces on a triangulated or tessellated model | *Merge faces* Flat | A triangulated crate: about 30 % smaller file | The tree is built twice. Nothing changes on models without such faces |
| Round shapes with fewer polygons | *Merge faces* Folded | A barrel: 15 % smaller file | In the game such faces change shape where the edge of the screen cuts them. The 1998 viewer shows thin gaps at the outline |
| A smaller file for a model whose parts run into each other | *Leave out hidden faces* (Expert options) | A wagon and a yard that were too big fit in exact order | Not for a closed body that the player can get into (its walls are missing from inside), nor for an object that becomes see-through in the game |
| A smaller file for an object that never gets the property Transparency (alpha) | *Faces to sort* Only see-through faces | Far fewer cuts, none in a model without glass or soft-edged textures | With the property the model looks wrong. Faces of different materials in one plane can flicker; the report warns. A texture you change later needs a new export |
| A file to compare with the old exporter | *Draw order* Old exporter (for comparing) | The old exporter's sort. Its exact bytes also need `fix_zero_normals=False`, from a script only | The order is wrong from some sides |

Settings to leave alone: *Free split planes* (on) and *Sweep planes* (1): both save cuts where a split plane can
pass between faces. A few small models get a slightly bigger file. *Repair bad faces* (on): warped and concave faces,
and those with over 64 edges (the game crashes on faces with very many), are split on a copy; your mesh is not changed.

### A model that is too big

A `.bin` has 65535 bytes for the faces and 65535 for the tree. If a model needs more, the export tries this by itself.
The report says what it did.

1. **Allowed overhang.** A face with only a small piece across a split plane is not cut. The export looks for the
   smallest overhang that fits, up to a square with 5 % of the model's size as its side. Such small pieces may be drawn in
   the wrong order.
2. **Order by what is seen.** If the overhang is over 1 %, or 5 % is not enough, the export also tries the order that shows the
   fewest errors ([when it switches](#when-the-export-switches-the-order)).
3. **Relaxed order.** If that does not fit either, a face is cut only where it really crosses another face. Then whole faces may
   be drawn in the wrong order.
4. If that is not enough either, nothing is written. Use fewer faces or split the model.

If parts of the model run into each other, turn on *Leave out hidden faces* (Expert options) first: a file without the buried
faces needs a smaller overhang or none.

With *Search effort* Normal the export goes on as Thorough here. It builds the tree up to 16 times. That took from half a
minute to seven minutes on the test models, with a second export running. Esc cancels.

Above 2 % overhang the report warns that the errors can be easy to see near the player. In the game, a tree with 2.1 % looked
acceptable; on a house with 3.4 % the rafters showed through the roof. Plain walls and roofs show errors most.

The report names the overhang in percent and in model units. *Select these faces* selects the faces it may affect; close
to the size limit that is nearly all of them, however small the errors are. You can also set *Allowed overhang* yourself (Expert options). The export then starts at your value; only
steps 2 and 3 work without it.
0, the default, means exact order as long as the model fits.

#### When the export switches the order

*Automatic (BSP tree)* switches to the order by what is seen only for a model that does not fit in exact order, and only in two cases:

- No overhang up to 5 % fits. Then this order is better than no file.
- The model needs more than 1 % overhang, clearly less of the picture is wrong with this order (at most about two thirds), and its worst
  view is not worse.

The add-on estimates this from 96 directions; it does not know what you will look at. The limits come from few models. So compare
yourself if the model matters to you: the report names the order it used and, if it built both, the estimate for the other one. Export
again with *Draw order* **By what is seen (test)** to get that one, and look at both files in [NewDarkViewer](ndv.md) or DromEd.

Which draw order when:

- **Automatic (BSP tree)**: every model. It cuts only where two faces really need an order.
- **By what is seen (test)**: for a model that is too big for the exact order. No file has every face right, but it shows few errors.
  Not for a model that fits.
- **By vertex group**: you set the draw order yourself by naming vertex groups; nothing is cut.
  Only right if your order is right from every side.
- **Don't sort**: the mesh's own order; fine for a model where no face can hide another (a convex
  box).
- **Old exporter (for comparing)**: the old exporter's sort, for comparing with old files.

## Import and export again

You can import a `.bin`, change it and export it again, as often as you like. The shape, UVs, joints and vhots come back. The
light comes back almost exactly: a few corners differ by a very small step ([details](../dev/shading.md#imported-models)).

This does **not** come back, because the format has no place for it:

| What | After the import |
|---|---|
| Separate main objects | One object |
| Modifiers, vertex groups, constraints other than the joint limits | Gone. The faces are the result of the modifiers |
| Names | Cut to 8 letters for moving parts, 16 for textures |
| Your material nodes | Texture, alpha, glow and *Unlit*. For bumps and highlights see [material files](materials.md#the-full-cycle) |
| Double-sided materials (DBL) | A front and a back face. The import option *Double-sided faces to DBL* turns them back |
| [Split planes by hand](#split-planes-by-hand) | Gone. *Drop* faces are not in the file, *keep* faces are ordinary faces |
| Faces with a colour instead of a texture (files of others) | Blender keeps the colour, but the export writes them as textured |

The new `.bin` is not the same byte for byte, even if you change nothing. **Your `.blend` is the original. Keep it.**

## Materials

Every face needs a material: without one the export is refused and names the object. The exporter reads these
settings:

| You want | Set in Blender |
|---|---|
| A texture | An *Image Texture* node on *Base Color* |
| Transparency | *Alpha* of the Principled BSDF. 1 is solid |
| Glow | *Emission Strength* and *Emission Color* |
| Faces without shading | *Material Properties > Dark BIN > Unlit (bright)* |
| Faces visible from both sides | *Material Properties > Dark BIN > Double-sided (DBL)* |
| Own shading for one material | *Material Properties > Dark BIN > Shading* |
| A split plane of your own | *Material Properties > Dark BIN > BSP split planes* ([more](#split-planes-by-hand)) |

![Material settings of the lantern's flame, and its vhot](media/material.png)

*The flame of the [lantern](#examples): "Unlit (bright)" is ticked. The small cube is a vhot.*

The two check boxes are the custom properties `bright` and `DBL` = 1 on the material, so older files and scripts
that set those properties by hand keep working. Unticking a box removes its property.

If one texture is used with different settings, for example lit and unlit, the import gives you one material for each.
All of them keep the texture's name on export.

To check a model without DromEd, see [NewDarkViewer](ndv.md).

Normal and specular maps for NewDark 1.29 (`.mtl` files, experimental): see [Material files](materials.md). The import
reads them too, if they lie beside the textures. To write such a file yourself, with a control for every line, use
the [material builder](material-builder.md).

## Many models at once

*One file per model* writes every model of the scene in one go. *Objects* still says which objects take part.

- A model is an object without a parent together with its children, their sub-objects. An object under an *Empty* is
  a model of its own, unless a mesh further up takes it in.
- Each file is named after that top object, in the folder that you choose; the file name in the browser is not used.
  Characters other than letters, digits, `_` and `-` become `_` (`chair.001` is `chair_001.bin`), and the name is cut
  to 15 characters. Two equal names get a number.
- Existing `.bin` files are replaced, as with a single export, without a question. The export dialog marks them
  *(replaces a file)*. Textures are never replaced. Material files are a separate export, except the
  [built `.mtl` files](material-builder.md#save-and-export).
- A `bbox` object counts for the model that it is a child of. Without a parent it belongs to none, and the report
  says so.
- A model that fails does not stop the others. An old file of that name stays as it was. The report names each file
  and what was wrong with it.
- With *Automatic (BSP tree)* the batch runs in the background like a single export. Esc stops it: the files that
  were written before stay, and the message names them.

## Textures beside the .bin

With *Copy textures* on, the export copies each texture of the model into the folder `txt16` beside the `.bin`, under the
name that the `.bin` holds (16 characters with the extension at most) and with the extension of your file.

- A file is never replaced. A texture that is in `txt16` or `txt` already, with any extension, is left as it is. To
  update it, delete the old copy first.
- The game reads `dds`, `png`, `tga`, `bmp`, `pcx`, `gif` and `cel`. Other files, for example `jpg`, are not copied:
  save the image as PNG.
- An image without a file, for example a generated or placeholder image, cannot be copied. A packed image can,
  if it is a PNG, GIF, DDS or BMP.
- The copy is the file on the disk. If you painted on the image in Blender, save it first (a GIF
  [as PNG](#import)).
- The report lists what was copied, what was there already and what could not be copied. It warns about a texture
  name that has no file beside the `.bin` and no picture in Blender.

## Texture names

The exporter writes the **name of the image in Blender**, not its file path. A number that Blender added is left out:
`wood.gif.001` becomes `wood.gif`.

To choose the names yourself:

- rename the image in Blender, or
- switch off *Texture name from image* and name the materials.

If two different pictures get the same name, the export warns you.

## Moving parts

A part that turns or slides is its own object and a child of the main object.

![A door leaf and its limits](media/joint.png)

*The [doors](#examples), opened a little by hand.*

1. Select the part, then the main object, and press Ctrl P, *Object*.
2. Name it with its joint number: `@s01door` is joint 1. Parts with the same number move together.
   DromEd counts from 1: this part is its *Joint 2*. DromEd has *Joint 1* to *Joint 6*, so use the numbers 0 to 5.
3. Put its origin on the hinge.
4. Add an object constraint, owner *Local Space*:
   - *Limit Rotation* for a part that turns
   - *Limit Location* for a part that slides
5. Tick the axis the part moves on and set its Min and Max. It is **the part's own** X, Y or Z: for an upright door
   that was not rotated, *Limit Z*. A part has one axis. The report says for each part how it moves.

An imported part has its number in the custom property `dark_joint`. That property wins over the name.

**Tip:** put a door on the front or back of its frame, not inside it. A door that turns inside the frame gives the
warning that the joint's sweep runs into a face of the parent (`SUBOBJECT_MOTION`): the order is then only right in
some positions, for example closed.

## Vhots

A vhot is a numbered point on a model, meant for attaching something, such as a flame.

1. *Add > Empty*.
2. Name it `vhot` and its number, for example `vhot1`. The first number in the name counts.
3. Make it a child of the part it belongs to.
4. Move it to its place.

The importer makes the same kind of Empty.

### Oldschool VHots

The import option *For 3ds + BSP.exe (old way)*: export to `.3ds`, then convert with `BSP.exe`. It makes
small cubes named `@h01...` and helper lines named `@x...` or `@z...` instead of Empties.

- The helper lines have `XX` in their name. Replace it with the parent yourself. Check the angles too.
- Do not use it with this exporter. It takes the cubes for moving parts and refuses the export, because they have no
  material.

## Split planes by hand

The export chooses the planes of its BSP tree itself. If you know a good one, for example a wall between two groups of
faces that keep cutting each other, you can give it one. Most models do not need this: try the defaults first.

1. *Add > Mesh > Plane* and put it where the split should be. Its size does not matter: a split plane is endless.
   Use single flat faces, not a box or a curved surface: each face gives its own plane.
2. Make it a child of your model: select the plane, then the model, Ctrl P, *Object*. For a moving part, make it a
   child of that part.
3. Give the plane a material of its own. In *Material Properties > Dark BIN > BSP split planes* choose:
   - *BSP split and drop*: the face is only a plane. It is not in the `.bin`.
   - *BSP split and keep*: the face is in the model as usual, and the tree can split along it.
4. Export with *Draw order: Automatic (BSP tree)*. The report says how many split planes were used.

Good to know:

- A plane is a preference, not a forced cut. It is used only where faces have to be cut apart, and only if it has faces
  on both sides there. Elsewhere it has no effect, and the report names it.
- Where it is used, it is taken before other planes, also if it cuts more faces. Compare the cuts in the report with
  and without it.
- With *Free split planes* on (the default), the tree often finds such a plane by itself.
- An object with only *drop* faces is a helper. It is no moving part, needs no UV map or texture, and is not in the file.
  Keep it visible: a hidden object is not exported, and the report warns.
- Set it on the plane's material only. On the material of a whole model it takes faces out (*drop*), or costs cuts and
  time (*keep*, more than 32 planes). The report warns in both cases.
- The menu shows what the export does. Choosing *Normal* for a material with `TRANSP` = 100 removes that property.
- The other draw orders make no tree. There the planes do nothing, and *drop* faces are still left out.
- Used to `BSP.exe`? A material with the custom property `TRANSP` = 100 also means *split and drop*.

## Examples

Each folder has the Blender file, the exported `.bin` and its textures.

| Example | Shows | Try this |
|---|---|---|
| [lantern](examples/lantern/) | Glass, crossing flames, an unlit material, a vhot | Export it with *Shading: Flat* and *Draw order: Automatic*. The report says 2 cuts |
| [doors](examples/doors/) | Two moving parts with limits | Select a leaf, press R X X and turn it. It stops at 90° |
| [vase](examples/vase/) | Smooth shading with sharp edges, many cuts | Import `vase.bin` with *Undo BSP cuts* off and on |
| [chest](examples/chest/) | Material files: baked bump, normal map, glow map | See [Material files](materials.md) |

## If something is wrong

| Problem | What helps |
|---|---|
| A test grid instead of the texture | The texture is not in `txt16` or `txt`. Put it there and import again |
| A black texture, and "... texture Blender cannot read" | It is a PCX or a damaged file. Save a PNG copy beside it and import again |
| "Faces of ... have no material" | Give those objects a material |
| "Split planes: ... had no effect" | Nothing is wrong. There the faces needed no cut, or the plane has faces on one side only. Move the named plane or delete it |
| "Not exported, as the material has BSP split and drop" | A part of your model has the material of a split plane. Give those faces another material |
| "Split plane objects not exported ..." | Unhide the helper objects, or select them with the model (*Objects: Selected*) |
| Faces are missing from the exported model | Their material is set to *BSP split and drop*, or has `TRANSP` = 100. The report counts them |
| "... faces are not flat" "... not convex" or "... have over 64 edges" | Turn on *Repair bad faces* (Expert options) |
| "Model too big" | Look for [parts that run through each other](modelling.md#parts-that-touch), use fewer faces, or split the model |
| "The model only fits with an allowed overhang" | The file is written. Check the model in the game. If the errors bother you, use fewer faces or split the model. After Fast or Custom, *Search effort* Thorough may need less overhang |
| "Cannot write ..." | The file or folder is read-only, or another program has the file open. An old file stays as it was |
| "Texture ... not copied: the game cannot read .jpg files, save it as PNG" (or another type) | Save the image as PNG, choose that file in the *Image Texture* node and export again |
| "Textures already there, not replaced: ..." | Nothing is wrong. To update a texture, delete the old copy and export again |
| "Unsaved paint changes are not in the copy of ..." | Save the image, delete the copy in `txt16` and export again |
| "Batch export: 5 of 6 models written ... Failed: chair_001.bin" | The other files are fine. The line "chair_001.bin ... failed: ..." in the report has the reason. Repair that model and export again |
| "Left out, as they belong to no model: bbox" | Make the `bbox` object a child of its model |
| Wrong faces drawn in front | Export with *Draw order: Automatic (BSP tree)* and *Faces to sort: All faces* (Expert options; the default). *Only see-through faces* is wrong for an object with the property Transparency (alpha) |
| Something behind glass or leaves is missing | See [Leaves, grates and glass](modelling.md#leaves-grates-and-glass). Often a leaf texture with soft edges |
| Two surfaces speckle or flicker | They lie [in the same plane](modelling.md#faces-in-the-same-plane). Move one a little |
| "... has no UV map" | Unwrap the object: *Edit Mode > U* |
| "No texture file for ..." | There is no picture of that name beside the `.bin` or in Blender: the material has no image, the image has no file, or its file was moved. Put the texture into `txt16` or the mission's `obj\txt16` yourself (if the mission has it already, all is well), or plug your Image Texture straight into *Base Color* of the Principled BSDF |
| "... never moves" | Tick the axis in the part's limit constraint and give it a Min and a Max |
| "Not exported: ..." | Only mesh objects are written. *Object > Convert > Mesh*, or show and select the object |
| "... is a DXT .dds without mip levels" | Save the picture again with mipmaps (an option of the DDS export), or use a PNG |
| "... the old game engine has room for 64 textures" | Join materials that show the same picture, or split the model |
| The new object is grey after an import | Switch the 3D view to *Material Preview* |
| Wrong texture name in the game | See [Texture names](#texture-names) |
| Coloured faces have no colour after an export | The exporter writes all faces as textured. Give them a small texture |
| "This is an AI mesh" | Characters and creatures cannot be imported, only object models |

## Not checked yet

- Only a few test models were looked at in DromEd. [What was seen](../dev/README.md#what-is-proven-and-what-is-not).
- Imported and exported again, a model has not been tried in DromEd or in the game.
- Files from a batch export have not been tried in DromEd or in the game.
- GIF textures were only tested in Blender. The importer takes the see-through colour that the GIF marks. Whether the
  game does the same, or always takes the first colour of the palette (index 0), was not checked.
- Original game files have not been tried. The importer was tested with 441 models from fan missions.
