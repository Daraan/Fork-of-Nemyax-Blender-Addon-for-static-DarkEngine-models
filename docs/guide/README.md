# User guide

The add-on *Dark Engine Static Model* brings Thief / DromEd object models (`.bin`) into Blender and writes them again.

**[Video: import, change and export a model (38 s)](media/usage.mp4)**

*Made from screenshots of Blender 5.3.1. The mouse pointer and the captions are painted in. It shows an older version
of the export dialog.*

Contents: [Install](#install) · [Import](#import) · [Export](#export) · [Materials](#materials) ·
[Texture names](#texture-names) · [Moving parts](#moving-parts) · [Vhots](#vhots) · [Examples](#examples) ·
[If something is wrong](#if-something-is-wrong)

## Install

**[Video: install the add-on (29 s)](media/install.mp4)** (Blender 5.3.1, pointer and captions painted in)

You need Blender 4.5 or newer. The BSP core in the zip is for Windows.

1. If an older version is installed, remove it first.
2. In Blender: *Edit > Preferences > Get Extensions*, open the menu in the top right corner, *Install from Disk*.
   Online access is not needed.

   ![The menu with Install from Disk](media/install_menu.png)

3. Choose `dark_bin-0.6.0.zip` and leave *Enable on Install* on. The add-on then shows under *Installed*.

   ![The installed add-on](media/install_done.png)

4. Check: *File > Import* and *File > Export* both list *Dark Engine Static Model (.bin)*.

## Import

1. *File > Import > Dark Engine Static Model (.bin)*.
2. Pick the file. The options are on the right. The defaults are fine for most models.
3. *Import BIN*.

Put the textures into a folder `txt16` or `txt` beside the `.bin`. The importer looks for the same name with any
extension, so `wood.png` is used for `wood.gif`. Blender cannot read GIF and PCX files. Convert those to PNG.

![Import options](media/import_dialog.png)

*The picture shows an older version of the dialog.* The table below is current.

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

*Left: off, 199 faces. Right: on, the 114 faces of the original.*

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
4. *Export BIN*.
5. The status bar says what was written, for example "Exported crate.bin: 6 faces, 0 cuts, 1 % of the size limit".
   The details are in the report: press N in the 3D view, tab *Dark BIN*.

![Export options with the BSP tree](media/export_dialog.png)

*The picture shows an older version of the dialog.* The table below is current.

The options that matter most:

| Option | What to choose |
|---|---|
| Objects | *Visible*: everything you can see |
| Origin | *Bounding Box center* puts the origin in the middle of the model |
| Texture name from image | On: the texture name is the image's name (`wood.gif`). Off: the material's name, if you name textures by hand |
| Shading | *Smooth*: everything smooth, sharp edges stay. *Flat*: every face flat. *From Blender*: as you see it in Blender |
| Double-sided materials (DBL) | On: materials with the custom property `DBL` are seen from both sides |
| Draw order | *Automatic (BSP tree)*, the default |
| Search effort | *Normal*. Higher levels search longer for fewer cuts; the same .blend gives the same file |
| Not quite flat faces | *Smaller file*. *Better order* orders the faces next to slightly warped faces exactly, for a bigger file (about 11 % on a rock). A model without warped faces gives the same file with both |

*Expert options* opens the rest. Leave them unless a case in [Which setting for what](#which-setting-for-what) applies.
If one differs from its default, the closed line says so, for example *Expert options (1 changed)*, and lists it.
*Reset to defaults* in the box sets them all back.

All options are in the [add-on reference](../dev/addon.md#export-dialog).

![Report after an export](media/report.png)

*The picture shows an older version of the panel.*

- The first line is the result: faces, cuts and how much of the size limit the file uses.
- Each problem follows in plain words. The *Select ...* button below it selects its faces. Warnings come first;
  usually harmless entries follow as information (icon *i*).
- The technical lines come last.
- "Corners made by cuts lie inside an edge of another face" (`T_JUNCTION`) and "pieces left by cuts are very thin"
  (`SLIVER`) are common after cuts and usually harmless.
- "Faces maybe in the wrong order" next to slightly warped faces (`EPSILON_BAND`): the order is right only up to their
  warp. To reduce it, choose *Not quite flat faces* > *Better order*, or lower *Planarity tolerance* (0 = exact).
- [What the other messages mean](../dev/addon.md#report-and-warnings)

Keep the file name at 15 characters or less, without the extension. DromEd does not load longer names.

### Which setting for what

Most models need none of this. Export with the defaults first; come back if the file is too big or the export too
slow.

Each setting trades something. What it changes, measured on the test models (Search effort Normal):

| You want | Setting | Gain | Cost |
|---|---|---|---|
| A smaller file from a big model | *Search effort* Maximum | DTrees (849 faces, the largest test model): 8 % smaller than with Normal. Thorough gives a 7 % bigger file there, because it fits the size limit with a less relaxed order ([why](../dev/addon.md#search-effort)) | DTrees: 3 min instead of 36 s. Blender does not respond meanwhile |
| A fast export while you work | *Search effort* Fast | DTrees: 6 s | About 5 % bigger on DTrees; small models are the same |
| No wrong order next to slightly warped faces | *Not quite flat faces* Better order, or *Planarity tolerance* lower (0 = exact) | A rock: 156 instead of 1251 doubtful face pairs | About 11 % bigger file there; tolerance 0 splits every warped face into triangles |
| Fewer cuts where crossing parts have a gap | *Free split planes* on | bottles in a crate: 10 % smaller, no cut at all | Build up to 2 times slower; on dense models a little bigger (DTrees +0.5 %) |
| Fewer faces on a triangulated or tessellated model | *Merge faces* Flat | A triangulated crate: about 30 % smaller file | The tree is built twice. Nothing changes on models without such faces |
| Round shapes with fewer polygons | *Merge faces* Folded | A barrel: 15 % smaller file | Not checked in the game; the 1998 viewer shows thin gaps at the outline |
| A smaller file, and order inside the object does not matter | *Mode* Partial | Far fewer cuts | NewDark does not depth-test inside an object: solid faces can show through each other |
| A file to compare with the old exporter | *Draw order* Old exporter (for comparing) | The old exporter's sort. Its exact bytes also need `fix_zero_normals=False`, from a script only | The order is wrong from some sides |

Settings to leave alone: *Sweep planes* (made most test files bigger), *Repair bad faces* (on: warped
and concave faces are split on a copy; your mesh is not changed).

Which draw order when:

- **Automatic (BSP tree)**: every model. It cuts only where two faces really need an order.
- **By vertex group**: you set the draw order yourself by naming vertex groups; nothing is cut.
  Only right if your order is right from every side.
- **Don't sort**: the mesh's own order; fine for a model where no face can hide another (a convex
  box).
- **Old exporter (for comparing)**: the old exporter's sort, for comparing with old files.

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

![Material settings of the lantern's flame, and its vhot](media/material.png)

*The flame of the [lantern](#examples): unlit through `bright` = 1. The small cube is a vhot. The picture shows an older
version of the panel.*

The two check boxes are the custom properties `bright` and `DBL` = 1 on the material, so older files and scripts
that set those properties by hand keep working. Unticking a box removes its property.

If one texture is used with different settings, for example lit and unlit, the import gives you one material for each.
All of them keep the texture's name on export.

Normal and specular maps for NewDark 1.29 (`.mtl` files, experimental): see [Material files](materials.md). The import
reads them too, if they lie beside the textures.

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
3. Put its origin on the hinge. A part turns around, or slides along, **its own X axis**. The axis of a door points up.
4. Add an object constraint, owner *Local Space*:
   - *Limit Rotation* for a part that turns, with Min X and Max X
   - *Limit Location* for a part that slides, with Min X and Max X

An imported part has its number in the custom property `dark_joint`. That property wins over the name.

**Tip:** put a door on the front or back of its frame, not inside it. A door that turns inside the frame gives the
warning `SUBOBJECT_MOTION`: the order is then only right in some positions, for example closed.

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
| A test grid instead of the texture | The texture is not in `txt16` or `txt`, or it is a GIF or PCX. Add a PNG and import again |
| "Faces of ... have no material" | Give those objects a material |
| "... faces are not flat" or "... not convex" | Turn on *Repair bad faces* (Expert options) |
| "Model too big" | Use fewer faces, or split the model |
| Wrong faces drawn in front | Export with *Draw order: Automatic (BSP tree)* and *Mode* *Full* (Expert options; the default). *Partial* lets solid faces show through each other |
| Wrong texture name in the game | See [Texture names](#texture-names) |
| Coloured faces have no colour after an export | The exporter writes all faces as textured. Give them a small texture |
| "This is an AI mesh" | Characters and creatures cannot be imported, only object models |

## Not checked yet

- Only a few test models were looked at in DromEd. [What was seen](../dev/README.md#what-is-proven-and-what-is-not).
- Imported and exported again, a model has not been tried in DromEd or in the game.
- Original game files have not been tried. The importer was tested with 441 models from fan missions.
