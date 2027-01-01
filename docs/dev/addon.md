# The add-on

The extension `dark_bin` needs Blender 4.2 or newer (4.5 LTS recommended). It adds:

- *File > Export > Dark Engine Static Model (.bin)*
- *File > Import > Dark Engine Static Model (.bin)* ([Import](#import))
- a report panel in the 3D view's sidebar (key N, tab *Dark BIN*)
- *File > Export > Dark Engine material files (.mtl, experimental)* ([Material files](#material-files-experimental))
- a material builder for `.mtl` files in the material properties and the Shader Editor
  ([Material files](#material-files-experimental))

This page is the reference. For the first steps, pictures and examples see the [user guide](../guide/README.md).

[Clip: an export from the menu to the selected faces of a report entry (29 s)](media/ui_export.mp4). It shows a real
Blender 5.2.6 window. The mouse pointer and the caption are painted in.

## Export dialog

![Export dialog with the expert options open](media/ui_export_dialog.png)

*Blender 5.2.6, with Expert options open. The rest of the box is further down.*

The dialog shows the few options most exports need. *Expert options* opens the rest; each
tooltip says in short what it does; the tables below give gain, cost and measurements. Menus have
their label above them. Expert options stay active while the box is closed, so the closed line
counts the changed ones (*Expert options (1 changed)*) and lists them (`expert_changed()`); *Reset to
defaults* in the box sets them back. Objects in Edit Mode are exported with their unsaved edits.

Normal options:

| Option | Default | What it does |
|---|---|---|
| Objects (`export_filter`) | Visible | Which objects are exported |
| Origin | Bounding Box center | Where the model's origin goes |
| Texture name from image (`node_texture`) | on | Writes the Base Color image's name as the texture name. Off, or without an image: the material name. See "Texture names" below |
| Copy textures (`copy_textures`) | on | Copies missing textures into `txt16` beside the written `.bin`, never over a file (`textures.py`). Script calls of `export_bin.do_export` copy only if they pass it |
| One file per model (`batch`) | off | One `.bin` per parented hierarchy (`export_bin.do_batch`); existing files are replaced |
| Shading | Smooth | Light normals: Smooth, Flat or From Blender ([shading](shading.md)) |
| Double-sided materials (DBL) | on | Material property `DBL`: adds a turned copy of each face before the sort, so those materials cost twice the faces |
| Draw order (`sorting`) | Automatic (BSP tree) | See the next table |
| Search effort | Normal | Only for *Automatic (BSP tree)*: how long the core searches for a smaller tree ([below](#search-effort)) |
| Not quite flat faces (`bsp_warp`) | Smaller file | Only for *Automatic (BSP tree)*: size against correctness for faces that are not quite flat ([below](#not-quite-flat-faces)) |

Draw orders:

| Draw order | What it does |
|---|---|
| Automatic (BSP tree) | The default. A real BSP tree from the new core: every face in the right order from every side, few cuts |
| By what is seen (test) | For trees and bushes that are too big for the BSP tree. The order that shows the fewest errors; only the faces that cost most are cut ([results](results.md#order-by-what-is-seen)). Search effort and overhang do not apply. *Automatic* tries it by itself for a model that is [too big](#models-that-are-too-big) |
| By vertex group | Faces in the alphabetical order of their vertex group names: you set the order by hand. No cuts |
| Don't sort | Keeps the mesh's own order. No cuts |
| Old exporter (for comparing) | The old exporter's sort: cuts faces, then writes one fixed list, so the order is wrong from some sides wherever a tree is needed. For comparing with old files |

The three older sorts come from nemyax's exporter of 2016 (`io_scene_dark_bin.py` 0.4.20161124,
the first commit of this repository).

### Search effort

The core first builds three quick trees (greedy), then searches for one with fewer cuts and keeps the best. The effort is
counted work, not time, so the same model gives the same file on every PC; a faster PC only finishes sooner.
*Fast* builds one quick tree only. *Normal* and *Custom* run one search. *Thorough* and *Maximum* run five different
searches side by side (`params.portfolio`, [core.md 5.3](../design/core.md)), each with the whole work limit, on several
processor cores. If a model does not fit in exact order with *Normal*, the export goes on as *Thorough*
([below](#models-that-are-too-big)).

Whole exports of DTrees (849 faces in), which does not fit in exact order and gets an
[allowed overhang](#models-that-are-too-big). Measured 2026-12-29 on the development PC (8 threads), two
exports each, the longer times with other programs running. Small models
finish their whole search at every level in well under a second:

| Search effort | Work limit | Export time | Overhang | Faces | Polygon + node bytes | Wrong pairs (order_check) |
|---|---|---|---|---|---|---|
| Fast | none, quick tree only | 9 to 16 s | 1.56 % | 1681 | 77377 | 72300 |
| Normal, not raised to Thorough | 250 million | 19 to 61 s | 0.73 % | 1808 | 84990 | 22949 |
| Thorough | 700 million, five searches | 41 to 88 s | 0.73 % | 1817 | 84573 | 28374 |
| Maximum | 5000 million, five searches | as Thorough | as Thorough | | | |
| Custom | *Work limit (millions)* | | | | | |

If the search stops at the limit, the report says so: a higher level may give a smaller file. A build whose quick tree
is more than 1.5 times over a size limit is not searched, because no search measured so far gains that much: the export
raises the overhang anyway. The overhang builds of *Maximum* use the work limit of *Thorough*, so a model that is far too big
gets the same file from both. Each build that is searched searches again from the start. The slowest export measured is skelc2
with *Maximum*: 251 s.

### Not quite flat faces

A face within *Planarity tolerance* is kept whole although it is not quite flat
([core.md 8.1](../design/core.md)):

- *Smaller file* (default): its warp counts as flat for its neighbours too, so fewer cuts. Near
  warped faces a pair may be drawn in the wrong order from some side.
- *Better order*: only a face's own warp gets slack; flat faces are ordered exactly. More cuts.
- A model without warped faces gives the same file with both.
- *Better order* also applies with an allowed overhang, but not to the relaxed order. A model that fits only with
  relaxed order gets *Smaller file* for those builds, and the report says so: on DTrees the other rule made
  the relaxed picture worse.
- The other way to exact order: *Planarity tolerance* 0 (Expert options) splits every warped face
  into triangles (with *Repair bad faces*).

Measured with Search effort Normal (rocks: 2026-12-26, DTrees: 2026-12-29). "Pairs" are the face pairs the self-check says
may be drawn in the wrong order next to warped faces (`EPSILON_BAND`), plus those of the relaxed
order (`ORDER_RELAXED`) or of the allowed overhang (`ORDER_GRAZED`); the rocks are generated by `tools/nonplanar` (`warp_cost.py`).
Measured before the score *needed* was added:

| Model | Planarity tolerance | Smaller file: bytes / pairs | Better order: bytes / pairs |
|---|---|---|---|
| Rock, 44 warped faces | 0.01 (default) | 36383 / 1251 | 40340 (+11 %) / 156 |
| Rock, fan faces | 0.1 | 22345 / 3057 | 33362 (+49 %) / 2105 |
| Rock, 86 warped faces | 0.1 | 28025 / 2829 | 37492 (+34 %) / 1222 |
| DTrees, overhang 0.81 % | 0.01 (default) | 84270 (polygon + node) / 1995 + 25798 | 84492 / 1106 + 26786 |

With a high tolerance, lowering *Planarity tolerance* gains more for the same bytes than *Better order*
([core.md 8.1](../design/core.md)).

### Progress

An export from the menu with *Automatic (BSP tree)* runs in the background (`export_run.py`): the status bar and the
report panel show the current build, the search's progress and the time. Other input waits, so the model cannot change
under the export. Esc cancels, and no file is written; in a batch the files written before stay, and the message names
them. The file is the same as without the background.

- The trees are built on a thread of the core (`darkbsp.start`). All Python stays on Blender's main thread: Blender
  does not support other threads. Reading the scene and writing the file therefore still block for a moment.
- The expert option *Keep Blender responsive* switches it off for one export. `BACKGROUND = False` in
  `export_run.py` switches it off for everybody and hides the option.
- Without it Blender does not respond during a build, and Esc does not stop it. The status bar says so before the
  build. Exports from a script always work like this.
- Windows slows down a program whose window is not in front; an export then takes many times as long. Every export
  switches that off for Blender and afterwards sets it back, also after Esc or an error (`full_speed.py`). If it was
  off already, or somebody else changes it during the export, it stays as it is. Cost: more power on battery.

Each build and every 10 % of the work limit are also printed to the terminal (*Window > Toggle System Console* on
Windows). The report ends with the total time of all builds.

### Expert options

With *Expert options* opened:

| Option | Default | What it does |
|---|---|---|
| Use Alpha, Use Emission | on | Switches in the file header: the game uses the materials' transparency and glow. Off: all opaque, nothing glows. The values: the Principled BSDF's Alpha; Emission strength from an Emission node, else the highest of R, G, B of Emission |
| TRANSP / ILLUM properties | on | Where those values come from for a material without a Principled BSDF: its custom properties `TRANSP` and `ILLUM`. With a Principled BSDF they come from Alpha and Emission. `TRANSP` = 100 is not such a value: it is a [split plane](#split-planes-set-by-hand) |
| Unlit faces (bright) | on | Material property `bright`: writes unlit polygons |
| Built .mtl files (`mtl_files`) | on | For materials whose `.mtl` was built in Blender: writes it into `txt16` beside the `.bin`, with missing maps that can be copied ([details](material-files.md#the-bin-export)) |

So *Use Alpha* / *Use Emission* decide whether the game uses the values; *TRANSP / ILLUM* decides
where the values come from for materials without a Principled BSDF. They do not overlap.

Not in the dialog, for tests and scripts: `fix_zero_normals` (*Positive zero in normals*, on: writes −0.0 as 0.0;
off gives the old exporter's bytes) and `bsp_traversal` (*Traversal*, H0: the engine model for the tree; the other two
are for an engine that does not draw a split node's own lists as H0 assumes). The changed count and *Reset to
defaults* include them.

Expert options of *Automatic (BSP tree)*. *By what is seen (test)* shows the same except *Allowed overhang*, *Free split
planes* and *Sweep planes*:

| Option | Default | What it does |
|---|---|---|
| Merge faces | Off | *Flat* merges faces in one plane where material, UV map and light fit, and removes corners on straight edges. The smaller of the trees with and without merging is written, so the build takes about twice as long. *Folded* also merges faces that meet at a small angle; in the game such faces change shape where the edge of the screen cuts them, and the 1998 viewer leaves thin gaps at the outline of such polygons ([details](nonplanar.md)) |
| Fold angle | 12° | Only with *Folded*: how far a face may turn away from the folded polygon it becomes part of |
| Faces to sort (`bsp_mode`) | All faces | *Only see-through faces* writes the solid faces first, uncut and unsorted: a smaller file, only for objects without the property Transparency (alpha) ([below](#only-see-through-faces)) |
| Leave out hidden faces (`bsp_hidden`) | off | Faces and pieces inside a closed solid part are not written ([below](#leave-out-hidden-faces)) |
| Repair bad faces | on | Triangulates warped or non-convex faces and those with over 64 corners on a copy, then builds again. Your mesh stays unchanged. Cost: more faces and a second build. Off: such faces cancel the export |
| Planarity tolerance | 0.010 | Allowed warp: distance off the plane / face diameter. 0 is strict. Higher: fewer triangles from Repair, but a warped face can be drawn in the wrong order (see [Not quite flat faces](#not-quite-flat-faces)) |
| Allowed overhang (`bsp_graze`) | 0 % | A face is not cut if its piece across a split plane is no larger than a square with this share of the model's size (the largest side of the sub-object's bounding box) as its side (`params.graze`, [core.md 8.1](../design/core.md)). Smaller file, but such pieces may be drawn in the wrong order. 0 to 5 %. A model that is too big raises it by itself ([below](#models-that-are-too-big)) |
| Free split planes | on | Also tries planes that pass between two faces, where that avoids a cut (below) |
| Sweep planes | 1 | Another, independent source of such planes: 1 = 13 fixed directions, 2 = also the face directions. 0 = off (below) |
| Keep Blender responsive | on | Runs the export in the background, with progress and Esc ([Progress](#progress)). Off: Blender waits until the file is written |

Free split planes and Sweep planes are independent: each adds planes that cut nothing, and *Sweep planes* 0 turns off
only the sweep. Both are on by default. Measured with Search effort Normal (2026-12-29), file bytes; DTrees does not fit in
exact order, so its row is polygon + node bytes of the strict tree:

| Model | Both off | Free planes | Sweep 1 | Free + sweep 1 (default) | Free + sweep 2 |
|---|---|---|---|---|---|
| bottles_in_crate | 5525 | 4945 (−10.5 %, no cut) | 4995 | 4895 | 4895 |
| chandelier | 7245 | 7245 | 7569 (+4.5 %) | 7569 | 7545 |
| tree_tiers | 2957 | 2957 | 3157 (+6.8 %) | 3157 | 3157 |
| foliage_cluster | 34859 | 34001 (−2.5 %) | 35595 | 35358 (+1.4 %) | 35504 |
| DTrees, strict tree | 214814 | 211621 | 210287 | 208660 (−2.9 %) | 210657 |
| the other 8 bench models | | same | same | same | same |

Polygon bytes are the tight limit on big models, and there both planes help more: on seven large real models (not in the
repository) the default saves 1.6 to 6 % of the strict tree's polygon bytes against both off. A few small models get a
bigger file, because each plane direction used adds a normal entry. Level 2 costs up to about 3 times the build time.

There is no time limit and no strategy choice in the dialog: a time limit would make the file
depend on the PC, and the other strategies ([list](bsp-core.md#strategies)) are for tests
(operator property `bsp_strategy`, hidden).

Materials:

- The add-on takes them from the final mesh, so faces and materials added by modifiers count.
- Every face needs a material. An empty slot or no slot cancels the export, with any sort.
- Exception: if no exported face has a material, the export still works.

### Split planes set by hand

*Material Properties > Dark BIN > BSP split planes* (`Material.dark_split`: `NORMAL`, `KEEP`, `DROP`). With *keep* and
*drop* the material's faces give the tree their planes; *drop* faces are not exported. The custom property `TRANSP` with
exactly the value 100 means *drop* too: BSP.exe's mark for a cutting plane ([BSP.exe](../research/bsp-exe.md#input-file)),
where `TRANSP` is a percentage. It counts for any material, also with a Principled BSDF and with *TRANSP / ILLUM
properties* off. A setting other than *Normal* wins over it. The other values of `TRANSP` are an alpha, read only without a
Principled BSDF: 0 to 1 as it is, between 1 and 100 divided by 100 as BSP.exe does (`TRANSP` = 30: 0.3, 30 % opaque). 0
and 1 are solid. Before, 2 to 99 went into the `.bin` unchanged.

The setting is stored in the material's custom property `BSP_SPLIT` (`"KEEP"` or `"DROP"`, absent for *Normal*), so it
works for scripts and without the add-on's menu. The menu shows what the export does: with `TRANSP` = 100 it shows
*drop*, and choosing *Normal* removes that property.

A file made before this option that has `TRANSP` = 100 on a material changes: its faces are left out now. The report
names their number. Where such a material had no Principled BSDF, the value 100 was written into the `.bin`, and NewDark
draws that solid ([DromEd](dromed-findings.md)): those faces showed in the game and are gone now.

How strong a plane is (`Node::prefer_hand` in the core, [core.md 5.3a](../design/core.md)):

- It counts only at a tree node that has to split, and only if faces of the node lie on both sides of it or are cut
  by it. Faces that need no split get none.
- Planes set by hand that cut nothing are taken first. Failing that, an automatic plane that cuts nothing. Failing
  that, a plane set by hand that cuts, before every automatic plane that cuts, whatever it costs.
- It keeps this place in every Search effort and with the allowed overhang. Under the last fallback, the
  [relaxed order](#models-that-are-too-big), only planes that cut nothing are taken.
- A plane that would cut through a moving part's sweep is not taken.
- A model that is too big with split planes is not retried without them. The message says what they cost in cuts.

Dropped faces are taken out before anything else (`writer.split_off`): no polygons, no vertices of their own, no material
in the file, no texture copy, no `.mtl`, not in the bounding box or the *Bounding Box center* origin, and they do not
bend the light of faces they touch. Their shape is free: warped, concave and many-cornered faces are fine, each gives the
plane through its centre. A face without area gives none; the report says so.

Faces dropped from an object that keeps other faces are most likely a mistake: the report warns, with object, material
and number.

**Helper objects.** An object whose faces are all dropped (by the materials its faces use; spare slots do not count) is no
subobject. Its planes go to the part it is a child of
(without a parent: the main model), in that part's space. A helper that carries other meshes or VHots refuses the export.
In a batch a helper without a parent belongs to no model and is left out, with a note that says to parent it. The export
dialog marks a helper *(split planes only)* in its list of objects. A helper that is hidden or not
selected gives a warning.

**Draw order** *Old exporter*, *By vertex group*, *Don't sort*: no tree, so the planes do nothing. Dropped faces are
still left out, and the report says both. *Only see-through faces*: the tree holds only the see-through faces, so the
planes act on those alone.

The report: `split planes: 2 given, 1 used (0 cuts), 1 had no effect; 6 faces with BSP split and drop not exported`.
Equal planes, such as the two halves of a helper or both sides of a `DBL` face, count once.

The panel names the planes without effect, by the object for a *drop* face and by the material for a *keep* face, and
says why that happens. Over 32 distinct planes it warns: most likely the setting is on a whole model.

### Only see-through faces

*Faces to sort* > *Only see-through faces* (`bsp_mode="partial"`). The game compares the depth of solid faces, unless the object
has the property Transparency (alpha) ([What DromEd showed](dromed-findings.md)). So the solid faces go first into the file,
uncut, and the tree holds only the see-through ones. With the property such a file is wrong
([picture](results.md#unsorted-partial-full)), and the `.bin` cannot tell which it will be. Hence it is off by default.

See-through is a face whose material has an opacity below 1, or whose texture has a texel with alpha 1 to 254, or cannot be
read in Blender. The report lists these materials with the reason. `.mtl` files are not read.

- A model with moving parts **and** see-through faces is sorted in full, because that was not tested in the game (`SORTED_ALL`).
- Solid faces of different materials that overlap in one plane can flicker (`SOLID_OVERLAP`).

### Leave out hidden faces

`bsp_hidden`, `params.hidden` of the core ([core.md 5.4a](../design/core.md)). A face is left out where it lies inside a closed
part, for example the end of a beam in a wall. Closed means: every edge has a face on both sides, and the normals point outward.
Glass, textures with holes and open parts hide nothing. Neither do `.gif` and `.pcx` textures, whose colour 0 is a hole in the
game, nor textures that Blender cannot read. The report lists these materials. A moving part hides nothing of another part, and the other way round.

The whole export of models that are too big, *Normal*, without and with the option (simulated, 2026-12-29):

| Model | Overhang needed, off / on |
|---|---|
| wagon_m | 0.45 % / none |
| yard_large | 0.37 % / none |
| skelc2 | 0.05 % / none |
| house_l | 2.58 / 1.31 % |
| DCart2 | 1.41 / 1.17 % |
| SyrKitFL_flat | none / none, 65.1 / 61.5 kB of polygons |

Trees and bushes gain nothing: their leaves are open. Off by default, because two things are wrong with it: a closed body seen
from inside has no walls, and an object that becomes see-through in the game shows that its inside is missing.

### Texture names

The texture name is the name of the Base Color image in Blender, not its file path. Blender adds a number if a name is
taken. The export leaves it out behind an image extension: `wood.gif.001` is written as `wood.gif`. `wood.001` stays,
because the number may be part of the name. The same holds for material names.

If two different pictures get the same name, the export writes it for both and warns. To choose the names yourself:

- rename the image in Blender, or
- switch off *Texture name from image* and name the materials. A material without an image always uses its
  own name.

## Shading

The export option *Shading* decides the light normals in the file: *Smooth* (default, close to the old
exporter), *Flat*, or *From Blender* (exactly what Blender shows, custom normals too). A material can
override it in *Material Properties > Dark BIN*. The mesh is never changed. That panel also has
[BSP split planes](#split-planes-set-by-hand) and the check boxes
*Double-sided (DBL)* and *Unlit (bright)*. They read and write the custom properties `DBL` and `bright`
(`custom_switch()`: on sets 1, off removes the property), so files and scripts that set them by hand keep working.
How this works and what is unproven: [shading.md](shading.md).

## What an export does

`ExportDarkBin.execute` runs the generator `export_bin.export_steps`, or `batch_steps` for *One file per model*. It yields
each tree that it needs. `export_run.begin` has them built in the background; `do_export` and `do_batch` build them at once.
For a BSP tree, `_tree_steps` does this:

1. `extract_ir` turns the objects into the [IR](../model_ir.md): a root, child subobjects with joints,
   materials and faces. It remembers the Blender face behind each polygon, and refuses faces without a material.
2. `bsp_adapter.build_steps` sends flat buffers to the core. It gets a result and a report back.
3. Did the core report `NOT_PLANAR`, `NOT_CONVEX` or `TOO_MANY_CORNERS`? With *Repair bad faces* on, those faces are triangulated
   on a copy and the core runs again.
4. Is the tree over a size limit? Then the [fallbacks](#models-that-are-too-big) run: allowed overhang, then relaxed order.
5. `bsp_encode.encode` applies the cuts to the IR. New corners get a position, UV and light normal.
6. `writer.build_bin` makes the bytes.
7. `write_file` writes the whole file beside the target and then puts it in its place.
8. `binreader` reads the bytes back. The sizes in the report come from there.

Then `export_steps` copies missing textures (`textures.copy`), if *Copy textures* is on, and looks for textures that
the game will miss (`textures.file_warnings`).

If a step before 8 fails, no file is written, and an old file stays as it was. In a batch the next model follows.

## Joint numbers

A `.bin` moves a part on the X axis of the part's frame. The export takes the axis from the last limit constraint: the
first of X, Y, Z that is ticked and has a range (`export_bin.joint_axis`), and turns the part's frame so that this axis
is X (`joint_turn`: vertices, light normals, vhots, child parts; nothing moves). Without a ticked range the X values
count, as the importer writes them. The report has a line per part, and warns about a part with a limit or a joint
number that never moves and about ranges on two axes. For X nothing is turned, and the bytes are as before.

Every child object is a moving part (it rotates unless it has a *Limit Location* constraint). The
number in its name is its joint: `@s03arm` is joint 3. The first number after `@` counts.

- Several parts may share a number. They then move together, for example the parts of a crane.
- A part without a number in its name gets joint 0, the lowest.
- The root part keeps -1.

An imported part has its joint number in the custom property `dark_joint`. The property wins over
the name: `@s03arm` with `dark_joint = 7` is written as joint 7. Delete the property to use the name.

## Report and warnings

The status bar shows one sentence per export or import, for example "Exported rock.bin: 309 faces, 102 cuts,
15 % of the size limit, 3 warnings. Details: sidebar (N) > Dark BIN". The panel *Dark BIN report* starts with the
same sentence, then each problem in plain words with its *Select* button below, then the technical lines (also in
the system console). The last import and the last *.mtl* export have a box each below, so the .bin lines and their
*Select* buttons stay. Long lines wrap to the panel's width.

![Report panel for the twin doors with a warning's face selected](media/ui_report_doors.png)

*Blender 5.2.6, model `twin_doors`: the summary, a warning about the joints, the T-junctions (usually harmless), how
each part turns, and a warning about the missing textures. The technical lines follow below.*

- A *Select …* button opens Edit Mode and selects the faces of that message.
- Here it selected the lower face of the lintel, seen edge-on. The door leaves graze it when they turn.

Errors cancel the export. This is a warped and a non-convex face with *Repair bad faces* off:

![Export refused, with the warped face selected](media/ui_error.png)

*Blender 5.3.1.*

| Error | What to do |
|---|---|
| `NOT_PLANAR`, `NOT_CONVEX`: "N faces are not flat / not convex" | Turn on *Repair bad faces*, triangulate yourself, or raise *Planarity tolerance* (warped faces only) |
| `DEGENERATE`: "N faces have no area" | Dissolve or delete them |
| "Faces of ... have no material" | Assign a material to the faces of the named objects. Also when no face has one: the game would have no texture to show |
| `PGON_BUDGET`, `NODE_BUDGET`: "Model too big: ... need N % of the space a .bin has" | Too big even after the fallback. Use fewer or merged faces, or split the model |
| "Cannot write ..." | The file or folder is read-only, or another program has the file open |
| "Nothing written: no mesh object is selected" (and the like per *Objects*) | Select the model, or set *Objects* to *Visible* |

Usually harmless entries are information (icon *i*): listed after the warnings, still with their *Select* button,
and not counted as warnings in the status bar sentence. They are `T_JUNCTION`, `SLIVER`, `OFF_PLANE`, `REPAIRED`,
`WORK_LIMIT_REACHED`, `EPSILON_BAND` without faces, and `ORDER_RELAXED` when its self-check found no wrong pair
(`bsp_adapter.level()`; it looks at the entry, not only its code). In the technical lines they start with `info:`.
All others are warnings.

Which textures were copied or were there already is information too; a texture that has no file at all is a warning
(`textures.py`). After a batch the
report has one entry per model, a failed one as an error, each followed by the messages of that model.

| Entry | Meaning |
|---|---|
| `T_JUNCTION` | A cut put a corner on the edge of an uncut neighbour. It can show as a pinhole |
| `SLIVER` | A cut left a piece below 1 % of its face's area |
| `OFF_PLANE` | Slightly warped faces were kept |
| `REPAIRED` | Warped or non-convex faces were split into triangles on a copy |
| `WORK_LIMIT_REACHED` | The search stopped at the *Search effort* limit; a higher level may give a smaller file |
| `SUBOBJECT_MOTION` | A child's joint runs into a parent face or another child. The order holds only for the poses in the message |
| `SUBOBJECT_UNORDERED` | The core found no order for a child that is right from every side, for example because it runs through a face. It is drawn where the fewest faces are wrong. The warning is cautious: sometimes nothing is wrong |
| `SUBOBJECT_ORDER` | A child at rest is drawn in the wrong order with faces of its parent or of another child |
| `ORDER_RELAXED` | The relaxed order was used. Some face pairs can be drawn in the wrong order (information if the self-check found none) |
| `ORDER_GRAZED` | Faces with only a small piece across a plane were not cut (*Allowed overhang*, or a model that is too big). Some faces may be drawn in the wrong order. The panel says it in one line with the overhang used; information if the self-check found no such face |
| `SOLID_OVERLAP` | *Only see-through faces*: solid faces of different materials overlap in one plane and can flicker. Move one a little away, or sort all faces |
| `SORTED_ALL` | *Only see-through faces* was not used: the model has moving parts and see-through faces |
| `EPSILON_BAND` | Next to slightly warped faces the order is right only up to their warp. To reduce it: *Not quite flat faces* > *Better order*, or a lower *Planarity tolerance* (0 = exact) |
| File name over 15 characters | DromEd does not load the file. It is written anyway |
| "Texture name too long: ... was cut to ..." | The .bin holds 16 characters of the texture name, extension included. Rename the image or material |
| "... has no UV map" | The texture will not show correctly. Unwrap the object |
| "No texture file for ..." | The texture name has no file in `txt16` or `txt` beside the `.bin` and no picture in Blender. A material named after a texture that is there is fine. With *Copy textures* off a linked picture is not reported |
| "... never moves" | A part with a limit constraint or a joint number whose range is empty |
| "...: only X moves, a part has one axis" | Ranges on two axes. Only the first of X, Y, Z moves the part |
| "... is a part of its own without limits: it stays still" | Information: a child object without a limit constraint or a joint number |
| "Not exported: ..." | Text, curves with a thickness, surfaces, metaballs, collection instances; child meshes that are hidden or not selected. A batch looks only at each model's children |
| "... belongs to no object" | A `vhot` Empty that is no child of an exported mesh |
| "... is a DXT .dds without mip levels" | NewDark makes none for DXT (its `modders_notes.txt`). Checked: the file in `txt16` or `txt`, else the linked picture |
| "N materials: the old game engine has room for 64 textures" | `MAX_TEX_PER_OBJ` 64 of the engine before NewDark, not checked there. NewDark's limit is not tested |
| "N different images are written as texture ..." | Two pictures get one name ([Texture names](#texture-names)) |
| "Texture ... not copied: ..." | The game cannot read the type, the name cannot be a file name, or the file could not be written. The `.bin` is written |
| "Unsaved paint changes are not in the copy of ..." | The copy is the file on the disk. Save the image first |
| "Material file: ... not written, kept ..." | A file there is not this text's own. To replace it: *File > Export > Dark Engine material files* |
| "Material file of ...: map ... not made" | The map needs a bake, which the `.bin` export never does. Export the material files with *Maps: Bake* |

All codes are in [core.md 3.3](../design/core.md).

Known problems of the panel:

- The three old sorts always report 0 cuts, even if *Old exporter (for comparing)* cut faces.

## Material files (experimental)

How to use it: [user guide](../guide/materials.md). What the files hold: [material-files.md](material-files.md).
The dialog is `material_ui.py`; the module `material_files.py` does the work (plan, make, write).

A material can also own its `.mtl` as a text, built in *Material Properties > Dark BIN* and in the Shader Editor
([material builder](material-files.md#material-builder)): `material_text.py` (text, files, exports),
`material_builder.py` (panel and operators) and `material_preview.py` (viewport).

- The export makes a plan and hands it on under a job number (`PENDING[job]`) to its popup and its run. Each of
  them takes only its own job, so exports in two windows never mix answers.
- The popup comes only for files that are not ours or in use (`FOREIGN`), or for warnings. Over 8 such files it shows one
  choice for all, and how many of them are in use or imported.
  If all were changed by hand or not made by us, the heading says so. Otherwise each file has its reason below it.
- The run makes one material per timer step; the status text names it ("Baking oak (1/3). Esc cancels after this
  material"). Input waits meanwhile: Esc cancels, nothing else starts. An error in
  a step ends the run with one line in the report; the traceback goes to the console. Nothing is written then.
- Loading a file ends a run or a popup; nothing is written.
- Cancel in the popup: a report from `cancel()` never reaches the window, so a timer sets the status text for 5 s
  and the panel line.
- Presets keep the options, not the folder and not `ask` (`SKIP_PRESET`).
- Called from a script there is no popup and no run: files that are not ours are kept.
- `//` needs a saved .blend; a folder that cannot be read gives one error line.

Tests: `tests/blender/test_material_ui.py` (headless) and `tests/blender/gui_material_ui.py` (a real window,
clicks measured per Blender version at UI scale 0.62). `tests/blender/gui_export_dialog.py` checks the .bin export
dialog, *Reset to defaults*, the status text during the build and the report panel in a real window. Blender 4.5
needs `--gpu-backend vulkan` there, or its screenshots come out grey.

## Models that are too big

A `.bin` has 65535 bytes for polygons and 65535 for nodes. If the tree is over one of them, `bsp_adapter.fit_steps`
tries these, and takes the first result that fits. "Fits" is judged on the written bytes, after *Merge faces*.

With *Search effort* Normal everything from here on runs as *Thorough* (`RAISED_EFFORT`), starting with the exact order. That
build is left out if the quick tree is out of reach of any search. *Custom* at 250 million is the same as Normal. The report
says that the effort was raised. Why: of 11 such models Thorough had less wrong area on 8, the same on 2 and more on one (4aTree,
1.42 instead of 1.29 %), in 1 to 2.6 times the time (simulated, 2026-12-29). SyrKitFL_flat then fits in exact order.

1. **Allowed overhang** (`params.graze`). A face is not cut if its piece across a split plane is no larger than a square of this
   size; such pieces may be drawn in the wrong order (`ORDER_GRAZED`).
   - One build at 5 % without search. If that does not fit (or the option is already at 5 %), go on to step 2.
   - Six more builds without search: bisection in log space between the option's value (at least 0.01 %) and 5 %.
   - Up to four builds with the *Search effort*, at 0.76, 0.84, 0.92 and 1 times the overhang found (a searched tree
     usually fits with less). The first that fits is written. If none fits, the tree without search is written.
     *Maximum* uses the work limit of *Thorough* here: on skelc2 its own took 3.6 times as long for the same file.
2. **The order by what is seen** ([core.md 5.6](../design/core.md)), one build. It has no exact order anywhere, but looks for the
   fewest errors. It is built in two cases:
   - No overhang fits. Then it is written if it fits.
   - The six builds end with an overhang over 1 % (`SEEN_FROM`). Then the core estimates for both how much of the picture is wrong
     (`visible_rate`). If this order has under half of what the tree without search has (`SEEN_SURE`), it is written and the
     searched builds are left out. Otherwise they run, and it is written only if it has under 0.7 times what their
     tree has (`SEEN_BETTER`). In both cases its worst view must also be no worse than the tree's. [Why these numbers](results.md#automatic-fallback).
3. **Relaxed order**, without overhang. A face that lies across a split plane is cut only if it really crosses a face that
   lies on the plane.
4. **Relaxed order, min part 5 %.** It also stays whole if the smaller piece is under 5 % of its area.

So such an export makes up to 15 builds, 16 with Normal; the status bar, the panel and the console name each one. If step 4 is still too
big, the export is cancelled ("Model too big: ... A relaxed drawing order did not fit either."). The add-on stops
earlier in two cases:

- The faces are over the limit before any cut. No rule can help; the message says "its N faces alone need ...".
- The strategy is `none` or `baseline_*`. These know neither the overhang nor the relaxed rule.

The report of a file from step 1 says "The model only fits with an allowed overhang: a face was not cut if its piece
across a split plane is no larger than a square of N % of the model's size (M units) a side; such pieces may be drawn in
the wrong order", with a *Select* button. Above 2 % (`VISIBLE_GRAZE`) it adds that the errors can be easy to see near the
player. The limit comes from six models in DromEd ([plane-choice.md, section 4](../research/plane-choice.md)): 2.1 % was
acceptable on a tree, 3.4 % was not on a house. A file from step 2 says how much of the
picture is wrong (estimated), and what an overhang would give. A file from step 3 or 4 carries a warning with the share and number of face pairs.

![Report of a tree that only fits with the relaxed order](media/ui_relaxed.png)

*Blender 5.3.1, from before the allowed overhang: the DTrees test tree now gets an overhang instead of this message.*

Measured on DTrees (849 faces) with the work limit of Normal, not raised to Thorough (2026-12-29):

| Build | Overhang | Polygon bytes (limit 65535) |
|---|---|---|
| 1, exact order | none | 123568 |
| 2, no search | 5 % | 34605, fits |
| 3 to 8, bisection, no search | 0.22 to 1.06 % | the smallest that fits: 0.96 %, 61974 |
| 9, with the search | 0.73 % (0.76 times 0.96) | 65102, fits: written |

All nine builds took about 20 s. With the relaxed order instead, the same model has 65184 face pairs that may be drawn in the
wrong order, against 22949 with the overhang.

[The results page](results.md#relaxed-order) shows the effect of the relaxed order.
`tests/wrapper/test_operator.py` tests the steps with the real core, `tests/wrapper/test_fallback.py` the choice in step 2 without it.

## Import

| Option | Default | What it does |
|---|---|---|
| Group in new collection | on | Puts the model into its own collection |
| Undo BSP cuts | on | Joins the pieces of faces that a BSP tree has cut |
| Custom normals | on | Takes the light normals of the file as custom normals and sets the new materials to *From Blender*, so an export writes them again. Off: flat shading |
| Merge flat faces | off | Also merges flat neighbours if material, texture and light run on. Results stay convex |
| Double-sided faces to DBL | off | Keeps the front face and sets the material property `DBL`. Only if every face of the material has a back with the same UVs |
| Material files (.mtl) | on | Experimental: also loads bumps, highlights and glow from the `.mtl` files and maps beside the textures ([details](material-files.md#import)). Off: only the textures |
| Test pattern for replace0-3 | on | A test pattern for the `replace0` to `replace3` textures |
| For 3ds + BSP.exe (old way) | off | Experimental, for the 3ds way ([explained](../guide/README.md#oldschool-vhots)). Our exporter refuses such a scene |

The report line in Blender and the console say what happened: faces in the file, cuts undone, missing textures.

What an import does (`import_bin.do_import`):

1. `binreader` reads the file. A damaged file or an AI mesh stops here, and the scene stays as it was.
2. `unsplit.undo_cuts` joins the pieces.
3. `bin_to_ir.to_ir` makes the [IR](../model_ir.md), the same form the exporter uses.
4. `import_bin` makes materials, meshes and objects from it. `material_import` adds what the `.mtl` files say.

### Undoing cuts

- Files of our exporter: all faces come back, bit for bit, in nearly every case. The rare exception is a cut that runs
  exactly through two corners of a face.
- Files of other tools (BSP.exe): these tools leave fewer traces. Two pieces are joined only if a corner disappears
  in a straight edge. There is no proof that every join is right.
- Files of the old *BSP* sort have no tree. Use *Merge flat faces*.
- `unsplit.py` tells the tools apart by the material numbers. Ours start at 0, no other file we saw does.
- Details and numbers: [the plan](../plans/bin-import.md#3-unsplit-exact-reversal).

### What to know

- An imported model that is exported again keeps its light normals ([shading](shading.md#imported-models)).
- The joint number is kept as the object property `dark_joint`. The exporter reads it first, before the name
  ([joint numbers](#joint-numbers)).
- A material of the scene is reused only if its values are the same as in the file, and in its `.mtl` if there is one.
  Otherwise a new one is made.
- Textures are searched in `txt` and `txt16` beside the file, with any extension. Blender cannot read GIF and PCX
  files itself. GIFs are read by `gifread.py` (our own, from the GIF89a specification: the vendored
  `modules/gif2png` has no licence file or header and needs `pkg_resources`, so none of it is used). PCX stays
  unreadable: a placeholder, if there is no other file. Test: `tests/wrapper/test_gifread.py`.
- The image of a GIF has the path `<file>.gif.png`, so that a save cannot write PNG data over the GIF, and the
  property `dark_gif` with the real file. Paint is in the packed data after *Image > Save*, but only in the file
  after `image.save()`; `material_import.gif_edit` looks at both, for the texture copy and a new import.
- Faces with a colour instead of a texture keep the colour. An export writes them as textured faces.
- Vhots are named `vhot<ID>`.
- An object `bbox` appears only if the box in the file is not simply the box of the mesh.

## The .bin writer and its limits

`writer.py` turns the IR into bytes. It uses only the standard library.

- Old sorts: it lays out the nodes itself. The bytes equal the old exporter's, apart from two fixes that can be
  switched off. The fixtures in `tests/fixtures/` guard this.
- BSP tree: it takes the node bytes from `bsp_encode.py`.
- The byte layout is in [format_structs.md](../format_structs.md) and [format.md](../research/format.md).

| Limit | Value | Note |
|---|---|---|
| Polygon bytes | 65535 | 13 + 6n for a polygon with n corners, 13 + 4n without texture |
| Node bytes | 65535 | list 19 + 2n, split 31 + 2n, call 23 + 2n, subobject 3 (n = polygons in the node) |
| Corners per polygon, materials, vhots, subobjects | 255 each | One-byte fields |
| File name | 15 characters | DromEd's limit, only a warning |

- A textured quad takes 37 bytes, so 1771 quads fill the polygon chunk.
- The writer enforces the two byte limits for BSP trees. Old sorts stop only when a field overflows.
