# The add-on

The extension `dark_bin` needs Blender 4.5 or newer. It adds:

- *File > Export > Dark Engine Static Model (.bin)*
- *File > Import > Dark Engine Static Model (.bin)* ([Import](#import))
- a report panel in the 3D view's sidebar (key N, tab *Dark BIN*)

[Clip: an export from the menu to the selected faces of a warning (19 s)](media/ui_export.mp4). It shows a real
Blender 5.3.1 window. The mouse pointer and the caption are painted in.

## Export dialog

![Export dialog with the options of the BSP tree sort](media/ui_export_dialog.png)

*Blender 5.3.1.*

General options:

| Option | Default | What it does |
|---|---|---|
| Use Alpha, Use Emission | on | Header flags: use the file's transparency and illumination values |
| Use image instead of material name | on | Writes the Base Color image's name as the texture name |
| Double-sided (DBL) | on | Material property `DBL`: adds a turned copy of each face before the sort |
| Unlit faces (bright) | on | Material property `bright`: writes unlit polygons |
| TRANSP / ILLUM properties | on | Reads alpha and illumination from these properties if a material has no Principled BSDF |
| Positive zero in normals | on | Writes −0.0 as 0.0. Off gives the old exporter's bytes |
| Sort | By vertex group | See the next table |
| Origin | Bounding Box center | Where the model's origin goes |
| Export only | Visible | Which objects are exported |

Sorts:

| Sort | What it does |
|---|---|
| BSP | The old sort: cuts faces, writes one list |
| By vertex group | Sorts by group name |
| Don't sort | Keeps the input order |
| BSP tree (darkbsp) | Uses the new core |

Options of *BSP tree (darkbsp)*. The dialog shows them only for this sort:

| Option | Default | What it does |
|---|---|---|
| Mode | Core default (= Full) | *Full* orders every face. *Partial* orders only translucent faces |
| Strategy | auto | How the core picks planes ([list](bsp-core.md#strategies)) |
| Search budget (s) | 5 | Time limit for the search. *auto* searches only if the quick result is too big |
| Traversal | H0 | Engine model for the tree. The other two are for an engine that does not draw a split node's own lists as H0 assumes |
| Repair bad faces | on | Triangulates warped or non-convex faces on a copy, then builds again. Your mesh stays unchanged |
| Planarity tolerance | 0.010 | Allowed warp: distance off the plane / face diameter. 0 is strict |
| Free split planes | off | Also tries planes that belong to no face, where that avoids a cut |
| Sweep planes | 0 | More such planes: 1 = 13 fixed directions, 2 = also the face directions (slower) |

Materials:

- The add-on takes them from the final mesh, so faces and materials added by modifiers count.
- Every face needs a material. An empty slot or no slot cancels the export, with any sort.
- Exception: if no exported face has a material, the export still works.

*Partial* gives smaller files. In NewDark it is wrong wherever opaque faces overlap
([picture](results.md#unsorted-partial-full)).

## Shader of a material

Each material has a *Shader* setting in *Material Properties > Dark BIN*. It decides the
light normal written for each corner of the material's faces. It changes only the file, never the
Blender mesh.

| Shader | Light normal per corner |
|---|---|
| As in Blender (default) | The normal Blender shows: flat or smooth faces, sharp edges, custom normals |
| Flat | The face normal, even if Blender shows the face smooth |
| Gouraud | Smooth: averaged over the neighbouring Gouraud and Phong faces, even if Blender shows them flat. Sharp edges and faces of other shaders stay hard |
| Phong | Same as Gouraud |

- Gouraud and Phong write the same bytes. No `.bin` field is known to tell them apart ([viewer.md §5](../research/viewer.md));
  the names are a guess. The polygon type is the same for all four.
- Cut faces (BSP sorts) get light normals interpolated from the cut edge's corners.
- An imported model keeps its light normals: the importer sets them as custom normals, and *As in
  Blender* writes them again (to within one 1/256 step of the packed value).

What changes for existing models: the old exporter wrote one normal per vertex, the average over
all faces at the vertex. A flat-shaded mesh was therefore lit smooth in the game. Now it is lit flat,
as in Blender, and the light table grows. Test models, lights / bytes before and after (Don't sort):

| Model | Lights | Bytes |
|---|---|---|
| cube_opaque | 8 → 24 | 779 → 907 |
| subobjects | 56 → 168 | 4582 → 5478 |
| dtrees_3b_lod | 1900 → 3110 | 73198 → 82878 |
| foliage_cluster, features, big_* | unchanged | unchanged |

Smooth-shaded meshes without sharp edges keep their size. The export operator has a hidden option
`vertex_normals` that writes the old vertex normals. The fixture tests use it (`tests/blender/cases.py`).

## What an export does

`ExportDarkBin.execute` calls `export_bin.do_export`. For a BSP tree, `_export_tree` runs these steps:

1. `extract_ir` turns the objects into the [IR](../model_ir.md): a root, child subobjects with joints,
   materials and faces. It remembers the Blender face behind each polygon, and refuses faces without a material.
2. `bsp_adapter.build` sends flat buffers to the core. It gets a result and a report back.
3. Did the core report `NOT_PLANAR` or `NOT_CONVEX`? With *Repair bad faces* on, those faces are triangulated
   on a copy and the core runs again.
4. Is the tree over a size limit? Then the [relaxed fallback](#models-that-are-too-big) runs.
5. `bsp_encode.encode` applies the cuts to the IR. New corners get a position, UV and light normal.
6. `writer.build_bin` makes the bytes.
7. `binreader` reads the bytes back. The sizes in the report come from there.

If a step fails, no file is written.

## Joint numbers

Every child object is a moving part (it rotates unless it has a *Limit Location* constraint). The
number in its name is its joint: `@s03arm` is joint 3. The first number after `@` counts.

- Several parts may share a number. They then move together, for example the parts of a crane.
- A part without a number in its name gets joint 0, the lowest.
- The root part keeps -1.

An imported part has its joint number in the custom property `dark_joint`. The property wins over
the name: `@s03arm` with `dark_joint = 7` is written as joint 7. Delete the property to use the name.

## Report and warnings

The panel shows the last export. The system console shows the same lines in full length.

![Report panel for the twin doors with a warning's face selected](media/ui_report_doors.png)

*Blender 5.3.1, model `twin_doors`.*

- A *Select …* button opens Edit Mode and selects the faces of that message.
- Here it selected the lower face of the lintel, seen edge-on. The door leaves graze it when they turn.

Errors cancel the export. This is a warped and a non-convex face with *Repair bad faces* off:

![Export refused, with the warped face selected](media/ui_error.png)

*Blender 5.3.1.*

| Error | What to do |
|---|---|
| `NOT_PLANAR`, `NOT_CONVEX` | Turn on *Repair bad faces*, triangulate yourself, or raise *Planarity tolerance* (warped faces only) |
| `DEGENERATE` | The face has no area. Dissolve or delete it |
| "Faces of ... have no material" | Assign a material to the faces of the named objects |
| `PGON_BUDGET`, `NODE_BUDGET` | Too big even after the fallback. Use fewer or merged faces, or split the model |

| Warning | Meaning |
|---|---|
| `T_JUNCTION` | A cut put a corner on the edge of an uncut neighbour. It can show as a pinhole |
| `SLIVER` | A cut left a piece below 1 % of its face's area |
| `OFF_PLANE` | Slightly warped faces were kept |
| `SUBOBJECT_MOTION` | A child's joint runs into a parent face or another child. The order holds only for the poses in the message |
| `SUBOBJECT_UNORDERED` | The core found no order for a child that is right from every side, for example because it runs through a face. It is drawn where the fewest faces are wrong. The warning is cautious: sometimes nothing is wrong |
| `SUBOBJECT_ORDER` | A child at rest is drawn in the wrong order with faces of its parent or of another child |
| `ORDER_RELAXED` | The fallback was used. Some face pairs can be drawn in the wrong order |
| File name over 15 characters | DromEd does not load the file. It is written anyway |

All codes are in [core.md 3.3](../design/core.md).

Known problems of the panel:

- Blender shortens long lines in the middle at the default sidebar width. Read them in the console.
- The three old sorts always report `cuts: 0`, even if the old *BSP* sort cut faces.

## Models that are too big

The add-on tries up to three rules and takes the first result that fits:

| Step | Cut rule | A face that lies across a split plane |
|---|---|---|
| 1 | strict | is always cut. The order is right from every side |
| 2 | relaxed | is cut only if it really crosses a face that lies on the plane |
| 3 | relaxed, min part 5 % | as step 2. It also stays whole if the smaller piece is under 5 % of its area |

If step 3 is still too big, the export is cancelled. The add-on stops earlier in two cases:

- The faces are over the limit before any cut. No rule can help, and the message says so.
- The strategy is `none` or `baseline_*`. These do not know the relaxed rule.

![Report of a tree that only fits with the relaxed order](media/ui_relaxed.png)

*Blender 5.3.1, the DTrees test tree with 849 faces. It is pink because its textures are missing.*

Measured on this tree with the default strategy:

| Step | Polygon bytes (limit 65535) |
|---|---|
| 1 | 188474 |
| 2 | 69128 |
| 3 | 60063, fits |

- 109993 of 1395285 face pairs (7.9 %) can be drawn in the wrong order from some side.
- All three builds took about 22 s with the default 5 s budget, and about 11 s with budget 0.

A file from step 2 or 3 always carries a warning with the number of pairs.
[The results page](results.md#relaxed-order) shows the effect. `tests/wrapper/test_operator.py` tests all three
steps with the real core.

## Import

| Option | Default | What it does |
|---|---|---|
| Group in new collection | on | Puts the model into its own collection |
| Undo BSP cuts | on | Joins the pieces of faces that a BSP tree has cut |
| Custom normals | on | Takes the light normals of the file as custom normals. Off: flat shading |
| Merge flat faces | off | Also merges flat neighbours if material, texture and light run on. Results stay convex |
| Double-sided faces to DBL | off | Keeps the front face and sets the material property `DBL`. Only if every face of the material has a back with the same UVs |
| Use fancy replace0.gif | on | A test pattern for the `replace0` to `replace3` textures |
| Oldschool VHots+Axis | off | Experimental, for the 3ds way. Does not fit our exporter |

The report line in Blender and the console say what happened: faces in the file, cuts undone, missing textures.

What an import does (`import_bin.do_import`):

1. `binreader` reads the file. A damaged file or an AI mesh stops here, and the scene stays as it was.
2. `unsplit.undo_cuts` joins the pieces.
3. `bin_to_ir.to_ir` makes the [IR](../model_ir.md), the same form the exporter uses.
4. `import_bin` makes materials, meshes and objects from it.

### Undoing cuts

- Files of our exporter: all faces come back, bit for bit, in nearly every case. The rare exception is a cut that runs
  exactly through two corners of a face.
- Files of other tools (BSP.exe): these tools leave fewer traces. Two pieces are joined only if a corner disappears
  in a straight edge. There is no proof that every join is right.
- Files of the old *BSP* sort have no tree. Use *Merge flat faces*.
- `unsplit.py` tells the tools apart by the material numbers. Ours start at 0, no other file we saw does.
- Details and numbers: [the plan](../plans/bin-import.md#3-unsplit-exact-reversal).

### What to know

- **The exporter does not write custom normals yet.** An imported model that is exported again gets Blender's vertex
  normals.
- The joint number is kept as the object property `dark_joint`. The exporter does not read it yet. It takes the number
  from the name.
- A material of the scene is reused only if its values are the same as in the file. Otherwise a new one is made.
- Textures are searched in `txt` and `txt16` beside the file, with any extension. Blender cannot read GIF and PCX
  files, so these give a placeholder if there is no other file.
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
