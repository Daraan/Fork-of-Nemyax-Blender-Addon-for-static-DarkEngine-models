# The add-on

Extension id `dark_bin`, Blender 4.5 or newer. It adds *File > Export > Dark Engine Static Model (.bin)*,
the matching import entry, and a report panel in the 3D view's sidebar (key N, tab *Dark BIN*).

[Clip: an export from the menu to the selected faces of a warning (19 s)](media/ui_export.mp4). Real
Blender 5.3.1 window; the mouse pointer and the caption are painted in.

## Export dialog

![Export dialog with the options of the BSP tree sort](media/ui_export_dialog.png)

*Blender 5.3.1.* The lower box appears only with *Sort* = *BSP tree (darkbsp)*. The default sort is still
*By vertex group*.

| Option | Default | What it does |
|---|---|---|
| Use Alpha, Use Emission | on | Header flags: the file's transparency and illumination values are used |
| Use image instead of material name | on | Writes the Base Color image's name as the texture name |
| Double-sided (DBL) | on | Material property `DBL`: writes a turned copy of each face. The copies go through the sort |
| Unlit faces (bright) | on | Material property `bright`: writes the faces as unlit polygons |
| TRANSP / ILLUM properties | on | Alpha and illumination from these custom properties, for materials without a Principled BSDF |
| Positive zero in normals | on | Writes −0.0 as 0.0. Off gives the old exporter's bytes |
| Sort | By vertex group | *BSP*: the old sort, one list with cuts. *By vertex group*: by group name. *Don't sort*. *BSP tree (darkbsp)*: the new core |
| Origin | Bounding Box center | Where the model's origin goes |
| Export only | Visible | Which objects are exported |
| **BSP tree box** | | |
| Mode | Core default (= Full) | *Full* orders every face. *Partial* orders only translucent faces; it is smaller but wrong in NewDark wherever opaque faces overlap ([picture](results.md#unsorted-partial-full)) |
| Strategy | auto | How the core picks planes, see [strategies](bsp-core.md#strategies) |
| Search budget (s) | 5 | Time cap for the search. *auto* searches only if the quick result is too big |
| Traversal | H0 | Which engine model the tree is written for. The other two are fallbacks in case the engine does not draw a split node's own polygon lists as H0 assumes |
| Repair bad faces | on | Triangulates warped or non-convex faces on a temporary copy and builds again. Your mesh is never changed |
| Planarity tolerance | 0.010 | Allowed warp: distance off the plane / face diameter. 0 is strict |
| Free split planes | off | Also try planes that are no face's plane where that avoids a cut |
| Sweep planes | 0 | More such planes: 1 = 13 fixed directions, 2 = also the face directions (slower) |

## What an export does

`ExportDarkBin.execute` calls `export_bin.do_export`. With the BSP tree sort, `_export_tree` then does this:

1. `extract_ir` turns the objects into the [IR](../model_ir.md): one root, child subobjects with their
   joints, materials, and one entry per face. It remembers which Blender face each polygon came from.
2. `bsp_adapter.build` hands flat buffers to the core and gets a result and a report back.
3. If the core reports `NOT_PLANAR` or `NOT_CONVEX` and *Repair bad faces* is on, those faces are
   triangulated on a copy and the core runs again.
4. If the tree is over a size limit, the [relaxed fallback](#models-that-are-too-big) runs.
5. `bsp_encode.encode` applies the cuts to the IR (positions, UVs and light normals of new corners) and
   `writer.build_bin` makes the bytes. On an error nothing is written.
6. The written bytes are read back with `binreader`; the sizes in the report come from there.

## Report and warnings

The panel shows the last export. The same lines go to the system console, where they are not shortened.

![Report panel for the twin doors with a warning's face selected](media/ui_report_doors.png)

*Blender 5.3.1, model `twin_doors`.* A *Select …* button goes to Edit Mode and selects the faces of that
message. Here it is the lintel's lower face, seen edge-on, which the door leaves graze while they turn.

Errors cancel the export. With *Repair bad faces* off, a warped and a non-convex face give this:

![Export refused, with the warped face selected](media/ui_error.png)

*Blender 5.3.1.*

| Message | Meaning, and what to do |
|---|---|
| `NOT_PLANAR`, `NOT_CONVEX` (errors) | Turn on *Repair bad faces*, triangulate yourself, or raise *Planarity tolerance* |
| `DEGENERATE` (error) | Zero-area face. Dissolve or delete it |
| `PGON_BUDGET`, `NODE_BUDGET` (errors) | Over a size limit even after the fallback. Use fewer or merged faces, or split the model |
| `T_JUNCTION` | A cut put a corner on the edge of a neighbour that was not cut there. Can show as a pinhole |
| `SLIVER` | A cut left a piece below 1 % of its face's area |
| `OFF_PLANE` | Slightly warped faces were kept as they are |
| `SUBOBJECT_MOTION` | A child's joint runs into a parent face or another child. The order holds only for the poses the message names |
| `SUBOBJECT_UNORDERED` | A child runs through a face at rest. No order is right from every side |
| `ORDER_RELAXED` | The fallback was used; some face pairs can be drawn in the wrong order |
| file name over 15 characters | DromEd does not load it. The file is written anyway |

The full list of codes is in [core.md 3.3](../design/core.md).

Known weak points of the panel: at the default sidebar width Blender shortens long lines in the middle (the
console has the full text), and for the three old sorts the line always says `cuts: 0`, even when the old
*BSP* sort did cut faces.

## Models that are too big

If the correct tree does not fit, the add-on does not give up at once. It asks the core again with a
weaker rule and takes the first result that fits:

| Step | Cut rule | A face lying across a split plane is … |
|---|---|---|
| 1 | strict | always cut. The order is right from every side |
| 2 | relaxed | cut only if it really crosses the face that gave the plane; otherwise it stays whole |
| 3 | relaxed, min part 5 % | as step 2, and also kept whole if the smaller piece were under 5 % of its area |

If step 3 does not fit either, the export is cancelled. Two cases stop earlier: if the faces are over the
limit before any cut, no rule can help and the message says so; and the strategies `none` and `baseline_*`
do not know the relaxed rule.

![Report of a tree that only fits with the relaxed order](media/ui_relaxed.png)

*Blender 5.3.1, the DTrees test tree (849 faces, textures missing, hence pink).* Measured with the default
strategy: the strict tree needs 188474 polygon bytes, step 2 needs 69128, step 3 needs 60063 and fits. Of
1395285 face pairs, 110035 (7.9 %) can be drawn in the wrong order from some side. The three builds took
about 22 s with the default 5 s budget and about 11 s with budget 0.

A file from step 2 or 3 always carries a warning with that number. What it looks like is shown in
[the results](results.md#relaxed-order). The add-on tests the whole way with the real core in
`tests/wrapper/test_operator.py`.

## The .bin writer and its limits

`writer.py` turns the IR into bytes, with the standard library only. For the old sorts it lays out the
nodes itself, byte for byte like the old exporter apart from two switchable fixes; the fixtures in
`tests/fixtures/` guard that. For a BSP tree it takes the node bytes from `bsp_encode.py`. The byte layout is
in [format_structs.md](../format_structs.md) and [format.md](../research/format.md).

| Limit | Value | Note |
|---|---|---|
| Polygon bytes | 65535 | 13 + 6n per polygon with n corners, 13 + 4n without texture |
| Node bytes | 65535 | list 19 + 2n, split 31 + 2n, call 23 + 2n, subobject 3 (n = polygons in the node) |
| Corners per polygon, materials, vhots, subobjects | 255 each | one-byte fields |
| File name | 15 characters | DromEd's limit, warning only |

A textured quad takes 37 bytes, so 1771 quads fill the polygon chunk. The two byte limits are the reason
for minimising cuts. For BSP trees they are enforced; the old sorts only stop when a field overflows.
