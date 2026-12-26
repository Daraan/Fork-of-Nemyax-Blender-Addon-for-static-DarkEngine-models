# Merging faces, n-gons and non-flat faces

State 2026-12-26. Numbers are from our own tools, not the game.

- **Built:** merging flat faces at export (level *Flat*).
- **Not built:** merging into folded faces. See [below](#not-built-folded-faces).

## Export option "Merge faces"

In the export dialog, with the sort *BSP tree (darkbsp)*. Values: *Off* (default), *Flat*.

*Flat* merges faces of one object part into one face if all of this holds:

- Same material. Both face the same way.
- They lie in one plane. Allowed distance: a tenth of the plane width of the core, about 0.000001 of the part's
  radius. That is float rounding. A fold larger than that stays a fold.
- The outline of the result is convex.
- One linear map gives the UV of every corner. This includes corners that vanish inside the new face.
- The same for the light normal: one value, or a linear change over the face.
- The result has at most 24 corners. Corners on straight edges do not count in the end, see below.

Then it removes corners on straight edges:

- Only if every face with that corner has it on a straight edge. So no face ends in the middle of another face's
  edge.
- Vertices that no face uses afterwards are not written.

Your mesh in Blender stays unchanged.

### How the result is chosen

1. The tree is built without merging, as before.
2. If something merges, the tree is built again from the merged faces.
3. The better result is written. Order of comparison:
   1. a file that fits the limits;
   2. the drawing order: the exact order before a relaxed one, then fewer face pairs the relaxed order may draw
      wrong, then fewer pairs the self-check can place only within the plane width;
   3. fewer faces;
   4. the smaller file.

So the file is never worse than with *Off*. The build takes about twice as long when something merges.

The merged tree is not used if a piece of a merged face has more than 27 corners after the cuts.

### Report

One line in the export report:

- `merge (flat): 12 faces with 36 corners into 6 with 24`
- `merge (flat): nothing to merge`
- `merge (flat): 40 faces with 120 corners into 16 with 72, not used: the tree without merging is as good`

Face numbers in warnings are still those of the faces before merging. *Select faces* works as before.

### Light

- A cut of the tree gives the new vertex the light normal between the two ends of its edge. Merging assumes the same:
  light changes linearly over a flat face.
- If the engine lights a face differently, a merged face with different light normals at its corners can be shaded
  a little differently. Not checked in the game.
- With the export option *Shading: Flat* every face has one light normal. Then a merged face has that one light
  normal at every corner, as its parts had.
- DromEd check still needed: a flat, smoothly lit face next to a light, subdivided, exported with *Off* and *Flat*.

### Import: "Undo BSP cuts"

- It joins the pieces of a merged face again. Checked on 19 models, triangulated and subdivided: all merged faces
  come back with flat shading. With smooth shading 4 of 1657 do not: a cut ran through two existing corners, the
  known limit of the undo.
- It cannot bring back the faces from before the merge, the removed corners or the removed vertices. They are not
  in the file.

## What Flat saves

`tools/nonplanar/merge_report.py --tree`, strategy auto. File size in bytes.

| Model | Faces | Faces after merging | File without | File with |
|---|---|---|---|---|
| The 19 test and bench models as they are | 537 | 537 | same | same |
| DTrees as it is | 849 | 849 | same | same |
| Rocks (triangles, no two in one plane) | 320 | 320 | same | same |
| Cube, triangulated | 12 | 6 | 941 | 779 |
| twin_doors, triangulated | 148 | 74 | 8449 | 6223 |
| bottles_in_crate, triangulated | 140 | 62 | 7922 | 5525 |
| Cylinder with 16 sides, triangulated | 60 | 18 | 3789 | 2631 |
| DTrees, triangulated | 1416 | 1052 | not written: 80471 polygon bytes | 174263 (64162 polygon bytes, relaxed order) |

- Models built from quads gain nothing. Flat merging helps triangulated and subdivided meshes.
- The triangulated DTrees only fits the polygon limit with merging.
- A triangulated test model with merging gives the same file as the model built from quads (17 of 19 models; the
  other two have warped quads).
- The 19 models with each quad cut into four, flat shading: 2100 faces become 625, and the tree has 1137 faces
  instead of 2658. The faces that stay apart are pieces of warped quads.
- With the strict light rule (one light normal over the whole face) smooth models gain little: twin_doors 148 to 140
  faces instead of 74.

Picture check with our painter simulation (not an engine): 60 model variants, 8.1 million pixels. Drawing order right
in every pixel, with and without merging. Depth differs by more than 0.0001 of the model size in 6 pixels, all on
foliage_cluster. Its quads are slightly warped, and the two trees cut them in different places.

## Report without exporting

```powershell
python -I tools/nonplanar/merge_report.py MODEL.bin           # or a test model .json, or an IR .json.gz
python -I tools/nonplanar/merge_report.py --tree MODEL.bin    # also builds both trees (needs the native core)
python -I tools/nonplanar/merge_report.py --flat-shading      # all repo models, each face with its own light normal
```

It prints faces and polygon bytes before and after, for the export's rule and for two other light rules.

## Not built: folded faces

Short version of [the study](../research/nonplanar.md) and [the View.exe probes](../research/nonplanar-view.md).

Polygon bytes saved by merging faces into folded polygons. A fold angle is how far a part may turn from the merged
face.

| Model type | Folds up to 12° | Up to 25°, concave outlines allowed |
|---|---|---|
| Cylinder | 25 % | 25 % |
| Barrel | 32 % | 42 % |
| Sphere (quads) | 23 % | 50 % |
| Bumpy rock | 33 % | 44 % |
| Torus, column | 0 % | 30–34 % |
| DTrees | not measured | 16.5 % |
| Boxes, cards, flat-shaded models | 0 % | 0 % |

What View.exe showed. View.exe is the 1998 viewer, **not NewDark**.

| Question | View.exe |
|---|---|
| Where do the triangles of a face start? | first stored corner (good for merging) |
| Back faces | both the whole face and each triangle are tested: folded faces can leave thin gaps |
| Face cut by the screen edge | folded faces change shape, convex ones too (size at small angles not measured) |
| Corners | crashes above 32 after clipping; 27 written corners is the safe number (calculated) |

- The textured start mode of View.exe fills a face without triangles; folded faces are wrong there.
- If NewDark does the same, folded merging either accepts small jumps at the screen edge or is dropped.
- The checks `np_cull` and `np_crown` in the DromEd note come first.
- The corner limit also matters without merging: the exporter writes the user's own faces with up to 255 corners.
