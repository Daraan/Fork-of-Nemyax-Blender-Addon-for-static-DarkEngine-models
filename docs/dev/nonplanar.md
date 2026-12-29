# Merging faces, n-gons and non-flat faces

State 2026-12-26. Numbers are from our own tools, not the game.

- **Built:** merging flat faces at export (level *Flat*).
- **Built, with a flaw in the game:** merging into folded faces (level *Folded*). DromEd (NewDark 1.27, 2026-12-29) draws
  them as a fan from the first corner, but their fold and outline jump where the edge of the screen clips them. See [below](#level-folded).

## Export option "Merge faces"

In the export dialog, with the draw order *Automatic (BSP tree)*. Values: *Off* (default), *Flat*, *Folded*.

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
   2. the drawing order: the exact order before a relaxed one, then the smaller allowed overhang, then fewer face
      pairs the relaxed order or the overhang may draw wrong, then fewer pairs the self-check can place only within the plane width;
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

`tools/nonplanar/merge_report.py --tree`, strategy auto, without Blender. File size in bytes; an export from Blender can
differ by some bytes.

| Model | Faces | Faces after merging | File without | File with |
|---|---|---|---|---|
| The 19 test and bench models as they are | 537 | 537 | same | same |
| DTrees as it is | 849 | 849 | same | same |
| Rocks (triangles, no two in one plane) | 320 | 320 | same | same |
| Cube, triangulated | 12 | 6 | 941 | 779 |
| twin_doors, triangulated | 148 | 74 | 8449 | 6223 |
| bottles_in_crate, triangulated | 140 | 62 | 7777 | 5525 |
| Cylinder with 16 sides, triangulated | 60 | 18 | 3789 | 2631 |
| DTrees, triangulated | 1416 | 1052 | not written: 80434 polygon bytes | 172708 (63545 polygon bytes, relaxed order) |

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

## Level Folded

**Not checked in the game.** It does everything *Flat* does. Then, after the tree is built, it merges faces that meet
at a small angle into one folded polygon.

A folded polygon is a fan: all its parts touch one corner, and that corner is stored first. Drawn as triangles from
the first stored corner, it is exactly its parts.

Faces fold into one polygon if all of this holds:

- They stand in the same list of one tree node, before or after its children.
- Each is flat. All touch one corner and follow each other around it.
- Same material. Equal UV and equal light normal at the corners they share. So flat-shaded faces never fold.
- No two of them can hide each other.
- The outline is convex and has at most 27 corners.
- No part turns more than the *Fold angle* (default 12°) away from the folded polygon's normal.
- The polygon takes the first part's place in the list. A part may pass another face on its way there only if
  neither can hide the other.

The tree and its planes do not change. Sizes count after folding: a tree that is too big for the limits is written
if it fits once folded.

Report line: `fold (12 degrees): 18 faces into 10`.

### What we know and what we do not

Our painter simulation, 60 views per model. Not an engine.

| Model | Faces | Polygon bytes | Wrong pixels if each triangle is culled by itself | Wrong pixels if the whole polygon is culled by its stored plane |
|---|---|---|---|---|
| Cylinder, 16 sides | 18 to 10 | 810 to 610 | 0 | 1.1 % |
| Barrel | 74 to 47 | 2834 to 2159 | 0 | 0.07 % |
| Sphere (quads) | 128 to 99 | 4544 to 3819 | 0 | 0.14 % |
| Icosphere | 320 to 158 | 9920 to 5870 | 0 | 0.48 % |
| Torus | 207 to 184 | 7305 to 6730 | 0 | 0.008 % |
| Bumpy rock | 575 to 512 | 18731 to 17156 | 0 | 0.04 % |
| DTrees | 1601 to 1564 | 57485 to 56560 | same as unfolded | same as unfolded |
| Boxes, the 19 test and bench models | no fold | same | | |

- With per-triangle culling the picture is the same as without folding.
- With whole-polygon culling there are holes near the outline of round shapes.
- View.exe (the 1998 viewer, not NewDark) does both tests. Measured there on the export's folded files, 100 views:
  holes in 0.76 % of the model's pixels (cylinder), 0.30 % (icosphere), 0.05 % (barrel), 0.01 % (rock). Never a
  pixel too many. No change in the order.
- View.exe, model cut by the screen edge: folded polygons change shape. The cylinder lost 1.1 % of its pixels, the
  rock 0.01 %.
- NewDark: not known. DromEd checks needed first: the test models `np_cull` and `np_crown` (from
  `tools/nonplanar/probes.py`, questions in `probes_readme.txt`), and a textured folded face (is the texture mapped
  per triangle?).
- The order checker gives the same verdict for a folded file, taken as triangles, as for the plain file (8 solids
  and 19 models).
- A smaller *Fold angle* gives fewer and smaller holes and saves less.

### Import

- A folded file imports. Each folded polygon becomes one n-gon that is not flat.
- Blender triangulates such an n-gon in its own way, not from the first corner. It can look slightly different.
- *Undo BSP cuts* cannot join a piece that became part of a folded polygon.
- Exporting the imported model again: *Repair bad faces* triangulates the n-gons that are warped too much.

## Background: what folding could save without a tree

Short version of [the study](../research/nonplanar.md) and [the View.exe probes](../research/nonplanar-view.md).

Polygon bytes saved by merging faces into folded polygons, before any tree. With the tree the saving is smaller:
only faces in one list of a node can fold (rock: 8 % instead of 33 %).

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
- NewDark 1.27 also changes the shape of folded faces at the screen edge (2026-12-29): folded merging either accepts
  these jumps or is dropped.
- The checks with the test models `np_cull` and `np_crown` (from `tools/nonplanar/probes.py`, questions in
  `probes_readme.txt`) come first.
- The corner limit also matters without merging: the exporter writes the user's own faces with up to 64 corners
  (255 until 2026-12-29). DromEd draws 64 and crashes on 128; nothing between was tried.
