# Non-flat faces and n-gons: what they would save

State 2026-12-26. Short version of [the study](../research/nonplanar.md) and [the View.exe
probes](../research/nonplanar-view.md). **Nothing is built.** Numbers are from our own tools, not the game.

## Saving

Polygon bytes saved by merging faces into folded polygons. A fold angle is how far a part may turn from the
merged face.

| Model type | Folds up to 12° | Up to 25°, concave outlines allowed |
|---|---|---|
| Cylinder | 25 % | 25 % |
| Barrel | 32 % | 42 % |
| Sphere (quads) | 23 % | 50 % |
| Bumpy rock | 33 % | 44 % |
| Torus, column | 0 % | 30–34 % |
| DTrees | not measured | 16.5 % |
| Boxes, cards, flat-shaded models | 0 % | 0 % |

- Where the tree cuts faces: about 20–25 %, and only with a merge step after the tree.
- Flat n-gons never change the picture, but help triangulated meshes only (triangulated cylinder: 1860 to
  810 bytes). Models built from quads gain nothing.

## What View.exe showed

View.exe is the 1998 viewer, **not NewDark**.

| Question | View.exe |
|---|---|
| Where do the triangles of a face start? | first stored corner (good for merging) |
| Back faces | both the whole face and each triangle are tested: folded faces can leave thin gaps |
| Face cut by the screen edge | folded faces change shape, convex ones too (size at small angles not measured) |
| Corners | crashes above 32 after clipping; 27 written corners is the safe number (calculated) |

The textured start mode of View.exe fills a face without triangles; folded faces are wrong there.

## What it means

If NewDark does the same, folded merging either accepts small jumps at the screen edge or is dropped, leaving
flat merging. The checks `np_cull` and `np_crown` in the DromEd note come first. No work on this before then.

The corner limit also matters today: the exporter writes faces with up to 255 corners.
