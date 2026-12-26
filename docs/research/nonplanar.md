# F: non-planar faces as a size optimisation (research, phase 1)

Date: 2026-12-25. Branch `research/nonplanar`. No change to `core/`, `addon/` or `tests/`.
Scripts: `tools/nonplanar/`. DromEd test files: `dark_bin_nonplanar_v2.zip` (attached to the task).

Updated 2026-12-25 after round 1 of the probes in View.exe: [nonplanar-view.md](nonplanar-view.md).
**View.exe is the model viewer of 1998. It is not NewDark. Nothing from it is an engine fact.**
Text that rests on it is marked "View.exe only". DromEd round 1 is still open.

## 1. Summary

- **Saving is real, but only on curved, smooth-shaded surfaces.** Merging faces into folded
  polygons saves 25 to 59 % of the polygon bytes on cylinders, barrels, spheres and rocks.
  On the 11 `bench/models` and the 8 small `tests/models` it saves 0 %: they are boxes and cards.
- **One merge class is exact: the fan.** Faces that all touch one corner, drawn as a triangle fan
  from that corner, give the same triangles as before. Fold angle does not matter for the shape.
- **Two engine facts decide the risk. Both are unknown.** No source we could read states them.
  1. Which corner the engine starts the fan from.
  2. Whether it hides back faces by the stored plane (one normal per polygon) or by the corner
     order on screen (per triangle).
- **If the engine tests per triangle:** fans are drawn exactly as the unmerged model (our model: 0
  wrong pixels). **If it tests the stored plane:** on convex solids about 1 to 2 % of the object's
  pixels are wrong near the outline, 5 % from the worst side; on a torus 3.4 % and 8 % (our model,
  sections 5 and 6). **If it uses both tests** (View.exe does): about a third fewer on average, 0.4 to
  1.4 % on the same solids; the worst side hardly improves.
- **BSP:** do not feed merged faces into today's tree builder. It then cuts less, but the order is
  no longer safe (section 6). Build the tree on the flat faces first, then merge inside each face
  list. Under the per-triangle rule that keeps the order exact, and it still saves about 20 to
  25 % on objects that need cuts.
- **Flat-shaded faces cannot be merged across a fold** without changing the look (section 7).
- **Recommendation:** build it in phase 2 as an option, default off, after the user's DromEd round 1.
  Start with mode (b), fans only, limit 25°, at most 27 corners (was 32; section 9, "Corner
  limit"). Mode (a) uses the same mechanism. Section 9 maps each probe outcome to a decision.
- **View.exe only (round 1, section 9):** fan from the first stored corner; back faces hidden by
  both tests; at most 32 corners after the screen edge has cut the polygon. One result is against
  the plan: a **folded** polygon changes shape when the screen edge cuts it, also with a convex
  outline. If NewDark does the same, only flat merges are exact.

Words:

| Word | Meaning |
|---|---|
| stored plane | the one normal and `d` a polygon record holds |
| corner order | corners are stored clockwise seen from the front; a triangle that appears clockwise on screen faces the eye |
| fan, hub | a polygon drawn as triangles (hub, i, i+1); the hub is the corner all triangles share |
| apex | the corner we want as hub: the one all merged faces touch |
| angle | largest angle between a merged polygon's stored normal and one of its flat parts |

## 2. What is known about the engine

Leaked engine source was not opened. Readers and exporters are not the engine.

### Stated by the user (2026-12-25)

- Non-planar faces are supported in the `.e` and `.bin` formats. Intermediate formats like 3ds
  never had quads or more, so this is unexplored territory.
- The three shaders are FLAT, GOURAUD and PHONG. Which one is used must be written into the `.bin`.

### Documented (read by us)

| Fact | Source |
|---|---|
| A polygon record has one normal index, one `d`, and per corner a vertex, a light and a UV index. Size 13 + 6n. | `format.md` 2.6; nemyax exporter |
| Corners are stored in reverse of Blender's order. | `writer.py:246`; nemyax "flip normal" |
| nemyax's exporter writes Blender faces as they are: no triangulation, no planarity or convexity test, always type `0x1B`. | https://sourceforge.net/p/blenderbitsbobs/code/ci/master/tree/io_scene_dark_bin.py |
| The RSoul82 toolkit triangulates every face before BSP.exe. Any n-gon in its output is a BSP.exe merge. | https://codefloe.com/RSoul82/Blender-NewDark-Toolkit (`export_bin.py`) |
| openDarkEngine draws a polygon as a fan **from the last stored corner**. | `ManualBinFileLoader.cpp`, `SubMeshFiller::addPolygon`: "As we triangulate the polygon, the order is slightly different from simple 0-(n-1)" |
| KCTools draws it as a fan **from the first stored corner**. | `SceneTracerBuilder.cs`: "Polygons are n-sided, but fortunately they're convex so we can just do a fan triangulation" |
| KCTools: light normals are used when `type & 0x18` is not 0, else the face normal. | `ModelFileParser.cs`: `polyUseVertexNormals = (polyRawType & 0x18) != 0` |
| openDarkEngine's author guesses the face normals are "used for collision detection" and renders with the packed corner normals only. | same file, `readLights` |
| Shaders in the tools: "Supported shaders: FLAT, GOURAUD, PHONG". FLAT = "Face evenly lit, using the brightness of the centre. Hard edges." PHONG: "true Phong is not supported by the Dark Engine, it will automatically use Gouraud." | https://sourceforge.net/projects/darkexporter/ ; RSoul82 `__init__.py`, README |
| `.e` material line: `num,"name",SHADING,TMAP "file",0 ...`. The shading word is per material. | RSoul82 `export_bin.py` |
| Objects are single-sided: "The plane is visible from both sides in Blender, but not in Dromed." Double-sided "doubles the poly count". | Dark Exporter docs; RSoul82 README |
| BSP.exe merges triangles ("Coplanar Limit ... affects how triangles are merged"; a wrong value gives "small gaps" or "flattened faces"). | RSoul82 README and tooltip |

### Inferred

- The two readers disagree on the hub, so one of them draws folded or concave polygons wrongly. Nobody
  reported it. Stock models therefore probably hold only flat convex polygons, where the hub does not show.
- The `.bin` material record has no shading field (name, type, slot, handle, one more value). The
  shader must sit in the polygon type bits or in the light normals.
- A loose coplanar limit lets BSP.exe merge triangles that are not quite coplanar. So slightly
  non-planar polygons from BSP.exe have probably shipped. No source confirms it.

### Unknown (each has a DromEd probe, section 9)

- The hub the engine uses, and whether it draws a fan at all.
- Back-face test: stored plane, corner order on screen, both, or none.
- How FLAT, GOURAUD and PHONG are written into a `.bin`. What type bits `0x08`, `0x10`, `0x18` mean one by one.
- The largest corner count the engine draws (the field allows 255).
- What happens to a concave or folded polygon that the screen edge or the near plane cuts.
- Whether texture coordinates are interpolated per fan triangle.
- Lead, not checked: a release page says NewDark 1.29 has a second, "hardware T&L" renderer
  (`Thief2_hwtl.exe`). If true, every answer above may differ between the two programs.
- TTLG threads could not be read (the site refuses automated fetches).
- View.exe gave answers to the first five points (section 9). They are View.exe only. All five
  stay unknown for NewDark.

## 3. What the exporter does today

- It writes each Blender face as one polygon. It merges nothing (STATUS decision 6: coplanar
  pre-merge stays with the user).
- Light normals are Blender's vertex normals, so every model is smooth shaded. Type is always
  `0x1B`, or `0x03` for `bright` materials. No FLAT / GOURAUD / PHONG choice exists.
- The core accepts faces up to `planar_tol` off plane (default 0.01 of the face diameter, at most
  0.1) and only convex outlines. Other faces are triangulated by "Repair bad faces".
- So a limited mode (a) exists already: slightly warped quads go out as one polygon (DTrees: 145).

## 4. Saving

One polygon record is 13 + 6n bytes. Merging two polygons over one shared edge removes one record
head and two corners:

- **25 polygon bytes per merge**, plus 2 node bytes (one list entry). Both count against the 65535 limits.
- Usually also one normal less (12 bytes, no limit applies).
- A fan of k triangles: 25 + 6k bytes instead of 31k. A fan of k quads: 25 + 12k instead of 37k.

Faces merge only if they have the same material and, at every shared corner, the same UV and the
same light normal. Merge classes (`tools/nonplanar/merge.py`):

| Class | Rule | Changes the picture? |
|---|---|---|
| coplanar | same plane, result convex, UVs fit one affine map | no, whatever the hub is |
| fan N | faces around one apex, parts at most N° off the merged normal. No two parts may be able to hide each other (section 5). "convex": the outline is convex seen along the normal. "any": the outline may be concave if the fan from the apex is still valid | no, **if the hub is the apex**, back faces are tested per triangle, and the fan keeps its hub when the screen edge cuts the polygon (it does not in View.exe, section 5) |
| loose T | anything within T (off-plane distance / diameter): what `planar_tol` allows today | yes: the surface moves by up to T |

Polygon bytes saved, in % of the model as it is (`python -I tools/nonplanar/merge.py`):

| Model | Faces | Bytes | coplanar | fan 12 convex | fan 25 convex | fan 25 any | fan 45 any | loose 0.10 |
|---|---|---|---|---|---|---|---|---|
| cylinder, 16 sides | 18 | 810 | 0 | 24.7 | 24.7 | 24.7 | 24.7 | 34.0 |
| same, triangulated | 60 | 1860 | 56.5 | 67.2 | 67.2 | 67.2 | 67.2 | 71.2 |
| barrel 12 x 6 | 74 | 2834 | 0 | 31.8 | 31.8 | 42.3 | 42.3 | 67.9 |
| same, triangulated | 164 | 5084 | 8.9 | 46.2 | 51.1 | 56.1 | 56.1 | 80.4 |
| sphere 16 x 8, quads | 128 | 4544 | 0 | 23.1 | 41.8 | 50.1 | 50.1 | 56.5 |
| same, triangulated | 224 | 6944 | 0 | 43.6 | 51.1 | 57.2 | 57.2 | 74.4 |
| sphere, 320 triangles | 320 | 9920 | 0 | 49.6 | 49.6 | 59.0 | 59.0 | 78.9 |
| rock (bumpy sphere), 320 triangles | 320 | 9920 | 0 | 32.8 | 38.3 | 44.4 | 52.4 | 67.3 |
| torus 16 x 8 | 128 | 4736 | 0 | 0 | 16.9 | 33.8 | 39.1 | 50.3 |
| column with flared ends | 38 | 1502 | 0 | 0 | 10.0 | 30.0 | 30.0 | 38.3 |
| box with bevelled edges | 26 | 914 | 0 | 0 | 0 | 0 | 27.4 | 38.3 |
| same, triangulated | 44 | 1364 | 33.0 | 33.0 | 33.0 | 33.0 | 51.3 | 58.7 |
| DTrees (real model, 849 faces) | 849 | 29721 | 0 | | | 16.5 | | 27.5 |
| 11 `bench/models`, 8 `tests/models` | | | 0 | | | 0 | | 0 |
| sphere 16 x 8, **flat shaded** | 128 | 4544 | 0 | 0 | 0 | 0 | 0 | |

Reading:

- **Coplanar merging alone gives nothing on models built from quads**, and it is what a user can
  do in Blender. It only pays for triangulated input.
- The strict coplanar rule refuses a trapezoid whose UVs are a rectangle (barrel sides): the
  texture would depend on the hub. Fans take those.
- Beyond 25° little is gained, except on hard bevels and bumpy rock. Concave outlines ("any") add 6 to 17 points.
- The largest merged polygon had 17 corners. A cap of 32 corners costs nothing, and neither does
  the cap of 27 that section 9 now proposes.
- Whole file, sphere of quads: 9865 to 6316 bytes (-36 %); 320-triangle sphere: 18633 to 9507 (-49 %).
- The light-normal rule is what stops flat-shaded models: every fold has two normals per corner.

Not measured: dropping corners that lie on a straight edge (6 bytes per polygon that has the
corner). It needs all neighbours to drop the same corner, or it opens a T-junction.

### Coplanar baseline in detail

Rules of `Mesh.coplanar` (greedy, pair by pair, not optimal):

- Same material. Same UV and same light normal at every corner of the shared edges.
- Same plane: normals within 0.02°, every corner within 1e-6 of the diameter of the common plane.
- The two faces share exactly one unbroken chain of edges. Vertices inside the chain vanish. They
  were surrounded by the two faces, so no neighbour loses a corner: **no new T-junction**.
- The two end corners of the chain stay, also when they now lie on a straight edge.
- **Convex results only.**
- UV rule "strict": all corners of the result fit one affine map from position to UV (1e-3). Then
  the texture is the same from any hub. UV rule "corners": equal UVs at the shared corners are
  enough. That is what a Blender quad exported today already is.

Triangulated solids, merged, then built with the core (greedy, full mode, default `planar_tol`;
`bsp_effect.py --coplanar`):

| Model | UV rule | Faces | Bytes | Tree: faces | Cuts | Polygon bytes | Node bytes | T-junctions |
|---|---|---|---|---|---|---|---|---|
| cylinder, triangles | none | 60 | 1860 | 60 | 0 | 1860 | 142 | 0 |
| | strict or corners | 18 | 810 | 18 | 0 | 810 | 58 | 0 |
| barrel, triangles | none | 164 | 5084 | 164 | 0 | 5084 | 350 | 0 |
| | strict | 146 | 4634 | 146 | 0 | 4634 | 314 | 0 |
| | corners | 74 | 2834 | 74 | 0 | 2834 | 170 | 0 |
| sphere 16 x 8, triangles | none or strict | 224 | 6944 | 224 | 0 | 6944 | 470 | 0 |
| | corners | 128 | 4544 | 128 | 0 | 4544 | 278 | 0 |
| bevelled box, triangles | none | 44 | 1364 | 44 | 0 | 1364 | 110 | 0 |
| | strict or corners | 26 | 914 | 26 | 0 | 914 | 74 | 0 |
| column, triangles | none | 92 | 2852 | 150 | 58 | 4830 | 872 | 20 |
| | strict | 62 | 2102 | 113 | 51 | 3821 | 1198 | 18 |
| | corners | 38 | 1502 | 78 | 40 | 2814 | 728 | 20 |
| torus, triangles | none or strict | 256 | 7936 | 380 | 124 | 12218 | 2232 | 47 |
| | corners | 128 | 4736 | 221 | 93 | 7847 | 2064 | 41 |

- Merging before the tree also saves cuts: column 58 to 40, torus 124 to 93.
- "strict" refuses every trapezoid with a rectangular UV map (barrel, sphere, torus sides).
  "corners" brings back the quads the model was made of.

Cut pieces of a finished tree, merged back over the whole model (same stored normal, convex result):

| Model | Faces in | Bytes | Pieces after the tree | Bytes | Merged back, strict | Bytes | Merged back, corners | Bytes |
|---|---|---|---|---|---|---|---|---|
| column | 38 | 1502 | 78 | 2814 | 76 | 2764 | 60 | 2364 |
| torus | 128 | 4736 | 221 | 7847 | 218 | 7772 | 186 | 6972 |
| rock | 320 | 9920 | 612 | 20094 | 536 | 18194 | 536 | 18194 |

- Pair-by-pair merging does not undo the cuts. Reason: a piece whose neighbour was cut again has
  no whole edge in common with it (a T-vertex sits on the edge). Rock: 292 cuts, 232 neighbour
  pairs with a whole common edge, 76 of them convex.
- To get the original faces back, an importer must group pieces by plane and trace the outline,
  or drop straight corners first. Pieces of one face carry the same normal index and `d` in our
  exports; other faces on the same plane carry them too.

## 5. Render risk

**Our model, not the engine** (`tools/nonplanar/simulate.py`). It paints one face list in file order,
later over earlier, no depth test: the part DromEd confirmed on 2026-12-24. The rest are switches.
Reference: the unmerged solid with a depth buffer. A pixel is wrong if its depth differs by more
than 1 % of the model radius, or it is missing, or extra. Mean / worst of 150 views.

| Solid | Merge | Faces | Largest angle | Stored-plane rule | Both tests | Per-triangle rule |
|---|---|---|---|---|---|---|
| cylinder | fan (any limit) | 10 | 11.3° | 0.97 % / 3.7 % | 0.69 % / 3.7 % | 0 |
| barrel | fan 12 | 38 | 4.4° | 0.08 % / 0.8 % | 0.05 % / 0.5 % | 0 |
| barrel | fan 25 any | 26 | 20.3° | 1.86 % / 5.4 % | 1.17 % / 3.9 % | 0 |
| sphere, quads | fan 12 any | 54 | 11.3° | 1.08 % / 4.3 % | 0.71 % / 3.6 % | 0 |
| sphere, quads | fan 25 convex | 52 | 13.6° | 1.42 % / 5.6 % | 0.92 % / 4.5 % | 0 |
| sphere, quads | fan 25 any | 37 | 19.3° | 2.13 % / 4.8 % | 1.40 % / 4.3 % | 0 |
| sphere, triangles | fan 25 convex | 123 | 10.1° | 0.54 % / 1.0 % | 0.35 % / 1.0 % | 0 |
| sphere, triangles | fan 25 any | 86 | 12.3° | 0.98 % / 1.9 % | 0.64 % / 1.6 % | 0 |

Column "Both tests" added 2026-12-25 (same run of `simulate.py risk`; the other columns came
out as before). It is the rule View.exe shows; whether NewDark uses it is open.

- **Per-triangle rule: no error at all.** Each triangle is hidden on its own, as before the merge.
- **Stored-plane rule:** two errors, both at the outline of the object.
  - The eye is behind the stored plane but in front of one part: that part is missing. A thin gap.
  - The eye is in front of the stored plane but behind one part: that part is drawn from behind,
    over whatever was painted before it.
- **Both tests** (the stored plane hides the whole polygon, then each triangle is tested; what
  View.exe does, View.exe only): the second error cannot happen. Only the gap is left. It is
  not the same as the stored-plane rule: about a third fewer wrong pixels on average in the
  table above. The worst view hardly improves (cylinder 3.7 % both ways).
- The error grows with the angle, not with the saving. 4° is almost invisible in the model.
- **Parts of one polygon must never need an order.** The engine draws the triangles of a polygon
  in a fixed order, and no tree can change it. If one part of a fan can hide another part, some
  view shows it wrong. So a fan is only made when no two of its parts can hide each other (the
  conflict test of `core.md` 5.1). Convex solids never have such a pair. Without the rule: rock,
  fan 25: 42 of 84 fans had one; torus and column only at 45° (20 of 44, 8 of 14).
- **A wrong hub is not a small error.** Sphere, fan 25, drawn from the last stored corner instead
  of the first: 74 % of the pixels are off. The hub must be known before anything ships.
- One more risk the model does not cover: the engine may clip a polygon in software (screen
  edge, near plane) and start the fan at a new corner.
  - A concave piece then breaks.
  - **Corrected 2026-12-25.** The first version said "a convex outline does not have this risk".
    That holds only for a polygon that is flat *and* convex: any fan of it gives the same shape.
  - A **folded** polygon with a convex outline is at risk too: with another hub the fold runs
    along another line, so the shape jumps while the object crosses the edge.
  - View.exe only: it does exactly that.
    - The concave crown breaks when the right or top screen edge cuts it, or the camera is
      close. Cut left or at the bottom, it stayed right.
    - Folded convex quads change shape too. Seen: `np_fold` piece 2 (folded 80°) cut at the
      bottom, `np_fan` piece 1 (71°) cut left. Other edges were not shown for them.
    - The size of the jump at 12° or 25° was not measured.
  - View.exe only: its start mode (textured, perspective) fills a polygon as one convex outline,
    with no fan. Folded and concave pieces are wrong there even when nothing cuts them.
  - Probe: `np_crown`, extra step, now with a folded convex piece too (section 9).
- Lighting: per-corner light normals are kept, so smooth shading does not change in theory.
  Not modelled. Probe: round 2.

## 6. Effect on the BSP tree

### What a non-planar polygon does to the tree builder (analysis)

- **Split planes.** A folded polygon has no plane of its own. Its stored plane cuts through its
  own parts, so it is a poor split plane. Its parts' planes are the natural candidates, and those
  are the planes of the unmerged model. The choice gets neither easier nor harder.
- **Classification.** A warped face B is placed as if it were flat, inside a band of its own
  warp, `w = eps + dev(B)` with `params.warp_band` 0 (`core.md` 8.1; the default is
  `eps + dev(A) + dev(B)`). With
  folds of 12 to 25° that warp becomes several percent of the object. The order of a pair with
  such a face is not guaranteed inside the band.
- **Cutting.** A plane can cross a folded outline more than twice. Cutting the outline as if it
  were flat moves the surface: the pieces' fans are not the old fan. The clean cut is per flat
  part: cut the parts, then merge the pieces on each side again where they still form a fan.
  New vertices lie on the edges of the flat parts, also on the fold lines inside the polygon.
- **Concave pieces.** A concave outline cut by a plane gives pieces that may have no valid hub.
  Cutting per flat part avoids the question.
- **Order.** The conflict test and the proof of the driver (`core.md` 5.2) hold for flat faces.
  For a fan they hold if every flat part is tested as its own face.

### Measured with today's core

`tools/nonplanar/bsp_effect.py`; greedy, full mode, `planar_tol` 0.1. Core: built in this
worktree with `bash core/build_wheel.sh` after merging `kepler/task-468f2bca` at `e532014`
(merge commit `4bf9e31`). A first run with the binary from C's worktree gave the same numbers.
The core refuses concave outlines and faces more than 0.1 off plane, so only convex fans could be
fed in. Wrong pixels are again our model: tree walked as traversal H0 says, per-triangle rule.

| Solid | Route | Faces out | Cuts | Polygon bytes | Node bytes | Wrong pixels |
|---|---|---|---|---|---|---|
| column | tree on flat faces (today) | 78 | 40 | 2814 | 728 | 0 |
| column | merged first (fan 25 convex), then tree | 44 | 12 | 1724 | 360 | 0.04 % / 0.3 % |
| column | **tree first, then fans inside each list** | 56 | 40 | 2264 | | 0 |
| torus | tree on flat faces (today) | 221 | 93 | 7847 | 2064 | 0 |
| torus | merged first (fan 25 convex), then tree | 189 | 93 | 7047 | 2000 | 0 |
| torus | **tree first, then fans** | 143 | 93 | 5897 | | 0 |
| rock | tree on flat faces (today) | 612 | 292 | 20094 | 6196 | 0 |
| rock | merged first (fan 12 convex), then tree | 297 | 107 | 10113 | 3616 | **5.2 % / 10.5 %** |
| rock | **tree first, then fans** | 455 | 292 | 16169 | | 0 |
| cylinder, barrel, 2 spheres | any route | as section 4 | 0 | as section 4 | | 0 |

- Convex solids need no cut either way. The merge saving arrives in full.
- **Merged first** looks best in bytes (rock: 10113 instead of 20094) but is not safe:
  - Each cut reshapes a folded polygon (see "Cutting" above).
  - The wide band hides real conflicts. The core's self-check reports 0 hard errors and 653 pairs
    inside the band for the rock.
  - The rock's 5.2 % is measured against the unmerged shape, so it is almost all moved surface
    (cut folded faces), not order. Corrected 2026-12-25: painter against a depth buffer of the
    **same** file gives 0.08 % of pixels with a farther face on top (124 face pairs in 60 views,
    up to 0.4 radius too deep). The "0.3 % / 1.0 % clear order error" of the first version was
    too high.
  - Faces folded more than 0.1 are refused (rock at fan 25: `NOT_PLANAR`).
  - Side finding, now fixed in the report: with warped faces kept, a pair of faces can be drawn
    in the wrong order while the self-check passes, also at the default `planar_tol` (smaller).
    The `EPSILON_BAND` warning now names the pairs and faces (`core.md` 8.1).
- **Tree first, then fans** (a 60-line sketch in `bsp_effect.py`): faces and cut pieces in the same
  list of one node are merged into fans, if no face drawn between them must stay between them
  (the conflict test of `core.md` 5.1 on the flat parts). Under the per-triangle rule the order
  stays exact in our model. Under the stored-plane rule it does not: torus 3.1 % / 7.9 %, rock
  0.2 % / 1.0 %, column 0.1 % / 1.0 % (both tests: not measured here). It saves 20 to 25 % on objects that need cuts; less than
  on convex solids, because cuts break up the fans.
- A smaller tree: fewer list entries (2 node bytes per merge). Split nodes are not saved.
- Not tried: a tree builder that knows the fans and prefers planes that keep them whole. It
  could land between the two routes. That is a core change for phase 2.

## 7. The three shaders

- FLAT, GOURAUD, PHONG are material settings of the BSP.exe tool chain. The tools say PHONG is
  drawn as GOURAUD.
- How they are stored in a `.bin` is unknown (section 2). Two candidates:
  1. the polygon type bits `0x08` / `0x10` / `0x18`;
  2. type `0x1B` for all, with FLAT written as "every corner carries the face normal".
- Effect on merging:
  - GOURAUD / PHONG: brightness comes from the corner light normals. Merging keeps them. No change expected.
  - FLAT by candidate 2: every fold has two light normals per corner, so nothing merges across a
    fold (0 % in section 4). Giving the merged polygon one normal instead would light the
    whole folded polygon as one flat face: the facets vanish, and the brightness jumps no longer
    match the shape.
  - FLAT by candidate 1: the engine would light by the stored normal. Same result.
  - So for FLAT materials only coplanar merges are safe.
- Probe files for this are in round 3. Fastest answer: three `.bin` files from BSP.exe, same
  model, one per shader. We read the difference from the bytes.

## 8. The two modes: what they need

Both modes are one mechanism: a **merge group** is a set of flat faces that should leave as one polygon.

| | (a) the author makes the face | (b) the tool merges |
|---|---|---|
| Where groups come from | every Blender face that is not flat, or not convex | found by the tool: fans within the limits |
| Flat parts | the fan triangles of the face, from the hub the engine uses | the model's own faces |
| If a group cannot stay whole (cut by a split plane, order) | its parts leave as smaller polygons, with a warning | silently less saving |
| Geometry | exactly what the engine will draw for that face. Blender may show another diagonal | unchanged |
| Risk the user takes | fold angle is the author's choice | bounded by the limit |

Interface sketch (not final; the Mesh / Result contract change needs the orchestrator's approval):

- **Wrapper to core**
  - one optional buffer: a corner id per polygon corner. Equal id = same UV, light normal and
    material. The core needs it to know where merging keeps the look.
  - one optional buffer: a group id per polygon (mode a), 0 = none.
- **Options**
  - `merge`: `off` (default) / `coplanar` / `fans`.
  - `merge_angle`: degrees, default 25 (12 if the stored-plane rule or both tests hold).
  - `merge_convex`: default true until the clipping probe allows concave outlines.
  - `merge_max_corners`: default 27, pending `np_ngon` in DromEd. It counts the corners we
    write; the screen edge can add more (section 9, "Corner limit").
  - Hub and back-face rule belong in `Traversal` (`fan_hub`, `cull_rule`), as the other engine unknowns.
- **Core**
  - a merge pass after the tree is built and before the budget check, per face list.
  - a group merges only if no two of its parts can hide each other, and no face drawn between
    its members has to stay between them.
  - a merged polygon needs its own normal and `d`. Today a piece reuses its source's normal
    index. The Result must carry new planes.
  - the corner list starts at the hub.
- **Fit ladder** (wrapper): strict, then strict + merge, then relaxed order. Merging is exact; relaxed order is not.
- **Report**: faces merged, bytes saved, largest fold angle, largest corner count.
- **Warnings**
  - `MERGE_FOLD`: polygons folded more than the limit (mode a only), with their ids.
  - `MERGE_SPLIT`: author-made faces that had to leave in parts.
  - `MERGE_FLAT_SHADED`: a FLAT material was skipped.
- **Dialog**: "Merge faces: Off / Flat only / Folded", "Largest fold angle", "Convex only".
  "Repair bad faces" turns into "keep as folded polygon when possible".
- **Checker** (`tools/order_check`)
  - treat a polygon as its fan triangles, with the hub from the traversal model; pair check and ray check.
  - new structure check: no fan triangle is turned over or empty.
  - if the stored-plane rule or both tests hold: count views where a polygon is hidden while a part faces the eye.
- **Writer**: the FLAT / GOURAUD / PHONG choice per material, once the encoding is known (user requirement).

## 9. DromEd probes and what each outcome decides

Files: `%TEMP%\dark_bin_nonplanar\`, zip attached to the task. Built by
`python -I tools/nonplanar/probes.py OUT_DIR`. The README in the zip tells what to look at. Folder
`expected` holds pictures from our simulation for each rule.

| File | Question | Outcome | Decision |
|---|---|---|---|
| `np_cull` | back-face rule | corner order | fans are exact; limit 25° or more |
| | | stored plane | fans lose 1 to 3 % of pixels at the outline (5 to 8 % from the worst side): limit 12° or coplanar only (user's call) |
| | | both | **not** as "stored plane" (corrected 2026-12-25). No part is ever painted from behind; only gaps at the outline are left. Fewer wrong pixels than "stored plane" (section 5, column "both tests"). Limit 12° or coplanar only (user's call) |
| | | none | as "corner order": a fan draws the same triangles as the unmerged faces |
| `np_fan`, `np_crown` | hub | first or last corner | store the apex there; go |
| | | another fixed corner | same, store the apex there |
| | | every piece right | engine triangulates properly: concave outlines are safe too |
| | | none right | no fan: only coplanar convex merging |
| `np_crown`, extra step: push the right piece over all four screen edges, then go very close. The same with `np_fan` piece 1 | clipping of concave and of folded polygons | both keep their shape | concave outlines allowed (+8 to 17 points) |
| | | only the crown breaks | convex only |
| | | the folded quad breaks too (corrected 2026-12-25: the first version did not have this outcome) | no folded merge is exact. Coplanar only, or accept a jump at the screen edge up to a small angle (user's call; the jump at 12° is not measured) |
| `np_fold` | folded face, both rules on a real fold | confirms `np_cull` | |
| `np_ngon`, `np_ngon64`, `np_ngon128` | corner limit | largest disc that stays complete **while a screen edge cuts it** | `merge_max_corners` = the corner count after cutting that still draws (32 in View.exe) minus 5 ("Corner limit" below) |
| `np_cyl`, `np_ball`, `np_ico` `_a` / `_m` | realistic look, smooth shading | same picture | go |
| | | gaps or patches at the outline | lower the limit, or coplanar only |
| | | brightness differs | light normals do not survive merging: stop |
| `np_ball_*13`, `*0b`, `*03`, `*fl` | shader encoding | which file looks flat / smooth / unlit | what the writer must write |

The `_m` files assume the hub is the first stored corner. If `np_crown` says otherwise, they must be rebuilt.

### Round 1 in View.exe (View.exe only, not NewDark)

Run by session H on 2026-12-25. Details and pictures: [nonplanar-view.md](nonplanar-view.md).
Software modes only; the Direct3D modes were not run.

| Probe | Seen in View.exe | If NewDark did the same |
|---|---|---|
| `np_cull` | both tests: stored plane and corner order. Wireframe: stored plane alone | outcome "both" above |
| `np_fan`, `np_crown` | fan from the **first stored corner** in the linear-texture and solid modes. The start mode (textured, perspective) uses no fan: folded and concave pieces are wrong there | hub = first corner, as the `_m` files assume. A second renderer may still differ |
| `np_crown`, extra step | the crown breaks when the right or top edge cuts it, or the camera is close. **Folded convex quads break too** | outcome "the folded quad breaks too" above |
| `np_fold` | hidden as a whole by the stored plane, then triangle by triangle | confirms "both" |
| `np_ngon*` | 32 corners after cutting. The 32-corner disc **crashes** when a screen edge cuts off exactly one corner. 64 and 128 crash when filled | "Corner limit" below |

- None of this decides anything yet. It tells which outcomes to expect and what to look at first.
- View.exe gives two answers to one question in two of its own modes. NewDark may do so between
  its renderers.

### Corner limit (corrected 2026-12-25)

- The first version proposed a cap of 32 corners, "pending `np_ngon`".
- View.exe only: the limit is 32 corners **after** the screen edge has cut the polygon. An edge
  that cuts off exactly one corner puts two in its place. A 32-corner disc cut so has 33 corners
  and crashes the program; a 31-corner disc cut so by two edges crashes too.
- Four screen edges and the near plane can add five corners. So 27 written corners is the safe
  number in View.exe. That is calculated by H, not tested.
- New start value for `merge_max_corners`: **27**. The saving does not change: the largest
  merged polygon measured had 17 corners (section 4).
- The limit of NewDark is unknown. DromEd must tell: the 32-corner disc moved slowly over a
  screen edge. Save first, it may crash.
- Not a merge question only: today's exporter writes a flat Blender face with up to 255 corners
  as it is. Whether NewDark draws such a face is the same open question.

### Shorter run order for DromEd (from H's View.exe round)

All of round 1 is still open for NewDark. The run can be shorter:

| Order | Look at | Why | Note |
|---|---|---|---|
| 1 | `np_cull`, **front high only** | back-face rule: decides the angle limit | one view is enough. Visible pieces: 1 3 4 = stored plane, 1 2 4 = corner order, 1 4 = both, all = none |
| 2 | `np_crown` from the front | hub: a wrong one breaks every merged face | |
| 3 | `np_crown`, the right piece pushed over **all four** screen edges, then very close. Then `np_fan` piece 1 the same way (added here; H's list names the crown only) | concave and folded faces at the screen edge | in View.exe only the right and top edge failed, so one edge is not enough |
| 4 | `np_ngon`, the 32-corner disc moved slowly over a screen edge | corner limit | **save first: it may crash.** Load `np_ngon64` and `np_ngon128` only if this works |

- Can wait:
  - `np_fan` from the side: only needed if in `np_crown` no piece or every piece is right.
  - `np_fold`: only needed if `np_cull` says "corner order". View b) then tells whether it works per triangle.
- 1 and 2 matter most: they set the two constants the plan depends on. Then 3: it can rule out
  folded faces that look right everywhere else.
- If NewDark has two renderers, look at 1 to 3 in both.
- The README inside `dark_bin_nonplanar_v2.zip` still describes the full round. It is not wrong, only longer.

## 10. Recommendation and phase 2 plan

Do it, as an option that is off by default, and only after round 1 of the probes.

1. **User: probes round 1** in DromEd, in the shorter order of section 9 (`np_cull`, `np_crown`,
   screen edge, `np_ngon`), then round 2. View.exe does not replace this step.
2. **Fix the two constants** (hub, back-face rule) in `Traversal`. Rebuild the `_m` probes if needed.
3. **Core: merge pass after the tree**, fans only, on flat parts. Result carries new planes.
   Contract change first (orchestrator).
4. **Checker: polygons as fans.** Without it the self-check cannot see a merged polygon's errors.
5. **Wrapper: corner ids, options, report, fit ladder with merging before relaxed order.**
6. **Mode (a):** author faces become groups; "Repair bad faces" keeps them whole where it can.
7. **Shaders:** material setting, written into the `.bin`; FLAT materials merge coplanar only.
   Needs the encoding (round 3 or BSP.exe files).
8. **Benchmark:** add the solids of `tools/nonplanar/solids.py` to `bench/models` with the byte
   counts of section 4 as expected values.
9. **Later, if the saving on cut-heavy models matters:** a tree builder that keeps fans whole.

Limits to start with: fans, 25°, convex outline, 27 corners, smooth-shaded materials only.

If DromEd shows what View.exe shows (both tests, folded faces break at the screen edge), the
start shrinks: 12° or coplanar only, and the user decides whether a jump at the screen edge is
acceptable at all (section 9). With coplanar only, the saving on models built from quads is 0
(section 4).

Not recommended:

- Feeding folded polygons into the current tree builder (section 6).
- The "loose" class beyond today's `planar_tol` 0.01: it moves the surface.
- Raising `planar_tol` towards 0.1 as a way to save bytes.

## 11. Open questions for the user

1. Please run round 1 of the probes in DromEd, in the shorter order of section 9, and say which
   program you used (and whether you use the 1.29 `hwtl` renderer, if it exists).
2. Can you make three small `.bin` files with BSP.exe, same model, FLAT / GOURAUD / PHONG? Or
   name stock models that use each? That settles how the shader is stored.
3. "Which shaders are used must be written into the .bin": per material, as a setting in Blender
   (like the NewDark Toolkit's "Shader Type")? Which default?
4. If the engine tests the stored plane, or both: is a thin error at the outline acceptable for
   the saving (limit about 12°), or only exact merging (coplanar)?
5. Mode (a): keep an author's folded face even beyond the limit, with a warning? Or cut it down to the limit?
6. Should merging run always, or only when the model does not fit?
7. If folded faces change shape at the screen edge (View.exe does it): is a small jump there
   acceptable, or only flat merging?

## 12. Reproduce, and what is not verified

```bash
python -I tools/nonplanar/solids.py                 # the test solids, with their own checks
python -I tools/nonplanar/merge.py                  # section 4
python -I tools/nonplanar/probes.py "$OUT"          # the DromEd files
PY=<blender>/4.5/python/bin/python.exe              # any Python 3.11+ with NumPy
"$PY" -I tools/nonplanar/simulate.py risk           # section 5 (about 3 minutes)
"$PY" -I tools/nonplanar/simulate.py look "$OUT/expected" "$OUT"
bash core/build_wheel.sh                            # the core, for the next two lines
"$PY" -I tools/nonplanar/bsp_effect.py core/python              # section 6
"$PY" -I tools/nonplanar/bsp_effect.py core/python --coplanar   # section 4, coplanar baseline
```

- Nothing here was seen in DromEd. Sections 5 and 6 are our model.
- Round 1 was seen in View.exe (1998) only, by session H. Not NewDark. Its Direct3D modes were
  not run. The 27-corner number is calculated, not tested.
- The simulation has one built-in check: unmerged solids, and every tree on flat faces, give 0 wrong pixels.
- `merge.py` has a small self-check (hand-counted bytes). The greedy fan search is not optimal;
  the savings are lower bounds for each class.
- The solids are synthetic. DTrees is the only real model measured.
- Light-normal equality is tested on values rounded to 4 decimals; UVs to 5.
- The "tree first, then fans" numbers come from a sketch that writes no file. Node bytes after
  merging are not computed.
- Web sources were read through a fetch tool; forum threads only as search summaries.
