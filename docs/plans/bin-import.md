# Plan: `.bin` to Blender import, with "unsplit"

Status: plan, 2026-12-25. Nothing is implemented.

## 1. Short answer

- **Does an importer exist?** Yes: `addon/dark_bin/import_bin.py`, inherited from the old exporter. It runs in
  Blender 4.5.18 and 5.3.1.
- **Is it good enough?** No. Shape and UVs are right. Light normals, some IDs and some material data are lost, and it
  changes existing materials.
- **Can the BSP cuts be undone split for split?** Yes, for files of our exporter. All 1680 original faces of 29 test
  cases came back bit for bit (position, UV, light normal), and no two faces were merged by mistake.
- **Is a metadata record needed?** Not for normal models. It would only help in rare ambiguous cases (section 4.3).
- **Are heuristics needed too?** Yes, for old-exporter files and probably for stock files. This should be a separate
  step that the user starts.
- **Large flat n-gons first, split later?** Leave it to the user, as already decided (STATUS, "User answers", 6).
  It saves nothing on models built from quads. It pays only for triangulated meshes (section 5).

Recommendation: rewrite the importer on top of `binreader.py`, undo exact cuts by default, and add a "Merge flat
faces" operator.

### How this was tested

- Throwaway scripts, not in the repo. The importer checks ran in both Blender versions, with the same results. The
  unsplit checks ran in plain Python.
- Models: `bench/models`, `tests/models` (without the `big_*` models) and the small DTrees tree.
- The core's `poly_source` tells which fragments belong together. It was the ground truth.
- **Not tested:** stock game files, BSP.exe files, v3 files, `vcall` nodes, the GUI, DromEd.

## 2. The importer today

Round trip: export, import into an empty scene, export again, compare.

### Works

- Face shapes, winding and UVs. Without sorting, all faces came back.
- Material name, alpha, illumination.
- Subobject tree, placement (also a rotated child), joint type and limits, bounding box.
- Origin: the model comes in at the file's origin. The original place in the scene is not in the file.
- Double-sided faces: they come in as two faces.
- A stored alpha of 0 comes in as 1. The old code treats 0 as "opaque"; unverified in the engine.
- The material order can change on re-export (`glass_table`, `features`). I see no harm in it, not checked in DromEd.
- Time: under 1 s for 1671 faces.

### Lost or broken

| # | Problem | Effect |
|---|---|---|
| 1 | Cuts stay | A sorted model comes in as fragments (`foliage_cluster`: 343 faces instead of 50) |
| 2 | Light normals are not read | Faces are flat. Re-export computes new normals: in `twin_doors` only 112 of 256 checked spots kept theirs |
| 3 | An existing material with the same name is overwritten | A user's `glass` went from alpha 0.25 to 0.5 |
| 4 | An existing material without a Principled BSDF stops the import | `KeyError` |
| 5 | Vhot IDs change on re-export if the subobject name has digits | `@s03arm-vhot-4` is read as ID 3 |
| 6 | The joint number is not read | It survives only if the name says it: joint 5 on `@s03arm` became 3 |
| 7 | Unlit faces (`bright`) and `DBL` are not restored | Unlit faces become lit. `DBL` stays as two faces |
| 8 | Read-only files fail | `PermissionError`: the file is opened for writing (`r+b`) |
| 9 | It ends in Edit Mode, with two UV layers per mesh, and has no undo flag | Annoying, easy to fix |
| 10 | Texture names change | `wood.gif` in the file, `wood.png` on disk: re-export writes `wood.png` |
| 11 | GIF textures are not converted | A blank image is used |
| 12 | Colour materials and untextured polygons lose their colour | They become a missing texture or no material |
| 13 | The transparency switch in the header (`mat_flags`) is ignored | Alpha 0.5 with the switch off comes in as see-through |
| 14 | Damaged files give a Python traceback; an AI mesh is cancelled with a console message only | The user sees no clear reason |

The format itself also loses things. No importer can bring them back:

- names over 8 (subobjects) or 16 (materials) characters
- separate root objects (they are joined), modifiers, vertex groups
- vertices at the same position in one subobject (they are merged)
- a child without a joint: our exporter writes it as "rotate, 0 to 0"

Risks for foreign files, from reading the code:

- It assumes our writer's section order.
- It walks the nodes in file order, and ignores the subobject number stored in the node.
- `binreader.py` parses more strictly, by offset. It is the better base.

## 3. Unsplit: exact reversal

### What the file keeps

- Every split node keeps its plane and its two sides.
- Fragments of one face share the same normal index, the same `d` (bit for bit), material and polygon type.
- The two halves of a cut share an edge: same two vertices, opposite direction.
- Original corners are never moved. Their position, UV and light normal stay exact.
- Our writer puts cut vertices **after** all original vertices of the subobject.

### Method

For each subobject, from the deepest split node up:

1. Take one polygon from the *behind* side and one from the *front* side.
2. Same normal index, `d`, material and type? Same edge, opposite direction? Same UV at both ends?
3. Join them. Remove an end point of the edge if it now lies on a straight line and its UV fits.
4. **Vertex rule:** if step 3 would remove an *original* vertex, do not join. This was an edge of the user's mesh.

For rule 4, run the method twice. The first run ignores the rule. The highest vertex number that is still a corner
after it is the last original vertex. The second run uses that number.

Bottom-up order matters. Merging in any order gets stuck at T-junctions.

**Plane check:** both ends of the shared edge must also lie on the split plane. The tolerance must match the core's
(core.md 8.1): ε plus the warp of the two faces. The warp can be measured from the file.

- A fixed tolerance failed on the warped DTrees faces: 576 of 849 back.
- No check at all failed on triangulated foliage with a relaxed tree: 54 of 100 back.
- With the core's rule, both are complete. The base must not be below the core's ε (I used 4e-5 and 4e-4 of the
  model's size; 4e-6 was too small).
- One missed join can block others, because it spoils the vertex rule. The report must therefore count leftover cuts.

### Results

"Back" = original outline found again (positions to 3 decimals, UV to 2). "Wrong" = groups that mix original faces.
Rows 1 to 5 sum 17 models with three core settings each: greedy, greedy with free and sweep planes, relaxed.

| Models | Original | In file | Tree only: back / wrong | **Tree + vertex rule: back / wrong** | Geometry only: back / wrong |
|---|---|---|---|---|---|
| as they are | 1557 | 2495 | 1557 / 0 | **1557 / 0** | 1551 / 0 |
| rotated | 1557 | 2496 | 1557 / 0 | **1557 / 0** | 1553 / 0 |
| triangulated | 3222 | 4830 | 3218 / 2 | **3218 / 2** | 0 / 1561 |
| each quad cut into 4 | 6084 | 7444 | 5408 / 336 | **6080 / 2** | 52 / 1539 |
| same, rotated | 6084 | 7443 | 6040 / 22 | **6084 / 0** | 51 / 1525 |
| DTrees (relaxed) | 849 | 1671 | 849 / 0 | **849 / 0** | 803 / 3 |

- These are the numbers of the method above, the same with both base tolerances.
- The bit-exact check of section 1 used one setting per case (greedy; DTrees relaxed). It includes four models with
  all faces double-sided.
- Free planes, sweep planes and relaxed trees need no special handling.
- DTrees takes 0.4 s in plain Python. Rust is not needed.
- "Geometry only" = same material, coplanar, UVs continue, result convex. Its "wrong" merges are errors for undoing
  cuts, but they are what "large flat n-gons" means. So these are two features.

### What cannot be recovered

- **A cut through two existing corners.** It looks the same as two triangles the user made. This caused the 2 wrong
  merges per row that the vertex rule leaves.
- **Faces triangulated by "Repair bad faces"** before the build. The tree does not know about them.
- **Old *BSP* sort.** Its files have no tree of the cuts, and each fragment has its own `d`.
- **Files written with the planned "Merge faces" option** (`docs/research/nonplanar.md`, section 8). A merged polygon
  gets its own normal and `d`, so the exact method will not match it. This follows from that plan; nothing is built yet.
- **Stock and BSP.exe files:** unknown. If their fragments do not share normal index and `d`, the exact method finds
  nothing. The vertex rule may also not hold.

## 4. Unsplit: other ways

### 4.1 Blender's Limited Dissolve

Angle 0.01, "All Boundaries" off, delimit by material and UV:

| File | Original | In file | Back |
|---|---|---|---|
| old exporter: `foliage_cluster` | 50 | 374 | 50 |
| old exporter: `nested_glass_boxes`, `cyclic_quads`, `mixed` | 12, 3, 17 | 24, 6, 27 | all |
| our exporter: `foliage_cluster` | 50 | 343 | 16 |
| our exporter: DTrees | 849 | 1671 | 704 |

- Good for old-exporter files.
- Weak for ours, probably because our cuts leave T-junctions. So undo exact cuts first.
- "All Boundaries" must stay off. With it on, whole faces disappear.
- It also joins coplanar faces that were separate in the original.

Two traps, both seen in a test:

- **Mirrored UVs are destroyed.** Two quads with U going 0-1-0 became one quad with U 0 everywhere. The UV delimiter
  sees only seams, not a change of direction. A temporary seam on such edges prevents the merge.
- **The result can be non-convex.** The core refuses such faces, or the repair triangulates them.
  `bmesh.ops.connect_verts_concave` cut an L-shape back into two quads.

### 4.2 Light normals

Share of corners with the right light normal in Blender:

| Way | File from Blender normals | Any other normals |
|---|---|---|
| Vertices joined by position | about half (DTrees 1642 of 3114) | about none |
| Vertices also split where lights differ | all in unsorted files, 5268 of 6390 in sorted DTrees | about none |
| **Custom normals** | all | all |

- Use custom normals.
- **Our exporter ignores custom normals.** It writes the vertex normal. Import alone therefore cannot give a lossless
  round trip. `export_bin.py` must write the corner normals too. The IR already has a field for it (`ln`).

### 4.3 Metadata record

Not recommended now. If the ambiguous cases ever matter:

- Content: the source face number per polygon. It would also cover repaired faces.
- Safe place: a small file next to the `.bin`. Weak point: it gets lost easily.
- Inside the `.bin`, after `mod_size`: **unverified** whether NewDark ignores it. The present importer would crash on
  it (from reading the code). Needs a DromEd test first.

## 5. Large flat n-gons before the tree

Numbers and rules in the first two parts are from `docs/research/nonplanar.md`, section 4 (`tools/nonplanar/merge.py`).
They were not measured again here.

### Merge rules used there

- Two faces merge if they have the same material, and the same UV and light normal at every shared corner.
- Same plane: normals within 0.02°, corners off the common plane by at most 1e-6 of the merged face's diameter.
- They share one unbroken chain of edges. Corners inside the chain vanish, so no new T-junction appears.
- The result is convex, with at most 255 corners.
- UV rule, two variants:
  - **strict:** one straight (affine) UV map fits the whole result. The picture cannot change.
  - **corners:** equal UVs at the shared corners are enough. This also brings back quads whose UVs are not affine, such
    as the sides of a barrel.

### Result

**0 % saved** on all 11 `bench/models`, 8 `tests/models`, DTrees and every solid built from quads.

Triangulated solids, merged first, then built (greedy, full mode):

| Model | UV rule | Faces before | Faces after the tree | Cuts | Polygon bytes | Node bytes |
|---|---|---|---|---|---|---|
| cylinder | no merge | 60 | 60 | 0 | 1860 | 142 |
| | strict or corners | 18 | 18 | 0 | 810 | 58 |
| barrel | no merge | 164 | 164 | 0 | 5084 | 350 |
| | strict | 146 | 146 | 0 | 4634 | 314 |
| | corners | 74 | 74 | 0 | 2834 | 170 |
| sphere 16 x 8 | no merge or strict | 224 | 224 | 0 | 6944 | 470 |
| | corners | 128 | 128 | 0 | 4544 | 278 |
| bevelled box | no merge | 44 | 44 | 0 | 1364 | 110 |
| | strict or corners | 26 | 26 | 0 | 914 | 74 |
| column | no merge | 92 | 150 | 58 | 4830 | 872 |
| | strict | 62 | 113 | 51 | 3821 | 1198 |
| | corners | 38 | 78 | 40 | 2814 | 728 |
| torus | no merge or strict | 256 | 380 | 124 | 12218 | 2232 |
| | corners | 128 | 221 | 93 | 7847 | 2064 |

- Each merge saves 25 polygon bytes and 2 node bytes before the tree is built.
- Merging first also saves cuts: 58 to 40 (column), 124 to 93 (torus).
- Node bytes can still grow: the column with the strict rule went from 872 to 1198.
- "corners" gives back the quads the solid was made of. It does not beat a model built from quads.
- Limits: these solids are synthetic. DTrees is the only real model. Nothing was looked at in DromEd.

### Merging after the tree is no replacement

- There, cut pieces were merged pair by pair in any order. Few came back: column 38 faces, 78 pieces, 60 to 76 after
  merging.
- The reason is the same as in section 3: T-junctions. "Undo BSP cuts" avoids it by going up the tree and dropping
  straight cut corners.
- The planned export option "Merge faces: Flat only" also runs after the tree. So it can save bytes, but no cuts.

### By-product of section 3

Not a pre-merge test. 17 models, greedy:

| Same shapes, modelled as | Faces before | Faces after the tree |
|---|---|---|
| as they are | 519 | 891 |
| triangulated | 1074 | 1730 |
| each quad cut into 4 | 2028 | 2586 |

- It points the same way: fewer input faces gave fewer output faces.
- The tree added 372, 656 and 558 faces. So a finer mesh gets more extra faces in total, but fewer per input face.

### Proposal

- **No automatic pre-merge in the exporter.** Most models gain nothing, and the user already decided this.
- The operator of stage 4 does it on request. The result is visible before export.
- It uses the **strict** UV rule, because Limited Dissolve also removes straight corners. With the "corners" rule that
  could change the texture (the mirrored UV trap in section 4.1).
- For triangulated quads that strict refuses (barrel, sphere, torus), Blender's own "Tris to Quads" may do. Not tested.
- Merging removes vertices, and with them their light normals. The operator keeps them by default (stage 4).

## 6. Automatic or user choice

| Step | Default | Who decides |
|---|---|---|
| Undo exact BSP cuts | on | import option "Undo BSP cuts" |
| Read light normals as custom normals | on | import option |
| Keep existing materials; make a new one if values differ | always | none |
| Bounding box object | only if the file's box differs from the mesh | none |
| Double-sided pairs to one face + `DBL` | off | import option |
| Merge flat faces | never automatic | operator "Merge flat faces" |
| Merge before export | never automatic | user runs the operator first |

- Import report: faces in the file, cuts undone, faces after. If the file has split nodes but nothing could be undone,
  it suggests the operator.
- `DBL` belongs to a material. The option may use it only if **all** faces of that material are pairs.

## 7. Implementation plan

Each stage can be merged alone. No new package is needed.

### Stage 1: importer on `binreader`

- New `addon/dark_bin/bin_to_ir.py`, without `bpy`:
  `to_ir(model: dict) -> dict`. Input is `binreader.read_bin()`. Output is an IR (`docs/model_ir.md`), with `ln` and
  `d` per polygon. Extra optional keys: untextured polygon, colour material.
- It takes polygons by following node links from each subobject's `node_start`. Polygons in no node are reported.
- Rewrite `import_bin.py`: IR to meshes, with light normals as custom normals. A back face needs its own vertices, or
  `mesh.validate` deletes it.
- Weld rule: one Blender vertex per file vertex **and facing**. Never per normal index: with that, Limited Dissolve
  brought back 3 instead of 50 faces of the old-exporter `foliage_cluster`.
- Fix problems 3, 4, 5 and 7 to 14 (`DBL` pairs: stage 4). Vhots are named `vhot<ID>`, so the exporter reads the right
  number. A GIF still gets a placeholder image, but with a clear message.
- Store the joint number as a custom property. Stage 3 reads it.
- Files: the two above, `__init__.py` (options, report, `UNDO`), `docs/model_ir.md`, `docs/dev/addon.md`.
- Tests: `tests/test_bin_to_ir.py` (plain Python): fixture to IR to `writer.build_bin`, same polygons. New
  `tests/blender/test_import.py`: one check per fixed problem.
- Done when: all fixtures pass in plain Python and in 4.5.18 and 5.3.1. A damaged file gives an error message and
  leaves the scene unchanged.

### Stage 2: undo BSP cuts

- New `addon/dark_bin/unsplit.py`, without `bpy`:
  `undo_cuts(model: dict) -> tuple[list[Polygon], dict]`. Method of section 3. The dict holds the counts for the
  report. It works on the `binreader` dict, because it needs vertex numbers and the tree.
- `bin_to_ir.to_ir` gets an optional argument for these polygons.
- **New rule for the writer:** cut vertices stay behind the original vertices of their subobject. It is true today
  (`bsp_encode.apply_result`). Write it into `docs/model_ir.md` and test it, or a later change breaks unsplit silently.
- Tests: `tests/wrapper/test_unsplit.py` with the native core and `poly_source` as ground truth:
  - every model in `bench/models`; greedy, free and sweep planes, relaxed
  - double-sided, rotated, and the finer meshes of section 3
  - DTrees with two base tolerances; triangulated foliage with a relaxed tree
  - the vertex order rule of the writer
- Done when: models as they are come back **bit-exact per corner** with 0 wrong merges, files without split nodes stay
  unchanged, and the known ambiguous cases are written down as expected numbers.

### Stage 3: lossless re-export

- `export_bin.py`: write corner normals (`ln`) if the mesh has custom normals. Other models keep their bytes.
- `export_bin.py`: read the joint number from a custom property if there is one, else from the name (problem 6).
- Tests: import and export again. Light normals and joint numbers must be equal. All existing fixtures must stay
  byte-identical.
- Done when: import, undo cuts, export with "Don't sort" gives the same polygons, UVs, light normals and joint numbers
  as exporting the original scene that way, for all bench models in both Blender versions.
- Touches the add-on session's file. Agree on it first.

### Stage 4: "Merge flat faces" operator

- `dark_bin.merge_flat_faces`, on selected objects, with undo. Options: angle, "keep light normals" (on), "convex
  only" (on).
- Uses Blender's `dissolve_limit` and `connect_verts_concave`.
- New code only for the guards: temporary seams where the UV map (strict rule, section 5) or the light
  normals change. `SEAM` must be in the delimit set for this. The user's own seams are restored.
- Also here: the import option for `DBL` pairs.
- Tests: mirrored UVs stay, an L-shape gives convex faces, old-exporter fixtures give the numbers of section 4.1. The
  triangulated cylinder and bevelled box come back to 18 and 26 faces (section 5).
- Done when: these tests pass in both Blender versions, and undo restores the mesh.

### Stage 5: foreign files

- Needs sample files (question 1). They are read by path and never copied into the repo.
- Check: does the import work, do fragments share normal index and `d`, does the vertex rule hold?
- Then decide whether the exact method needs looser matching.
- Done when: every sample imports or gives a clear error, and this file lists what was found per sample.

Order: 1, 2, 3. Stage 4 can run beside 2 or 3. Stage 5 starts when files arrive.

## 8. Questions for the user

1. Can you give us a few stock or BSP.exe `.bin` files (outside the repo)? Best: one with glass, one with a joint.
2. Shall "Undo BSP cuts" be on by default? Recommended: yes.
3. Is "Merge flat faces" as a separate operator enough? Recommended: yes. An export option would only help
   triangulated models (section 5).
4. May the exporter write custom normals (stage 3)? Models that already have custom normals will then export
   differently.
5. Do you need GIF textures? If yes, that is an extra task (a small decoder of our own).
6. A metadata record: agree to leave it out?

## 9. Open or unverified

- "Tris to Quads" as the way back for triangulated quads (section 5).
- Pre-merge on real triangulated models. Section 5 has synthetic solids only.
- All of stage 5: stock files, BSP.exe files, v3, `vcall`.
- Whether NewDark ignores bytes after `mod_size`.
- Whether DromEd cares about the extension in a texture name (problem 10).
- The import dialog and operator in a real Blender window.
