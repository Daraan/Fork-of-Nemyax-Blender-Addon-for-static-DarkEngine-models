# Plan: `.bin` to Blender import, with "unsplit"

Status: 2026-12-26. **Stages 1 to 4 are built**, and stage 5 as far as possible without ground truth. Sections 2 to 7
describe the plan and the state before that. What came out differently is in section 10. How to use it:
[user guide](../guide/README.md#import), [add-on reference](../dev/addon.md#import).

## 1. Short answer

- **Does an importer exist?** Yes: `addon/dark_bin/import_bin.py`, inherited from the old exporter. It runs in
  Blender 4.5.18 and 5.3.1.
- **Is it good enough?** No. Shape and UVs are right. Light normals, some IDs and some material data are lost, and it
  changes existing materials.
- **Can the BSP cuts be undone split for split?** Yes, for files of our exporter. All 1680 original faces of 29 test
  cases came back bit for bit (position, UV, light normal), and no two faces were merged by mistake.
- **Is a metadata record needed?** Not for normal models. It would only help in rare ambiguous cases (section 4.3).
- **Do files from other tools work?** Yes, 441 public fan-mission models were checked (section 3, "Files from other
  tools"). Today's importer opens all of them. Unsplit needs a looser rule there.
- **Are heuristics needed too?** Yes, for old-exporter files. This is an import option, off by default.
- **Large flat n-gons first, split later?** No, not on export. The user wants merging on import only.
  It saves nothing on models built from quads. It pays only for triangulated meshes (section 5). (Changed on 2026-12-26: the export option *Merge faces* does this now.)

Recommendation: rewrite the importer on top of `binreader.py`, undo BSP cuts by default, and offer "Merge flat
faces" as an import option.

### How this was tested

- Throwaway scripts, not in the repo. The importer checks ran in both Blender versions, with the same results. The
  unsplit checks ran in plain Python.
- Models: `bench/models`, `tests/models` (without the `big_*` models) and the small DTrees tree.
- The core's `poly_source` tells which fragments belong together. It was the ground truth.
- Later added: 441 different public fan-mission models (section 3).
- **Not tested:** original game files, `vcall` nodes, the GUI, DromEd.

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

### Files from other tools

Checked: 441 different models from public fan-mission repositories. They stay outside the repo. 53 are v3, 388 are v4,
89 have joints, 96 have a real BSP tree. The trees are not from our exporter, probably from BSP.exe.

- `binreader` parses all of them. The section order and the header length vary. No `vcall` node occurred.
- Today's importer opens all 441 in Blender 4.5.18. Face and object counts are right. Shapes and UVs were not compared.
- Four models have untextured polygons (type `0x59`). 38 of 786 material entries (duplicate files included) are colour
  materials. So problem 12 is real.

Unsplit on the 96 models with a tree (11716 faces):

| Rule | Faces left |
|---|---|
| exact method with vertex rule | 11686 |
| **without vertex rule** | **10017** |
| without vertex rule, `d` may differ by 1e-4 of the model's size | 9693 |

- **The vertex rule blocks nearly everything.** These tools do not put cut vertices last.
- Neighbours on a split plane share the normal index in 2930 of 3302 pairs, and the exact `d` in 2403.
- In 1698 of 1699 joins a straight corner disappeared. That is the typical trace of a cut.
- **There is no proof that every join is right.** 20 models came with their source file, but none of those has a tree.

Rule for the importer:

1. Run the exact method with the vertex rule.
2. If the vertex rule blocks most joins, the file is from another tool. Then run without it, and join only if a straight
   corner disappears and the result is convex.
3. The report says which rule was used.

The limit in step 2 is not tested yet. The header does not tell the tools apart.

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

**Dropped.** Nothing is missing from our files today. The idea was an extra note by the exporter: "these fragments were
one face". It would only help in the few ambiguous cases of section 3 and for repaired faces. Kept for reference:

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

### Decision

- **No merging on export.** Most models gain nothing. The user wants merging on import only.
- "Merge flat faces" is an import option (stage 4).
- It uses the **strict** UV rule, because Limited Dissolve also removes straight corners. With the "corners" rule that
  could change the texture (the mirrored UV trap in section 4.1).
- For triangulated quads that strict refuses (barrel, sphere, torus), Blender's own "Tris to Quads" may do. Not tested.
- Merging removes vertices, and with them their light normals. The option keeps edges where the light normals change.

## 6. Automatic or user choice

| Step | Default | Who decides |
|---|---|---|
| Undo exact BSP cuts | on | import option "Undo BSP cuts" |
| Read light normals as custom normals | on | import option |
| Keep existing materials; make a new one if values differ | always | none |
| Bounding box object | only if the file's box differs from the mesh | none |
| Double-sided pairs to one face + `DBL` | off | import option |
| Merge flat faces | off | import option "Merge flat faces" |

- Import report: faces in the file, cuts undone, faces after. If the file has split nodes but nothing could be undone,
  it suggests "Merge flat faces".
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
- Fix problems 3, 4, 5, 7 to 10 and 12 to 14 (`DBL` pairs: stage 4). Vhots are named `vhot<ID>`, so the
  exporter reads the right number. GIF textures get no extra work (user's answer).
- Store the joint number as a custom property. Stage 3 reads it.
- Files: the two above, `__init__.py` (options, report, `UNDO`), `docs/model_ir.md`, `docs/dev/addon.md`.
- Tests: `tests/test_bin_to_ir.py` (plain Python): fixture to IR to `writer.build_bin`, same polygons. New
  `tests/blender/test_import.py`: one check per fixed problem.
- Done when: all fixtures pass in plain Python and in 4.5.18 and 5.3.1. A damaged file gives an error message and
  leaves the scene unchanged.

### Stage 2: undo BSP cuts

- New `addon/dark_bin/unsplit.py`, without `bpy`:
  `undo_cuts(model: dict) -> tuple[list[Polygon], dict]`. Method of section 3, with the rule for other
  tools. The dict holds the counts for the report. It works on the `binreader` dict, because it needs vertex numbers and the tree.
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

### Stage 3: lossless re-export (exporter work)

**Built on 2026-12-26** by the add-on session, with the export option *Shading* ([shading](../dev/shading.md)). It
differs from the list below: a material setting decides if the custom normals are written, and the importer sets it to
*From Blender*. Two points are weaker than planned:

- Import and export are compared on five fixtures (`test_light.py`), not on all bench models. The test does not call
  "Undo BSP cuts" on cut files, and 4 of 488 light normals are one step off.
- The fixtures stay byte-identical only with a hidden option (`vertex_normals`). The new default *Smooth* changes some
  light normals ([what changes](../dev/shading.md#what-the-exporter-writes)).

What custom normals make possible:

- An imported model keeps its shading when it is exported again.
- Hard and soft edges in one mesh, without splitting the mesh by hand.
- Blender's normal tools work for the game: Weighted Normal, normals copied from another mesh (round-looking foliage).
- They cost no polygon bytes. Different normals at one vertex cost light entries. The look in DromEd is not checked.

- `export_bin.py`: write corner normals (`ln`) if the mesh has custom normals. Other models keep their bytes.
- `export_bin.py`: read the joint number from a custom property if there is one, else from the name (problem 6).
- Tests: import and export again. Light normals and joint numbers must be equal. All existing fixtures must stay
  byte-identical.
- Done when: import, undo cuts, export with "Don't sort" gives the same polygons, UVs, light normals and joint numbers
  as exporting the original scene that way, for all bench models in both Blender versions.

### Stage 4: "Merge flat faces" on import

- Import option, off by default. It runs after "Undo BSP cuts". Angle fixed at 0.01, convex results only, edges with
  different light normals stay. No separate operator and no export option.
- Uses Blender's `dissolve_limit` and `connect_verts_concave`.
- New code only for the guards: temporary seams where the UV map (strict rule, section 5) or the light
  normals change. `SEAM` must be in the delimit set for this.
- Also here: the import option for `DBL` pairs.
- Tests: mirrored UVs stay, an L-shape gives convex faces, old-exporter fixtures give the numbers of section 4.1. The
  triangulated cylinder and bevelled box come back to 18 and 26 faces (section 5).
- Done when: these tests pass in both Blender versions.

### Stage 5: files from other tools

- Samples: the fan-mission models of section 3. They are read by path and never copied into the repo.
- Compare shapes and UVs after the import, not only counts.
- Set the limit for dropping the vertex rule. It must keep the results of section 3 for our own files.
- Look at some joined models by eye. There is no ground truth.
- Original game files: only if the user has some. Do not download them.
- Done when: every sample imports or gives a clear error, and this file lists the result.

Order as planned: 1, 2, 3, with stages 4 and 5 beside 3.

## 8. The user's answers (2026-12-25)

1. **Sample files:** none at hand, search online. Done: 441 fan-mission models (section 3).
2. **"Undo BSP cuts" on by default:** yes.
3. **"Merge flat faces":** import only. No export option.
4. **Exporter writes custom normals:** allowed. Built, see stage 3.
5. **GIF textures:** no work on them.
6. **Metadata record:** the user asked what it is for. Explained in section 4.3 and dropped, because nothing needs it.

Later the same day: **build it, and make custom normals optional, else import flat.** Option "Custom normals", on by
default. No question is open.

## 9. Open or unverified

- "Tris to Quads" as the way back for triangulated quads (section 5).
- Pre-merge on real triangulated models. Section 5 has synthetic solids only.
- Original game files and `vcall` nodes.
- Whether the joins in files from other tools are all right (section 3).
- Whether NewDark ignores bytes after `mod_size`.
- Whether DromEd cares about the extension in a texture name (problem 10).
- An imported and exported model in DromEd or the game.

## 10. What was built, and what changed on the way

- **Telling the tools apart:** by material numbers, not by counting blocked joins. That guess failed on uncut models of
  our own. Ours start at 0. None of the 441 foreign models does.
- **A new case:** a cut can end at an existing vertex of another face. The vertex rule then refused a real cut
  (`twin_doors`, rotated). A second look at faces that still hold a cut vertex solves it.
- **Results of the final code** (17 models): every variant and setting comes back completely, bit for bit, except
  triangulated models with sweep planes: 1102 of 1106, 2 wrong joins. DTrees: 849 of 849.
- **Other tools' files:** 11716 faces become 10018.
- **Reader fix:** many v4 files have a short header of 122 bytes. `binreader` skipped its transparency switch and
  aux table. Now all 441 models are rebuilt byte for byte by `write_bin` (159 before).
- **All 441 models imported in Blender 4.5.18:** 199249 corners have the right position, UV and light normal. With
  "Merge flat faces" and "Double-sided faces to DBL" on, all of them import too.
- The option "Convert gifs" is gone. It never worked in this version.

After the code review and the user's answers (2026-12-26):

- **Export after import:** light normals and joint numbers survive. 4 of 488 corners of the test files come back one step
  (1/256) off, see [shading](../dev/shading.md#imported-models). Not lossless in the strict sense, and compared for the
  sort "Don't sort" only.
- **One texture with several settings:** the import gives one material for each. The export writes the same texture name
  for all of them. Before, it wrote `wood.gif` and `wood.gif1`.
- **Texture names:** Blender's number behind an extension is left out (`wood.gif.001` gives `wood.gif`), for images and
  materials. The export warns if two different pictures get the same name.
- **"Oldschool VHots+Axis" stays** (user's decision). Our exporter refuses its helper cubes, because they have no material.
- **The import dialog works in a real window:** Blender 5.3.1, with simulated clicks ([video](../guide/media/usage.mp4)).

Not checked: DromEd, original game files.
