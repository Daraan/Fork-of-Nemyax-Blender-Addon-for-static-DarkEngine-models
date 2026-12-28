# `.bin` fixtures

**Captured with the minimally fixed main exporter** (`main_fixed/io_scene_dark_bin.py`, which is
`main:io_scene_dark_bin.py` plus the fixes below). The restructured exporter in `addon/dark_bin/`
must reproduce every file byte for byte (`tests/README.md`).

- Name: `<case>.<sorting>.bin`, sorting = `vgs` (the old exporter's default), `none` or `bsp`.
- Cases (`tests/blender/cases.py`): every `tests/models/*.json`, plus
  - `dtrees_3b_lod`: `3bLeavesLod2` + `3bTrunkLod` from `tests/models/DTrees292.blend`;
  - `mixed_vgroups`: `mixed` with three vertex groups, so `vgs` really reorders;
  - `subobjects_joints`: children named `@sNN<name>` (joint ids, `@`-name sort key);
  - `subobjects_world`, `subobjects_custom`: root moved to (1, 2, 0.5), origin World / Custom.
- Exception, **captured with this repo's exporter** (`tests/blender/capture_features.py`), because
  main has no such features: `features` (material switches DBL, bright, TRANSP/ILLUM,
  `tests/models/features.json`) and `features_off` (the same scene, the three operator switches
  off). Identical in 4.5.18 and 5.3.1. Their structure is checked by
  `tests/wrapper/test_features.py` (copies, type byte, aux values), not by a second exporter.
- `expected.txt` lists every case and sorting with its file size, or `REJECT`. The tests fail on
  a missing or extra fixture.
- Options: the old exporter's defaults (Use Alpha, Use Emission, image instead of material name,
  origin = bounding box centre) and `export_filter = all` on a scene that holds only the case.
- Captured in Blender 4.5.18 and 5.3.1: all 41 files of the old exporter are identical across the two versions, and
  two separate 4.5.18 runs gave identical files (first 27).
- Recapture: `blender -b --factory-startup --python-exit-code 1 --python tests/blender/capture_fixtures.py -- <dir>`

## Minimal fixes to main (byte-neutral by intent)

See `git diff --no-index io_scene_dark_bin.py tests/fixtures/main_fixed/io_scene_dark_bin.py`
(the root file is unchanged main).

| Fix | Where | Why |
|---|---|---|
| A1 | `Model.__init__`, aux data | Blender 4.0 renamed Principled `Emission` to `Emission Color` and added `Emission Strength` (default colour white, strength 0). Unfixed: `KeyError: 'Emission'` on every model. 2.83 had no strength socket, so emission = max(R,G,B) of the colour meant "colour × 1"; the fix uses max(R,G,B) × strength. Default materials give 0, as in 2.83. |
| A2 | `extend_verts`, `extend_loops`, `extend_faces`, `gather_materials` | Main assigned vertex, UV, light and normal indices in `set` iteration order. These sets hold `bytes`/tuples, and Blender runs Python with hash randomization, so every export numbered them differently (A1-only main: all 14 tested outputs differed between two runs, same sizes). Material order came from a `set` of `Material` objects (pointer hashes). Fix: insertion-ordered dicts, i.e. first-occurrence order; materials in object order, then slot order. The file content is the same up to index numbering. |
| A3 | `do_bsp`, `slash` | Same problem with `set`s of `BMFace` (pointer hashes): set order decided `rate()` ties and the `bisect_plane` geometry order, so the BSP result changed between runs, sizes included (`mixed.bsp` 2416 vs 2243 B, `nested_glass_boxes.bsp` 2133 vs 2165 B). Fix: insertion-ordered dicts. The algorithm is unchanged. |

Test-side, not an exporter change: `DTrees292.blend` has two materials without a node tree
(`replBark`, `replace1.gif`). Main crashes on such materials (`m.node_tree.nodes`), in any
Blender version. 5.x converts them to node trees on load, 4.5 does not. `cases.py` enables
nodes on them so both versions export the same input.

## Cases the exporter rejects (no fixture file)

| Case | Sorting | Error |
|---|---|---|
| `big_over_offset` | all | `struct.error: ushort format requires 0 <= number <= 65535` (a polygon starts after byte 65535) |
| `dtrees_3b_lod` | `bsp` | same: BSP cuts push the polygon chunk past the u16 offsets |

Main raises this `struct.error` from `Model.__init__`, outside the `try` that should turn it into
"too many polygons", so the operator would show a Python traceback instead of the message.

## Polygon-chunk bytes (polygons) per fixture

From `python addon/dark_bin/binreader.py`. The conservative core budget is 65535 bytes in total.

| Case | vgs | none | bsp |
|---|---|---|---|
| `cube_opaque` | 222 (6) | 222 (6) | 222 (6) |
| `nested_glass_boxes` | 444 (12) | 444 (12) | 936 (24) |
| `crossing_planes` | 74 (2) | 74 (2) | 111 (3) |
| `cyclic_quads` | 111 (3) | 111 (3) | 222 (6) |
| `foliage_cluster` | 1850 (50) | 1850 (50) | 13844 (374) |
| `subobjects` (and `_joints`, `_world`, `_custom`) | 1554 (42) | 1554 (42) | 1554 (42) |
| `mixed`, `mixed_vgroups` | 629 (17) | 629 (17) | 999 (27) |
| `big_under` | 65527 (1771) | 65527 (1771) | 65527 (1771) |
| `big_over_total` | 65564 (1772) | 65564 (1772) | 65564 (1772) |
| `big_over_offset` | REJECT (65601, 1773) | REJECT | REJECT |
| `dtrees_3b_lod` | 29721 (849) | 29721 (849) | REJECT (207049, 5515 after cuts) |
| `features` | 259 (7) | 259 (7) | 296 (8) |
| `features_off` | 185 (5) | 185 (5) | 222 (6) |

What main's exporter does with these:
- No sort mode writes a real BSP tree. `vgs` and `none` keep the stored order; `bsp` cuts with
  `bisect_plane` and writes one fixed order into one raw node per subobject, so transparency can
  only be right from some viewpoints. Every fixture has exactly one raw/call/split node per
  subobject (split nodes only fork to child subobjects, with a dummy plane).
- `bsp` cuts far more than needed: the nested boxes need no cut but go 12 -> 24 polygons; the
  foliage grows 7.5x; the DTrees tree 6.5x, over the limit.
- `big_over_total` is accepted although its total is over 65535: main checks only that each
  polygon *starts* at or below 65535.
- DTrees' leaf material has Principled alpha 1.0 (its transparency would come from the texture),
  so `transparent` is false for it in the IR.
