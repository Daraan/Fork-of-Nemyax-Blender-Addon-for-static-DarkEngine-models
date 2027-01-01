# Intermediate model (IR) `dark-bin-ir/1`

The IR is the boundary between Blender and the `.bin` writer:

```
Blender scene --export_bin.extract_ir()--> IR --writer.build_bin()--> .bin bytes
                 (addon/dark_bin, bpy)          (addon/dark_bin/writer.py, stdlib only)
```

It is a plain dict of lists, strings and numbers, so it round-trips through JSON exactly (Python
`json` writes floats with `repr`). Examples: `tests/fixtures/ir/*.json.gz`, one per fixture,
dumped from Blender 4.5.18 (5.3.1 produces the identical IR).

It is the test-model schema (`tests/models/README.md`, `dark-bin-test-model/1`) plus the values
that only Blender computes. `bsp_adapter.py` turns this shape into flat buffers for the BSP
core, and `bsp_encode.py` turns the core's result back into it: polygons reordered and cut, vertices
added, the derived fields (`normal`, `normals`) filled.

`addon/dark_bin/testmodel.py` (`to_ir`) builds an IR from a test model without Blender (Newell
face normals, averaged vertex normals, bbox through the parent matrices). Its output matches the
Blender fixtures in structure but not byte for byte (`tests/test_json_models.py`).

## Shape

```jsonc
{
  "schema": "dark-bin-ir/1",
  "use_trans": true,          // header mat_flags bit 0 (UI "Use Alpha")
  "use_illum": true,          // header mat_flags bit 1 (UI "Use Emission")
  "leave_out_hidden": true,   // optional: export option Leave out hidden faces (params.hidden of the core)
  "split": {"dropped": 6, "degenerate": 0, "helpers": ["plane"]},  // optional: what split_off took out
  "bbox": {"min": [x, y, z], "max": [x, y, z]},   // model space, after the origin shift
  "materials": [
    {"name": "glass",         // written name: image name or material name, max 16 chars
     "alpha": 0.5,            // aux "trans" field (main writes Principled Alpha as is)
     "emission": 0.0,         // aux "illum" field, clamped to <= 1 by the writer
     "transparent": true,     // classification hint for the BSP core; the writer ignores it
     "see_through": "soft alpha in the texture",  // optional: why faces of it need an order in any object
     "holes": true,           // optional: the texture has texels with alpha below 255; such faces hide nothing
     "split": "keep",         // optional: "keep" or "drop", split planes set by hand; "drop" goes in split_off
     "double_sided": true,    // optional, only when true: see "IR transforms"
     "bright": true}          // optional, only when true: polygons written unlit (type 0x03)
  ],
  "subobjects": [             // depth-first order: a parent, then each child's whole subtree
    {
      "name": "base",         // max 8 chars after ASCII escaping; made unique by the writer
      "parent": null,         // index of an earlier subobject; null only for subobject 0
      "matrix": [[...4 rows of 4...]],  // local to the parent, row-major; ignored for the root
      "motion": {"type": "none", "min": 0.0, "max": 0.0},  // none | rotate | slide
      "joint": -1,            // joint id (parm), -1 = none
      "vhots": [{"id": 1, "pos": [x, y, z]}],
      "vertices": [[x, y, z], ...],     // subobject space
      "normals":  [[x, y, z], ...],     // per vertex, parallel to "vertices"
      "polygons": [
        {"v": [0, 3, 2, 1],             // indices into "vertices", CCW = front (Blender)
         "mat": 0,                      // index into "materials"
         "uv": [[u, v], ...],           // per corner, same order as "v" (V already flipped)
         "normal": [x, y, z],           // face normal
         "ln": [[x, y, z], ...],        // optional: light normal per corner (else the vertex's);
                                         // the Blender exporter fills it (export option Shading)
         "d": 0.0}                      // optional: plane constant (else derived, see below)
      ],
      "split_planes": [[nx, ny, nz, d], ...],  // optional: planes of the dropped faces, in subobject space
      "split_from": ["object", ...],     // with split_planes: what each plane came from, for the report
      "plane_normals": [[x, y, z], ...]  // optional: normals of free BSP split planes (bsp_encode),
                                         // added after the polygons' normals, same de-duplication
    }
  ]
}
```

## Differences from the test-model schema

| Field | Test model | IR |
|---|---|---|
| `normals`, polygon `normal` | absent | required. Blender computes them in float32; the writer stores them as given and derives the polygon plane `d` and the packed vertex-light normals from them. |
| `uv` | Blender convention | V flipped (`1 - v`), as main wrote it. Only polygons whose material slot holds a material are flipped (main's behaviour). |
| `vertices` | per subobject | the same, but *not* deduplicated: one entry per Blender vertex. The writer merges equal coordinates (packed float32 bytes) into one `.bin` vertex; lights still depend on each Blender vertex's own normal. |
| `matrix` | local to parent | the matrix main wrote: `origin_shift @ matrix_world` for root children, `matrix_local` deeper. The root's matrix is ignored (main writes zeros). |
| `motion` | `none` allowed on a child | a child without a Limit Rotation / Limit Location constraint is `rotate` with limits 0 (main's rule). |
| `materials` | `transparent`, `alpha`, optional `props`, `principled` | adds `emission`; `transparent` is `0 < alpha < 1` (main treats alpha 0 as opaque). `props` DBL / bright become `double_sided` / `bright`; without a Principled BSDF, `alpha` / `emission` come from `props` TRANSP / ILLUM. |
| `bbox`, `use_trans`, `use_illum`, `joint` | absent | added. |

## Material sources (`export_bin.material_ir`)

- Principled BSDF (found by name, else the shader linked to the material output) with an
  `Emission Color` input: `alpha` = its Alpha, `emission` = max(R, G, B) x Emission Strength, or,
  when Emission Color is linked, the linked node's `Strength` (through a Shader to RGB node, as
  the WIP branch's importer builds it); a linked node without `Strength` (a texture) uses the
  Emission Strength socket. This is main's path plus guards.
- Otherwise (no node tree, no such shader): the NewDark Toolkit custom properties
  `TRANSP` (default 1.0; between 1 and 100 it is BSP.exe's scale and divided by 100) and `ILLUM` (default 0.0), as the WIP branch read them. Operator switch
  "TRANSP / ILLUM properties" (`custom_props`, default on); off gives 1.0 / 0.0.
- `see_through`, `holes`: only where the export reads every pixel of the texture: with *Only see-through faces*, *Leave
  out hidden faces* or *By what is seen (test)*, and for a BSP tree that may fall back to that order. A texture that
  Blender cannot read counts as both.
- `double_sided`: custom property `DBL` present and not 0 (switch `double_sided`, default on).
- `bright`: custom property `bright` present and not 0 (switch `bright_faces`, default on).
  The WIP branch tested presence only; a value of 0 switching it off is this repo's addition.

## IR transforms (`writer.py`, run by `extract_ir` before any sort or BSP build)

- `split_off(ir, face_ids)`, first: the polygons of materials with `"split": "drop"` go, with the vertices only they
  used and the materials. Each leaves its plane (Newell normal through the centroid) in `split_planes`. A child left
  without polygons is removed and its planes move into the parent's space. Nothing changes without such a material.
- A material has `"split"` if it has the custom property `BSP_SPLIT` (`KEEP` or `DROP`, what `Material.dark_split`
  stores), or else `TRANSP` = 100.
- `fix_zero_normals(ir)`: face normal components `-0.0` become `0.0` (the WIP branch's fix in
  `extend_faces`). On by default since 2026-12-24 (user's decision): operator switch "Positive
  zero in normals" (`fix_zero_normals`), default `writer.FIX_ZERO_NORMALS = True`. It changes the
  bytes of 30 existing fixtures (sign bits; in `nested_glass_boxes.bsp` two normals merge), so
  the fixture tests pin it off (`tests/blender/cases.py` OPTIONS). Open: the user checks the
  files for differences in DromEd (TODO at the flag).
- `double_sided(ir, face_ids)`: after each polygon of a `double_sided` material, a copy with
  reversed `v` and `uv`, normal `0.0 - c` (never `-0.0`), `ln` = the original's light normals
  (its `ln`, else its vertex normals) reversed and negated, and `d` negated when present. Same
  vertices: no new vertex (the WIP branch added one per corner; the writer merges equal positions
  anyway). All subobjects, not only the root as in the WIP branch. The BSP core gets the copies
  as ordinary polygons; the legacy sorts (vgs / none / bsp) keep each copy right after its
  original.

`merge_faces.flat(ir)` (`merge_faces.py`, export option *Merge faces*, only with the BSP tree) runs later, after the repair of
bad faces: flat neighbours of one material become one polygon with `ln`, corners on straight edges go, and vertices
no polygon uses any more are removed from `vertices` and `normals`. Rules: `docs/dev/nonplanar.md`.
`merge_faces.Fold` (level *Folded*) changes the polygons after `bsp_encode.apply_result`: a folded polygon has a new
`normal`, no `d`, and its apex last in `v`, because the writer stores the corners reversed.

Polygon order is the draw order inside a subobject's node (main writes one raw, call or split
node per subobject; see `docs/research/format.md` §2.7). The writer never reorders.

**Vertex order after BSP cuts:** `bsp_encode.apply_result` puts the vertices made by cuts behind the original vertices
of their subobject. Keep it so: the importer (`unsplit.py`) relies on it to tell cuts from the model's own edges.
`tests/wrapper/test_unsplit.py` checks it.

## From a `.bin` back to the IR (`bin_to_ir.py`)

`to_ir(binreader.read_bin(data))` fills the same shape. Differences:

- `ln` and `d` are always there, as stored. `normals` are the averages of `ln`.
- Only materials that a face uses are listed. A material with lit and unlit faces becomes two (`bright`).
- Alpha 0 becomes 1. Alpha and emission count only if the header switch is on.
- Extra keys, which the writer ignores: material `color` `[r, g, b]` (colour material, or no material at all) and
  polygon `untextured`.
- A polygon in no node is left out. A subobject without a parent hangs under the first one.

## What the writer derives

Everything main computed in Python, reproduced exactly:
- index numbering by first occurrence: vertices by packed coordinates over vertex order; UVs by
  value, lights by (material, `.bin` vertex, packed normal) and normals by packed value, over
  polygon and corner order;
- polygon records (`13 + 6n` bytes, corners reversed: engine winding), plane `d = -(n . centroid)`
  unless the polygon has `"d"`; type byte `0x1B` (texture mapped `0x03` + lit `0x18`, main's
  constant), `0x03` for `bright` materials (the WIP branch's `encode_pgon`);
- light normals from `"ln"` when present, else the corner vertex's normal;
- node chunk (one subobject node plus raw / call / split chain per subobject);
- header radius, max polygon radius and node spheres. main used mathutils (float32) for these;
  the writer emulates it (`_mag32`), checked against mathutils on 200k random vectors;
- names (ASCII, truncated, de-duplicated), material and subobject records, header offsets.
  Materials with the same name, alpha and emission share one slot, for example the lit and the
  `bright` material of one texture. With another alpha or emission each has its own slot, with the
  same name (main wrote `wood.gif` and `wood.gif1`). Only different names that are equal after 16
  characters get a number.

`writer.BinLimitError` is raised when a field overflows: a polygon starting after byte 65535
of the polygon chunk, more than 65535 vertices / lights / UVs / normals, more than 255
materials, vhots or subobjects, or a material index above 255.
