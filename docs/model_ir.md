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
that only Blender computes. The BSP core reads and writes this shape: it may reorder and cut
polygons, add vertices, and must keep the derived fields (`normal`, `normals`) filled.

`addon/dark_bin/testmodel.py` (`to_ir`) builds an IR from a test model without Blender (Newell
face normals, averaged vertex normals, bbox through the parent matrices). Its output matches the
Blender fixtures in structure but not byte for byte (`tests/test_json_models.py`).

## Shape

```jsonc
{
  "schema": "dark-bin-ir/1",
  "use_trans": true,          // header mat_flags bit 0 (UI "Use Alpha")
  "use_illum": true,          // header mat_flags bit 1 (UI "Use Emission")
  "bbox": {"min": [x, y, z], "max": [x, y, z]},   // model space, after the origin shift
  "materials": [
    {"name": "glass",         // written name: image name or material name, max 16 chars
     "alpha": 0.5,            // aux "trans" field (main writes Principled Alpha as is)
     "emission": 0.0,         // aux "illum" field, clamped to <= 1 by the writer
     "transparent": true}     // classification hint for the BSP core; the writer ignores it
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
         "normal": [x, y, z]}           // face normal
      ]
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
| `materials` | `transparent`, `alpha` | adds `emission`; `transparent` is `0 < alpha < 1` (main treats alpha 0 as opaque). |
| `bbox`, `use_trans`, `use_illum`, `joint` | absent | added. |

Polygon order is the draw order inside a subobject's node (main writes one raw, call or split
node per subobject; see `docs/research/format.md` §2.7). The writer never reorders.

## What the writer derives

Everything main computed in Python, reproduced exactly:
- index numbering by first occurrence: vertices by packed coordinates over vertex order; UVs by
  value, lights by (material, `.bin` vertex, packed normal) and normals by packed value, over
  polygon and corner order;
- polygon records (`13 + 6n` bytes, corners reversed: engine winding), plane `d = -(n . centroid)`;
- node chunk (one subobject node plus raw / call / split chain per subobject);
- header radius, max polygon radius and node spheres. main used mathutils (float32) for these;
  the writer emulates it (`_mag32`), checked against mathutils on 200k random vectors;
- names (ASCII, truncated, de-duplicated), material and subobject records, header offsets.

`writer.BinLimitError` is raised when a field overflows: a polygon starting after byte 65535
of the polygon chunk, more than 65535 vertices / lights / UVs / normals, more than 255
materials, vhots or subobjects, or a material index above 255.
