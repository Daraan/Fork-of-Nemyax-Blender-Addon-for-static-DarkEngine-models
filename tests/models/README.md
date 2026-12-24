# Synthetic test models

`gen_models.py` (stdlib only) writes one JSON file per model. Rerunning it must reproduce
every file byte for byte:

```
python tests/models/gen_models.py
git diff --exit-code tests/models
```

`tests/blender/load_model.py` builds a Blender scene from a model (see its docstring).
`DTrees292.blend` is a real tree model, restored from commit `e22311f` (`testing/DTrees292.blend`).

## Models

| File | Polygons | Polygon bytes (13 + 6n each) | What it tests |
|---|---|---|---|
| `cube_opaque` | 6 | 222 | opaque baseline, no ordering needed |
| `nested_glass_boxes` | 12 | 444 | glass box inside a glass box |
| `crossing_planes` | 2 | 74 | two transparent quads in an X, needs a cut |
| `cyclic_quads` | 3 | 111 | three transparent quads overlapping cyclically, needs a cut |
| `foliage_cluster` | 50 | 1850 | 50 crossing alpha cards (random, seed 292) |
| `subobjects` | 42 | 1554 | subobject tree (raw, call, split-2 and split-3 node paths), joints, vhots |
| `mixed` | 17 | 629 | opaque floor and cube, two glass panes (one through the cube) |
| `features` | 5 | 185 | WIP material switches: DBL card (root and child), bright lamp, nodeless TRANSP/ILLUM ghost |
| `big_under` | 1771 | 65527 | just under the 65535 budget |
| `big_over_total` | 1772 | 65564 | total over 65535, last polygon still starts at 65527 (u16 offsets fit) |
| `big_over_offset` | 1773 | 65601 | last polygon starts at 65564, u16 node offset overflows |

Polygon bytes assume v4 textured records (`13 + 6n`) and that no polygon is dropped or cut.

## Schema `dark-bin-test-model/1`

```jsonc
{
  "schema": "dark-bin-test-model/1",
  "name": "cube_opaque",
  "description": "free text",
  "info": {"polygons": 6, "polygon_bytes": 222},   // derived, for convenience only
  "materials": [
    {"name": "stone", "transparent": false, "alpha": 1.0},
    {"name": "ghost", "transparent": true, "alpha": 0.4,
     "principled": false,                             // optional, default true
     "props": {"TRANSP": 0.4, "ILLUM": 0.6}}          // optional custom properties
  ],
  "subobjects": [
    {
      "name": "cube",
      "parent": null,                // index into "subobjects", null for the root
      "matrix": [[1,0,0,0], ...],    // 4x4 row-major, local to the parent (Blender matrix_basis)
      "motion": {"type": "none", "min": 0.0, "max": 0.0},   // none | rotate | slide
      "vhots": [{"id": 1, "pos": [0.0, 0.0, 0.5]}],          // local to this subobject
      "vertices": [[x, y, z], ...],  // local to this subobject
      "polygons": [
        {"v": [0, 3, 2, 1], "mat": 0, "uv": [[0,0], [1,0], [1,1], [0,1]]}
      ]
    }
  ]
}
```

Rules:
- Exactly one root (`parent: null`), and it comes first. Subobjects are in depth-first order:
  a parent, then each child's whole subtree (the order the exporter writes).
- `v`: indices into this subobject's `vertices`, 3 or more, any convex planar n-gon.
  The front side is counter-clockwise (right-hand rule, Blender convention). Polygons are
  single-sided.
- `mat`: index into `materials`. `uv`: one pair per corner, same order as `v`.
- `transparent` is the classification flag for the BSP core. `alpha` is what the Blender
  loader puts into the Principled BSDF "Alpha" input; transparent materials use alpha < 1.
- `props` (optional): material custom properties, as the WIP branch / NewDark Toolkit use them:
  `DBL` (double-sided), `bright` (unlit), `TRANSP` and `ILLUM` (alpha and illumination, read only
  when there is no Principled BSDF). `"principled": false` removes the Principled BSDF node.
- `motion` on a child without a joint: `none` adds no constraint (the main exporter then writes
  motion type 1, rotate, with limits 0).
- Vertices are not shared between polygons except where a generator does it on purpose
  (boxes, grids). Coordinates are rounded to 4 decimals.
