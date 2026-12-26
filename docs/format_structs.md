# `.bin` (LGMD) record structures

Field-by-field reference for the structures that `addon/dark_bin/writer.py` writes and
`addon/dark_bin/binreader.py` reads. Byte offsets are from the start of each record. All values
are little-endian. File-level layout, limits and runtime semantics: `docs/research/format.md`.

Provenance: the field names and groupings follow the C struct comments in the WIP branch
(`origin/Developement---No-PIL`: `DarkBinImportExport/io_scene_dark_bin.py` lines 1336-1478,
1546-1562, 2028-2055, and `DarkBinImportExport/testing/Object structure.txt`, marked "Part of
MDS.h"). Those comments look like they come from an LGS header, so they are **not copied here**;
this file restates them as tables, and every offset and width is checked against our own pack and
unpack code (all 47 fixtures round-trip through `binreader.py`). Field meanings marked *(WIP)*
come only from those comments and are not confirmed by us.

Types: `u8/u16/u32` unsigned, `i16/i32` signed, `f32` float, `vec3` = 3 × f32 (12 bytes),
`sphere` = vec3 centre + f32 radius (16 bytes).

## Header `mds_model` (132 bytes in v4; v3 ends after `mod_size`, at 110)

| Off | Type | Field | Notes |
|---|---|---|---|
| 0 | char[4] | id | `"LGMD"` (`"LGMM"` is the AI mesh format, not supported) |
| 4 | u32 | ver | 3 (Thief 1) or 4; the writer writes 4 |
| 8 | char[8] | name | the writer uses the root subobject's name |
| 16 | f32 | radius | bounding sphere radius, model centred at 0 |
| 20 | f32 | max_pgon_radius | largest polygon radius (half the largest vertex-to-vertex distance) |
| 24 | vec3 | bmax | bounding box maximum |
| 36 | vec3 | bmin | bounding box minimum |
| 48 | vec3 | pcen | centre relative to the parent; the writer writes 0 |
| 60 | u16 | pgons | polygon count |
| 62 | u16 | verts | vertex count |
| 64 | u16 | parms | highest joint (parameter) id; the writer writes `subobjects - 1` |
| 66 | u8 | mats | material count (at least 1) |
| 67 | u8 | vcalls | 0 |
| 68 | u8 | vhots | vhot count |
| 69 | u8 | subobjs | subobject count |
| 70 | u32 × 9 | subobj_off, mat_off, uv_off, vhot_off, point_off, light_off, norm_off, pgon_off, node_off | section offsets from the file start |
| 106 | u32 | mod_size | file size |
| 110 | u32 | mat_flags | v4: bit 0 translucency used, bit 1 self-illumination used |
| 114 | u32 | amat_off | v4: offset of the aux material table |
| 118 | u32 | amat_size | v4: bytes per aux material record (8 or 16) |
| 122 | u32 | mesh_off | v4: the writer writes `mod_size` *(meaning unknown)* |
| 126 | u32 | submeshlist_off | v4: 0 *(meaning unknown)* |
| 130 | u16 | meshes | v4: 0 *(meaning unknown)* |

Some v4 files end the header early (WIP note); `binreader.py` reads the v4 fields only if they
fit before the first section.

## Subobject `mds_subobj` (93 bytes)

| Off | Type | Field | Notes |
|---|---|---|---|
| 0 | char[8] | name | |
| 8 | u8 | type | 0 none, 1 rotating, 2 sliding |
| 9 | i32 | parm | joint id driving the motion, -1 none; several subobjects may share one *(WIP)* |
| 13 | f32 | min_range | motion limit (radians or units) |
| 17 | f32 | max_range | motion limit |
| 21 | f32 × 12 | trans | 3 × 3 rotation stored column by column, then the translation; applied after the motion. The writer stores 0s for the root. |
| 69 | i16 | child | first child subobject, -1 none. main's exporter points at the *last* child added. |
| 71 | i16 | next | next sibling, -1 none (main: the sibling added before this one) |
| 73 | u16 × 2 | vhot_start, vhot_num | range in the vhot table |
| 77 | u16 × 2 | point_start, point_num | range in the vertex table |
| 81 | u16 × 2 | light_start, light_num | range in the light table |
| 85 | u16 × 2 | norm_start, norm_num | range in the normal table |
| 89 | u16 × 2 | node_start, node_num | byte offset of the subobject's first node in the node chunk; node count *(WIP: informational)* |

## Material `mds_mat` (26 bytes) and aux material (8 or 16 bytes)

| Off | Type | Field | Notes |
|---|---|---|---|
| 0 | char[16] | name | texture name (the writer: image or material name) |
| 16 | u8 | type | 0 texture map, 1 virtual colour |
| 17 | u8 | num | slot number; polygons refer to it |
| 18 | u32 | handle | texture handle or ARGB colour; the writer writes 0 |
| 22 | u32 | uv / ipal | union: f32 texels per unit (for mipmapping) or u32 inverse-palette index; the writer writes 0 |

Aux record (v4, `amat_size` bytes each, same order as the materials): `trans` f32, `illum` f32,
and with 16 bytes also two f32 maximum texel sizes (u, v). Semantics of `trans`: see
`docs/research/format.md` §2.4 (unresolved).

## Small tables

| Table | Record | Size |
|---|---|---|
| UVs | u f32, v f32 | 8 |
| vhots | id u32, position vec3 | 16 |
| vertices | vec3 | 12 |
| normals | vec3 (shared by polygons and split nodes) | 12 |
| lights `mds_light` | mat u16 (material index), point u16 (vertex index), norm u32 (packed vertex normal) | 8 |

Packed light normal: three 10-bit two's-complement fixed-point values with 8 fraction bits,
x in bits 22-31, y in bits 12-21, z in bits 2-11 (bits 0-1 unused). Decode one component as
`((norm >> shift) & 0x3FF)`, sign-extend from 10 bits, divide by 256
(`shift` = 22, 12, 2). Encoder: `writer.pack_light`.

## Polygon `mds_pgon` (12 + 2n·k bytes, + 1 in v4)

| Off | Type | Field | Notes |
|---|---|---|---|
| 0 | u16 | index | absolute polygon index (the writer: 0..N-1 in file order) |
| 2 | u16 | data | texture-mapped: material slot; solid: colour / palette index |
| 4 | u8 | type | bit field, below |
| 5 | u8 | num | vertex count n |
| 6 | u16 | norm | normal index (object space) |
| 8 | f32 | d | plane constant for `norm`; the writer uses `d = -(n · centroid)` |
| 12 | u16 × n | verts | vertex indices (engine winding = reverse of Blender's) |
| 12+2n | u16 × n | lights | light indices |
| 12+4n | u16 × n | uvs | UV indices, only if the primitive is texture-mapped |
| end | u8 | mat | v4 only: material index (for the aux table) |

`type` bits: `0x07` primitive (0 none, 1 solid, 2 wire, 3 texture map); `0x18` lit by vertex
normals; `0x60` colour mode (`0x20` palette, `0x40` vertex colour). main writes `0x1B`
(texture map, lit). Size: v4 texture-mapped `13 + 6n`, v4 otherwise `13 + 4n`.

## Nodes

Node type ids: 0 raw, 1 split, 2 call, 3 vcall, 4 subobject. Node links are u16 byte offsets
from `node_off`; polygon lists are u16 byte offsets from `pgon_off`.

| Node | Layout (offset: field) | Size |
|---|---|---|
| raw `mds_node_raw` | 0 type, 1 sphere, 17 num u16, 19 polys u16[num] | 19 + 2·num |
| split `mds_node_split` | 0 type, 1 sphere, 17 pgons_before u16, 19 norm u16 (normal index of the plane), 21 d f32, 25 node_behind u16, 27 node_front u16, 29 pgons_after u16, 31 polys u16[before + after] | 31 + 2·(before + after) |
| call `mds_node_call` | 0 type, 1 sphere, 17 pgons_before u16, 19 node_call u16, 21 pgons_after u16, 23 polys u16[before + after] | 23 + 2·(before + after) |
| vcall `mds_node_vcall` | 0 type, 1 sphere, 17 index u16 (vcall index) | 19 |
| subobject `mds_node_subobj` | 0 type, 1 index u16 (subobject started here; the next node follows directly) | 3 |

*(WIP)* names: split = polygons drawn before the split, then the two sides, then the polygons
after; call = polygons before, the called node, polygons after. Which side of a split is drawn
first, and the sign convention of `d`, are open (`docs/research/format.md` §3).
