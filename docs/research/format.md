# B1: Dark Engine static model (`.bin`, "LGMD") — format and rendering research

Scope: Thief 2 / DromEd object models (LGMD v4; v3 = Thief 1 read-only), NewDark 1.19–1.28, original LGS engine where relevant.
Purpose: format-side specification for the BSP core (session C).

## Confidence tags and source keys

| Tag | Meaning |
|---|---|
| **[C]** | Confirmed by code (pack/unpack code in this repo or in an independent open-source reader) |
| **[S]** | Stated by a credible source I read directly |
| **[SS]** | Search-engine summary of a TTLG post. ttlg.com and web.archive.org refuse automated fetches, so I could not read the page itself. Treat these as leads, not quotes. |
| **[I]** | Inferred by me from the above |

| Key | Source |
|---|---|
| `main:F:L` | `git show main:io_scene_dark_bin.py`, line L (nemyax 0.4 lineage, Daraan fork 0.5.7) |
| `dev:F:L` | `git show origin/Developement---No-PIL:DarkBinImportExport/<F>`, line L |
| KCT | KCTools `KeepersCompound.Formats/Model/ModelFileParser.cs`, https://github.com/JarrodDoyle/KCTools (MIT), an independent reader/writer |
| OPDE | openDarkEngine `src/base/loaders/ManualBinFileLoader.cpp` and `BinFormat.h`, https://github.com/volca02/openDarkEngine (GPL-2.0) |
| RS | RSoul82 Blender-NewDark-Toolkit, https://codefloe.com/RSoul82/Blender-NewDark-Toolkit (files `__init__.py`, `export_bin.py`, `README.md`, `LICENSE`) |
| NY | nemyax wiki: https://sourceforge.net/p/blenderbitsbobs/wiki/Dark%20Engine%20model%20importer-exporter/ |
| SB | Sean Barrett, "The 3D Software Rendering Technology of 1998's Thief": https://nothings.org/gamedev/thief_rendering.html |
| T143886 | TTLG "Dromed limits 2014": https://www.ttlg.com/forums/showthread.php?t=143886 (page 2) |
| T140164 | TTLG "New Dark Tutorials On-Line": https://www.ttlg.com/forums/showthread.php?t=140164 |
| T14576 | TTLG "i need some help with Bsp.exe": https://www.ttlg.com/forums/showthread.php?t=14576 |
| DX | Dark Exporter docs: https://sites.google.com/site/tgtdpng/dark-exporter-obsolete/configuration |

Leaked LGS source: I did not open it. The repo's WIP branch already contains C-struct comments (`dev:io_scene_dark_bin.py:1336-1478, 1546-1562, 2028-2055`; `dev:testing/Object structure.txt`). Their wording looks like it comes from an LGS header (`mds.h`). I do not reproduce them here. The tables below give only field offsets and widths. Every field is cross-checked against independent pack/unpack code (main exporter, KCT, OPDE).

---

## 1. Summary: limits

All multi-byte values are little-endian. "Hard" means a field-width overflow, i.e. a corrupt file.

| What | Limit | Where it comes from | Conf. |
|---|---|---|---|
| **Polygon start offset inside the polygon chunk** | **≤ 65535**: every polygon referenced by a node must *start* at byte ≤ 65535 of the pgon chunk | Node polygon lists are `ushort` byte offsets relative to `pgon_off`. The exporter packs each start with `<H` (`main:...:785`), and a `struct.error` there means "too many polygons" (`main:...:1622-1631`). OPDE resolves them as `offset_pgons + polys[n]` (OPDE `ManualBinFileLoader.cpp:985-989`). | [C] |
| ⇒ textured triangles (31 B each) | **2115** max (start offsets 0…65534). Forum figure: 2114. | 65535 / 31 = 2114.03, so indices 0..2114 fit. nemyax on TTLG gave "max 2114 UV-mapped triangles" and "can't have a face chunk exceeding 65535 bytes plus one face entry" (T143886) [SS]. | [C]/[SS] |
| ⇒ textured quads (37 B each) | **1772** max | 65535 / 37 = 1771.2, so indices 0..1771 | [C] |
| Polygon chunk total size | ≤ 65535 + size of last record (≤ 65535 + 13 + 6·255) | Follows from the start-offset rule. The WIP's `check_poly_count` is stricter: total ≤ 0xFFFF (`dev:io_scene_dark_bin.py:2303-2328`). | [I] |
| **Recommended budget for the core** | **Σ record sizes ≤ 65535** (conservative, total bytes) | Avoids the off-by-one-record question. It costs at most one polygon. | [I] |
| Node-chunk offsets | **≤ 65535**: any node that is the *target* of `node_behind`, `node_front`, `node_call` or subobj `node_start` must start at byte ≤ 65535 of the node chunk | These fields are `ushort` (`main:...:1053-1061`, `946`; KCT reads `BspNodeStartIndex` as UInt16). OPDE reads them as *signed* `short` (OPDE `BinFormat.h:442-443`, `363-364`), so files with offsets above 32767 may break OPDE, but not necessarily the engine. | [C] width, [I] engine effect |
| ⇒ split-node budget | about 1985 one-polygon split nodes (31 + 2 B each) fill 65535 B. A typical tree uses far fewer nodes than polygons. | arithmetic | [I] |
| Polygon count (header `pgons`) | ≤ 65535 (`ushort`); the byte rule binds first | `main:...:1085-1088`; KCT | [C] |
| Polygon `index` field | `ushort`, must be < header `pgons` (exporter writes 0..N-1 sequentially; KCT writes `pgons = max(index)+1`) | `main:...:1536,1547`; KCT `Write` | [C] width, [I] "< pgons" |
| Vertices (header `verts`, all vertex indices) | ≤ 65535 (`ushort`) | `main:...:1086`, `1477` | [C] |
| Vertices per polygon | ≤ 255 (`ubyte num`) | `main:...:1547` | [C] |
| Face normals (12 B each) | ≤ 65535 (index `ushort`) | `main:...:1540,1547` | [C] |
| Light entries ("vertex normals", 8 B each) | ≤ 65535 (index `ushort`) | `main:...:1509` | [C] |
| UVs (8 B each) | ≤ 65535 (index `ushort`). No count in the header; derived from offsets. | `main:...:1512`; KCT | [C] |
| Materials | ≤ 255 (`ubyte` header count, `ubyte` slot, `ubyte` v4 per-polygon material) | `main:...:1089-1090, 1142, 1548` | [C] |
| Subobjects | ≤ 255 (`ubyte` header count) | `main:...:1093` | [C] |
| VHots | ≤ 255 (`ubyte` header count) | `main:...:1092` | [C] |
| Per-subobject ranges (`point_start/num`, `light_*`, `norm_*`, `vhot_*`, `node_start/num`) | `ushort` each | `main:...:937-947` | [C] |
| Section offsets in the header, file size | `uint32`: no practical limit | `main:...:1094-1109` | [C] |
| NewDark-specific polygon caps | None found. Forum folklore (≈1200, 1800, 2000 polys) is explained by the byte rule. The 2014 thread says "the limit … does not appear to be for the number of polys itself but … something that relates somehow to polys" (T143886). | [SS] |

**Cost of one BSP cut** [I, from the record formula below]: splitting a convex n-gon on a plane yields two convex polygons with n₁ + n₂ = n + 2 vertices (or n + 1 or n if the plane passes through existing vertices). That adds one record: **+13 + 6·(n₁+n₂−n) = +25…+37 B**, or **+37 B** in the common case, whatever n is. Also +2 B in the node list, plus new vertices (12 B), lights (8 B) and UVs (8 B) in chunks that have no 16-bit byte limit. **Never triangulate split results.** An n-gon costs 13 + 6n, so a quad (37 B) is much cheaper than 2 triangles (62 B). The engine stores n-gons natively ([C] `num` field; BSP.exe merges triangles: RS `README.md:45`).

---

## 2. Byte layout

### 2.1 File order as written by the exporter

`header(132) | subobjs | mats | mats_aux | uvs | vhots | verts | lights | normals | pgons | nodes`. Source: `main:...:1146-1196`. The readers use the header offsets, so the order is conventional [C].

### 2.2 Header (v4, 132 bytes as written; v3 ends after `mod_size` at byte 110)

| Off | Size | Field | Notes |
|---|---|---|---|
| 0 | 4 | id `"LGMD"` | |
| 4 | 4 | version (u32) | exporter writes 4 |
| 8 | 8 | name (char[8]) | |
| 16 | 4 | radius (f32) | bounding sphere radius |
| 20 | 4 | max polygon radius (f32) | |
| 24 | 12 | bbox max (3×f32) | |
| 36 | 12 | bbox min (3×f32) | |
| 48 | 12 | centre relative to parent (3×f32) | exporter writes 0 |
| 60 | 2 | pgons (u16) | |
| 62 | 2 | verts (u16) | |
| 64 | 2 | parms (u16) | max joint/parm id; exporter writes `num_subobjs−1` |
| 66 | 1 | mats (u8) | exporter writes at least 1 |
| 67 | 1 | vcalls (u8) | 0 |
| 68 | 1 | vhots (u8) | |
| 69 | 1 | subobjs (u8) | |
| 70 | 4×9 | subobj, mat, uv, vhot, point(vert), light, norm, pgon, node offsets (u32) | relative to file start |
| 106 | 4 | mod_size (u32) | |
| 110 | 4 | mat_flags (u32) | bit0 = translucency used, bit1 = self-illum used |
| 114 | 4 | amat_off (u32) | aux material table |
| 118 | 4 | amat_size (u32) | 8 (trans, illum) or 16 (+ max texel u, v) |
| 122 | 4 | mesh_off (u32) | exporter writes = mod_size. 295 of 418 public fan-mission v4 files end the header before this field |
| 126 | 4 | submeshlist_off (u32) | 0 |
| 130 | 2 | meshes (u16) | 0 |

Sources: `main:...:1073-1110` [C]; parse `main:...:252-264` [C]; KCT (mat_flags bits 0x1 / 0x2) [C]; `dev:testing/BinNodeExtractor.py:1046-1059` (notes that v4 files vary in where they end) [C].

### 2.3 Subobject (93 bytes)

name char[8] · type u8 (0 none, 1 rotate, 2 slide) · parm i32 (joint id, −1 = none) · min f32 · max f32 · transform 12×f32 (3×3 rotation stored column-wise, then translation) · child i16 · next i16 · vhot_start, vhot_num, point_start, point_num, light_start, light_num, norm_start, norm_num, node_start, node_num (10×u16).
Sources: `main:...:916-947` and `71-75`, KCT [C].
Implication for the core [I]: vertices, lights and normals are stored per subobject in contiguous ranges. Vertices created by a split must go into the owning subobject's range, and later subobjects' `*_start` values shift.

### 2.4 Material (26 bytes) and aux material (8 or 16 bytes)

- Material: name char[16] · type u8 (0 = texture, 1 = colour) · slot u8 · handle/ARGB u32 · uv-scale f32 / ipal u32 (union). `main:...:1138-1144`, `103-111`; KCT [C].
- Aux material (v4, `amat_size` = 8 or 16): trans f32 · illum f32 [· max texel u, v f32]. KCT; `dev:testing/BinNodeExtractor.py:175-181` [C].
- **Conflict on `trans` semantics.** OPDE uses alpha = 1 − trans when `mat_flags & 1` and trans > 0 (OPDE `ManualBinFileLoader.cpp:1244, 1296-1297`). RS exposes "0 = opaque, 100 = transparent" (`README.md:80`). The fork exporter writes Blender alpha into this field, with the comment "Alpha = 1 is fully visible, as is alpha = 0!" (`main:...:874-878`). One reading fits all three [I]: 0 means "no translucency", and the engine ignores or special-cases 1.0. **Unverified.** See §8.

### 2.5 Vertices, UVs, normals, lights, vhots

| Section | Record | Index width | Source |
|---|---|---|---|
| vertices | 3×f32 = 12 B | u16 | `main:...:136-146, 1470` [C] |
| UVs | 2×f32 = 8 B | u16 | `main:...:148-157, 1511` [C] |
| face normals | 3×f32 = 12 B (deduplicated, shared by polygons **and split nodes**) | u16 | `main:...:1528-1534`; KCT [C] |
| lights ("vertex normals") | mat u16 · vertex u16 · packed normal u32 (3×10-bit fixed point, 1 sign + 1 int + 8 frac) = 8 B | u16 | `main:...:1063-1071, 1484-1498`; KCT decode [C] |
| vhots | id u32 · 3×f32 = 16 B | — | `main:...:127-134` [C] |

### 2.6 Polygon record (`pgon`)

| Off | Size | Field |
|---|---|---|
| 0 | 2 | index (u16): absolute polygon index |
| 2 | 2 | data (u16): material slot for textured polygons; palette/colour for solid ones |
| 4 | 1 | type (u8): bits 0-2 primitive (0 none, 1 solid, 2 wire, 3 texture-mapped); bits 3-4 (0x18) "lit by vertex normals" (Gouraud); bits 5-6 colour mode (0x20 palette, 0x40 vcolour). Exporter writes **0x1B** (textured + lit). |
| 5 | 1 | num (u8): vertex count n |
| 6 | 2 | norm (u16): face-normal index |
| 8 | 4 | d (f32): plane constant. Exporter: d = −(n · centroid), i.e. plane **n·p + d = 0** |
| 12 | 2n | vertex indices |
| 12+2n | 2n | light indices |
| 12+4n | 2n | UV indices (**only if primitive = 3**) |
| end | 1 | material index (u8), **v4 only** |

**Record size = 12 + 4n + (textured ? 2n : 0) + (v4 ? 1 : 0)**. For v4 textured that is **13 + 6n** (triangle 31, quad 37); for v4 untextured, 13 + 4n.
Sources: `main:...:1535-1548` (writer), `main:...:159-184` (reader, "garbage = 9 + version"), `dev:testing/BinNodeExtractor.py:22-34, 225-260`, KCT [C]. Type bit names: KCT and `dev:io_scene_dark_bin.py:2028-2039` [C].
Winding [C]: the exporter reverses Blender's loop order (`main:...:1542`, "flip normal") but stores Blender's face normal. So engine winding is the reverse of Blender's CCW. Polygons are single-sided. Double-sided materials are emulated by duplicating polygons (RS `README.md:82`; WIP "DBL" doubling, `dev:io_scene_dark_bin.py:2316-2318`) [C]/[S].

### 2.7 Node chunk

All offsets inside nodes are byte offsets from `node_off` (the start of the node chunk), u16. `polys[]` entries are byte offsets from `pgon_off`, u16. Node sphere = centre 3×f32 + radius f32 (16 B).

| Type | Id | Layout (byte offsets) | Size |
|---|---|---|---|
| raw | 0 | 0 type · 1 sphere · 17 num u16 · 19 polys[num] | **19 + 2·num** |
| split | 1 | 0 type · 1 sphere · 17 pgons_before u16 · 19 norm u16 (normal index) · 21 d f32 · 25 node_behind u16 · 27 node_front u16 · 29 pgons_after u16 · 31 polys[before+after] | **31 + 2·(before+after)** |
| call | 2 | 0 type · 1 sphere · 17 pgons_before u16 · 19 node_call u16 · 21 pgons_after u16 · 23 polys[before+after] | **23 + 2·(before+after)** |
| vcall | 3 | 0 type · 1 sphere · 17 index u16 (vcall index) | **19** |
| subobj | 4 | 0 type · 1 subobj index u16 | **3** |

Sources: writers `main:...:1050-1061`, size precalc `main:...:1041-1048`, readers `main:...:186-235` and `dev:testing/BinNodeExtractor.py:264-330`, OPDE `ManualBinFileLoader.cpp:932-970` [C]. (OPDE calls type 4 "HDR" and treats its two trailing bytes as unknown fields. Our code uses them as the subobject index.)

How the existing exporter uses nodes [C] (`main:...:776-831`):
- Per subobject it writes `subobj(i)` followed by exactly one node. The subobj header's `node_start` points at the `subobj` node, and `node_num` = 1, or the number of children − 1.
- No children: a **raw** node holding all of the subobject's polygons, *in stored order*.
- 1 child: a **call** node with `pgons_before` = all polygons, `node_call` = the child's subobj node, `pgons_after` = 0.
- ≥2 children: a chain of **split** nodes with norm = 0 and d = 0 (a dummy plane, used only as a fork to reach each child's subobj node). The first holds all polygons as `pgons_before`.
- **The existing "BSP" sort option never writes real split nodes.** `do_bsp` cuts polygons with `bmesh.ops.bisect_plane` (dist = 0.05) and then emits one *static* order into a raw node (`main:...:1706-1765`). One static order cannot be right from every viewpoint unless the geometry allows it, which explains NY's "acceptable results only on simple geometry" [S]. The WIP branch started emitting real split trees (`dev:testing/Nodes.py:207-253, 317-465`; `dev:io_scene_dark_bin.py:940-1138`, behind a `g_NewNodes` flag). It is unfinished and unverified in game.

---

## 3. Node semantics (runtime)

What is established:
- **raw**: its polygons are a list of references. The engine draws them in list order. I found no evidence of any intra-node sorting. [I], strongly suggested by NY "depends on the order that polygons are listed in the model file" [S] and by the existing exporter relying on it.
- **subobj**: starts subobject *i* (selects its transform) and continues with the node that physically follows it (+3 bytes). [C] for structure (`main:...:792`, OPDE), [I] for runtime.
- **call**: draws `pgons_before` polygons, then the subtree at `node_call`, then `pgons_after` polygons. [I] from field names ("render before/after call"). Exercised by the exporter with after = 0, and it works in practice.
- **split**: plane = (`normals[norm]`, `d`) in the current subobject's space. It draws `pgons_before` polygons, then the two children `node_behind` and `node_front` in a viewpoint-dependent order, then `pgons_after` polygons. [I] from field names. Original LGS objects were "sorted using a BSP tree" (SB) [S].

**Update 2026-12-28:** files built with the original `BSP.exe` agree with 1, answer 2 (n·p + d = 0, no reversal) and 3 (same direction: *behind* child, opposite: *front* child), and never hold an empty child (4). Its node spheres are tight per subtree (5). See [bsp-exe.md](bsp-exe.md). This is what LGS wrote; how the engine reads it is still not tested.

Unverified in the engine, and needed for the core's order checker:
1. **Which child is drawn first.** For a painter's-algorithm engine (the original had no z-buffer; SB [S]), the child on the far side of the plane must be drawn first: camera in front ⇒ `node_behind` first, then `node_front`. [I], not confirmed.
2. **Sign convention of the plane test.** Polygons use n·p + d = 0 with d = −n·c [C]. The WIP author noted "split planes seem to be packed with −d / normal reversed" (`dev:io_scene_dark_bin.py:1281-1292`; `dev:testing/Nodes.py:242-244`). Not resolved. The WIP's `NodeMaker` also puts the split polygon itself into the *behind* child (`dev:testing/Nodes.py:414-425`).
3. **On-plane polygons.** No source shows where BSP.exe puts them. A layout that is safe under (1) [I]:
   - polygons facing +n (visible only from the front) go first in the front child;
   - polygons facing −n go first in the back child;
   - polygons that conflict with nothing (they never overlap anything from any view where both are front-facing) can go in `pgons_before`/`pgons_after` anywhere.
4. **Empty child encoding.** Unknown. Candidates: point at an empty raw node (19 B), or a sentinel offset. The WIP used `SubobjectNode` placeholders. An empty raw node is the safe choice [I].
5. **Purpose of the node sphere.** Probably culling or a quick plane-side test. The exporter writes the subobject's bounding sphere in every node [C], so a loose sphere is tolerated [I].
6. **vcall**: calls an attached "virtual" model by index. Exporters write `vcalls = 0`. Not needed.

A useful property for minimal cuts [S]: SB says LGS's object BSP (by James Fleming) reduced the number of BSP decisions "based on the fact that single-sided polygons often couldn't occlude each other from any angle". So two polygons need ordering only if some viewpoint sees both front faces overlapping. This is exactly the conflict relation the WIP's `LookUpMatrix` tried to compute (`dev:testing/Nodes.py:63-81`).

---

## 4. Rendering model

### 4.1 Original LGS engine (Thief 1/Gold software renderer)

- Thief "didn't use a z-buffer". World and objects are drawn back-to-front (painter's algorithm), interleaved per cell. Objects spanning cells are split per cell with clip planes. Object polygons are BSP-sorted (SB) [S].
- Consequence: in the original software renderer, **every** polygon order matters, opaque ones included. BSP order is the only hidden-surface removal inside an object [I from S].
- Thief 2 / SS2 shipped hardware-only (NewDark "is based on the T2 source so it doesn't have a software renderer either", TTLG thread t=147461 [SS]). Whether the original T2 Direct3D path z-buffered objects is **unknown**.

### 4.2 NewDark (1.19+)

- **Object-level order** [SS, T140164]: first opaque objects (those without `Renderer → Transparency (alpha)`) "in undetermined order", then transparent objects "sorted by viewing distance". The NewDark `Renderer → Render Order` property adds steps and an option to "render the object without updating the z-buffer". Drawing opaque objects in an undetermined order is only correct with depth testing, which supports a z-buffered object pass [I].
- `cam_ext.cfg dark_zcomp_arm` makes the player arm/weapon use the z-buffer (SS2/NewDark configurator, https://www.systemshock.org/index.php?topic=6038.0 [SS]). So depth compare exists in the NewDark object path [I].
- `Renderer → Z-Bias` property / `set_obj_zbias` command exist (thief.fandom DromEd/Properties [SS]), which again implies depth testing on objects [I].
- Practitioner evidence [S]: RS's BSP.exe option tooltip says "0: Cleanest model, **opaque/alpha keyed materials only**, 3: Messy triangles, but **required for transparent materials**" (RS `__init__.py:406`). DX says level 1 "can produce reduced number of splits and polygons" but causes problems with double-sided/transparent surfaces and recommends 3. NewDark users get correct opaque models with the least-splitting BSP setting.
- Within an object, translucent material polygons blend with what is already in the colour buffer. Whether they **write depth** in NewDark is unknown.
- Sources of "transparent" for a polygon [C]/[S]:
  1. Material aux `trans` > 0 with `mat_flags & 1` (OPDE, KCT).
  2. Object-level `Transparency (alpha)` property in DromEd. This makes **all** polygons of the object blend.
  3. Texture alpha: `t_`-prefixed palettized textures with colour 0 keyed out (Totality guide [SS]), PNG/DDS alpha in NewDark. Colour-keyed / alpha-tested texels are "opaque-like" (RS groups them with opaque). Smooth PNG alpha behaves like translucency [I].

---

## 5. Hypothesis verdict

**Update 2026-12-29:** answered in DromEd (NewDark 1.27) for objects without the Transparency property. The hypothesis holds if
"transparent" includes every texture with a texel of alpha 1 to 254: [What DromEd showed](../dev/dromed-findings.md).
The text below is the state before that test.

> "Only transparent faces (and whatever must be ordered against them) need strict BSP ordering; opaque faces are handled by the z-buffer."

**Verdict: plausible for NewDark, false for the original software engine, and not confirmed for either.**

For (NewDark):
- The default object pass draws opaque objects in an undetermined order, and a "no z-buffer update" option exists (T140164 [SS]). `dark_zcomp_arm` and Z-Bias exist [SS]. This all implies depth-tested object rendering.
- RS and DX: minimal-split BSP is fine for opaque and alpha-keyed models but not for transparent ones [S].
- Independent GPU readers (OPDE, KCT) render opaque LGMD models correctly with only a z-buffer [C, but these are not the engine].

Against / caveats:
- In the original renderer there is no z-buffer (SB [S]), so opaque order matters too. If T1/Gold software rendering is in scope, the hypothesis fails.
- "Whatever must be ordered against them" is not small. Within one draw stream, every opaque polygon that can be seen *through* a translucent polygon must be drawn *before* it:
  - If translucent polygons write depth, an opaque polygon behind them drawn later is depth-rejected, which leaves a hole showing the world behind.
  - If they don't write depth, an opaque polygon behind them drawn later overwrites them.
  - Either way the order is opaque-behind before translucent-in-front.
- Object-level `Transparency (alpha)` makes every polygon translucent. Then all polygons need BSP order, and the hypothesis does not apply.

**Practical consequence for the core** [I]: emit, per subobject:

```
subobj(i) → split/call node with pgons_before = ALL opaque + alpha-keyed polys (any order)
            → BSP tree containing only translucent polys
```

- The opaque set needs no cuts at all.
- BSP planes are chosen among translucent polygons, but *only translucent polygons are cut*.
- This is correct in NewDark if two things hold: (a) opaque polygons are depth-tested and write depth, and (b) the split traversal is far-child-first.
- It is never worse than a full BSP for byte budget.
- If (a) is false, the fallback is a full BSP over all polygons, i.e. the original-engine requirement.

**DromEd tests to confirm** (each a tiny model, viewed from both sides):
1. **Opaque depth.** Two overlapping opaque quads stored in the "wrong" order in one raw node. If the front one always wins from both sides, the object pass is z-buffered.
2. **Translucent before opaque.** In one raw node, list a translucent quad (material trans 0.5) *before* an opaque quad behind it. A hole or overwrite shows the failure mode. Then list the opaque quad first, which should be correct. Also tells whether translucent polygons write depth.
3. **Split traversal and sign.** A split node with two translucent quads, one in each child, plane between them. Swap `node_behind`/`node_front`, and flip the sign of d, to find which convention draws far-first.
4. **Empty child.** A split node with one child an empty raw node (num = 0). It should load without crashing.
5. **Limit probe.** A model whose last polygon starts at exactly byte 65535 (pad with polygons of chosen sizes). It should load; one more polygon fails at export.
6. **`trans` semantics.** trans = 0.0, 0.5 and 1.0 with `mat_flags` bit 0 set, to settle §2.4.
7. Repeat 1–3 with the object-level `Transparency (alpha)` property set.

---

## 6. BSP.exe (LGS `.e` → `.bin` converter)

**Superseded 2026-12-28** by the analysis of the program itself, [bsp-exe.md](bsp-exe.md). In particular `-l1` to `-l3` give identical files. The text below is what public sources say.

- **Pipeline** [S]: 3DS → `n3ds2e` → `.e` (text) → `bsp.exe` → `.bin` (DX workflow page; Totality guide). RS writes `.e` and invokes, verbatim from RS `export_bin.py:247-263`:
  `BSP.exe <in.e> <out.bin> [-ep<coplanar>] -l<opt 0..3> -V [-o] -M<cos(smooth angle)> <extra>`
- **Options known** [SS T14576 help text; S RS/DX]:
  - `-ep` coplanar limit (RS default 1.0; "other values may lead to small gaps or vertices merged", RS `README.md:47`);
  - `-el` colinear limit; `-ee` epsilon; `-ev` vertex epsilon;
  - `-es`, `-et` (`-es` "shrinks subobjects", Totality);
  - `-V` verbose;
  - `-M` smoothing-group threshold (default −0.5 = 120°);
  - `-o` centre on centroid, or bias an axis to max/min;
  - `-s<scale>` scale;
  - `-w@` renders the whole object as wireframe (RS `README.md`);
  - `-l<0..3>` "BSP optimization": RS `__init__.py:406` "0: Cleanest model, opaque/alpha keyed materials only, 3: Messy triangles, but required for transparent materials"; RS README "affects how BSP tries to merge triangles or split them when they intersect"; DX default 3, level 1 = fewer splits and polygons but rendering problems with double-sided/transparent surfaces. Running BSP.exe without arguments prints the full list (RS README).
- **Behaviour** [I]: it merges coplanar triangles into n-gons (coplanar/colinear limits), builds a real split tree, and splits polygons that straddle planes. At the "clean" levels it apparently avoids splits or sorting that only transparency needs. No public description of its plane-selection heuristic was found.
- **Baseline value**: BSP.exe output files would settle open items §3 (1)–(4) by reading their split nodes (d sign, on-plane placement, empty children). That needs a BSP.exe-produced `.bin` from a stock model. **None are at hand.** Stock `obj.crf` models from a Thief 2 install also contain LGS-built trees and are the best reference corpus.

---

## 7. Licences

| Project | Licence | Evidence | Conf. |
|---|---|---|---|
| nemyax, "Bits and bobs for Blender" (`io_scene_dark_bin.py`) | **Public Domain** (SourceForge project licence field). The script itself has no licence header (`main:io_scene_dark_bin.py:1-12` holds only `bl_info`, author nemyax). | https://sourceforge.net/projects/blenderbitsbobs/ | [S] |
| This repo (Daraan fork) | MIT (2020) | `main:LICENSE` | [C] |
| RSoul82 Blender-NewDark-Toolkit | **GPL-3.0**: `LICENSE` is "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007". It moved from GitHub (repo there is now a README stub) to CodeFloe. It bundles `convert.exe` with a separate `convert-copyright.txt`. Upstreams are Telliamed's toolkit and Elendir's Dark Exporter 2 (`README.md:4`); I did not check their licences. | RS `LICENSE`; https://github.com/RSoul82/Blender-NewDark-Toolkit | [C] |
| KCTools | MIT | GitHub API licence field | [C] |
| openDarkEngine | GPL-2.0 | GitHub API licence field | [C] |
| LoadGameMesh (C reader) | MIT (per f3d issue #3683; not checked myself) | https://github.com/f3d-app/f3d/issues/3683 | [SS-level] |

Implication [I]: reading format facts from GPL code is fine. Copying RS or OPDE code into an MIT project is not. KCTools (MIT) and our own MIT/PD lineage are the clean references.

---

## 8. Open questions / unverified

Items 1, 3 and 8: `BSP.exe` output now shows what LGS wrote ([bsp-exe.md](bsp-exe.md)). The engine test is still open.

1. **Split traversal order and the d sign convention** (§3 items 1–2). Blocks the order checker. Resolve with DromEd test 3, or by reading split nodes in a BSP.exe/stock `.bin`.
2. **Do translucent polygons write depth? Are opaque object polygons depth-tested in NewDark?** (DromEd tests 1–2). Decides whether "opaque first, BSP over translucent only" holds.
3. **On-plane polygon placement and empty-child encoding** in LGS-built trees (tests 3–4, or a stock `.bin`).
4. **Exact last-polygon rule**: start ≤ 65535 [C, exporter and readers] vs nemyax's "2114 triangles" (one fewer) [SS]. The engine side is not verified. Use the conservative Σ ≤ 65535 budget.
5. **Aux `trans` semantics** (0 vs 1.0; §2.4). Which values make a material count as "translucent" for the core's classification.
6. **Original T2 Direct3D object path**: z-buffered or pure painter's? Matters only if original (non-NewDark) T2 is a target.
7. **Ordering across subobjects**: subobjects move, so their relative order is decided by the dummy split/call chain (`main:...:796-826`) and is static per parent. Translucent polygons in different subobjects cannot be BSP-ordered against each other by plane geometry fixed at export [I]. Moving subobjects with translucency need their own handling.
8. **The node sphere's runtime use** and whether a tight per-node sphere is required.
9. **Whether the polygon `index` must be < header `pgons` and unique** (likely, if the engine uses per-polygon arrays) [I].
10. All TTLG-derived facts ([SS]) were seen only through search summaries (ttlg.com returns 403 to automated fetches). Re-read T143886 p.2, T140164 and T14576 in a browser before relying on exact wording.
