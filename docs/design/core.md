# C: Rust BSP core — design (gate 3)

Status: design, approved by the user on 2026-12-24; implementation follows the milestones of
section 9. The user's answers to the open questions are
worked in (section 11). Session D's contract questions are answered in 3.3 and 3.4 (fork nodes,
report codes, fragment normals, polygon order) and in 8.1 (planarity tolerance).

Target: **NewDark only.** The original software renderer is out of scope.

Inputs: `docs/research/format.md` (B1), `docs/research/algorithms.md` (B2), `docs/STATUS.md`,
`spike/wheel_smoke/`, the old exporter (`io_scene_dark_bin.py` on `main`), and session A's work
at `cleanup/a` 580a6d8: the test model schema (`tests/models/README.md`,
`dark-bin-test-model/1`), the IR (`docs/model_ir.md`, `dark-bin-ir/1`), the writer
(`addon/dark_bin/writer.py`) and the fixture byte totals (`tests/fixtures/README.md`).

Priorities, in this order, decide every trade-off below:

1. correct rendering order;
2. fit within the format limits;
3. few and cheap cuts;
4. a reasonably balanced tree.

**The central caveat.** Four runtime semantics of the engine are unknown (section 2). The design
makes them parameters of one "engine traversal model". Every correctness result in this project is
relative to the traversal model it was checked against. **A zero-error result against a guessed
traversal model proves nothing about the engine.** Only stock LGS-built files or DromEd tests can
settle the model (section 6.4). A first DromEd probe (2026-12-24) settled the list order inside a
raw node. Its other result, no depth test, holds only for objects with the Transparency property (section 2,
"Correction"). The rest is still open.

Contents: 1 overview · 2 engine traversal model · 3 interface · 4 crate layout and tests ·
5 algorithms and approaches · 6 checker · 7 benchmark · 8 robustness · 9 milestones · 10 risks ·
11 decisions · 12 unverified.

---

## 1. Overview

```
Blender mesh ──foreach_get──▶ flat buffers ──▶ darkbsp.build() ──▶ Result ──▶ Python .bin writer
                                                    │
                    validate ▶ planes ▶ per subobject: Strategy ▶ emit ▶ report ▶ self-check
```

- The core (`darkbsp`, Rust) takes a whole model: vertices, convex planar polygons, per-polygon
  flags and subobject ids, and the subobject hierarchy. It returns the complete node chunk as a
  table, the polygon list in file order with split fragments, new vertices, and a report.
- Python stays the writer of bytes. It packs the fields the core hands over and interpolates
  UVs, lights and normals for split fragments from a derivation table. **That Python code —
  encoding real split nodes and interpolating fragment attributes — is owned by the wrapper
  session D, not by the core.** The core's side of the contract is sections 3.2 to 3.4.
- The core does not know Blender, materials, UVs or the file's other chunks.
- A separate checker (`tools/order_check`) reads the emitted node list and verifies the draw order.
  It shares no code with the builder.

Why one call per model, not per subobject: both u16 budgets are model-global, node polygon lists
hold byte offsets into the one polygon chunk, and the node chunk also contains the `subobj` nodes
and the links to child subobjects. A per-subobject interface would leave the budget arithmetic and
the hierarchy layout split between Rust and Python. Trees are still built **per subobject**, each
in its own local space.

---

## 2. Engine traversal model

One config object, used by the builder's emission step and by the checker. Defaults are preset
`H0`, the hypothesis from `format.md` section 3. It is unverified except for `list_order` in a
raw node and `depth`, which a DromEd probe settled on 2026-12-24 ("Probe result" below).

| Field | Values (default first) | Meaning | Settled by |
|---|---|---|---|
| `plane_d_sign` | `+1`, `-1` | Written split-node d = sign × d, where the plane is n·p + d = 0 (the polygon convention). | stock files (compare a split node's d with a polygon on the same normal index); DromEd test 3 |
| `eye_front_first` | `behind`, `front` | With the eye on the +n side: which file field's child is drawn first. | stock-file sweep (6.4); DromEd test 3 |
| `list_order` | `forward`, `reverse` | Draw order inside one polygon list. | `forward` confirmed for a raw node's list by the probe of 2026-12-24 (below); lists on split and call nodes are not covered |
| `own_lists` | `before_children_after`, `before_only`, `untrusted` | Whether a split/call node draws `pgons_before`, then its children, then `pgons_after`. `before_only`: the builder uses before-lists but no after-lists. That is the part the old exporter exercises in the game (it always writes after = 0). `untrusted`: the builder puts no polygons on split nodes at all (see 5.2). | stock files; a DromEd probe |
| `on_plane` | `facing_child`, `node_before`, `node_after` | Where polygons lying on a split plane go. `facing_child` is safe under back-face culling (5.2). The others exist to mimic LGS files once we can read some. | stock files |
| `empty_child` | `raw0`, `offset0`, `offsetFFFF` | How a split node with one empty side is encoded. The builder never produces one (5.2); the reader and checker need it for stock files. | stock files; DromEd test 4 |
| `backface_cull` | `true`, `false` | Polygons are single-sided (`format.md` 2.6). | — |
| `depth` | `auto`, `painter`, `zbuffer_opaque` | Which pairs are order-sensitive (below). `auto` follows `Options.mode`: `painter` for full, `zbuffer_opaque` for partial. | `painter` is what NewDark does for an object with the Transparency (alpha) property. An ordinary object is depth-tested, but its see-through faces still need an order (below, "Correction") |

Order-sensitive pairs, for a nearer fragment N and a farther fragment F on the same ray:

| `depth` | Wrong when |
|---|---|
| `painter` | N is drawn before F, for every pair |
| `zbuffer_opaque` | N is translucent and is drawn before F. Opaque N never matters: the depth test resolves it. Whether translucent polygons write depth changes how the error looks, not which pairs are errors. |

`Options.mode` (what the builder does) and `Traversal.depth` (what the checker counts) are separate
fields, and `depth = "auto"` keeps them in step. Setting `depth` by hand is for experiments, for
example checking a partial-mode tree under `painter` to see what breaks if the z-buffer assumption
is wrong. `build()` warns when the two disagree.

`painter` is not there for the software renderer, which is out of scope. It is the model that
full mode is checked against, and by the probe below it is the one that describes NewDark.

**Probe result (DromEd, NewDark, run by the user on 2026-12-24).** Two one-sided quads, a small
one 1 unit in front of a large one, exported unsorted, so the file's list order is the draw order
under test. One pair was opaque in front of opaque, one opaque in front of a 50 % translucent pane.

| File | Seen |
|---|---|
| near face first, far face second | The far face paints over the near one. Opaque pair: the near square shows only where it sticks out past the far face's outline. Glass pair: the pane tints the nearer wall. |
| control, far face first | Looks right in both pairs. |

What it settles:

- NewDark does not depth-test the faces of one object against each other, neither opaque against
  opaque nor translucent against opaque. `depth = "painter"` is the engine's behaviour, and
  `zbuffer_opaque` is not.
- A raw node's polygon list is drawn in file order and a later polygon paints over an earlier
  one: `list_order = "forward"`.
- Full mode is right for every object, partial mode only without the Transparency (alpha) property (5.4).

**Correction (DromEd, NewDark 1.27, 2026-12-29, from a test report).** An ordinary object is depth-tested: a wrong order of
opaque faces does not show. An object with the property Renderer > Transparency (alpha), also at 1.0, is not. The probe above would
fit if its object had that property. Statements about the missing depth test further down mean objects with the property.

**The missing property alone does not mean that no order is needed.** The model can still have see-through faces:

| Object | Faces | Order needed |
|---|---|---|
| Transparency property set | all | yes, `painter` and full mode |
| ordinary | solid, solid texture | no |
| ordinary | glass (material opacity below 1) | yes, also in front of solid faces: glass stored first hides what is behind it |
| ordinary | texture with any texel of alpha 1 to 254 | yes: what is drawn after it vanishes behind the whole face, solid faces too, also in its holes, at every distance. One texel at 128 or solid parts at 254 are enough |
| ordinary | cutout texture, every texel alpha 0 or 255 (PNG) | no, also cutout behind cutout, up to 80 units away |

- The material's opacity is not a sufficient check: a texture can be half transparent while the material says 1.0.
- The game can load another texture under the same name, or a `.mtl`. The `.bin` does not show that.
- Not tested: DDS and TGA textures (compression may add values in between), animated opacity, opacity from a `.mtl`, HWTL (NewDark 1.29), moving parts with glass.

Full mode stays the default. All results and what is only inferred: [What DromEd showed](../dev/dromed-findings.md).

What it does not settle: which child of a split node is drawn first (`eye_front_first`), the sign
of d (`plane_d_sign`), `own_lists`, `on_plane`, `empty_child`, and the order across subobjects.
The probe had no split node. It is one model on one installation; the reading of the picture is
the orchestrator's and mine, from the user's description.

**Files from the original `BSP.exe` (2026-12-28).** 11 bench models converted with it have no wrong
pair under H0. Every other combination of `--sweep` gives wrong pairs (`docs/research/bsp-exe.md`).
LGS wrote its trees for `plane_d_sign +1`, `behind` first and `before_children_after`, and places
on-plane faces in the children. That supports H0; it does not replace a test in DromEd.

Each model has a `name`. Reports and benchmark rows carry the name and the full field values.

---

## 3. Interface

### 3.1 Boundary rules

- In: buffer-protocol objects (`array.array`, `bytes`, `memoryview`, NumPy arrays). A typed buffer
  must have the right item size; raw `bytes` are read as little-endian. Non-contiguous buffers are
  copied. This is the pattern verified in `spike/wheel_smoke/src/lib.rs`.
- Out: `bytes` objects, wrapped as typed `memoryview`s by a thin pure-Python layer.
- Options go in as a JSON string, the report comes back as a JSON string. The same JSON is used by
  the CLI, the benchmark and the tests.
- No third-party Python dependency. No NumPy.
- The GIL is released around the build (`Python::detach` in PyO3 0.30).
- All integer buffers are 32-bit except `poly_flags` (u8). They are accepted by item size,
  signed or unsigned (`array('i')` from `foreach_get` works). Values must be non-negative except
  in `subobj_parent`.

### 3.2 Python API (package `darkbsp`)

```python
FLAG_TRANSLUCENT = 1   # order-sensitive in partial mode
FLAG_UNTEXTURED  = 2   # polygon record is 13 + 4n bytes instead of 13 + 6n
FLAG_NO_COVER    = 4   # hides nothing behind it: its texture has holes (5.4a)

@dataclass(frozen=True, slots=True)
class Mesh:
    vertices: Buffer         # f32[3V]  subobject-local coordinates, exactly the f32 values written to the file
    poly_loop_start: Buffer  # u32[P+1] first loop of each polygon, plus L at the end
    loop_vertex: Buffer      # u32[L]   vertex index per corner; counter-clockwise = front (Blender convention)
    poly_flags: Buffer       # u8[P]    FLAG_* bits
    poly_subobject: Buffer   # u32[P]
    subobj_parent: Buffer    # i32[S]   -1 = root; IR order (depth-first). The core checks parent < child
    subobj_sphere: Buffer    # f32[4S]  centre + radius; copied into every node of that subobject
    subobj_anchor: Buffer    # f32[3S]  joint origin in the parent's space; where the child attaches
    poly_planes: Buffer | None = None   # f32[4P] (nx, ny, nz, d) with n·p + d = 0, the values Python will write
    # where each subobject sits in its parent, and its joint; all three or none (see below)
    subobj_basis: Buffer | None = None  # f32[9S]  row-major 3x3 B: p_parent = B · p_child + subobj_anchor
    subobj_motion: Buffer | None = None # u8[S]    0 none, 1 rotate, 2 slide; the axis is the subobject's own x
    subobj_range: Buffer | None = None  # f32[2S]  joint min, max as written to the file

@dataclass(frozen=True, slots=True)
class Traversal:             # section 2; defaults = preset "H0"
    name: str = "H0"
    plane_d_sign: int = 1
    eye_front_first: str = "behind"
    list_order: str = "forward"
    own_lists: str = "before_children_after"   # | "before_only" | "untrusted"
    on_plane: str = "facing_child"
    empty_child: str = "raw0"
    backface_cull: bool = True
    depth: str = "auto"      # | "painter" | "zbuffer_opaque"; auto follows Options.mode

DEFAULT_MODE = "full"        # NewDark has no depth test inside an object (section 2); stays full

@dataclass(frozen=True, slots=True)
class Options:
    mode: str = DEFAULT_MODE # "full" | "partial"
    strategy: str = "auto"   # "auto" | "none" | "greedy" | "lookahead" | "restarts"
                             # | "baseline_old" | "baseline_qbsp"
    seed: int = 0
    time_budget_ms: int = 0  # wall-clock cap for the search, 0 = none, up to 120000 (5.3)
    work_limit: int = 250_000_000   # counted cap for the search of lookahead and auto (5.3); with
                             # params.portfolio each of its searches gets it whole
    threads: int = 0         # for restarts and auto's portfolio, 0 = all cores; no effect on the bytes
    epsilon: float = 0.0     # 0 = automatic (section 8)
    planar_tol: float = 0.01 # allowed warp of a face: off-plane distance / face diameter, 0 to 0.1 (8.1)
    pgon_limit: int = 65535
    node_limit: int = 65535
    self_check: bool = True  # run the static certificate (6.1) on the result
    traversal: Traversal = Traversal()
    params: Mapping[str, float] = field(default_factory=dict)   # restarts, top_k, temperature, lookahead_width, lookahead_depth, free_planes, sweep_planes, cut_rule, min_part, search_reach, progress, portfolio (5.3); child_order (5.4); hidden (5.4a); warp_band, graze (8.1)

# Mesh also takes, both or neither: split_planes f32[4K] (nx, ny, nz, d; unit normal) and
# split_subobject u32[K]: split planes set by hand (5.3a)

def build(mesh: Mesh, options: Options = Options()) -> Result: ...
def start(mesh: Mesh, options: Options = Options()) -> Job: ...   # build on a native thread; not in the stub
def version() -> str: ...
BACKEND: str                 # "native" | "stub"
```

**Build in the background** (`start`): `Job.share()` is the used share of the search's work limit, 0 to 1;
`Job.done()` says whether `Job.result()` would have to wait; `Job.result()` returns the `Result` of `build`, once.
`Job.cancel()`, or dropping the job, ends the build soon, and `result()` then raises `RuntimeError`. The threads
of the strategy `restarts` do not see a cancel; the add-on does not offer that strategy.

**Placement and joints** (`subobj_basis`, `subobj_motion`, `subobj_range`; added 2026-12-24 for
the child ordering of 5.4):

- `subobj_basis` is the rotation part of the child's `matrix` in the IR (`docs/model_ir.md`;
  Blender `matrix_basis`, local to the parent), row-major, for column vectors:
  p_parent = B · p_child + `subobj_anchor`. The root's row is not read; pass the identity.
- `subobj_motion` is the file's motion type. The joint turns about, or slides along, the
  subobject's **own x axis**. That is what the exporter and the importer assume (Limit Rotation
  and Limit Location on x, `export_bin.py`, `import_bin.py`); the engine is not verified.
- `subobj_range` is min and max exactly as written to the file's subobject record: **radians**
  for rotate (the exporter writes Blender's `min_x` / `max_x` of the Limit Rotation constraint
  unchanged), **model units** for slide. The rest pose, 0, always counts as part of the range,
  and a max below the min is read as the same range with its ends swapped. The sense of the turn
  (which way a positive angle goes) is Blender's; unverified in the engine.
- All three absent: every subobject is unturned and fixed, which is all the core knew before.
  If one is given, all three must be, each with S entries; otherwise `ValueError`. Also
  `ValueError`: a motion above 2, a non-finite basis or range value.
- A basis that is not a rotation (some entry of B·Bᵀ more than 0.001 from the identity) is
  **used as given**, with the warning `SUBOBJECT_BASIS`. The arithmetic does not need a
  rotation; what the engine does with a scaled or sheared subobject is unknown.
- The stub takes and checks the three buffers in the same way and gives the same warning. Its
  layout does not use them.

The native function behind it (`darkbsp._native`, PyO3) is deliberately dumb:

```python
def build(vertices, poly_loop_start, loop_vertex, poly_flags, poly_subobject,
          subobj_parent, subobj_sphere, subobj_anchor, poly_planes,
          subobj_basis, subobj_motion, subobj_range, options_json, /
          ) -> dict[str, bytes | str]: ...
def version() -> str: ...
```

Blender side, for orientation (session D owns this code):

```python
co = array("f", bytes(12 * len(me.vertices)));   me.vertices.foreach_get("co", co)
ls = array("i", bytes(4 * len(me.polygons)));    me.polygons.foreach_get("loop_start", ls)
lv = array("i", bytes(4 * len(me.loops)));       me.loops.foreach_get("vertex_index", lv)
ls.append(len(me.loops))
```

### 3.3 `Result`

All arrays are `memoryview`s (`'f'`, `'I'`, `'i'`, `'B'`).

**Vertices.** Ids `0..V-1` are the input vertices, unchanged. New ones follow.

| Field | Type | Meaning |
|---|---|---|
| `new_vertices` | f32[3·Vn] | Positions. Authoritative: Python writes these exact values. |
| `new_vert_src` | u32[2·Vn] | The edge (a, b) the vertex lies on. May refer to earlier new vertices. |
| `new_vert_t` | f32[Vn] | position = a + t·(b − a) |
| `new_vert_subobject` | u32[Vn] | Owner, so Python can place the vertex in that subobject's range (`format.md` 2.3). |

`new_vert_src` is for positions and debugging only. **Do not interpolate attributes with it.** The
vertex pool merges by position (3.4), so one new vertex can be shared by polygons whose input
vertices are different Blender vertices with different normals; `new_vert_src` then names only one
of those edges. Attributes go through the corner table below.

**Polygons**, in polygon-chunk order. Guaranteed:

- Records are grouped by subobject, in ascending subobject index, whatever the input order was.
  The writer's per-subobject vertex, light and normal ranges can rely on it.
- Inside a subobject, records are in the order their ids first appear when walking that
  subobject's nodes in node-chunk order. For `strategy = "none"` that is the input order.
- Every output polygon is in exactly one node list, exactly once.

| Field | Type | Meaning |
|---|---|---|
| `poly_loop_start` | u32[Q+1] | As in the input. |
| `loop_vertex` | u32[Lq] | Vertex id per corner, same winding as the source polygon. |
| `loop_corner` | u32[Lq] | Corner id per corner (below). |
| `poly_source` | u32[Q] | Input polygon this record comes from: material, normal, flags are looked up there. |
| `poly_offset` | u32[Q] | Byte offset of the record in the polygon chunk. Python asserts its own offsets match. |

**Derived corners.** UVs and lights are per corner, not per vertex, so the mapping is per corner.

| Field | Type | Meaning |
|---|---|---|
| `corner_src` | u32[2·K] | (corner a, corner b) |
| `corner_t` | f32[K] | attribute = attr[a] + t·(attr[b] − attr[a]) |

A corner id below L is input loop number id. Id `L + k` is derived corner k. Derived corners are in
topological order, so Python computes any per-corner attribute in one pass:

```python
for k in range(K):
    a, b = corner_src[2*k], corner_src[2*k + 1]
    uv.append(lerp(uv[a], uv[b], corner_t[k]))
```

This survives nested cuts. A second cut through a fragment puts its new vertex on the first cut's
chord, which is inside the source polygon, not on a source edge. "Source edge + t" could not
express that; a chain of lerps can. Both fragments that share a cut vertex get the same derivation,
so there is no UV seam.

A derived corner's (a, b) is ordered like its vertex's edge: position(a) before position(b) in
lexicographic order, and `corner_t` is the same f32 as that vertex's `new_vert_t`. Two polygons
that meet at a cut on a shared edge therefore compute the same expression, and equal inputs give
equal bits (one light entry on a smooth edge, not two).

**Normals of fragments** (the writer is D's; this is the intended use of the tables):

- *Face normal and plane.* A fragment writes the normal index **and the d** of `poly_source`.
  It must not recompute d from its own centroid, as `writer.py`'s `find_d` does per record: the
  bits would differ from the source polygon's, and split nodes reuse exactly those values.
- *Vertex normals (light entries).* Per corner. An input corner uses its input vertex's normal
  unchanged. A derived corner is the lerp chain over `corner_src` / `corner_t`, not normalised on
  the way, normalised once at the end. If the result is shorter than about 1e-6, use the source
  polygon's face normal. Because the IR stores normals per vertex, a new vertex that ends up with
  two different normals needs two IR vertices; the writer merges equal coordinates again.

**Nodes**, in node-chunk order. One row per node.

| Field | Type | Meaning |
|---|---|---|
| `node_type` | u8[N] | 0 raw, 1 split, 2 call, 4 subobj |
| `node_offset` | u32[N] | Byte offset in the node chunk |
| `node_a`, `node_b` | i32[N] | split: node indices for the `node_behind` and `node_front` fields, already mapped by the traversal model (fork nodes: not mapped, see below). call: `node_a` = callee. subobj: `node_a` = subobject index. Unused = −1. |
| `node_plane` | f32[4·N] | split: normal and the d to write (sign applied). Fork node: all four 0.0. Other types: 0.0. |
| `node_plane_poly` | i32[N] | split: input polygon whose stored normal index Python reuses. −1 with an all-zero `node_plane` = fork node. −1 with a non-zero plane = free plane, Python adds a normal entry. Three sources: `params.free_planes = 1` and `params.sweep_planes` ≥ 1 (5.3, both off by default), and the ordering of child subobjects (5.4), which uses such planes with both options off. So any model with a child subobject can hold one. The wrapper's encoder accepts it: the normal goes into that subobject's normal table, de-duplicated byte-wise. Its zero components are always +0.0. Other types: −1. |
| `node_sphere` | f32[4·N] | Copied from `subobj_sphere` |
| `node_list_start` | u32[N+1] | Range of this node's polygon list in `node_list` |
| `node_list` | u32[…] | Output polygon ids, in the order to write them |
| `node_before` | u32[N] | split/call: how many list entries are `pgons_before`; the rest are `pgons_after` |
| `subobj_node` | u32[S] | Node index of each subobject's `subobj` node (for `node_start`) |

Python encodes a node with one `struct.pack` per row; child offsets are `node_offset[node_a]`,
list entries are `poly_offset[id]`.

**Fork nodes.** The legacy chain that reaches two or more child subobjects is built by the core
(and by the stub), not by Python. It is the layout of `writer.py:_encode_nodes`:

- A fork is `node_type` 1 with `node_plane_poly = −1` and `node_plane` all zero. Python writes
  **normal index 0 and d 0.0**. The zero normal is what tells a fork from a free plane, whose
  normal is never zero.
- The wrapper's encoder refuses with `EncodeError`: a non-finite split plane;
  `node_plane_poly` < −1; a zero normal with `node_plane_poly` ≥ 0; a fork (zero normal) whose d
  is not 0.
- k children give k − 1 fork nodes in a row. The first carries the whole polygon list with
  `node_before` = list length (after = 0); the others have empty lists.
- `node_a` (the `node_behind` field) = the `subobj` node of child i. `node_b` (the `node_front`
  field) = the next fork node, or the last child's `subobj` node on the last fork.
- Fork rows bypass the traversal model: no d sign (−0.0 would be different bytes), no child swap.
  This keeps `strategy = "none"` byte-identical to A's fixtures.
- `counts.split_nodes` counts real splits only; forks are `counts.fork_nodes`.

The engine does not see a null plane there. It sees the plane of whatever normal has index 0,
through the subobject's origin, so the draw order of sibling subobjects probably depends on the
eye's side of an arbitrary plane. That is the old exporter's behaviour, kept for byte parity, and
unverified (risk 4). The checker treats a fork as giving its two branches no order (6.1).

Forks are what `none`, the baselines and `params.child_order = 0` write. The other strategies
place each child inside its parent's tree (5.4), which uses two things this table always
allowed but that did not occur before: a **call node with an after-list** (`node_before` below
the length of its list: polygons, the call, more polygons), and **free-plane split nodes even
when `params.free_planes` and `params.sweep_planes` are off** (between two children there is
often no polygon plane).

**Report** (`Result.report`, a dict):

```jsonc
{
  "ok": true,                       // false: do not write a file
  "built": true,                    // false: no build was done, all Result arrays are empty
  "backend": "native", "version": "0.1.0",
  "mode": "full", "strategy_used": "greedy", "seed": 0, "restarts_done": 0,
  "score": "expected",              // "auto" only: the plane score of the tree kept (5.3): "bytes", "expected", "expected_counts", "needed" or "conflicts"
  "cut_rule": 0.0,                  // the rule that was applied: 1.0 = relaxed (5.3). Always there, failed builds too
  "warp_band": 1.0, "graze": 0.0,   // the limits applied (8.1); the checker needs the same values
  "traversal": { "name": "H0", ... },          // full echo
  "budgets": { "pgon_bytes": 1924, "pgon_limit": 65535,
               "node_bytes": 214,  "node_limit": 65535,
               "verts": 208, "vert_limit": 65535, "fits": true,
               "over_before_cuts": false },   // true: the input's own polygon bytes, without what is hidden (5.4a), exceed pgon_limit, no cut rule can help
  "counts": { "polys_in": 50, "polys_out": 52, "cuts": 2, "verts_new": 4,
              "split_nodes": 3, "fork_nodes": 0, "raw_nodes": 4, "call_nodes": 0,
              "depth_max": 3, "depth_mean": 2.1, "conflict_edges": 17, "cyclic_sccs": 1,
              "slivers": 0, "t_junctions": 2, "max_off_plane": 0.0 },
  "per_subobject": [ { "budgets": ..., "counts": ... } ],
  "timing_ms": { "validate": 0.1, "conflicts": 0.4, "build": 1.2, "emit": 0.1, "check": 0.3 },
  "self_check": { "relative_to": "H0", "hard": 0, "cross_subobject": 0, "epsilon_band": 0 },   // null: not run (off, stub, not built, strategy "none")
  "warnings": [ { "code": "T_JUNCTION", "polys": [3, 9], "msg": "..." } ],
  "errors":   [ { "code": "NOT_CONVEX", "polys": [12], "msg": "..." } ]
}
```

**Codes.** This is the complete list for version 1. `polys` always holds **input** polygon ids
(fragments are mapped back through `poly_source`) and may be empty. One entry per code, with all
affected polygons. Any error sets `ok` to false. A wrapper should treat a code it does not know
as a fatal error, or as a plain message if it is a warning.

| Error code | Meaning | `built` | Wrapper repair |
|---|---|---|---|
| `NOT_CONVEX` | Polygon, projected onto its plane, is not convex beyond ε. | false | triangulate |
| `NOT_PLANAR` | A vertex is further off the polygon's plane than `planar_tol` allows (8.1). | false | triangulate, or raise `planar_tol` |
| `DEGENERATE` | Fewer than 3 corners, fewer than 3 distinct positions, two consecutive corners at one position, or near-zero area. | false | not by triangulation: dissolve or delete the face. Triangulating a non-convex face can itself produce zero-area triangles, so this code can appear on the second call. |
| `NON_FINITE` | NaN or infinity in vertices, planes, spheres or anchors. `polys` lists the polygons that touch them. | false | none |
| `PLANE_MISMATCH` | The `poly_planes` entry is wrong for a face that is itself flat enough: not unit length, facing against the winding, or the vertices fail the test of 8.1 against it while they pass against the face's own Newell plane. A wrapper bug. | false | none |
| `PIECES_MISMATCH` | The pieces of these faces do not add up to the face: their area, seen along the face's normal, is not the face's (allowed: 1e-4 of it, and the f32 rounding of cut vertices). Pieces overlap or a part is missing. A bug in the core; checked on every build. | true | none, report it |
| `TOO_MANY_CORNERS` | A polygon has more than 64 corners. The format allows 255, but DromEd (NewDark 1.27) crashes on 128 and draws 64; nothing between was tried. Only input polygons get this error. A fragment can grow over the limit, because a cut can add one corner: it is written as two polygons, halved along a diagonal. | false | none |
| `MODE_UNSUPPORTED` | `mode = "partial"` with `own_lists = "untrusted"` (5.4). | false | none |
| `PGON_BUDGET` | Polygon bytes over `pgon_limit`. `msg` says if the input was already over before any cut. | true | none |
| `NODE_BUDGET` | Node bytes over `node_limit`. | true | none |
| `TOO_MANY_POLYS` | More than 65535 output polygons. | true | none |
| `TOO_MANY_VERTS` | More than 65535 vertices. | true | none |
| `SELF_CHECK_FAILED` | The certificate found hard violations. `polys` = the polygons in the violating pairs. With `cut_rule` 1 only a broken node structure raises it; wrong pairs are reported as `ORDER_RELAXED`. Never raised for `strategy = "none"`: that strategy keeps the input order by request, so its result is not certified and `self_check` is null. | true | none |

| Warning code | Meaning |
|---|---|
| `STUB_BACKEND` | The pure-Python stub answered, not the native core. |
| `STRATEGY_FALLBACK` | The requested strategy is not available and another was used: the stub uses `none`. The native core has every strategy and does not raise it. |
| `DEPTH_MODE_MISMATCH` | `traversal.depth` was set by hand and disagrees with `mode` (section 2). |
| `TIME_BUDGET_CLAMPED` | `time_budget_ms` was above 120000 and was clamped. |
| `WORK_LIMIT_REACHED` | `lookahead`, asked for by name or run as the search of `auto`, stopped at `work_limit`; the rest of the tree was built with greedy picks (5.3). The result is still the same on every machine; a higher limit may give a smaller file. With `auto` it is reported even if greedy's own result was kept. |
| `TIME_LIMIT_REACHED` | As `WORK_LIMIT_REACHED`, but `time_budget_ms` stopped the search first, so the result may differ between machines and runs. Reported instead of `WORK_LIMIT_REACHED`. |
| `OFF_PLANE` | These faces are warped by more than ε but within `planar_tol`; they were kept. The order near them is right only up to their warp (8.1). |
| `T_JUNCTION` | Cuts left T-vertices on these polygons (section 8): `polys` are the polygons that have a cut vertex inside one of their edges. `counts.t_junctions` counts the (vertex, edge) cases. |
| `SLIVER` | These polygons have fragments below 1 % of the face's area (section 8). `counts.slivers` counts the fragments. |
| `ORDER_RELAXED` | Only with `cut_rule` 1, then always and once (also when a budget error follows), if the self-check ran. `pairs` (integer, 0 possible) = pairs of written faces that may be drawn in the wrong order (6.1); `polys` = the faces in them. |
| `EPSILON_BAND` | The certificate found violations only inside the band of 8.1: warped faces were kept, and the order is right only up to their warp. With `warp_band` 0 these are warped faces that reach across a plane by less than their own warp. If the second pass of 8.1 finds pairs of faces that may be drawn in the wrong order, `msg` gives their number and `polys` their faces, without the faces that `ORDER_RELAXED` or `SUBOBJECT_ORDER` already name; otherwise `polys` is empty. |
| `ORDER_GRAZED` | Only with `params.graze` above 0, if the self-check ran and found such pairs: faces that reach only a little across a plane were not cut (8.1). `pairs` = pairs of faces that may be drawn in the wrong order because of it (not in the `pairs` of `ORDER_RELAXED`), `polys` their faces, without the faces that are wrong with the limit too. |
| `SUBOBJECT_BASIS` | These subobjects have a `subobj_basis` that is not a rotation; it was used as given (3.2). |
| `SUBOBJECT_MOTION` | The volume the joint of these moving subobjects sweeps runs into a face of the parent (`polys`) or into another child (5.4). Two entries are possible, told apart by `msg`: ordered for every pose in which the subobject stays on its rest side of the faces in `polys`; or ordered for the rest pose only. |
| `SUBOBJECT_UNORDERED` | For these subobjects no order against the parent's faces or the other children is right from every side, not even at rest: typically the child runs through a face. They are drawn where the fewest faces are wrong, or after all polygons on a fork chain (5.4). The order of the parent's own faces is not affected. |
| `SUBOBJECT_ORDER` | The certificate found pairs of faces in two subobjects that are drawn in a wrong order (`self_check.cross_subobject`, joints at rest); `polys` = the faces. A warning, not an error: see below. |

The three `SUBOBJECT_BASIS` / `_MOTION` / `_UNORDERED` entries carry one more key, `subobjects`
(the subobject indices). `self_check.hard` counts violations inside a subobject, as before, and
only those make `SELF_CHECK_FAILED`. Violations between subobjects are counted apart, in
`self_check.cross_subobject`, and are a warning: a child that runs through a face of its parent
has no right order at all, and files with a mis-ordered child were written before without a
word. The baselines do not order children, so on a model with children they usually get
`SUBOBJECT_ORDER`.

With `built` false every array of this section has length 0, the report still carries `errors`,
and all geometry errors of the whole model are listed in that one call, not only the first.

### 3.4 Rules of the interface

- **Errors.** Malformed input raises `ValueError`: wrong buffer length or item size, an index out
  of range, a parent that does not come before its child, an unknown option value. Everything
  else is reported with the codes of 3.3: bad geometry (non-convex, non-planar, degenerate, NaN),
  an exceeded budget, a failed self-check. Then `ok` is false and `errors[]` lists input polygon
  ids, so the wrapper can select the faces. An over-budget result is still returned in full
  (`built` true), so the user sees by how much it misses.
- **Budgets.** Polygon bytes = Σ record sizes ≤ `pgon_limit`. Node bytes = Σ node sizes ≤
  `node_limit`. Both are the conservative totals from `format.md` section 1. Record size is
  13 + 6n, or 13 + 4n with `FLAG_UNTEXTURED`. Node sizes: raw 19 + 2n, split 31 + 2n, call 23 + 2n,
  subobj 3. Also checked: polygons ≤ 65535, vertices ≤ 65535, vertices per polygon ≤ 255. Python
  still checks the chunks the core cannot see (lights, UVs, normals).
- **One owner for planes.** With `poly_planes` the core classifies with exactly those values,
  after checking them against the vertices (8.1). Without it (tests, benchmark) it computes planes with
  Newell's method in f64 on the f32 positions and rounds to f32. Fragments inherit their source
  polygon's plane and never recompute it. A split plane is always the plane of an input polygon, so
  the node reuses that polygon's normal index and d bit for bit.
- **Shared cut vertices.** A new vertex is computed in f64 along the edge taken in lexicographic
  order of its endpoint positions, then rounded to f32. The vertex pool is keyed by the two endpoint
  positions and the plane. Two polygons that share an edge get the same bits even if they use
  different vertex ids, so Python's position-based vertex dedup still merges them.
- **Fragments stay n-gons.** Nothing is ever triangulated.
- **Not an input:** material (looked up through `poly_source`), UVs, normals. Double-sided faces
  are duplicated by Python before the call; the format has no double-sided flag. The two copies are
  coplanar and opposite-facing, the same planes cut both, and they share cut vertices.
- **Input must be flat, planar and convex.** That is the assumption for now. "Planar" means
  within `Options.planar_tol`, a ratio of the face's size (8.1), so slightly warped quads pass
  uncut and untriangulated. The core only reports violations, with polygon ids, and its test is
  the authoritative one. The wrapper may do a cheap repair with Blender operators and call again;
  that repair is the wrapper's, and the user can switch it off.
- **Default mode in one place.** `DEFAULT_MODE` in `_types.py` is the only default for `mode`. The
  Rust `Options` has no default for it; the CLI and the benchmark always pass a mode. With
  `depth = "auto"`, changing that one line switches builder and checker together.
- **Mapping from A's IR** (`dark-bin-ir/1`, `docs/model_ir.md`; the test-model schema maps the
  same way): concatenate the subobjects' vertex arrays and offset the indices;
  `FLAG_TRANSLUCENT` = `materials[mat].see_through` or `transparent`; `FLAG_NO_COVER` = `materials[mat].holes`; `subobj_anchor` = the translation of
  `matrix`; `subobj_basis` = its upper-left 3×3, row by row; `subobj_motion` and `subobj_range`
  = `motion.type` (none 0, rotate 1, slide 2), `motion.min`, `motion.max`; `subobj_sphere` = the bounding-box sphere the writer computes; `poly_planes` = the
  polygon's `normal` and the d the writer's `find_d` gives. UVs and vertex normals are not passed.
  The wrapper (D) does this mapping and turns the `Result` back into an IR; the core itself
  takes and returns flat buffers only. A loader for the test-model JSON lives in the `darkbsp`
  crate for tests and the benchmark.

### 3.5 Pure Rust API (crate `darkbsp`)

```rust
pub struct Mesh<'a> {
    pub vertices: &'a [[f32; 3]],
    pub poly_loop_start: &'a [u32],
    pub loop_vertex: &'a [u32],
    pub poly_flags: &'a [u8],
    pub poly_subobject: &'a [u32],
    pub subobjects: &'a [Subobject],
    pub poly_planes: Option<&'a [[f32; 4]]>,
}
pub struct Subobject { pub parent: i32, pub sphere: [f32; 4], pub anchor: [f32; 3] }

#[derive(Serialize, Deserialize)] pub struct Options { /* as in 3.2 */ }
#[derive(Serialize, Deserialize)] pub struct Traversal { /* as in 3.2 */ }

pub struct Output { /* the arrays of 3.3 as Vec<_> */ pub report: Report }
/// validate -> planes -> per subobject: Strategy -> emit -> report. Does not run the certificate.
pub fn build(mesh: &Mesh, options: &Options) -> Result<Output, InputError>;

/// One ordering approach. Receives the order-sensitive polygons of one subobject.
pub trait Strategy: Sync {
    fn name(&self) -> &'static str;
    fn build(&self, set: PolySet, env: &mut Env<'_>) -> Tree;
}

/// Semantic tree. `neg`/`pos` are the two sides of the plane of polygon `plane`.
pub enum Tree {
    List(Vec<PolyId>),
    Split { plane: PolyId, neg: Box<Tree>, pos: Box<Tree>, before: Vec<PolyId>, after: Vec<PolyId> },
}
```

`Env` carries the shared services: the geometry kernel (classify, cut, vertex pool, corner
derivations), the conflict graph, the byte-cost function, a seeded generator and the deadline.
Every strategy cuts through `Env`, so cut geometry and accounting are identical across approaches.

### 3.6 Stub plan

Session D must be able to build the wrapper before the core exists.

- `core/python/darkbsp/_stub.py`: pure Python, the same `build()` signature, the same dataclasses
  (`_types.py`), `BACKEND = "stub"`.
- It implements `strategy="none"` only: one list per subobject in input order, no cuts, the legacy
  node layout (5.4), a correct budget report, and a `STUB_BACKEND` warning. Any other strategy
  falls back to `none` with a warning. It runs the same input validation as the core (the
  geometry codes of 3.3, the planarity test of 8.1), so the wrapper's repair loop behaves the
  same on both backends. Files written from it load, and render like the old exporter
  without sorting.
- `darkbsp/__init__.py` imports `_native` and falls back to `_stub` only if the import fails. The
  wrapper shows `BACKEND` in its report so a missing wheel is never silent.
- The stub is milestone M0, the first thing implemented. Later it stays as the parity reference:
  native `none` must return identical buffers.
- The signature in 3.2 and the tables in 3.3 are the contract D codes against.

---

## 4. Crate layout, tests, fuzzing

The code is laid out differently today: see [the core page](../dev/bsp-core.md#where-to-look-in-the-code).

```
core/                       cargo workspace
  Cargo.toml
  pyproject.toml            maturin: abi3-py311, python-source = "python",
                            module-name = "darkbsp._native", manifest-path = crates/darkbsp-py
  crates/darkbsp/           pure lib, no PyO3
    src/geom.rs             planes, thick-plane classification, cutting, vertex pool
    src/conflict.rs         occlusion relation, digraph, SCC, topological order
    src/strategy/           one file per strategy + the shared conflict-driven driver
    src/emit.rs             Tree -> node table; the only place that reads Traversal
    src/report.rs, model_json.rs, lib.rs
  crates/darkbsp-py/        cdylib: buffers -> lib -> bytes, nothing else
  python/darkbsp/           __init__.py, _types.py, _stub.py, __init__.pyi, py.typed
tools/order_check/          own cargo package (lib + CLI). No dependency on `darkbsp`.
bench/                      own cargo package (bin). Depends on `darkbsp` and `order_check`.
```

- Dependencies: `serde`, `serde_json`, `rayon` (lib and checker); `pyo3` 0.30 (`darkbsp-py` only);
  `proptest` (dev).
- Dependency edges, one way only: `darkbsp-py` → `darkbsp` and `order_check`; `bench` → `darkbsp`
  and `order_check`. `darkbsp` and `order_check` never depend on each other. The self-check is
  therefore run by the binding layer, not inside `darkbsp::build`: `darkbsp-py` (and `bench`) copy
  the `Output` arrays into `order_check`'s own input struct, in process, without JSON, call the
  certificate and add its result to the report. `order_check` has its own `Traversal` type that
  reads the same JSON.
- Build on this machine as in the spike: gnu host toolchain, `PYO3_USE_RAW_DYLIB=0`,
  `PYO3_CROSS_LIB_DIR=<uv python 3.11>\libs`.
- `tools/order_check` and `bench` are separate packages, not workspace members: the missing
  dependency edge from the checker to the builder is then enforced by cargo.

Tests:

| Kind | What |
|---|---|
| Unit (lib) | Classification and cutting (n₁ + n₂ between n + 2 and n + 4, shared vertices, inherited planes); the occlusion relation on the cases of `algorithms.md` section 2; SCC and stable topological order; record and node sizes against `format.md`; budget arithmetic. |
| Expectation | A's models (`tests/models/*.json`, read-only for me): polygon-chunk byte totals equal the `none` column of `tests/fixtures/README.md`; `big_under` fits, `big_over_total` and `big_over_offset` do not; cube gives 0 cuts and 0 split nodes; `crossing_planes` gives at least one cut; every model has zero certificate violations under H0. |
| Property (`proptest`) | Random polygon soups: the independent certificate passes; fragment areas sum to the source area; fragments are convex and lie on the source plane; every input polygon is covered; offsets recomputed from scratch match; the same seed gives identical bytes; degenerate input returns an error and never panics. |
| Differential | All strategies on one model must pass the certificate. Certificate pass must imply zero raster errors outside the epsilon band. |
| Python boundary | stdlib `unittest` under Python 3.11 and headless Blender 4.5 / 5.3: malformed buffers raise `ValueError`; stub and native `none` agree. |

Fuzzing is long `proptest` runs (a raised case count, left running). cargo-fuzz is not planned:
as far as I know libFuzzer does not work with the windows-gnu toolchain, and CI is out of scope.

---

## 5. Algorithms

### 5.1 The model

As in `algorithms.md` section 2. For one-sided polygons A and B:

> occ(A, B) ⇔ some vertex of B is behind A's plane by more than ε **and** some vertex of A is in
> front of B's plane by more than ε.

occ(A, B) means A can hide B, so B must be drawn before A. This is a necessary condition for
occlusion, so the relation is conservative: it may demand an order that no viewpoint needs, never
the reverse. A constraint exists only if the nearer polygon is order-sensitive (section 2): every
polygon in full mode, translucent ones in partial mode.

One side-classification kernel feeds both the conflict edges and the partitioning. That
consistency is what makes the termination argument below hold with thick planes. For a pair that
involves a warped face, "more than ε" reads "more than w(A, B) = ε + dev(A) + dev(B)" here and in
5.2 (section 8.1).

### 5.2 The conflict-driven driver (shared by `greedy`, `lookahead`, `restarts`)

For the polygon set M of one tree node:

1. Build the constraint digraph over M and run Tarjan's SCC algorithm.
2. **No cycle:** emit a static list in topological order (ties by input order, so decals stay above
   their base). Done. A convex solid, a room interior and coplanar faces all end here with zero
   cuts and zero split nodes.
3. **Cycles:** split M three ways.
   - *Before* = polygons not reachable from any cyclic SCC. They can be drawn first.
   - *After* = polygons that are reachable from a cyclic SCC but reach none. They can be drawn last.
   - *Middle* = the rest: the cyclic SCCs and whatever is ordered between them.

   Before and after go uncut into the split node's `pgons_before` and `pgons_after`. Only the
   middle is partitioned. With `own_lists = "before_only"` the after-set joins the middle. With
   `"untrusted"` nothing is peeled off and all of M is partitioned. Each step costs more cuts but
   depends on fewer unknowns.
4. Candidate planes: the planes of polygons in cyclic SCCs, deduplicated. For each, classify the
   middle into negative, positive, on-plane and straddling. Drop candidates that leave one side
   empty. If every one of them has to cut something, the plane of any other polygon of M is a
   candidate too, provided it cuts nothing and has part of the middle on each side: the top of a
   pot under crossing leaf cards, a plate between two groups of panes. That polygon may itself be
   in the before or after list; only its plane is used. (Found with the simple models of 7.2:
   without this rule `greedy` cut the potted plant 20 times instead of 4.)
5. The strategy picks a candidate (5.3). Straddlers are cut. On-plane polygons go to the child
   they face (`on_plane = "facing_child"`) and are handled there like any other polygon.
6. Recurse into both sides.

Why `facing_child` is safe: a polygon on the plane facing +n lies on the boundary of the positive
side. Nothing on that side has a vertex behind it, so nothing there must be drawn before it; and
everything on the negative side is drawn first when the eye is in front. From behind it is
back-face culled. The split node needs no own polygon list for it, which avoids one unknown.

Termination: the chosen polygon A sits in a cycle, so some polygon has a vertex behind A's plane
and the negative side is not empty. A itself goes to the positive side, where it has no in-edges
left and can never be in a cycle again. Each split removes at least one plane from the cyclic set
on both sides. No empty child is ever produced. A clean plane of another polygon (step 4) cuts nothing and has
part of the middle on each side, so both children are strictly smaller than the middle.

Cost model, used by every score. Per straddler with n vertices cut into n₁ and n₂:
`13 + 6·(n₁ + n₂ − n)` polygon bytes (25 to 37; 4 instead of 6 if untextured) plus 2 node bytes.
Per split: 31 node bytes plus 19 for the extra leaf. Two budgets, two running totals.

A cut also adds file bytes outside both budgets: 12 for each new vertex, and up to 8 for a UV
entry and 8 for a light entry per new corner. Python deduplicates those, so the core counts
28 bytes per edge crossed as an estimate. A quad cut into two quads therefore costs about 95 file
bytes (37 + 2 + 2 × 28), a split node with its extra leaf 50. That is why cuts rank before split
nodes in every score.

### 5.3 Approaches

**Objective** (the user, 2026-12-24): the smallest final file first, which means the fewest new
faces from cuts; then fewer split nodes; then a balanced tree. Always below correct order and
fitting the limits.

**All strategies are built** (the user, 2026-12-24: "Plan to build all"). Build order: `none` and
`greedy` first, then the benchmark, then `baseline_old`, `baseline_qbsp`, `lookahead`, `restarts`
and the full `auto`. All of them are in the native core now, so only the stub still raises
`STRATEGY_FALLBACK`. The old exporter's real output is also in A's fixtures (column `bsp` of
`tests/fixtures/README.md`); the port of `baseline_old` writes the same number of faces on the four
test models that need cuts (374, 27, 6 and 24).

**Double-sided faces** arrive as two coplanar polygons with opposite normals (the wrapper
duplicates them). They cause no conflict edge and no cut between each other: each is on the
other's plane, each goes to the child it faces, and a third plane cuts both at the same shared
vertices.

Each is a `Strategy`. The three D-family ones differ only in how step 5 picks the plane.

**Plane scores** (`Score`). Four ways to compare the planes of a node that all cut something.
Under every score a plane that cuts nothing wins first, chosen as under `Bytes`, and a plane with
an uncuttable straddler loses to all others. Lowest wins.

| Score | Value | Ties | Used by |
|---|---|---|---|
| `Bytes` | file bytes the cuts add | conflict edges broken, balance, input order | `greedy`, `lookahead`, `restarts`, `auto` |
| `Expected` | Ns + 0.5 (Nf^1.5 + Nb^1.5): Ns = faces cut, Nf and Nb = faces on the two sides, a cut face on both | input order | `auto` |
| `Needed` | Ns − 1.5 Nn + 0.3 (Nf^1.5 + Nb^1.5): Nn = the cut faces that really cross a face on the plane | input order | `auto` |
| `Conflicts` | cut bytes per conflict edge broken, among the 32 cheapest planes | balance, input order | the portfolio of `auto` |

`Bytes` alone is weak: it sees only the cuts of this node. It ignores what a lopsided split costs
later. A plane that cuts one face and leaves all the others on one side looks cheap, but almost
the whole problem is still there, and every later plane pays for it. `Expected` adds an estimate
of that: the cuts still to come grow faster than the number of faces, so two halves are cheaper
than one large side. x^1.5 is computed as x × sqrt(x), not with `pow`, so that every platform
gets the same bits. `Needed` also tells two kinds of cuts apart. If two faces really cross, one of
them has to be cut on the line their planes share, in every tree, so such a cut is progress. A cut
of a face that only meets the plane beyond the face that gave it is waste. Measured in
[plane-choice.md, section 5](../research/plane-choice.md). Under the relaxed cut rule (below) Ns also counts the faces kept whole, so
that a plane that keeps every order is still preferred. The shortlist of `lookahead` is ranked by
the score in use; where the node has a plane without cuts, the rest of the list is ranked by
`Bytes`.

| Name | What it does | Why it is in the set |
|---|---|---|
| `greedy` (D+A) | Takes a cut-free separating plane if one exists. Otherwise the candidate whose cuts add the fewest file bytes (cost model of 5.2; the score `Bytes` below). Ties go to the plane that breaks more conflict edges, which means fewer splits later, then to the better balance. Deterministic. | The cheapest correct tree, in the order of the objective. Fast enough to be the default. |
| `lookahead` (D+B) | Same score (`auto` also uses it with the other scores below), but each plane of a shortlist is rated by its own cut bytes plus the cut bytes greedy then spends in both children, down to the leaves (a greedy rollout). The shortlist is greedy's own pick and the next cheapest planes, 8 in all (`params.lookahead_width`). Greedy's pick is rated first, so the tree never costs more cut bytes than greedy's. `params.lookahead_depth` limits the rollout to that many levels; limits of 0 and 1 were worse than greedy on the foliage model. It stops at `work_limit` (counted work, below) and at `time_budget_ms` if that is set: both are checked before each candidate is rated; after either, the node takes the best candidate rated so far (greedy's pick if none), so the rest of the tree is greedy. The work limit keeps it deterministic; only a reached time limit makes the result depend on machine speed. Costs roughly the width times the tree depth times greedy's time. | Measures whether greedy's short sight costs bytes on real models. |
| `restarts` (D+C) | Each build picks among greedy's choice and the next cheapest planes, k = 4 in all (`params.top_k`), with probability ∝ exp(−extra cut bytes / T), T = 40 bytes (`params.temperature`). Runs 64 seeded builds per subobject (`params.restarts`) in parallel and keeps the best. Restart 0 is plain greedy, so it is never worse. A subobject whose set needs no plane is not searched. | Turns time into bytes by chance. Measured gain over greedy: 2 to 3 %, against 14 to 20 % for `lookahead` (7.1), so `auto` does not use it. |
| `baseline_old` | Port of the old exporter: `rate()` plane choice, cut every straddler, assign by centroid sign, flatten to **one static list** (`io_scene_dark_bin.py:1684-1765`). It keeps the old tolerance: a vertex within 0.05 units of the plane counts as on it. | What users have today. It fails the certificate on every test model that needs a tree, so with `self_check` on its result is `ok: false`. |
| `baseline_qbsp` | Classic autopartition with no conflict stop and no before/after peeling: it keeps splitting while any polygon plane has polygons on both sides, with the score `5·facing − 5·splits − abs(front − back)` (qbsp3). It uses the driver's partition rules (on-plane polygons to the facing child, one-sided candidates dropped). When no candidate is left, no polygon has a vertex behind another's plane, so the rest is a list. It never emits an empty child either. | The textbook reference. Shows what the conflict stop saves. |
| `none` | Input order, one list per subobject. | Stub parity, byte oracle against the old exporter. |
| `auto` | Three greedy builds, with the scores `Bytes` (= `greedy`), `Expected` and `Needed`, then, unless the input alone is over the polygon budget or `work_limit` is 0, the search: `lookahead` within one shared `work_limit`, with `Needed` at rollouts one level deep, two levels deep and to the leaves, then the same with `Bytes` with the work that is left (below). The best of all results is kept, the earlier one on a tie. `strategy_used` names it (`greedy` or `lookahead`) and `score` its score, so it is never worse than greedy. "Best": fits both budgets first, then bytes over budget, then corners over the limit, then correctness warnings (unresolved sets, uncuttable straddlers, stuck children), then polygon plus node bytes. No `restarts` afterwards (below). | Shipping default (the user, 2026-12-24: lookahead instead of restarts; 2026-12-26: the smallest file we can find, the same bytes on any PC). |

Results are compared lexicographically: certificate violations, bytes over budget, polygon bytes
(the new faces), new vertices, node bytes (the splits), maximum depth. That is the priority list
of this project and the objective above. Inside `restarts` the comparison is per subobject and
before emission, so it uses what is known there: sets left with a cycle, straddlers that could
not be cut, polygon bytes, new vertices, split nodes, depth, and last the restart index.

Reproducibility: restart i uses a seed derived from (`seed`, i), so results do not depend on the
thread count. The restart count is fixed by `params`; a time limit, if set, is only a cap. If the cap
cuts a run short, `restarts_done` in the report says so: it is the number of builds finished on
the subobject that got the fewest, restart 0 included, and 0 if no search ran. No restart is
started after the deadline, but one that has started is finished.

**Why `auto` searches each score at three depths.** A rollout to the leaves gains most (DTrees −27 % polygon and
node bytes against greedy), but costs about 4.5e9 work units (7 minutes). Stopped part way it gains
almost nothing on DTrees, because the first nodes, which decide most, are rated last when the
search is cut off deep in the tree. One-level rollouts finish at about 2.4e8 units (DTrees −10 %,
12 s), two-level ones at about 4.6e8 more (−14 %). So `auto` runs the cheap depths first and the
full one with what is left of the limit; each finished depth is a valid result, and the best one
is kept. The small models finish all three within 1e6 units. These numbers were measured with
`Bytes`; `Needed` now goes first, and `Bytes` only gets the work it leaves.

**Portfolio** (`params.portfolio = 1`, off by default). Instead of that search `auto` runs five
independent `lookahead` searches, rollouts to the leaves (`params.lookahead_depth`), each with
the full `work_limit`, on up to `threads` threads:

1. `Expected`, width 16;
2. `Expected`, width 16, with the rollouts charging 10 per cut and 1 per split node instead of
   cut bytes (score `expected_counts`);
3. `Conflicts`, width 16;
4. `Bytes`, width 8;
5. `Needed`, width 16.

`params.lookahead_width` overrides all five widths. The three greedy builds still come first. The
result is chosen by the same order, then by the place in this list, so it does not depend on the
number of threads. `report["search"]["work"]` is the sum of the five, so it can be up to five
times `work_limit`. Cancel stops all five (3.2), and the share of `Job.share()` is that of the
five limits together.

**Rollouts end early.** A rollout stops as soon as its plane costs as much as the best plane rated so
far: it can only lose from there. The tree is the same, and the search uses less work: 5 to 17 % less
time where it finishes, no difference where it runs into the work limit.

**Counted work.** `Stats::work` adds n² for every set of n faces a rollout rates (each node rates
every plane against every face), so the same input does the same work on any machine; about 12e6
units per second on the development PC. `work_limit` (default 250e6, `DEFAULT_WORK_LIMIT`) is the
budget of the whole search of one build (of each search of a portfolio); 0 leaves `auto` with its
three greedy builds. `report["search"]` gives
`work`, `work_limit`, `work_limit_reached` and `time_limit_reached`. Hash sets and maps in the
core are only inserted into and looked up, never iterated for output, so they do not change the
order either. With `params.progress = 1` the core prints a line to stderr at every 10 % of the work
limit used; a search that finishes early stops printing. The tree does not change.
With `params.search_reach` r > 0, `auto` does not search when the polygon or node bytes of the
best greedy build are over r times their budget; `report["search"]["out_of_reach"]` says so. The add-on sets 1.5: the
best gain measured is −27 %, so such a tree does not fit after any search, and the export builds it
again with relaxed order (the quick tree of DTrees is 1.9 times over the polygon budget). Off by default,
so `auto` called directly always searches.

**Why `auto` runs no restarts after lookahead.** Restarts pick by `exp()`, which may round
differently between CPUs, and they gained little on DTrees. If lookahead finishes and the model still does not fit, restarts would
have to beat lookahead's tree with randomised greedy builds, and those stay close to greedy:
on the generated card cluster `gen:cards:60:1` greedy writes 2010 faces, restarts 1970, lookahead
1603 (the only one that fits); on `foliage_cluster` 343, 337 and 296. A search that could help
there is restarts over lookahead's own shortlist rating, which is not built. `restarts` stays
available by name, and `restarts_done` is 0 for `auto`.

Time limit: `time_budget_ms` is a wall-clock cap for `lookahead` (also as the search of `auto`)
and `restarts`, for experiments only; the add-on does not set it. Default 0, no cap; then
`restarts` runs every restart. Accepted range 0 to 120000; larger values are clamped with a
warning. A reached time limit makes the result depend on machine speed and is reported as
`TIME_LIMIT_REACHED`. The limit is not a hard stop on wall time: the deadline counts from the start of the
call, and after it the tree is finished with greedy picks, so a call can run over by about the time
of one greedy build (7.1).

Deliberately not in the first round, added only when the benchmark shows a need: beam search,
simulated annealing, the unsplit pass, a tighter occlusion test with projection overlap,
T-junction repair. Coplanar pre-merge is out of the first version by the user's decision: it stays
with the user in Blender.

**Free separating planes** (opt-in, `params.free_planes = 1`, off by default). Two faces that
straddle each other's plane form a cycle that no polygon plane resolves without a cut, even if
the faces do not touch. Where every polygon plane of a node has to cut something, the driver then
also tries planes that pass between such a pair (normal = an edge of one crossed with an edge of
the other, halfway in the gap) and keeps those that cut nothing. Such a split node has
`node_plane_poly = −1` and a non-zero plane (3.3). Measured gain: 2 to 4 % fewer cuts on dense
foliage (section 7.1), and 4 cuts down to 0 on bottles_in_crate (7.2). Free planes that cut
something were tried and dropped: greedy and lookahead both got worse with them.

The user decided on 2026-12-24 to support free planes. The wrapper's encoder writes them (a free
normal becomes an entry of its own subobject's normal table, de-duplicated byte-wise) and the
export dialog has the option "Free split planes". Off is the default in the core; the export
option is on by default (`bsp_adapter.DEFAULT_FREE_PLANES`), and so is "Sweep planes" 1. Whether the engine accepts a normal entry that only a split node uses is untested in
DromEd.

**Sweep planes** (opt-in, `params.sweep_planes`, off by default; 7.3). A second source of planes
that cut nothing, used at the same nodes: along each of 13 fixed directions (a cube's axes, face
diagonals and space diagonals) the faces' ranges are sorted, and the plane goes to the middle of
the gap that splits them most evenly with a whole cyclic face on each side. Level 2 also sweeps
along the normals of the node's own faces; such a plane is a shifted copy of a face's plane and
reuses its stored normal. They are written like free planes (`node_plane_poly = −1`, non-zero
plane, no negative zeros), so the wrapper needs nothing new. A fixed direction costs one normal
entry per subobject that uses it. The pair-based free planes and the sweep find different planes
and add up.

Both options off does not mean no free plane in the result: where a child subobject is on a
cycle, the same sweep runs regardless, at level 2 and also along the normals of the child's
faces (5.4).

Negative zero: the cross product, and the flip that orients the plane, give components of −0.0,
for example (−0, 1, −0) next to a polygon's (0, 1, 0). Byte-wise de-duplication would store both.
The core therefore writes +0.0 for every zero component of a free plane, normal and d (d before
`plane_d_sign` is applied). A free normal that differs from a polygon's normal in the last bit
still costs its own entry.

**Relaxed cut rule** (`params.cut_rule = 1`, 0 by default; the user, 2026-12-25). For models whose
correct tree does not fit the format. The wrapper asks for it by itself after a budget error; the
core never switches it on. The tree is built as always, with one difference: a face that lies
across the split plane is cut only if it **really crosses a face that lies on the plane** (both
cover a common stretch of the line their planes share, `Geo::touches`): the one that gave the
plane or a coplanar one, since coplanar faces share one candidate. If only the infinite plane
runs through it, the face stays whole and goes to the side of its centre. `params.min_part`
(0 to 0.5, default 0) also keeps a face whole if the smaller piece would hold less than that share
of its area.

- A face kept whole can be drawn in the wrong order against faces on the other side of the plane.
  The report counts those pairs (`ORDER_RELAXED`, 6.1). They are never an error.
- A plane is rated as if the face were cut, so planes that keep every order are still preferred.
  A set that no plane splits further becomes one list, although it may hold a cycle; `lookahead`
  charges it 37 bytes per conflict edge on a cycle (if a child subobject is on one, as much as
  without the rule: a child's order is not traded for bytes).
- **List order: outer faces later** (the user, 2026-12-25). In a list without a cycle the usual
  valid order holds, ties in input order. Faces on a cycle have no right order; among them the
  one with more faces of the subobject behind its plane is drawn later (`Env::outer`,
  `Node::order`), ties in input order. It is a count, not a distance, so a decal and its wall tie
  and the decal stays on top. The edges inside a cycle are ignored: breaking the cycle at the
  innermost face and following the edges from there was worse than input order (DTrees, wrong rays
  773 with input order, 789 that way, 747 as built).
  - A child on a cycle is taken out of such a list and placed where it costs least
    (`place_child`, 5.4).
  - Measured on the written files with 600 eyes and 64 x 64 rays, input order against outer later,
    sizes equal. Wrong rays seen from outside / from inside the bounding box: DTrees 25384 to
    24509 / 63548 to 61468; bottles_in_crate 910 to 891 / 268 to 419; subobjects 6496 to 4216 /
    5477 to 8896; foliage_cluster 13003 to 13047 / 36868 to 36952. So it helps the view from
    outside or changes nothing worth mentioning, at the cost of the view from inside a closed
    shape. Wrong pairs never went up on the test and bench models.
  - The gain is small, because few faces are stuck: with greedy, 4 lists on foliage_cluster and 67
    on DTrees (`min_part` 0.05), each with 2 to 4 of them. Nearly all wrong pairs are between a
    face kept whole and the faces beyond the plane. Choosing the side of such a face by how far
    out it is, instead of by its centre, was tried in six variants and dropped: on DTrees all six
    gave more wrong rays from outside (787 to 2089 against 747).
- It applies to `greedy`, `lookahead`, `restarts` and `auto`. `none`, the baselines and the stub
  ignore it and echo `cut_rule` 0. Partial mode applies it to the translucent faces.
- Termination: every candidate plane has a member on each side. A piece that a plane has cut lies
  on one side of it for good, so the cuts are finite in number, and between two cuts both sets are
  strictly smaller.
- **Child subobjects** are ordered as in 5.4 and never cut. A parent's face kept whole can be wrong
  against a child too; `pairs` includes that, `SUBOBJECT_ORDER` does not. `pairs` also includes
  the pairs that are wrong with any rule (a knob through its door).

Measured with `auto`, 5 s, full mode. "Rays" = wrong ones of the bench's 48 × 40 × 40:

| Model | Rule 0: cuts, polygon / node bytes | Rule 1, `min_part` 0: cuts, bytes, wrong pairs, rays | Rule 1, `min_part` 0.05 |
|---|---|---|---|
| bottles_in_crate | 4, 2538 / 654 | 0, 2390 / 496, 24, 31 | same |
| chandelier | 12, 2984 / 782 | 12, 2984 / 782, 0, 0 | same |
| shrub | 26, 1850 / 622 | 22, 1702 / 614, 8, 31 | same |
| tree_tiers | 8, 1060 / 228 | 8, 1060 / 228, 0, 0 | same |
| foliage_cluster | 293, 12691 / 6958 | 142, 7104 / 4256, 1190, 424 | 119, 6253 / 3960, 1338, 625 |
| dtrees_3b_lod | 4319, 188474 / 66708, over | 1067, 69128 / 30054, 127414, 690, **over** | 822, 60063 / 30414, 109993, 747, **fits** |

The other bench models (banners, fence, glass_table, lantern, potted_plant, twin_doors, window)
come out the same under both rules with 0 wrong pairs. The rule does not pay on small models,
which fit anyway; it is a fallback, not a default.

### 5.3a Split planes set by hand

`Mesh.split_planes` / `split_subobject`: planes that the user gave, each in the space of its subobject. They are not
polygons: they are never written, never cut and take no part in the order. Equal planes, either way round, count once.

A node that has to split (5.2) rates them like free planes, and takes one only if faces of the middle lie on both sides
or are cut, faces lying on the plane not counted. So a plane is used at most once on a path, and it cannot repeat without
progress. Then (`Node::prefer_hand`):

1. Hand planes that cut nothing replace all other candidates.
2. Else, if another candidate cuts nothing, the hand planes are not used here.
3. Else the hand planes that cut replace all other candidates, unless `cut_rule` 1 is on: the relaxed rule is there to
   save cuts.

So every strategy, the search and its rollouts honour them alike. `none` and the baselines ignore them. A hand plane
that is used is written as a free plane (`node_plane_poly` -1). The report has
`"split_planes": {"given": K, "used": U, "cuts": C, "idle": [i, ...]}` if any were given: distinct planes, those in at
least one node, the faces cut at those nodes, and for every distinct plane in no node one index into `split_planes`
(the first of the equal ones). The search's work counts the hand planes of a node like its other candidates.

BSP.exe's `TRANSP 100` faces differ: they are part of its face list until it writes the file, so they can need cuts of
their own.

### 5.4 Modes and hierarchy

- **Full mode.** Every polygon is order-sensitive. This is the default and it stays the default:
  the probe of 2026-12-24 (section 2) showed that NewDark does not depth-test the faces of one
  object against each other, so only full mode gives a correct picture from every side. The
  earlier plan, to make `partial` the default once a z-buffer was confirmed, is dropped.
- **Partial mode.** An option for objects without the Transparency (alpha) property (section 2, "Correction"; the
  add-on's *Only see-through faces*, checked in DromEd 2026-12-29). Opaque polygons are not ordered and never cut. The tree covers translucent
  polygons only, and the opaque ones are drawn before it:

  ```
  tree is one list:   subobj(i) ─▶ raw(opaque…, translucent list)
  tree has a split:   subobj(i) ─▶ split(pgons_before = all opaque, plane, children…)
  ```

  This follows `format.md` section 5 and needs no extra node. It is valid only if opaque polygons
  are depth-tested and write depth. NewDark does that for an ordinary object, not for one with the
  Transparency (alpha) property. There a partial-mode file shows a far face over a near one wherever an opaque face of the object can hide another of its faces
  or stand in front of a translucent one; the translucent faces are still ordered among
  themselves. What it buys is size: no opaque face is cut. Nothing in the builder or the checker
  changes: `depth = "auto"` still checks a partial tree under `zbuffer_opaque`, which says the
  tree is what partial mode promises. Check it with `depth = "painter"` to count what NewDark gets
  wrong with the property. Partial mode also relies on "a
  split node draws `pgons_before` before its children". The old exporter writes such lists (on
  its dummy-plane split nodes) and they do get drawn in the game, but nothing proves they are
  drawn *before* the children. With `own_lists = "untrusted"` partial mode is refused with an
  error; use full mode then.
- **Legacy layout** (`strategy = "none"`, and any subobject whose tree is a single list): exactly
  what `io_scene_dark_bin.py:776-831` writes. Per subobject, in index order: `subobj`, then a raw
  node (no children), a `call` node (one child) or the chain of fork nodes (two or more; their
  rows in the node table are defined in 3.3). The core builds all of these, Python none.
- **Child subobjects** are ordered inside their parent's tree; see "Order of a child
  subobject" below. `none`, the baselines and `params.child_order = 0` do not: there a child
  hangs on the leaf of the parent's tree whose region contains `subobj_anchor`, after all of
  that leaf's polygons (`call(before = leaf list, callee = child's subobj node)`, several
  children on a fork chain, 3.3). With no split nodes that is the legacy layout.

**Order of a child subobject** (2026-12-24). In DromEd the user saw, in `features` exported with
`greedy`, a face painted over one in front of it. The cause: the child `flap` was called after
all five faces of the root, so it was always drawn last, also from where a root face is in front
of it. Until then neither the builder nor the checker compared a child with its parent's faces.

The rule (for `greedy`, `lookahead`, `restarts`, `auto`):

- In the parent's tree a child, with everything attached to it, is **one item that cannot be cut
  and has no plane**: a set of points in the parent's space whose hull holds the child. It is
  never culled. A face can hide it if a point of it lies behind the face's plane; it can hide the
  face if a point lies in front. (Exact for a child seen from every side: an eye on the line
  through a point of the face and a point of the child exists in both cases.) Two children can
  always hide each other, so they always need a plane between them.
- The driver of 5.2 orders it like a polygon, with three differences. A plane that would cut a
  child is no candidate. A child stays out of a split node's own lists, which hold polygons only.
  And where a child is on a cycle and every polygon plane cuts something, the zero-cut sweep of
  5.3 runs whatever the options say, along 13 fixed directions, the normals of the node's faces
  and the normals of the child's own faces.
- Emission: a leaf list with one child in it becomes `call(before, child, after)`. With
  `own_lists` other than `before_children_after` a call's after-list is not trusted; then a
  face that has to follow a child counts as in conflict with it and gets a plane instead.
- **Moving children.** With `subobj_motion` and `subobj_range` (3.2) the points are the hull of
  the joint's whole sweep: a slide adds the two end positions; a turn is covered in steps of at
  most 45°, each step by its two ends and the point where the tangents at the ends meet (about
  8 % outside the true arc). Joints of the child's own children are swept first. A point set
  above 4096 points is replaced by its bounding box (after a cut at a face's plane, by the part
  of the box on the kept side).
- **When no order exists.** A sweep that runs into a face of the parent (the swept points cross
  the face's plane and no tested direction separates them from the face) or into another child
  cannot be ordered as it is.
  - *Into a face that has the child's rest pose on one side:* the swept volume is cut back to
    that side of the face's plane (exactly: the points kept plus every crossing of the plane
    between a point kept and a point cut off). The child is then ordered for every pose in
    which it stays on that side. The face passed least far is taken first, and the test is
    repeated until nothing is in the way. This is the usual case: a door that fits its frame
    grazes the frame with a corner while it turns (the corner's radius is a little more than
    the door's height), and must keep the order for the rest of its swing. Warning
    `SUBOBJECT_MOTION` with the faces.
  - *Into a face the child rests on both sides of, or into another child:* the child is
    ordered for its **rest pose** only. Warning `SUBOBJECT_MOTION`, second wording.

  If a subobject still ends with a child on a cycle that no plane resolves,
  all its moving children fall back to the rest pose and the build is redone once. A child that
  cannot be ordered even at rest (it runs through a face) gets `SUBOBJECT_UNORDERED`; several
  such children in one list hang on a fork chain as in the legacy layout.
- **A child among faces that need planes of their own** (dense foliage; 2026-12-25). Every plane
  left at a node can run through the child, while the faces around it are on cycles that need
  more planes. One list for all of them would break the order of the parent itself, which the
  self-check refuses. Two steps, tried in this order; children are never cut:
  1. *A region of its own* (`add_child_planes`): the planes that touch the child on either side,
     along its face normals and the 13 fixed directions, are allowed to cut the parent's faces.
     Only if that makes the child's order right (no face on the cycle runs through it), or if one
     list would break the parent's order anyway; and not under `cut_rule` 1, which saves cuts.
  2. *Set aside* (`set_aside`, `place_child`): if a face does run through it, the faces get their
     tree without the child, and the child goes into the leaf list, at the index, where the
     faces in the wrong order with it cost least. It gets `SUBOBJECT_UNORDERED`, unless that
     cost is 0 and it is the only child there.
     - A face drawn before the child costs the share of the child's depth that lies behind the
       face, one drawn after it the share in front (`sides`). A plain count cannot decide about the
       face the child sticks out of, as either place counts as one wrong face.
     - The leaf's faces are sorted around the child as far as their own order allows
       (`around_child`).
     - Since 2026-12-29 also where one list would keep the order of the parent's faces. Before, the
       child then came last and showed through the parent: a box pushed 4 cm into a post had 214
       wrong rays, now 95, the least of all orders (simulated).

  Measured with a cube of a tenth of the model's width at 60 random places in `foliage_cluster`
  (greedy): exports 38 of 60 before, 60 of 60 after. Wrong pairs between cube and foliage, all
  places together, 343 before and 91 after; wrong rays 1541 and 176. Cost: 7 cuts, 255 polygon
  bytes and 258 node bytes on average. The warning errs on the safe side: in 6 of the 29 places
  that get it the checker finds no wrong pair, because the child is ordered as a volume.

What it does on the test models (greedy, full mode; "across" = the certificate's violations
between subobjects, joints at rest):

| Model | Before | After |
|---|---|---|
| features (the exported file's IR, 7 faces) | stone, card, ghost, card, lamp, then flap. Across 2: the flap against the card's far side and against the lamp | stone, ghost, card, **flap**, card, lamp. Across 0. Node bytes 62, unchanged |
| subobjects, subobjects_joints | forks 3, call 1; node bytes 297; across 413 | splits 3 (free planes), forks 0, calls 6; node bytes 412; across 4 (21 before 2026-12-29) |

The 4 left on subobjects are all between the door and its knob: the knob sticks through the
door's face, which no order can draw right (`SUBOBJECT_UNORDERED`). With the joints passed, the
arm and the lever get `SUBOBJECT_MOTION`: their turn dips 0.03 and 0.01 into the top of the
base, so they are ordered for every pose above it (same tree as for the rest pose, 412 node
bytes). The door slides clear and is ordered over its whole way.

twin_doors (bench model: two leaves flush in a frame, each turning a quarter about its bottom
edge) showed why the rest pose is not enough (DromEd, 2026-12-25, door open: the frame was
painted over the leaf in front of it). A leaf's top corner passes 0.0025 into the lintel's
bottom face. Ordered for the rest pose, the frame's outer faces came after the leaves in one
list: 380 node bytes, right only when shut. With the sweep cut back at the lintel, planes
along the posts and the lintel keep frame and leaves apart for every angle: 530 node bytes, no
extra cut. `tests/children.rs` checks open poses with the certificate and the rays.

Limits: the check of a sweep against a face tests 13 fixed directions and the normals of the
child's faces, not every separating axis, so it can fall back to the rest pose where an order
exists. The planes tried between a child and the faces around it have the same directions.
In the poses where a child does pass the face that limits it (the door's corner in the lintel),
the part beyond the face is drawn in the wrong order.
The engine facts this rests on are listed in section 12.

### 5.4a Hidden faces (`params.hidden = 1`, off by default)

`hidden.rs`. Faces and cut pieces that lie inside a closed solid part of the same subobject are left out of the tree and of
the file. Nobody outside a solid sees them, but for an edge up to about 4 ε wide.

- **Solid.** A group of opaque faces (no `FLAG_TRANSLUCENT`, no `FLAG_NO_COVER`) connected by edges, in which every edge is used
  as often in one direction as in the other and the volume is positive. An edge ends at every corner that lies on it, because cut
  models have a long edge on one side and several short ones on the other. A closed group with normals inward is a cavity.
- **Hidden.** The piece, moved 4 ε to its front and shrunk as much, has a winding number over 0.5 in a solid,
  no face of that solid crosses it, and no cavity is near. With warped faces the same must hold for a copy moved by the warps
  too; that copy alone would jump over a visible gap. Everything else is kept: a gap in a mesh costs bytes, not a hole.
- **When.** Whole input faces before the tree, pieces after each cut. If a cut leaves one side empty that way, no split node is
  written and the rest is ordered anew. The rollouts of the search subtract the bytes saved.
- **Report.** `hidden: {solids, faces}`: closed parts found, faces left out whole. `over_before_cuts` counts only the corners
  of a face that lie in no solid. `PIECES_MISMATCH` counts the pieces left out with the written ones.
- A subobject hides nothing of another one, since either may move.
- **Checked** (2026-12-29): sampled points of all removed surface of house_l, yard_large, wagon_m, DCart2, skelc2 and SyrKitFL_flat
  lie in a solid, except single points within 0.001 units of an edge.

### 5.5 Emission

`emit.rs` is the only code that reads `Traversal`. It maps the semantic tree to file fields:

| Semantic | File |
|---|---|
| plane of polygon k: (n, d) | normal index of k (Python), `d` = `plane_d_sign` × d |
| negative-side subtree, to be drawn first when the eye is on +n | `node_behind` if `eye_front_first = "behind"`, else `node_front` |
| list order | reversed if `list_order = "reverse"` |
| before / after | `node_before` and the list split |

Then it lays out the nodes (subobject blocks in index order, each tree in depth-first order),
orders the polygon records (grouped by subobject in index order, then by first appearance in
that subobject's node lists; the guarantees of 3.3), computes all byte offsets and fills the
budgets. Fork nodes are emitted literally and do not pass through the table above.

### 5.6 The order by what is seen (strategy `visible`, a test)

`visible.rs`. For models whose exact tree does not fit. It does not promise an order that is right from every side; it looks
for the one that shows the fewest errors.

1. Look at the model from 200 directions, 110 x 110 pixels each. Per pixel note which face should cover which. The weight is
   the share of the picture, times 3 if only one of the two has holes, times 2 if they are far apart. A face with holes counts as
   half solid (`FLAG_NO_COVER`). The real alpha was tried: 2.39 against 2.27 % wrong on tree 4a, so it is not passed in.
2. Order one list: single faces move while less is wrong. The best order is a weighted feedback arc set, which is NP-hard, so
   this is a local search.
3. Split where it saves most. A face goes to the side of its centre. The best 4 planes by a quick rating are tried with both
   sides newly ordered. Two children always get a plane between them if there is one. Hand planes go first.
4. Let every face look for a better place in the whole tree.
5. Cut. Faces that run through each other cannot be right uncut; they are 60 to 70 % of what is left. In 4 rounds the faces that
   cost most are cut, by the plane of the face that crosses them or by a split plane they lie across, until 99 % of the polygon
   bytes are used. Steps 1 to 4 then run again. A round that does not help is undone.
6. At the same time, do all this with more cuts: 12 rounds, and a fifth of the least gain a plane or cut must have. Keep the build with
   the better estimate, for each subobject on its own. Which one is better differs from model to model.

- A set whose rule has no conflict cycle gets its exact list, without steps 1 to 6. Decals keep the order of the input.
- Same input, same bytes: integer weights, no clock, no `sin` or `cos`, threads only share out work of fixed order.
- A 20 times longer search for step 2 to 4 (30 random restarts) gained 0.5 % on 4a. Cutting 119 faces gained 27 %.
- `report["visible"]`: planes, and the wrong pixels estimated from 96 other views; per subobject if the build with `more_cuts` was kept,
  and what the `other` one had wrong. Warning `ORDER_VISIBLE`.
- It has no fallbacks: too big without cuts means too big. The add-on uses it as a fallback for the other strategies
  ([which model gets it](../dev/addon.md#models-that-are-too-big)).
- `params.visible_rate = 1` makes the same estimate for the tree of any strategy: `report["rating"]`, wrong pixels in % (mean and worst
  view, the subobject with the most). It flatters `visible` a little, because that chose its order by the same kind of picture.
- Moving parts are ordered as one item, for the rest pose or their sweep, as in the exact tree.

Earlier tries without cuts (2025-12-25, `v4`) put faces into given planes with a fixed "outer faces later" rule and kept about
half of the unsorted errors. Here planes and order are chosen together, by what is seen.

Not done, proposals:

- **The user's own order in a box.** Pairs of faces whose order was set by hand would get a very large weight in step 1; the search
  then keeps them without another rule. Hand split planes already work.

---

## 6. Ordering checker (`tools/order_check`)

Input: a file-level model as JSON — vertices, polygons with flags, and the node list as it stands
in the file (type, plane, child references, polygon lists) — plus a traversal model. Two producers
feed it: a dump of the core's `Result`, and a `.bin` read back through session A's reader. The
checker computes its own planes from the emitted f32 vertices and interprets the node fields
literally. It never calls builder code.

### 6.1 Static certificate (exact, no viewpoints)

For every pair of polygons, the lowest common node gives their relation. Polygons of different
subobjects are compared too, if the model says where the subobjects are (`subobj_parent`,
`subobj_matrix`): all polygons and split planes are taken into the root's space, **with every
joint at rest**, and a call is followed into the subobject it calls. A called subobject's
polygons then stand between the call node's before-list and its after-list. Without that data
every subobject is checked on its own, as before 2026-12-24.

- **Static relation** (same list; a node's before-list against its subtree; a subtree against the
  after-list): i is always drawn before j. Required: i cannot occlude j, tested with the checker's
  own occ() and counting only order-sensitive pairs.
- **Split relation** (i and j under different children of a split node): required: every polygon
  under a child lies on that child's side of the emitted plane. Then a ray from an eye on one side
  can never meet the far child's polygons before the near child's.
- **Fork nodes** (3.3) give their two branches no order: the plane that decides it is not in
  the model. Required: no polygon of one branch can occlude one of the other, in either
  direction. The fork's own list is checked as a before-list.

**Pairs that may be drawn wrong** (`wrong`, `wrong_total`, `wrong_polys`; the tool's "wrong
pairs"). `hard` is a pass / fail measure: it also counts a polygon that lies across a split plane,
once per plane, whether or not that does any harm. For a tree that is wrong on purpose (the relaxed
cut rule of 5.3) the checker counts pairs instead: two polygons for which **some eye position
exists from which the one drawn first hides the other**. In lists that is the static relation. Across
a split plane, with i drawn first for eyes on side S: some point x of i lies in front of j's
plane and some point y of j behind i's, and the ray from y through x gets to side S beyond x (x is
on S, or y is on the other side and further from the plane than x). Every eye position counts, also
one inside the model, so the number is an upper bound for what a player can see. Fragments of one
input face count as faces of their own. Tests: every pair the rays see wrong is among the counted
ones (`tests/relaxed.rs`), and `bin_look.py eyes`, a random search for eye positions, found one for
every counted pair of the four small models in the table of 5.3.

**Grazing limit** (`Traversal.graze`, the builder's `params.graze`, CLI `--graze X`; 8.1). With
a share above 0 a polygon may reach across a plane, beyond the band, with a piece no larger than
a square whose side is that share of the largest side of its subobject's bounding box. The checker measures the box itself. Only faces
of the subobject being checked get it: a pair of faces of two subobjects is judged without it, as
the builder never grazes a child. What only this excuses is neither hard nor band. The self-check
then runs twice: the pass with the limit decides `ok`, and a pass without it finds the pairs that
only the limit lets through. They are counted and reported as `ORDER_GRAZED` (3.3). The warp band
of 8.1 is measured from the pass without the limit, so a pair that warp and grazing both excuse
is named by `EPSILON_BAND`.

Violations between two subobjects are also counted apart (`cross_total`, the tool's "across
subobjects"). Poses other than the rest pose are not checked by the tool or the self-check; a
test can pass the checker a model with the child's matrix turned (`tests/children.rs`).

A pass proves the order correct for every viewpoint, under the traversal model and the occ()
model. Violations are listed as pairs, in two classes: *hard* (violated by more than the band)
and *epsilon band* (inside the thick plane). The band is ε for flat faces and w of section 8.1
for warped ones, with dev measured by the checker itself: the largest off-plane distance over
all polygons that store the same plane, so the fragments of one warped face share the dev of
the whole face, as in the builder. Cost: milliseconds to a fraction of a second at 5000
polygons. The wheel includes it and the binding layer runs it on every export (`self_check`,
section 4).

### 6.2 Raster check (empirical)

As `algorithms.md` section 3.6:

- Views: 256 Fibonacci-sphere directions at each of 1.1, 1.5 and 3.0 × the bounding radius, plus
  two eyes per split plane (just in front of and just behind its polygon), plus optional eyes
  inside the bounding box.
- Per view: simulate the engine traversal to get every polygon's draw index; rasterise at 256²
  into per-pixel fragment lists with back-face culling per the model; count inverted
  order-sensitive pairs whose depths differ by more than a threshold.
- Output: error pixels and pairs per view, the worst views with eye positions, a histogram of
  offending polygon pairs, optional image dumps.

It catches what the certificate cannot: mistakes in the occ() model itself and float effects in the
emitted geometry. Like the certificate it follows calls into child subobjects, joints at rest;
the two branches of a fork are drawn in file order.

### 6.3 Checking the checker

- Mutations must be caught: swap the children of a split node, shuffle a list, flip
  `plane_d_sign`. Each must turn a clean result into errors.
- A cube in any order has none. `crossing_planes` uncut in one list has some.
- On random soups: certificate pass implies zero raster errors outside the epsilon band.

### 6.3a The tool, as built

- `tools/order_check/src/main.rs`: `order_check MODEL.json [--sweep] [--d-sign -1]
  [--front-first] [--list-reverse] [--zbuffer-opaque] [--epsilon X] [--flat] [--rays]
  [--verbose]`. Exit
  code 0 if the order is correct under the chosen traversal model, 1 if not, 2 on a bad file.
  `--sweep` prints all eight combinations of plane sign, child order and list order. `--rays`
  adds the raster check. `--flat` gives warp no allowance (8.1, the second pass).
- `MODEL.json` is "order-check-model/1": `vertices`, `polygons` (`verts`, `plane`,
  `translucent`), `nodes` (`type`, `a`, `b`, `plane`, `list`, `before`; an all-zero plane on a
  split node marks a fork), `subobj_node`, and optionally `subobjects` (`parent`, and `matrix`:
  the 3×4 map into the parent's space, row-major). With `subobjects` calls are followed.
- `tools/order_check/bin2json.py MODEL.bin [OUT.json]` writes that JSON from a `.bin` through the
  add-on's reader. It marks every polygon translucent and recognises a fork as a split node
  whose `behind` child is a subobject node. It writes `subobjects` from the child / next links
  and the stored transforms.
- `tools/order_check/test_roundtrip.py` is step 2 of 6.4: core result → wrapper encoder → bytes
  → reader → tool. It passes for `greedy` on six test models, the one with child subobjects
  included.
- The raster check of 6.2 is `raster()` in `src/raster.rs`, in a smaller form than planned: eye
  points on a Fibonacci sphere at 1.3 and 2.5 bounding radii (`raster_inside()`: spread in the
  bounding box instead; none per split plane), a grid of rays instead of a rasteriser, no image output. For each ray it compares
  the replayed draw order with the real depth order of the polygons hit. Hits within a small
  margin of a polygon's outline are ignored; without that, one grazing ray along the shared edge
  of two warped faces of DTrees was reported, a case the certificate counts as band, not hard.
  The vertex order of a polygon does not matter: a `.bin` lists a face clockwise seen from its
  front, the core's result counter-clockwise. Until 2026-12-25 the rays only hit faces listed
  counter-clockwise, so `--rays` on a converted `.bin` always reported 0 errors; the certificate
  was not affected. `test_roundtrip.py` now checks a wrong and a right file with rays.
- Certificate against rays (6.3), in `core/crates/darkbsp/tests/random.rs`: 36 trees the
  certificate accepts (9 models, 4 strategy variants, free planes included) show no ray error;
  unsorted lists and the old exporter's flat list show errors; a partial-mode tree is clean
  under the z-buffer model and wrong when read as a painter. The bench table has a
  `ray errors` column; DTrees with `greedy` has 0.
- Reading `own_lists` variants from a file is not in the sweep; the tool always reads a node's
  lists as before-children-after.

### 6.4 Split nodes without an oracle

The old exporter never writes a real split node, so no reference bytes exist for them. The plan:

1. **Byte oracle where one exists.** `strategy = "none"` through the Python writer must equal the
   old exporter's output (A's fixtures): polygon, vertex and node bytes.
2. **Round trip.** Core result → Python writer → `.bin` → A's reader → the same node list →
   checker. The file-level check must equal the core-level check. This catches encoding mistakes
   (offsets, field order, list split). The byte layout itself is confirmed by three independent
   readers (`format.md` 2.7).
3. **Stock files identify the traversal model.** LGS-built files must be correct under the true
   engine semantics. Run the checker over stock `.bin` files under every combination of
   `plane_d_sign` × `eye_front_first` × `list_order` × `own_lists` reading. The combination with
   near-zero errors across many files is the engine's convention; wrong ones give many errors.
   Independently, a split node's d compared with the d of a polygon using the same normal index
   gives the d sign with no rendering at all. The same files show where BSP.exe puts on-plane
   polygons and how it encodes an empty child. The user can provide such files later. They are
   game assets and stay **outside the repository**: `order_check` and `bench` take a directory
   path as an argument, nothing is copied into the tree, and results that are committed hold
   only aggregate numbers.
4. **DromEd probes** for whatever remains; the user can run them later. Because the model is a
   parameter, the same small model is exported once per variant and the user reports which one
   renders correctly. The probe list:

   | Probe | Settles |
   |---|---|
   | Two translucent quads, one per child of a split node, exported for each `plane_d_sign` × `eye_front_first` | split traversal and d sign (`format.md` test 3) |
   | Two overlapping opaque quads in the "wrong" order in one raw node | z-buffer for opaque polygons (test 1). **Run 2026-12-24: no depth test** (section 2), so `partial` does not become the default |
   | A translucent quad listed before, then after, an opaque quad behind it | `list_order`, and whether opaque-first is enough (test 2). **Run 2026-12-24** in one direction (opaque near, translucent far): forward order, and opaque-first is not enough |
   | A split node with polygons in `pgons_before`, then in `pgons_after`, that are only correct in that position | `own_lists` |
   | A split node with one child an empty raw node | `empty_child` (test 4) |
   | The first three again with the object's `Transparency (alpha)` property set | whether full mode is needed for such objects (test 7) |

Until step 3 or 4 has happened for split nodes too, every "0 errors" in this project means
"0 errors under H0". The first two probes are done; the split-node probes are not.

---

## 7. Benchmark (`bench/`)

- Models: A's JSON files; seeded generators inside `bench` for scale and stress (random triangle
  soup, crossed foliage cards, a ring of glass panes, a three-stick cycle, 1k–5k polygon props);
  `DTrees292` once it can be dumped to the JSON schema (needs a Blender run).
- Matrix: model × strategy × mode × seed, under a named traversal model.
- One row per run: polygon bytes and node bytes against their limits, faces in and out, vertices
  in and new, cuts, split nodes, leaves, depth max and mean, build time, check time, certificate
  violations (hard, epsilon band), raster errors (pixels, pairs, worst view, share of views with
  errors), slivers, T-junctions, traversal model, seed, parameters.
- Output: `results.jsonl` and a `summary.md` table per run, in a git-ignored directory. One
  command runs everything.

### 7.1 Measured, 2026-12-24

Full mode, traversal model H0, this machine. Commands (from `bench/`):
`cargo run --release -- --strategies none,greedy,lookahead,restarts,baseline_qbsp,baseline_old,auto ../tests/models`,
and for DTrees (the unpacked `tests/fixtures/ir/dtrees_3b_lod.none.json.gz`) the same with
`--time 60000`; lookahead on DTrees was run once, separately. Every tree strategy has 0 hard
certificate violations on every model; `none` and `baseline_old` fail it wherever a tree is needed.

Faces written (input → output); the old exporter's own files are the column `bsp` of
`tests/fixtures/README.md`:

| Model | in | old exporter | `baseline_old` | `baseline_qbsp` | `greedy` | `restarts` | `lookahead` | lower bound |
|---|---|---|---|---|---|---|---|---|
| nested_glass_boxes | 12 | 24 | 24 | 12 | 12 | 12 | 12 | 12 |
| crossing_planes | 2 | 3 | 3 | 4 | 3 | 3 | 3 | 3 |
| cyclic_quads | 3 | 6 | 6 | 7 | 5 | 5 | 5 | 3 |
| mixed | 17 | 27 | 27 | 32 | 21 | 21 | 21 | 21 |
| foliage_cluster | 50 | 374 | 374 | 786 | 343 | 337 | 296 | 182 |
| dtrees_3b_lod | 849 | 5515 | 5478 | 7638 | 5184 | 5019 | 3964 | 2168 |

Build time on DTrees: `greedy` 2 s, `restarts` 26 s (64 builds), `baseline_qbsp` 0.3 s,
`lookahead` 6 minutes. On foliage_cluster: 0.01 s, 0.14 s, 0.04 s and 0.6 s.
The DTrees `lookahead` figures (3964 faces, 6 minutes) were measured before `lookahead` had a time
cap. They can be rerun with `lookahead`, no time limit and a `work_limit` of 5e9 (not rechecked
since; `auto` at that limit writes 186114 polygon and node bytes, −27 %).

- **Lower bound** = faces in + `internal.min_cuts`: two faces that really touch cannot be ordered
  until one of them is cut along the line their planes share, and one cut of a face serves only
  the partners that meet it on that line (both sides of a double-sided face, all cards crossing
  on one axis). The bound counts touching pairs of which no two can share a cut. It is not
  tight. Its first version counted per partner plane, not per line, and was too high for cards
  that cross on a common axis; the simple models showed that.
- **DTrees does not fit in full mode with any strategy**: the best result (`lookahead`) is 144 kB of polygons
  against the limit of 65.5 kB. The bound alone leaves it open (29.7 kB of input plus 1319 cuts at
  the smallest possible 25 bytes is 62.7 kB), but a real cut through two edges costs 37 bytes,
  which gives 78.5 kB. In partial mode it needs no cut and fits (849 faces, 29.7 kB), because
  its leaf material counts as opaque; that holds only without the Transparency (alpha) property (5.4).
- **Where the cuts come from** (`internal.cuts_touching`): with `greedy`, 196 of 293 cuts on
  foliage_cluster and 1977 of 4335 on DTrees are cuts where the face that gave the plane really
  touches the face it cut. The rest, 33 % and 54 %, are cuts by the infinite plane of a face
  that is somewhere else. Of the pairs of faces that straddle each other's plane, 117 of 249
  (foliage) and 5035 of 7438 (DTrees) do not touch.
- **Free separating planes** (5.3) remove few of those: foliage_cluster 343 → 336 faces with
  `greedy` and 296 → 286 with `lookahead`; DTrees 5184 → 5087 with `greedy`. A plane that cuts
  nothing rarely exists inside a dense cluster.
- **Lookahead is the lever that works**: 14 % fewer faces than `greedy` on foliage_cluster, 24 %
  on DTrees. `restarts` with the default 64 builds gains 2 to 3 %.
- `baseline_old` writes the same face counts as the old exporter on the four small models and
  5478 against 5515 on DTrees; the old exporter's result depended on set order (fixtures README).

Later changes: with the candidate rule of 5.2 step 4, `greedy` on DTrees writes 5168 faces and
`restarts` 5053; the small models above are unchanged. With its time cap at the maximum of two
minutes, `lookahead` on DTrees wrote 5104 faces (measured before that rule).

`auto` with lookahead as its search, full mode, default budget of 5 s (faces written, what
`strategy_used` says, wall time):

| Model | greedy | `auto` | used | time |
|---|---|---|---|---|
| foliage_cluster | 343 | 343 | greedy (it fits, no search) | 0.02 s |
| `gen:cards:60:1` | 2010, over the polygon limit | 1603, fits | lookahead | 2.9 s |
| dtrees_3b_lod | 5168, over both limits | 5168, over both limits | greedy, with `TIME_BUDGET_REACHED` | 6.8 s |

On DTrees one greedy build takes 2 s, so 5 s rate only the first candidates of the top node and
the tree stays greedy's. The wall time passes the budget by about one greedy build: after the
deadline the rest of the tree is still built, with greedy picks.

Since 2026-12-26 the search is bounded by `work_limit`, not time, and `auto` always searches
(5.3). One build of DTrees in full mode, polygon plus node bytes (greedy 255182, 2 s):

| `work_limit` | Time | Bytes | Against greedy |
|---|---|---|---|
| 7e7 | 5.3 s | 252330 | −1.1 % |
| 1.2e8 | 7.0 s | 249656 | −2.2 % |
| 2.5e8 | 14.2 s | 228719 | −10.4 % |
| 7e8 | 48.8 s | 219375 | −14 % |
| 5e9 | 422 s | 186114 | −27 %, finished at 4.49e9 |

The same on the tree the export writes (relaxed order, `min_part` 0.05; greedy 90477 bytes, 2 s):
2.5e8 −5.8 % in 27 s, 7e8 −7.4 % in 45 s, finished at 2.7e9 −23.6 % in 155 s. The bench models
finish their whole search under 2e5 units; only shrub gains (1702 against 1850 polygon bytes).
`lookahead_width` 16, 32 and 64 gained nothing on the bench models; restarts gained 50 to 150
bytes on three small models, but are not used (5.3). Whole exports per Search effort: addon.md.

### 7.2 Simple models, 2026-12-24

The user's judgement on DTrees: it has many intersecting and noisy planes, is very hard to
optimise and likely cannot be made correct within the limits. It stays in the benchmark as a
stress case; the builder is judged by simpler models. `bench/models/` holds eleven clean objects
with few, deliberate intersections, each with a reasoned perfect result
(`bench/models/README.md`; the reasoning is not verified beyond what the builder reaches).
`core/crates/darkbsp/tests/simple.rs` holds these numbers as tests.

Cuts in full mode (`cargo run --release -- --strategies greedy,lookahead --modes full models`
from `bench/`; every result has 0 certificate violations and 0 ray errors):

| Model | faces | reasoned minimum | `greedy` | `lookahead` | lower bound |
|---|---|---|---|---|---|
| window | 26 | 0 | 0 | 0 | 0 |
| glass_table | 38 | 0 | 0 | 0 | 0 |
| bottles_in_crate | 62 | 0 | 4 (0 with `free_planes`) | 4 (0 with `free_planes`) | 0 |
| lantern | 48 | 2 | 2 | 2 | 2 |
| banners | 10 | 2 | 2 | 2 | 2 |
| potted_plant | 16 | 4 | 4 | 4 | 2 |
| twin_doors | 74 | 4 | 4 | 4 | 4 |
| tree_tiers | 20 | 8 | 8 | 8 | 8 |
| fence | 12 | 10 | 10 | 10 | 10 |
| chandelier | 68 | 12 | 12 | 12 | 12 |
| shrub | 24 | 22 | 26 | 22 | 22 |

- `greedy` reaches the reasoned minimum on nine of the eleven. Before the candidate rule of 5.2
  step 4 it needed 20 cuts on potted_plant and 8 on bottles_in_crate.
- bottles_in_crate is the case for free separating planes (5.3): no face plane passes between
  the separate bottles without cutting one, a free plane does. In partial mode it needs no cut.
- shrub (twelve cards, eleven crossings) needs `lookahead` to reach the minimum.

---

### 7.3 Census of further ideas, 2026-12-24

The user asked for further ways to cut less. Before building any, the core counts how much each
idea could save on the tree it builds anyway. `params.census = 1` adds `internal.census` to the
report and changes no tree; `python -I bench/census_table.py` prints the table from a bench run
with `--param census=1`.

Why the pair test itself is not on the list: with backface culling, face X hides face Y from
some eye exactly if a point of X is in front of Y's plane and a point of Y is behind X's plane.
That is the relation of 5.1, so it is exact for a pair, and two faces that straddle each other's
plane without touching are a real cycle of two, not a false one.

| Idea | What the census counts | Result |
|---|---|---|
| 1. Pairwise-correct tree. A face that crosses the split plane may stay whole in one child if no face of the other child is drawn wrongly against it: the eye on the positive side draws the negative child first, so the face must not hide anything there from such an eye, and the other way round (exact for two convex faces; the code is in commit 40417f1 and was removed with the experiment below). | Cuts where the face could have stayed whole: `whole_loose` against the faces wholly on the other side, `whole_strict` also against every other straddler. | Generated card clusters (10 seeds): 15 to 20 % strict, 46 to 64 % loose. Random triangles (10 seeds): 13 to 19 % and 32 to 55 %. foliage_cluster 14 % and 46 %. DTrees 2 % and 9 %. Simple models: none. |
| 2. One subtree per cycle group, drawn in fixed order through fork nodes. | Cuts of faces outside the cycle group of the face that gave the plane. | 0 on every model. Dropped. |
| 3. More planes: planes parallel to a face at any offset (they reuse a stored normal), and planes along 13 fixed directions. | At each node that cut something, the fewest cuts such a plane needs with a whole cyclic face on each side; saved cuts counted at the node only, and only cuts of faces that do not touch the face that gave the chosen plane. | Random triangles 56 to 72 % of the cuts, DTrees 38 %, foliage_cluster 8 to 14 %, card clusters 0 to 4 %, bottles_in_crate all 4. The 13 directions do as well as the face normals. An upper estimate: a cut avoided at one node may come back below it. Today's free planes get 7 to 13 % on the triangles and 2 % on DTrees. |
| 4. Bound by vertex cover. Two faces that touch need one of them cut along the line their planes share; one cut of a face along a line is a vertex, a touching pair an edge, and the fewest cuts are a minimum vertex cover (`cover.rs`, exact by branch and bound, a range when cut short). Valid for any correct tree, also a pairwise-correct one: every cut is one fragment and one plane, so it serves one (face, line). | `cover_lower`, `cover_upper`. | Equal to the matching bound of `min_cuts` except where several faces meet on one line: potted_plant 4 instead of 2, three double-sided cards on one axis 4 instead of 2. On ten of the eleven simple models the bound equals the cuts of the best tree, and on bottles_in_crate it is 0, which free planes reach. So those minimums are proven, given the argument above. On clusters the best tree has about 2 times the bound (cards, foliage), 3 to 4 times (triangles, DTrees). |
| 5. Search. | Rows of what lookahead rated (`picks`), and seconds per phase. | Lookahead replaces greedy's pick at 10 to 27 % of the nodes; in 9 of 10 of those it accepts more cut bytes at the node, in 8 of 10 the plane is better balanced, in half it breaks more conflict edges. So balance is worth more than a tie-break. Greedy on DTrees: 0.7 s conflict graph and 1.1 s rating the candidates, of 2 s; both are redone from nothing at every node. |

What followed: ideas 1 and 3 were built as opt-in parameters and measured on real trees (the
user, 2026-12-24: "Yes build"). Full mode; 10 seeds each of `gen:cards:30` and `gen:soup:100`;
every tree passed the certificate and the ray check.

**Idea 1 failed and is removed again.** Built as `params.keep_whole` (commit 491c1eb: the
builder, and a certificate that applied the pair rule at split nodes and counted faces reaching
over a plane). It kept 1 to 8 faces per model and the cuts did not go down: foliage_cluster 293
and 293 with greedy, 246 and 246 with lookahead; random triangles 3 % fewer; one card cluster got
worse. The census had overstated it: a face "fits" a child trivially when the other child holds
nothing, and that is no split. Counted honestly (both children must keep a whole face, and even
choosing the plane for the fewest cuts after keeping), 1 to 8 % of the cuts at the node are left.
The reason: a face in the cyclic middle of a node nearly always has a real, view-dependent
conflict with faces on both sides of the plane. The row of idea 1 above is that overstated count.

**Idea 3 works where faces are spread out**: `params.sweep_planes` (5.3). Cuts against no extra
planes, summed over the group:

| Group | greedy | 13 directions | + face normals (level 2) | 13 directions + free planes | lookahead | 13 directions | + face normals | 13 directions + free planes |
|---|---|---|---|---|---|---|---|---|
| random triangles, 10 seeds | 1818 | 1598 (median −12 %) | 1538 (−16 %) | 1519 (−16 %) | 1405 | 1177 (−15 %) | 1127 (−20 %) | 1097 (−23 %) |
| card clusters, 10 seeds | 3097 | 3067 (−1 %) | 3064 (−1 %) | 3049 (−2 %) | 2537 | 2501 (−1 %) | 2501 (−2 %) | 2485 (−2 %) |
| foliage_cluster | 293 | 282 | 282 | 280 | 246 | 244 | 244 | 241 |
| dtrees_3b_lod | 4319 | 4148 | 4123 | 4137 | not run | | | |
| bottles_in_crate | 4 | 0 | 0 | 0 | 4 | 0 | 0 | 0 |

No other test or simple model changes. Never worse on a simple model; worse on one card cluster
of ten by a few cuts. Time: greedy on DTrees 1.7 s plain, 2.7 s with the 13 directions, 7.8 s with
the face normals too; lookahead takes about twice as long with the 13 directions and up to 5 times
as long with the face normals. The census estimate
for DTrees (38 %) was the upper end it was labelled as: the real gain is 4 to 5 %, because a cut
avoided at one node mostly comes back below it.

So the remaining gap to the bound on dense clusters is not closed by more planes or by leaving
faces whole. What is left from the list is the search itself (idea 5): a score for greedy that
values balance, and not rebuilding graph and ratings at every node.

## 8. Robustness

| Issue | Handling |
|---|---|
| Plane classification | Thick planes: a vertex is on the plane if its distance is at most ε (plus warp, 8.1). Automatic ε = max(1e-5 × bounding radius, a few f32 ulps at the model extent). f64 arithmetic on f32 inputs. A polygon straddles only with vertices beyond both +ε and −ε. |
| Input precision | Blender stores coordinates as 32-bit floats, about 7 significant digits. The core reads exactly those values and computes in f64, so its own rounding is far below the input's. What is left is the input: ε covers f32 rounding, `planar_tol` covers faces that are warped in the model itself (8.1). |
| Plane drift | Planes are fixed once per input polygon. Fragments inherit them. |
| Cracks at cuts | Canonical edge direction and a shared vertex pool (3.4). |
| Slivers | No suppression in the first version: correctness comes first, and the thick plane already absorbs near-plane vertices. A fragment whose area is below 1 % of its face's area is counted and reported (`SLIVER`). The score does not penalise slivers. Measured with `greedy` in full mode: 92 slivers from 293 cuts on foliage_cluster, 1403 from 4335 on DTrees. |
| T-junctions | A cut vertex that lies inside an edge of a polygon which has no corner there is a T-vertex. This happens when a neighbour across a shared edge is not cut at the same point (it was peeled into a before or after list, or is opaque in partial mode), and far more often between two fragments of one face, when only one of them is cut again along their common edge. Counted and reported (`T_JUNCTION`), not repaired. Measured with `greedy` in full mode: 362 on foliage_cluster, 5252 on DTrees, 7 on mixed. Visual impact in the engine is unknown. |
| Coplanar faces | Same facing: no constraint, input order kept. Opposite facing: never both visible. |
| Interpenetrating faces | They appear as 2-cycles and are cut. |
| Degenerate input | Fewer than 3 distinct vertices, near-zero area, non-planar beyond `planar_tol` (8.1), non-convex, NaN: reported with polygon ids, no build. |
| Growth | A fragment with more than 255 vertices, more than 65535 polygons or vertices: reported as errors. |

### 8.1 Faces that are not quite flat

Real models have warped quads. In A's fixture `dtrees_3b_lod` (849 polygons, bounding radius 13.5)
140 faces are more than 1e-4 units off their plane. The worst is 0.008 units off, which is 0.27 %
of that face's diameter. Triangulating such a face costs about 25 polygon bytes. So the core
tolerates a small warp instead of rejecting it.

**The test.** For every input polygon:

- dev = the largest distance of one of its vertices from its plane, in model units. The plane is
  the `poly_planes` entry, or the Newell plane through the centroid if none is given.
- diameter = the largest distance between two of its vertices.
- `NOT_PLANAR` ⇔ dev > max(ε, `planar_tol` × diameter).

The tolerance is a ratio **relative to the face size**, not to the model radius: a warp is a
property of the face, and models differ in size by orders of magnitude. Default 0.01, which is a
square quad folded by about 4.6° along its diagonal and 3.7 times the worst DTrees face. That
default rests on this one model. 0 means strict (ε only); the accepted range is 0 to 0.1.
Convexity is tested on the polygon projected onto its plane. The core's test is the one that
counts: the wrapper should not run a stricter test of its own before the call.

**Classification: a warped face is placed as if it were flat.** A vertex of polygon B is on the
plane of polygon A when its distance is at most

> w(A, B) = ε + dev(B) + k · dev(A)

k is `params.warp_band`, 0 to 1, default 1. There are two rules:

- **k = 1, the default: w = ε + dev(A) + dev(B).** The warp of A widens A's plane for every
  face near it. A face inside that band gets no cut and no order against A, also a flat one.
  Few cuts. This is the rule the core always had.
- **k = 0: w = ε + dev(B).** The warp of a face widens no plane for another face. A flat face
  is judged exactly against every plane, also against the plane of a warped face. So two flat
  faces are always ordered exactly, however warped the faces around them are. More cuts.

Which rule is the default, and an export option for it, is open with the user. Until then the
default is k = 1 and no file changes: 56 of 56 measured rows (60 builds, 2026-12-26, the
export's defaults) give the bytes they gave before k existed. Only one of them, DTrees, keeps
warped faces. Three rocks with more warp (`warp_cost.py`) were built too: two give the same
bytes, and `rock_fan12` (`planar_tol` 0.1) changes by the cut fix below alone, 22440 to 22345
bytes. A dev(A) of at most ε counts in full under both rules: it is
rounding, not shape. So a model without warped faces builds the same with every k. The checker
takes the same k (`Traversal.warp_band`) and the report echoes it. Measured 2026-12-26
(`tools/nonplanar/warp_cost.py`): values between 0 and 1 give no better trade than the two ends.

The same w is used in occ() (5.1), in partitioning and in cutting. Under both rules:

- A polygon is always on its own plane, so the termination argument of 5.2 holds.
- A warped polygon classified with dev(B) of slack behaves like its flat projection, so a plane
  crosses its outline at most twice and the convex cut stays valid. That is my reasoning, not a
  proof: `internal.uncuttable` counts the cases where it fails, and is 0 on every model measured.
- Cut vertices lie on real edges. A fragment is never further off the plane than its source, so
  it inherits the source's plane and dev, and nothing is tested again.
- The two pieces of a cut share one chord. Where several vertices of the outline are in the
  band between the two sides, only the one nearest the plane joins both pieces. Until
  2026-12-26 all of them did. For a flat face they lie on one line, so nothing showed; the
  pieces of a warped face overlapped (found with View.exe: 11 pairs on the sphere below, 2.6 %
  of its surface, with k = 0; a few pairs in some builds with k = 1 too).
  `PIECES_MISMATCH` (3.3) now checks every build.

With k = 0 there is no rule for faces that touch. A neighbour that shares a corner of A lying
off A's plane is cut by A's plane like any other face (if it is flat), or counts as on it (if
that corner is within its own warp). Tried and dropped, measured on the sphere below:

- The band of k = 1 kept between faces that share a corner. Not simulated: of the 653 band
  cases of the k = 1 build only 96 were between faces that do not touch, so little would change.
- The band of k = 1 kept at the shared corners only, fading along the edges. 60 views: wrong
  pairs 124 -> 106, cuts 107 -> 186. (k = 0 in the same 60 views: 44 pairs.)
- No slack even for the polygon's own warp, except on its own plane: a saddle then cannot be
  cut by a plane almost parallel to it. 544 cuts instead of 279 and the same picture (200 views:
  0.016 % / 0.025 % of the pixels, against 0.017 % / 0.024 %; the 544-cut build was measured
  before the overlap fix below).

**The price.** A warped face B is ordered and cut as the flat polygon on its stored plane. Its
real surface is up to dev(B) away from that.

- A part of B that reaches less than dev(B) across a plane is not cut off, and B counts as lying
  on one side.
- So a pair with at least one warped face can be drawn in the wrong order. What can show is a
  strip at most dev(B) deep, but the two faces can be far apart in depth.
- With k = 1 the same holds for every face within dev(A) of the plane of a warped face A, so
  two flat faces can be drawn in the wrong order too.
- With k = 0 models with warped faces get more cuts, because their flat neighbours are cut.
- Simulated with the painter model H0 (section 2), not seen in DromEd, on a noisy sphere whose
  triangles were merged into warped fans (190 faces, `core/tests/fixtures/warped_rock.json`,
  `planar_tol` 0.1, worst dev 0.036), 200 views. Two numbers where the culling matters: faces
  culled by the winding of their triangles / by their stored plane (H0).

  | | k = 1 (default) | k = 0 |
  |---|---|---|
  | pixels that show a farther face | 0.080 % / 0.077 % | 0.017 % / 0.024 % |
  | wrong pairs seen | 248 / 256 | 103 / 115 |
  | of them two flat faces (winding) | 12 | 0 |
  | cuts | 107 | 279 |
  | polygon / node bytes | 10113 / 3616 | 16309 / 6610 |

  The same sphere with warps inside the default 0.01: 31 / 58 pixels with k = 1, 2 / 2 with
  k = 0. So there is no safe value of `planar_tol` above 0, only smaller errors.
- With the DTrees numbers dev is at most 0.008 units.
- Tolerated faces with dev > ε are listed in the `OFF_PLANE` warning, and `counts.max_off_plane`
  gives the largest dev.
- An exact order needs flat faces: `planar_tol` 0, and triangulate what `NOT_PLANAR` then names.

**The checker** measures dev itself, from the emitted vertices against each polygon's stored
plane, and applies the same w: a polygon may reach across a plane by ε plus its own dev plus k
times the dev of the face that owns the plane. Its dev is the largest of all polygons that
store the same plane, because the fragments of one face share the dev of the whole face.
Violations between ε and w count as epsilon band, not as hard, so a tolerated face does not fail
the self-check.

**Grazing limit** (`params.graze`, 0 to 0.1, default 0 = off). Faces that reach a tiny bit
across a plane cost a cut each, and nobody can see the difference. g is the share times the
largest side of the subobject's bounding box; a piece of a face is small if its area is at most g²,
a square with side g.

- A face that **crosses** a plane (corners beyond w on both sides) with a small piece on one side
  counts as wholly on the other side. That piece causes no cut and no conflict.
- The area decides, not how far the piece reaches: what can be seen wrong is an area. At the same
  file size a limit on the reach gave 1.2 to 2.3 times the wrong area on four of the seven models that are
  too big (4aTree 3.3 % of the picture against 1.8 %), about the same on the other three.
  Simulated, 2026-12-29.
- All other tests stay exact. A face that does not cross keeps its side, however close it is: a
  decal in front of a wall stays in front of it for that pair.
- A third plane can still undo that. A tilted plane that grazes both can put the decal behind it
  and the wall in front of it, and then the wall hides the whole decal. `ORDER_GRAZED` names the
  pair.
- The same rule serves the conflict graph, the plane choice, partitioning, cutting and the free
  and sweep planes (`Geo::classify`, `Geo::signs_at`). The volume of a child subobject is never
  grazed.
- The values outside 0 to 0.1 are clamped. `none` and the baselines ignore the limit and echo 0.
- The price is a face with a small piece across a plane being drawn as if it had none: that
  piece is wrong, or in the case above a whole face close behind it. The report names the pairs
  (`ORDER_GRAZED`, 6.1). How this looks in DromEd: [plane-choice.md, section 4](../research/plane-choice.md).
- With 0 every output is the same, byte for byte, as without the parameter.

**The second pass.** A band count above 0 is not left as a bare number:

- The self-check runs the certificate again with dev = 0 for every face (`certify_flat`;
  `order_check --flat`). What was band is a violation there.
- Its wrong pairs (6.1), minus those of the first pass, are the pairs the band lets through.
  `EPSILON_BAND` gives their number in `msg` and their faces in `polys` (faces that
  `ORDER_RELAXED` or `SUBOBJECT_ORDER` already name are left out).
- With k = 0 every such pair has at least one warped face: two flat faces are judged the same
  in both passes. With k = 1 a pair of two flat faces near a warped one can be among them.
- The number is an upper count: every pair an eye could see wrong if each face were flat on its
  stored plane, however thin the strip. On the sphere above it names 3336 pairs and 188 of 190
  faces (k = 0: 2907 and 186); the simulation showed 248 to 256 pairs in 200 views (k = 0: 103
  to 115).
- For a warped face the stored plane is only near the surface, so pairs with a warped face can
  be missing or too many. Zero pairs is no proof.
- `self_check.epsilon_band`, `self_check.hard` and `ok` are as before. The file is written.
- The ray check (6.3) does not see these pairs: it skips hits closer than
  1e-4 r + 2 × (largest dev in the subobject) to an outline or to each other.

---

## 9. Milestones

| # | Content | Done when |
|---|---|---|
| M0 | Interface freeze: dataclasses, `.pyi`, pure-Python stub | Stub passes the budget tests on A's models (polygon-chunk byte totals of `tests/fixtures/README.md`, column `none`; fit flags). D can import it. |
| M1 | Workspace, geometry kernel, emission, native `none`, wheel | Native `none` returns the same buffers as the stub on all A models. The wheel builds with the spike's workaround and imports under Python 3.11. Kernel property tests pass. |
| M2 | `order_check`: certificate, traversal simulator, rasteriser, CLI | Mutation tests are caught; cube passes; uncut `crossing_planes` fails. |
| M3 | `greedy`; full and partial mode; a double-sided test model | On A's models: zero violations under H0, the expected cut counts, fewer polygon bytes than the old exporter's `bsp` fixtures on every model that needs cuts, no opaque polygon cut in partial mode, no cut between the two sides of a double-sided face. |
| M4 | `bench` with generators | One command writes the table: `greedy` against the old exporter's fixture numbers. |
| M5 | `baseline_old`, `baseline_qbsp`, `lookahead`, `restarts`, full `auto` | The table covers all strategies; a fixed seed reproduces identical bytes; `restarts` is never worse than `greedy`; `greedy` is never above `baseline_qbsp` in bytes. |
| M6 | Blender smoke test, 4.5 and 5.3 | `build()` from `foreach_get` buffers gives the same result bits as the CLI on the same model. |
| M7 | Round trip through A's reader; traversal sweep | File-level check equals core-level check. With stock files: a table of error rates per traversal variant. |

The checker (M2) comes before the strategies (M3) so that each strategy is checked from its first
run. M7 depends on A's reader and on session D's writer: encoding real split nodes and
interpolating fragment attributes from the derivation table are D's work, not part of these
milestones. The stock-file half of M7 waits for the user's files and does not block the rest.

---

## 10. Risks

1. **Traversal semantics are guesses.** A tree that is perfect under H0 can render wrong in the
   engine. Mitigation: everything is parametrised; stock files or DromEd settle it (6.4).
2. **Before/after lists with real planes were never exercised** by the old exporter (it writes
   after = 0 everywhere, and its split nodes carry a dummy plane). If they misbehave,
   `own_lists = "before_only"` or `"untrusted"` works but costs cuts.
3. **Partial mode is wrong for an object with the Transparency (alpha) property** (section 2), and the file cannot
   tell. `full` is the default; `partial` is an option for the other objects (5.4).
4. **Order across subobjects.** Since 2026-12-24 a child is ordered against its parent's faces
   and against its siblings (5.4), and the checker covers that for the rest pose. What is left:
   poses other than rest are covered by the builder's swept volume but by no check; the joint
   axis, unit and sense are taken from the exporter, not from the engine; a child whose sweep
   meets a face is right at rest only; and the new layout uses a call node's after-list and
   calls from deep in a tree, neither of which the old exporter ever wrote. If the engine
   handles one of them differently, `params.child_order = 0` gives the old layout back.
5. **The occlusion test is conservative.** It may report cycles that no viewpoint realises and so
   cut more than needed. The benchmark will show whether a tighter test is worth adding.
6. **Budget.** A model over roughly 1770 quads does not fit, whatever the tree. The report says
   "over budget before any cut" in that case. Pre-merging coplanar faces is the lever, and it is
   outside the first version.
7. **Node sphere.** The core copies the subobject's sphere into every node, as the old exporter
   does. If the engine culls or tests sides with it, a subtree sphere may be needed.
8. **Checker independence is limited.** Separate code, own arithmetic, but the same author and the
   same model of the engine.
9. **Toolchain.** Only the windows-gnu build is proven. `rayon` threads inside Blender's process
   are untested.
10. **Float edge cases.** Thick planes make classification consistent, not exact. The checker's
    epsilon-band class measures what is left.

---

## 11. Decisions (user answers, 2026-12-24)

| # | Question | Answer | Where it lands |
|---|---|---|---|
| 1 | Stock Thief 2 `.bin` files? | Can be provided later. They stay outside the repository; tools take a path. | 6.4 step 3, M7 |
| 2 | DromEd probes? | Possible later. | 6.4 step 4 (probe list) |
| 3 | NewDark only? | Yes. The software renderer is out of scope. `full` stays the default until the z-buffer is confirmed, then `partial`. | header, section 2, 3.2 `DEFAULT_MODE`, 5.4 |
| 4 | Search time during export? | One to two minutes on large models is acceptable. Default 5 s stays; up to 120000 ms allowed. Replaced on 2026-12-26 by a counted work limit; there is no time limit by default (5.3). | 3.2, 5.3 |
| 5 | Non-convex / non-planar faces? | Assume flat, planar, convex faces. The core only reports; the wrapper may repair cheaply, with an opt-out. | 3.4 |
| 6 | Coplanar pre-merge? | Stays with the user in Blender. Out of the first version. | 5.3, risk 6 |
| 7 | What to optimise? | A simple BSP, optimised for the final file size: fewest new faces from cuts first, then fewer splits, then balance. | 5.2 cost model, 5.3 objective and `greedy`, M3 to M5 |
| 8 | Float precision? | The user notes that tolerance errors can be high with Blender data. Blender stores f32; the core computes in f64. | section 8, 8.1 |

| 9 | Design approved? | Yes, 2026-12-24: "Approve the design; C can go ahead." | status line |
| 10 | Only `none` and `greedy` first? | No: "Plan to build all." | 5.3, M3 to M5 |
| 11 | Partial mode after the depth-test probe? | "Keep the partial as a weaker option." `full` stays the default. This replaces the second half of row 3. | section 2 "Probe result", 3.2 `DEFAULT_MODE`, 5.4, risk 3 |
| 12 | A model whose correct tree does not fit? | Build v5 (cut only where faces really cross) as an automatic fallback and warn with the number of possibly wrong pairs (2026-12-25). Trees without any cut (v4) are rejected. | 5.3 "Relaxed cut rule" |

Also decided: the Python writer's support for real split nodes, and the interpolation of fragment
attributes from the derivation table, belong to the wrapper session D (section 1, section 9).

Nothing in the design existed only for the software renderer, so nothing is removed: `full` mode
and the `painter` check model are still needed in NewDark (section 2). No question is open on the
core's side. What remains open is listed in section 12.

---

## 12. Unverified

- Every field of the traversal model (section 2) except `depth` and the `list_order` of a raw
  node, and therefore every "correct" in this document for a tree with a split node.
- Partial mode with moving parts that have see-through faces (the add-on sorts these in full).
- Whether a `subobj` node may be the callee of a `call` node inside a deeper tree. The old
  exporter only calls it from the root. The child ordering of 5.4 relies on it.
- That a call node draws its after-list after the called subobject has been drawn, and that
  the parent's transform is in force again there. The old exporter always wrote an empty
  after-list.
- The joint: that it turns about and slides along the subobject's own x axis, that the range
  is in radians and model units, the sense of a positive angle, and that the game never moves
  a joint outside the stored range (3.2).
- That a child's split planes and polygons are used in the child's own space, moved by its
  transform and joint, as the checker assumes for the rest pose.
- That a split node draws `pgons_before` before its children when it has a real plane and real
  subtrees. Partial mode and the before-lists of 5.2 depend on it.
- That PyO3's typed `PyBuffer` accepts a signed 32-bit buffer where unsigned is expected. If not,
  the binding tries both formats. To check at M1.
- The per-polygon material that the brief lists as an input is left out on purpose (3.4). If
  pre-merge is added later it comes back as an optional field.
- The soundness arguments for `facing_child`, for termination and for the certificate are my own
  reasoning. They are not taken from a source and are not yet tested.
- Session A's `docs/model_ir.md`, writer and bpy-free reader exist (`cleanup/a` 580a6d8). I read
  the IR doc, the fixture README and the writer's geometry and node code; the reader
  (`binreader.py`) I have not read, so the checker's input schema is not yet aligned with its
  output. `model_ir.md` says the core "reads and writes this shape"; in this design the core
  takes flat buffers and the wrapper maps the IR (3.4).
- The fork plane: the engine evaluates normal index 0 with d 0 there, so the order of sibling
  subobjects may depend on the view. Not tested.
- The rule for fragment vertex normals (3.3) is a choice, not something the format prescribes.
- Warped faces (8.1): the default `planar_tol` of 0.01 comes from one model and is untested. The
  band rule and its "at most two crossings" argument are my own reasoning. With warped faces the
  order is guaranteed only up to the band. How the engine triangulates and culls a warped polygon
  is unknown; the raster check will assume a fan from the first corner.
- maturin with `manifest-path` into a workspace crate plus `python-source`: read in the docs, not
  built. `rayon` in the windows-gnu wheel: not built.
- That cargo-fuzz does not work on windows-gnu: from memory.
- Runtime expectations come from the micro-benchmark in `algorithms.md` 3.7, extrapolated.
- The `node_num` field of the subobject header stays Python's business; its meaning under real
  trees is unknown.
