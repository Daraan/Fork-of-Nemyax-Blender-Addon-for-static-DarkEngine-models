# The BSP core

`darkbsp` takes a mesh as flat buffers and returns the polygons to write (some of them cut), the node table
and a report. It never sees Blender. The API is in [core.md 3](../design/core.md), the algorithms are in
core.md 5. This page is the short version, with pictures.

The pictures on this page are drawn by `tools/docs_media/split_planes.py` from the core's own result
(`node_plane`, `node_plane_poly`, `poly_source`). Numbers follow the tree order, colour is the depth in the
tree. A solid plane is the plane of one of the model's faces, a hatched one is a *free plane* that belongs to
no face. New edges made by cuts are red.

## From faces to a tree

![Potted plant: faces that get cut, the two split planes, the pieces](media/sp_plant.png)

*`potted_plant`, 16 faces: three crossing leaf cards on a pot.* [Turntable clip](media/planes_orbit.mp4).

For the faces of one node the core does the following:

1. **Who must be drawn before whom?** Face A can hide face B if a corner of B is behind A's plane and a
   corner of A is in front of B's plane. Then B goes first. This may ask for more than needed, never for less.
2. **No cycle?** Then one sorted list is right from every side: no plane, no cut. A box or any other convex
   solid ends here. Above, the pot is one such list.
3. **A cycle?** Faces that everything else allows to be first or last are taken out and stay uncut. The rest
   needs a split plane.
4. **Choose a plane.** One that cuts nothing wins. Plane 1 above is the pot's top: it separates pot and cards
   for free. Otherwise the strategy picks one; plane 2 is a card's own plane and cuts the other cards at
   the crossing line.
5. **Cut and repeat** on both sides.

The core then lays out the nodes. The Python binding (`core/crates/darkbsp-py`) runs the pair check of
[`order_check`](tools.md#order_check-is-the-order-in-this-file-right) on the result before it is returned. An order error inside a subobject makes the export fail (`SELF_CHECK_FAILED`) instead of writing a
wrong file.

## Reading the tree level by level

![Lantern: root plane, then two, then three planes](media/sp_levels.png)

*`lantern`, 48 faces, 3 planes, 2 cuts.* The root plane splits everything. Plane 2 splits only what is on one
side of plane 1, plane 3 only what is left there. That is why each plane is drawn clipped.

## Strategies

| Name | What it does | Use |
|---|---|---|
| `auto` | `greedy`; if that is over a size limit, `lookahead` within the time budget, and the better one | Default |
| `greedy` | A plane without cuts if there is one, else the one whose cuts add the fewest bytes | Fast, repeatable |
| `lookahead` | Tries the 8 best planes of each node to the end before it chooses | Fewer cuts, slower |
| `restarts` | 64 builds with random choices among the 4 best planes, keeps the best | Small gain, for comparison |
| `none` | No tree, input order | Comparison with the old exporter |
| `baseline_qbsp` | The textbook BSP that splits by every face plane | Shows what stopping early saves |
| `baseline_old` | The old exporter's sort: cuts, but one fixed list. Fails the check wherever a tree is needed | Comparison |

![Shrub: cuts of three strategies](media/sp_shrub.png)

*`shrub`, 12 crossing double-sided cards (24 faces).* All three trees are correct. The textbook BSP cuts 52
times, `greedy` 26 times, `lookahead` 22 times, and 22 is the lower bound for this model (two per crossing pair).

## Free planes

![Bottles in a crate with face planes only](media/sp_bottles_full.png)

![Bottles in a crate with free planes](media/sp_bottles_free.png)

*`bottles_in_crate`, 62 faces.* Top: only planes of faces, 4 cuts in the crate's rim. Bottom: *Free split
planes* on. Two of the six planes (hatched, 3 and 6) belong to no face, and nothing has to be cut.

The option is off by default. In DromEd the user found the `bottles` files right, with and without free
planes.

## Child subobjects and joints

A child subobject (a door leaf, a lid) has its own tree and hangs in its parent's tree as one item that
cannot be cut. The parent's planes have to separate it from the parent's faces and from other children. For
a moving child the core uses the whole volume that the joint sweeps, not only the rest pose.

![Twin doors: planes of the frame level by level](media/sp_doors.png)

*`twin_doors`, the frame's tree.* Planes 1 and 2 lie along the posts. Plane 3 runs between the lintel and the
leaves and plane 4 between the two leaves. Both are free planes. The core uses free planes between children
even when the option is off.

- If the sweep runs into a parent face, as the leaves do at the lintel by 0.0025 units, the core keeps the
  part of the sweep on the child's own side and warns with `SUBOBJECT_MOTION`.
- If a child runs through a face at rest, like a knob through its door, no order is right
  (`SUBOBJECT_UNORDERED`).
- The joint axis is the child's own x axis. Which way a positive angle turns in the engine is not verified.

Known bug (2026-12-25): a child placed inside dense foliage can end in `SELF_CHECK_FAILED`, which cancels the
export. A fix is approved but not in this version.

## Relaxed cut rule

With `cut_rule = 1` a face is cut only if it really crosses the face that gave the plane. A face that only
the endless plane runs through stays whole and goes to the side of its centre. `min_part` also refuses cuts
that would leave a very small piece. The result is much smaller for foliage, and some face pairs can be drawn
in the wrong order; the report counts them (`ORDER_RELAXED`, key `pairs`).

The core never turns this on by itself. The add-on does when a tree does not fit
([how](addon.md#models-that-are-too-big), [pictures](results.md#relaxed-order)). Small models gain
next to nothing from it.

## Parameters

`Options.params` is a dictionary of numbers. The dialog reaches only some of them.

| Key | Default | Meaning | In the dialog |
|---|---|---|---|
| `free_planes` | 0 | 1 = also planes that pass between two faces | Free split planes |
| `sweep_planes` | 0 | 1 = planes in gaps along 13 fixed directions, 2 = also along face normals | Sweep planes |
| `cut_rule` | 0 | 1 = relaxed cut rule | set by the fallback |
| `min_part` | 0 | 0 to 0.5: smallest piece a cut may leave, as a share of the face; only with `cut_rule` 1 | set by the fallback |
| `lookahead_width`, `lookahead_depth` | 8, to the leaves | Planes tried per node, levels looked ahead | no |
| `restarts`, `top_k`, `temperature` | 64, 4, 40 | The random search | no |
| `child_order` | 1 | 0 = children hang in the tree as in the old exporter | no |
| `census` | 0 | 1 = extra counters for `bench/census_table.py` | no |

## Where to look in the code

All in `core/crates/darkbsp/src/`. (core.md section 4 still shows an earlier layout with a `strategy/`
folder.)

| File | Content |
|---|---|
| `lib.rs` | Options, input and output types |
| `validate.rs` | Input checks: planar, convex, degenerate |
| `geom.rs` | Vectors, planes, side tests, cutting with shared vertices |
| `conflict.rs` | Who must be drawn before whom, cycles |
| `strategy.rs` | The splitting loop, the strategies, free and sweep planes, the relaxed rule |
| `child.rs` | Children as items in the parent's tree, swept joints |
| `emit.rs` | Tree to nodes and polygon order; the only place that knows the traversal model |
| `report.rs` | The build from start to end, sizes, counts, warnings |
| `cover.rs`, `census.rs` | Lower bound for the cuts, extra counters |
| `model_json.rs`, `generate.rs` | Test models: JSON loader and generators |

The Python side is `core/python/darkbsp/`: `_types.py` (Mesh, Options, Result), `_stub.py` (used when the
native module is missing; it does not sort and says so in the report).
