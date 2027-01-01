# The BSP core

`darkbsp` takes a mesh as flat buffers. It returns:

- the polygons to write, some of them cut
- the node table
- a report

The core does not know Blender. For details see [core.md](../design/core.md): section 3 has the API, section 5
the algorithms.

How to read the pictures on this page:

- Numbers follow the order in the tree. Colour is the depth in the tree.
- A solid plane is the plane of a face. A hatched plane is a *free plane*: it belongs to no face.
- Red edges are new edges from cuts.
- `tools/docs_media/split_planes.py` draws them from the core's result (`node_plane`, `node_plane_poly`,
  `poly_source`).

## From faces to a tree

![Potted plant: faces that get cut, the two split planes, the pieces](media/sp_plant.png)

*`potted_plant`, 16 faces: three crossing leaf cards on a pot.* [Turntable clip](media/planes_orbit.mp4).

The core does this for the faces of each node:

1. Find out which face must be drawn first. Face A can hide face B if a corner of B is behind A's plane and a
   corner of A is in front of B's plane. Then B goes first. This rule can ask for too much, never for too little.
2. If there is no cycle, write one sorted list. It is right from every side and needs no cut. Any convex solid
   ends here, for example a box. The pot above does too.
3. If there is a cycle, take out the faces that can safely go first or last. They stay uncut. The rest needs a
   split plane.
4. Choose a plane. A plane without cuts wins. Plane 1 is the pot's top and separates pot and cards for free.
   Otherwise the strategy decides. Plane 2 is a card's own plane and cuts the other cards.
5. Cut, then repeat on both sides.

After that:

- The core lays out the nodes.
- The Python binding (`core/crates/darkbsp-py`) runs the pair check of
  [`order_check`](tools.md#order_check-is-the-order-in-this-file-right) on the result.
- In a strict tree, an order error inside a subobject stops the export (`SELF_CHECK_FAILED`).

## Reading the tree level by level

![Lantern: root plane, then two, then three planes](media/sp_levels.png)

*`lantern`, 48 faces, 3 planes, 2 cuts.*

- Plane 1 is the root. It splits everything.
- Plane 2 splits only one side of plane 1.
- Plane 3 splits only what is left there.

Each plane is therefore drawn only inside the region that it splits.

## Strategies

| Name | What it does | Use |
|---|---|---|
| `auto` | Runs `greedy` twice (by bytes, and by the cuts expected further down), then `lookahead` within a counted work limit, and keeps the best. Same input, same bytes on any PC | Default |
| `greedy` | Takes a plane without cuts, else the one whose cuts add the fewest bytes | Fast, repeatable |
| `lookahead` | Tries the 8 best planes of each node to the end, then chooses | Fewer cuts, slower |
| `restarts` | Builds 64 times with random picks among the 4 best planes, keeps the best | Small gain, for comparison |
| `visible` | A test: the order that shows the fewest errors, with few cuts ([core.md 5.6](../design/core.md)) | Trees that are too big for an exact tree |
| `none` | Builds no tree, keeps the input order | Comparison with the old exporter |
| `baseline_qbsp` | Textbook BSP: splits by every face plane | Shows what stopping early saves |
| `baseline_old` | The old exporter's sort: cuts, but one fixed list. Fails the check wherever a tree is needed | Comparison |

The work limit (`Options.work_limit`, default 250 million) counts the faces the search rates,
not seconds, so a faster PC finishes sooner but writes the same file. `auto` searches with
look-ahead one level deep first, then two levels, then to the leaves, first with the expected-cuts
score and then by bytes, all within one limit, and keeps the best tree
([core.md 5.3](../design/core.md)): a search cut off deep in the tree gains almost nothing, a finished shallow one
gains a lot (DTrees, strict tree: −10 % bytes at 250 million, −27 % when the full search finishes at
about 4500 million; the export of DTrees needs an allowed overhang and [gains less](addon.md#search-effort)). The add-on's *Search effort* sets the limit ([addon](addon.md#export-dialog)).
`time_budget_ms` still exists as a wall-clock cap for experiments; a reached time limit is
reported as `TIME_LIMIT_REACHED`, because then the result depends on the PC.

![Shrub: cuts of three strategies](media/sp_shrub.png)

*`shrub`, 12 crossing double-sided cards (24 faces).* All three trees are correct.
They need 52, 26 and 22 cuts. 22 is the lower bound for this model (two per crossing pair).

## Free planes

Only planes of faces:

![Bottles in a crate with face planes only](media/sp_bottles_full.png)

With *Free split planes* on:

![Bottles in a crate with free planes](media/sp_bottles_free.png)

*`bottles_in_crate`, 62 faces.*

- Face planes only: 4 cuts in the crate's rim.
- With free planes: no cuts. Planes 3 and 6 are free, the other four are planes of faces.
- The user found both versions right in DromEd. The option is off by default in the core; the add-on turns it on.

## Split planes set by hand

A face of a material with *BSP split planes* gives its plane to the tree. The core gets the planes apart from the faces
(`Mesh.split_planes`); where a node must split and such a plane divides it, the plane goes before the core's own, as
[core.md 5.3a](../design/core.md) says. The user's side: [add-on reference](addon.md#split-planes-set-by-hand).

## Child subobjects and joints

A child subobject is, for example, a door leaf or a lid.

- It has its own tree.
- In its parent's tree it is one item that cannot be cut.
- The parent's planes must separate it from the parent's faces and from other children.
- For a moving child the core uses the whole volume that the joint sweeps.

![Twin doors: planes of the frame level by level](media/sp_doors.png)

*`twin_doors`, the frame's tree.*

- Planes 1 and 2 lie along the posts.
- Plane 3 is a free plane between the lintel and the leaves.
- Plane 4 is a free plane between the two leaves.

The core uses free planes around children even if the option is off.

Special cases:

- The sweep runs into a parent face. The door leaves do this at the lintel, by 0.0025 units. The core keeps the
  part of the sweep on the child's own side and warns with `SUBOBJECT_MOTION`.
- A child runs through a face at rest, like a knob through its door. No order is right, and the core warns with
  `SUBOBJECT_UNORDERED`.
- A child sits among faces that need cuts of their own, for example in dense foliage. In a strict tree the core may
  cut the faces around the child to give it its own region. If a face runs through the child, the core orders the
  faces first. Then it puts the child where the fewest faces are wrong, usually with `SUBOBJECT_UNORDERED`.

Joints:

- The joint axis is the child's own x axis. For a part limited on Y or Z the add-on turns the part's frame first
  ([joint numbers](addon.md#joint-numbers)).
- The rest pose always counts as part of the joint's range.
- A maximum below the minimum is read as the same range with its ends swapped.
- The turn direction of a positive angle in the engine is not verified.

## Relaxed cut rule

The add-on turns this rule on when a tree does not fit; the core never does it by itself
([rules](addon.md#models-that-are-too-big), [pictures](results.md#relaxed-order)).

- `cut_rule = 1` cuts fewer faces. A face kept whole goes to the side of its centre.
- `min_part` also prevents cuts that would leave a very small piece.
- The report counts the face pairs that can be drawn in the wrong order (`ORDER_RELAXED`, key `pairs`).
- Foliage gets much smaller. Small models gain almost nothing.

### List order under the relaxed rule

The relaxed rule can leave a list with a cycle. The faces on it have no order that is right from every side.

- Faces outside the cycle keep their valid order.
- Faces on the cycle: outer faces are drawn later. A face is further out if more faces of its subobject lie
  behind its plane.
- Equal counts keep the input order. A decal therefore stays above its wall.
- A child on a cycle is taken out of the list and put where the fewest faces are wrong.

What to expect:

- The view from outside gets a little better or stays about the same. The view from inside a closed shape can get
  worse ([numbers](results.md#relaxed-order)).
- Few faces are affected. Most wrong pairs are between a face kept whole and faces beyond the split plane.
- Strict trees do not use this rule.

## Parameters

`Options.params` is a dictionary of numbers.

| Key | Default | Meaning | In the dialog |
|---|---|---|---|
| `free_planes` | 0 | 1 = also planes that pass between two faces | Free split planes |
| `sweep_planes` | 0 | 1 = planes in gaps along 13 fixed directions, 2 = also along face normals | Sweep planes |
| `cut_rule` | 0 | 1 = relaxed cut rule | Set by the fallback |
| `warp_band` | 1 | 0 to 1: the share of a face's warp that counts for its neighbours too. 1 = smaller file, 0 = flat faces are ordered exactly | Not quite flat faces: Smaller file sends nothing, Better order 0 |
| `min_part` | 0 | Smallest piece a cut may leave, as a share of the face (0 to 0.5). Needs `cut_rule` 1 | Set by the fallback |
| `lookahead_width` | 8 (16 in a portfolio) | Planes tried per node | No |
| `portfolio` | 0 | 1 = `auto` runs five different searches on several threads, each with the whole work limit | Search effort Thorough and Maximum |
| `graze` | 0 (off) | 0 to 0.1: a face is not cut if its piece across a plane is no larger than a square with this share of the model's size as its side | Allowed overhang; raised for a model that is too big |
| `hidden` | 0 (off) | 1 = faces and pieces inside a closed solid part are not written ([core.md 5.4a](../design/core.md)) | Leave out hidden faces |
| `search_reach` | 0 (off) | `auto` does not search if greedy's tree is over a size limit by more than this factor | 1.5, always |
| `progress` | 0 | 1 = print the search's progress to stderr | 1, always |
| `lookahead_depth` | to the leaves | Levels looked ahead | No |
| `restarts`, `top_k`, `temperature` | 64, 4, 40 | Random search | No |
| `child_order` | 1 | 0 = children hang in the tree as in the old exporter | No |
| `visible_fill` | 0.99 | `visible`: share of the polygon bytes that cuts may fill. 0 = no cuts | No |
| `visible_cut_rounds` | 4 | `visible`: rounds of cuts | No |
| `visible_both` | 1 | `visible`: also build with more cuts (3 x the rounds, 1/5 of `visible_gain`) and keep the better one. 0 = off | No |
| `visible_views`, `_size`, `_hole`, `_gain`, `_planes`, `_tries`, `_rounds` | 200, 110, 0.5, 10, 1000, 4, 6 | `visible`: the search | No |
| `visible_rate` | 0 | 1 = estimate how much of the picture is wrong, for any strategy: `report["rating"]` (0.1 to 0.3 s) | Set by the fallback |
| `census` | 0 | 1 = extra counters for `bench/census_table.py` | No |

## Where to look in the code

Rust, in `core/crates/darkbsp/src/`:

| File | Content |
|---|---|
| `lib.rs` | Options, input and output types |
| `validate.rs` | Input checks: planar, convex, degenerate |
| `geom.rs` | Vectors, planes, side tests, cutting with shared vertices |
| `conflict.rs` | Which face must be drawn first, cycles |
| `strategy.rs` | Splitting loop, strategies, free and sweep planes, relaxed rule |
| `child.rs` | Children as items in the parent's tree, swept joints |
| `visible.rs` | The order by what is seen |
| `emit.rs` | Tree to nodes and polygon order. Only this file knows the traversal model |
| `report.rs` | The build from start to end, sizes, counts, warnings |
| `control.rs` | Progress and cancel of a build on another thread |
| `cover.rs`, `census.rs` | Lower bound for the cuts, extra counters |
| `model_json.rs`, `generate.rs` | Test models: JSON loader and generators |

Python, in `core/python/darkbsp/`:

| File | Content |
|---|---|
| `__init__.py` | `build`, and `start` for a build in the background ([core.md 3](../design/core.md)) |
| `_types.py` | Mesh, Options, Result |
| `_stub.py` | Used if the native module is missing. It does not sort, and the report says so |
| `mtl.py` | `darkbsp.mtl`: the rules of `.mtl` files ([material builder](material-files.md#material-builder)). Not part of the BSP core. No stub: `ImportError` without the native module |

Section 4 of core.md still shows an older layout with a `strategy/` folder.
