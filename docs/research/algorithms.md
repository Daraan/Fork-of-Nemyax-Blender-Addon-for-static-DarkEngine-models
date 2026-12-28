# B2: Algorithms for BSP ordering of Dark Engine `.bin` models

Status: research, 2026-12-24. Format facts (byte costs, node semantics, z-buffer use) are
**parameters** here. B1 (`format.md`) fixes them.

Citation marks: **[v]** means verified this session (source opened or its abstract/index
checked). **[m]** means cited from memory and not re-checked. Treat [m] numbers as
approximate.

---

## 0. TL;DR

- **Build around the pairwise "can occlude" relation, not around "split until every leaf has
  one polygon".**
  - A set of one-sided polygons whose occlusion digraph has no cycle can be drawn in one
    fixed order from every viewpoint, with no split node and no cut.
  - A cycle needs a **split node** (31 bytes). It needs a **polygon cut** only when no
    cut-free separating plane exists.
  - One-sided 2-cycles need each polygon to straddle the other's plane, for example
    intersecting faces. Mutually facing faces, such as a room interior, have **no** edge.
  - Double-sided faces cycle much more easily, but usually one of their own planes resolves
    the cycle at zero cuts.
- **Top recommendation: a conflict-driven greedy BSP with a byte-cost score** (candidate D+A
  below).
  - Recurse. Stop as soon as the node's conflict graph is acyclic and emit a topologically
    sorted static list.
  - Otherwise pick the plane that breaks the most conflict edges for the fewest added bytes.
  - In partial mode, only order-sensitive polygons count and get split. Order-insensitive
    straddlers go to either side whole.
  - Add randomised restarts (C) as the "try harder / over budget" mode, and lookahead or beam
    (B) as a comparison point.
- **Checker:** an exact static certificate (viewpoint-free, cheap) plus an independent
  software rasteriser with per-pixel fragment lists over about 800 viewpoints. The rasteriser
  counts mis-ordered fragment pairs.
- **Rust verdict: justified, but not for every part.**
  - Measured cost of one polygon-vs-plane classification: Rust about 12 ns, CPython 3.11
    about 670 ns, CPython 3.13 about 715 ns, so 55 to 60 times faster.
  - A sampled-candidate greedy builder would run in a few seconds in pure Python.
  - Search (restarts, lookahead), the full conflict graph and the raster checker need minutes
    in Python and about a second in Rust.

---

## 1. Context: what the current code does (baseline)

`io_scene_dark_bin.py` on `main`, lines 1681–1765:

- `split_plane()` / `rate()` sorts candidate faces by `(-distance of the face plane from the
  set centroid, -area)`.
  - It takes the first one: a face whose plane passes far from the centroid, then the largest
    such face.
  - This is **not** least-crossed or balance scoring. It never counts splits.
- `slash()` cuts every other face with `bmesh.ops.bisect_plane(dist=0.05)`. It then assigns
  each face by the **sign of its centroid** (`a >= 0` goes front).
  - Faces coplanar with the plane go to "front" arbitrarily.
  - The plane is recomputed from vertex coordinates on each pass.
- `walk()` flattens the tree into **one static list**: front paths reversed, then back paths.
  `reorder_faces()` rebuilds the bmesh in that order.
  - The writer (lines 780–826) emits per subobject one raw node, or one split node per
    child link for the subobject hierarchy. That node lists **all** faces of the subobject
    in that one order.
  - `encode_split_node` writes normal index 0 and d = 0, so the old exporter produces **no
    BSP planes at all**. Read in this session.
  - The order is the same for every viewpoint, so it cannot be correct for a model whose
    occlusion relation is cyclic. The "3ds + external BSP.exe" option exists for real BSP
    output.

WIP branch `origin/Developement---No-PIL`, `DarkBinImportExport/testing/SortingHelper.py`:

- `ExportFace.FaceVisible(f1, f2)` is exactly the "can occlude" test of section 2: "some
  vertex of f2 is behind f1's plane AND some vertex of f1 is in front of f2's plane", with
  eps 1e-2.
- `_FaceVisibleNPworks` builds the full n×n matrix.
- `getConflicts*` read the upper triangle of the matrix (conflicts under the current order).
- `SortingAlgorithms.kOpt*` swap faces to minimise the upper-triangle sum.
  - That is a local-search heuristic for the **minimum feedback arc set / linear ordering
    problem**.
  - It never splits, so it minimises the number of violated pairs but cannot reach zero when
    there is a cycle.
  - It is prior art for candidate D. The new design adds SCCs plus splits to remove the
    residual conflicts.

**Baselines to benchmark against:**

1. A port of `rate()` plus centroid assignment.
2. Classic least-crossed + balance (section 3.1).
3. BSP.exe output, if the user supplies it.

---

## 2. The model that everything else uses

**Polygon.** A convex, planar polygon with a plane `(n, d)` computed **once**, from the
float32 coordinates that get written. Fragments inherit the parent's plane and never
recompute it. Flags: `transparent`, `double_sided` (if the format or engine has it),
material, subobject.

**"A can occlude B" (one-sided, back-face culled).** Suppose a ray from eye E hits A at p and
then B at q, and both faces point towards E.

- E is in front of A, and q lies beyond A, so q is behind A's plane.
- E is in front of B, and p lies between E and B, so p is in front of B's plane.
- Therefore `occ(A,B) ⇔ ∃ vertex of B with dist_A < −ε ∧ ∃ vertex of A with dist_B > +ε`.
  This is a necessary condition. Adding a projection-overlap test makes it tighter, but it
  is conservative as is.
- **Edge B→A means "draw B before A".** A static list is correct for all viewpoints iff it is
  a topological order of this digraph.

The relation gives these cases:

- The faces of a convex closed polytope (normals outward) have no edges at all, so any order
  works. This is Schumacker's priority-cluster observation.
- Mutually facing faces (a concave corner or room interior seen from inside) have no edge
  either: B lies wholly in front of A, so A cannot hide B. Expect 0 cuts and 0 split nodes.
- Coplanar faces facing the same way have no edge, so any order works. Use a stable
  tie-break: input order, so decals stay above their base.
- Coplanar faces facing opposite ways are never both visible.
- **A one-sided 2-cycle needs each polygon to straddle the other's plane.** `occ(A,B)` and
  `occ(B,A)` together force parts of B on both sides of A's plane, and vice versa.
  - The typical case is intersecting faces, such as foliage cards crossed in an "X". There a
    cut is unavoidable.
  - Longer cycles (3 or more) can occur without any straddling: the classic cyclic overlap
    of three sticks.
- **Double-sided polygons.** For the relation, treat a double-sided polygon as two one-sided
  polygons with opposite normals. For bytes and order it stays **one record**.
  - Suppose B lies wholly in front of A's plane. Then "A before B" is required when the eye
    is behind A, and "B before A" when it is in front of A. At record level that is a
    2-cycle, so no static list works.
  - **A's own plane resolves it as a split node with zero cuts.**
  - So double-sided foliage costs mainly nodes (31 bytes each), and cuts only where cards
    intersect.
- **Two separate costs.** Breaking a cycle always costs a split node (N bytes plus, if the
  plane is new, a 12-byte normal entry). It costs polygon cuts only if no candidate plane
  separates the cycle without straddling. The score must price both.

**Engine parameters B1 must provide** (the algorithms branch on them):

| Parameter | Effect |
|---|---|
| Back-face culling per polygon, and whether a double-sided flag exists | Decides whether the one-sided relation applies |
| Are opaque polygons z-tested and z-written? Do transparent ones z-test without z-write? | Decides whether partial mode is valid and which pairs are sensitive (section 4.3) |
| Split-node traversal: where node-own polygons are drawn (before, between or after the children) | Leaf and list semantics |
| Can a node hold an arbitrary ordered polygon list (raw/call nodes)? | Static-order leaves without split nodes |
| Must a split plane be a polygon plane, or can it be any `(n, d)`? | Allows free separating planes that cut nothing |
| Bytes: polygon header `H`, per-vertex ref `r`, vertex `V`, uv `U`, normal or light record, split node `N`, per-polygon list entry `l` | Byte-cost function |
| Hard limits: 16-bit offsets per chunk, index widths | Budget constraints |

**Byte cost of one split** of a k-gon into a k1-gon and a k2-gon, with k1 + k2 = k + 2:
`Δ = H + 2r + l + (new vertices not already created by a neighbour's split) × (V + U + light)`.
Each split node adds `N`.

What the old writer uses, read this session from `extend_faces` and `encode_*_node` (B1 has
the authoritative layout):

- Textured polygon record: `<HHBBHf` header (12 bytes), plus 6 bytes per vertex (vertex,
  light and uv index, 2 bytes each), plus 1 trailing byte. So H ≈ 13 and r = 6: a triangle
  is 31 bytes, a quad 37.
- Each polygon also costs a 2-byte offset in its node's list, so l = 2. The offsets are
  16-bit (`pack('<H', addr)`), which is what caps the polygon chunk at 64 KB.
- Split node: N = 31 bytes (`<B16sHHf3H`). Its plane is a **normal index plus d**, so an
  arbitrary plane costs one extra 12-byte normal entry if no existing normal matches.

Scale, assuming textured polygons and that the polygon chunk is the binding limit:

- 65535 / 37 ≈ 1770 quads, or 65535 / 31 ≈ 2110 triangles, **before** any split.
- *If* that holds, models with "a few thousand" faces are over the limit before BSP starts.
  Pre-merging (section 3.4) would then be the biggest single lever.

---

## 3. Topics

### 3.1 Split-plane selection heuristics (autopartition)

- **Fuchs, Kedem, Naylor (1980)** introduced BSP trees for a-priori visible-surface ordering
  [m]. Their heuristic picks, from a few candidates, the polygon plane that splits the fewest
  others.
  - "On visible surface generation by a priori tree structures", SIGGRAPH '80, Computer
    Graphics 14(3):124–133.
- **Thibault & Naylor (1987)** discuss plane-selection heuristics that trade splits against
  balance [m].
  - "Set operations on polyhedra using binary space partitioning trees", SIGGRAPH '87.
- **The common "BSP FAQ" formulation** (folklore, not Thibault–Naylor's exact formula) uses
  `score = K·splits + |front − back|` with K about 3–8 [m]. Some versions add a
  minimum-balance ratio. Pick the minimum score.
- **Naylor (1993)** defines tree quality as the **expected cost** of operations under a
  probabilistic model [v, abstract]. Planes are chosen to minimise that expected cost, not
  the worst case. Details from memory [m]: a node's cost includes the probability that a
  query visits each subtree, roughly proportional to region size.
  - "Constructing good partitioning trees", Graphics Interface '93,
    <https://graphicsinterface.org/wp-content/uploads/gi1993-27.pdf>.
  - For painter's ordering, every polygon is visited on every frame, so the query-cost part
    matters little for us. The useful part is the idea of a **weighted cost objective**.
- **Quake 2 qbsp3, `SelectSplitSide`** [v] scores each plane as
  `value = 5*facing − 5*splits − abs(front−back)`.
  - It adds `+5` for axial planes and `−1000·epsilonbrush` for planes that cut a brush by
    less than 1 unit (sliver avoidance).
  - It skips planes that would make a tiny volume, and hint faces override everything.
  - Source:
    <https://github.com/id-Software/Quake-2-Tools/blob/master/bsp/qbsp3/brushbsp.c>.
  - Two takeaways: reward coplanar "facing" polygons, which are absorbed for free, and
    explicitly penalise near-tangent cuts.
- **Random sampling of candidates.** Evaluating every polygon plane costs O(m²) per node.
  Evaluating k random candidates (k = 16–64) costs O(k·m) and is reported in practice to be
  nearly as good [m]. Paterson–Yao's random autopartition (3.2) is the extreme case, with
  k = 1.
- **Byte-weighted cost (recommended).** Replace `splits` with Σ Δbytes over straddling
  polygons (section 2), so splitting a 9-gon costs more than splitting a triangle.
  - Optionally weight balance by bytes as well.
  - Score:
    `S(P) = Δbytes(P) + w_bal·|B_front − B_back| − w_cop·(coplanar bytes absorbed) +
    w_sliver·(#fragments with height < h_min)`.
  - Planes that cut nothing and have polygons on both sides are "free cuts" (Paterson–Yao),
    so take them immediately.
  - Deduplicate candidate planes first: many polygons share a plane.
- **Conflict-weighted variant (for D).** Rank candidates by
  `Δbytes − w_c·(#conflict edges / cycles broken)`, and consider only planes of polygons that
  lie in non-trivial SCCs, plus free separating planes.

### 3.2 Search beyond greedy, and known results

- **Hardness.**
  - Finding a minimum-cut **autopartition** is NP-hard even for segments in the plane.
    Deciding whether a cut-free autopartition exists is also NP-hard [v, from a thesis
    summary and the paper index; full text not read].
    Source: de Berg & Khosravi, "Optimal binary space partitions for segments in the plane",
    IJCGA 22(3):187–206, 2012 (COCOON 2010), <https://doi.org/10.1142/S0218195912500045>.
  - So exact optimisation is out. Heuristics plus search are the right tool.
- **Bounds (Paterson & Yao 1990)** [m].
  - "Efficient binary space partitions for hidden-surface removal and solid modeling",
    Discrete & Computational Geometry 5:485–503.
  - Random autopartition has expected size O(n log n) for disjoint segments in 2D and O(n²)
    for disjoint triangles in 3D.
  - Some 3D inputs (Chazelle-type grids) need Ω(n²) fragments in any BSP.
  - Tóth improved the 2D lower bound to Ω(n log n / log log n) [m].
  - Survey: C. D. Tóth, "Binary space partitions: recent developments", MSRI Publ. 52
    (2005) [m].
  - Real models behave far better than the worst case. Near-linear growth with 10–50 %
    fragmentation is typical folklore [m]. Measure it on our own models.
- **Evolutionary and global search.** Cassen, Subramanian & Michalewicz, "Near-optimal
  construction of partitioning trees by evolutionary techniques", Graphics Interface '95
  [v, title and abstract only]. They treat tree building as an optimisation problem with cost
  metrics for rendering and point location.
  - <https://graphicsinterface.org/wp-content/uploads/gi1995-31.pdf> (a scan; numbers not
    extracted, so no quantitative claim is made here).
- **Practical options, cheapest first:**
  1. **k-step lookahead.** At a node, score each of the top-k candidates by its own Δ plus
     the best greedy Δ in both children (depth 2). Cost is about k× greedy per level.
     Catches "a cheap cut now forces an expensive cut later".
  2. **Beam search.** Keep the B best partial trees, expanded in breadth-first order (the
     frontier is a set of open nodes). Cost is about B·k× greedy. Search spaces for whole
     trees are awkward, so lookahead is usually the better value.
  3. **Randomised restarts.** Pick a candidate with probability proportional to
     `exp(−S/T)` among the top-k, run R independent builds (embarrassingly parallel) and keep
     the best by objective. This is the simplest way to turn time into bytes.
  4. **Simulated annealing / subtree re-optimisation.** Moves: re-pick the plane at node v
     and rebuild v's subtree greedily. Accept by the Metropolis rule on total bytes.
     Re-optimising a subtree is local, so it is cheaper than a full rebuild. This works best
     as a polish after (3).
  5. **Branch and bound.** Exact search over plane choices for small subproblems only: a
     non-trivial SCC with at most about 12 polygons. Lower bound: each remaining 2-cycle
     needs at least one cut of its cheaper polygon. Useful for the hard foliage clusters,
     never for the whole model.
- **Expected gains.** Greedy-to-search gains in the literature are typically single-digit to
  roughly 20 % fewer fragments [m]. For us the payoff is binary near the budget edge: fit or
  don't fit. Search is therefore worth running **only when greedy exceeds the limit**, or as
  an opt-in.

### 3.3 Ordering without splitting

- **Schumacker et al. (1969)** [m] introduced priority clusters. Polygons inside a cluster
  get a viewpoint-independent priority (for example the faces of a convex object), and
  clusters are separated by planes so that cluster order is computed per frame.
  - "Study for applying computer-generated images to visual simulation", AFHRL-TR-69-14.
  - This is exactly the "static list inside a leaf, BSP between clusters" design.
- **Newell, Newell & Sancha (1972)** [m] give the viewpoint-dependent depth sort with overlap
  tests, splitting only on cycles. That is per frame, so it is useful as the checker's
  reference idea, not for us at build time.
- **Chen & Wang, "The feudal priority algorithm on hidden-surface removal", SIGGRAPH '96**
  [v, abstract: two phases, claims fewer splits than BSP].
  - Detail from memory [m]: the preprocessing builds a priority tree from one-way and two-way
    priority relations between polygons, and splits only where relations are two-way.
  - It is close in spirit to candidate D. Copy:
    <https://discmaster.textfiles.com/file/16650/SIGGRAPH%201996:%20Proceedings.iso/pc/papers/chen/paper.pdf>.
- **Snyder & Lengyel, "Visibility sorting and compositing without splitting…", SIGGRAPH '98**
  [v, abstract: detects occlusion cycles and handles them by compositing or by merging them
  into one layer, without splitting].
  - Detail from memory [m]: an occlusion graph between objects, cycles found as SCCs.
  - <https://www.microsoft.com/en-us/research/publication/visibility-sorting-and-compositing-without-splitting-for-image-layer-decompositions/>.
- **de Berg, de Groot & Overmars, "Perfect binary space partitions"** (CGTA 1997) [m] tests
  whether a BSP with zero cuts exists. That is polynomial in some restricted cases and
  NP-hard for autopartitions in general (see 3.2).

Practical recipe:

1. Build the conflict digraph over the node's polygons with `occ()` from section 2. Prefilter
   with bounding spheres and plane-side tests. Add an optional exact projection-overlap test
   (two convex polygons can overlap from some viewpoint unless a separating plane exists),
   which removes false edges.
2. Run Tarjan SCC, O(V+E).
   - Every SCC of size 1 is trivially orderable.
   - The condensation DAG gives a static order between SCCs.
3. **Stop criteria, so no further split is needed:**
   - the graph is acyclic: emit a topological order;
   - the set is coplanar (any facing);
   - the set is convex (all pairs mutually "behind", which is a special case of acyclic).
4. **Breaking cycles needs geometry, not only graph cuts.**
   - A minimum feedback arc set (Eades, Lin & Smyth, "A fast and effective heuristic for the
     feedback arc set problem", IPL 47, 1993 [m]; also what the WIP kOpt does) tells you
     which **order violations** are cheapest to tolerate.
   - To get zero violations, every cycle must be separated by a split plane.
   - **First try cut-free planes:** the planes of SCC members that straddle nothing in the
     node. This always works for double-sided pairs where one lies wholly on one side of
     the other. Cost: one node.
   - Only when no such plane exists, pick the plane among SCC member planes with the best
     `(Δbytes_cuts + N) / edges removed`.
   - After the split, recompute the conflict graph only for that SCC: the rest of the order
     stands.
5. **Representing "static order of sub-blocks" in the file** (B1 decides):
   - (a) a raw or list node holding a polygon list in order;
   - (b) a split node whose plane separates the blocks and cuts nothing (a free separating
     plane, which need not be a polygon plane if the format allows arbitrary planes);
   - (c) **unverified trick:** a "sequence node", a split node whose plane is placed so that
     every possible eye lies on one side (for example far outside the bounding sphere). Its
     traversal order is then fixed. This costs one node instead of polygon splits. It needs
     engine confirmation, because it might break bounding-sphere culling or the engine might
     reject degenerate planes.

### 3.4 Merging coplanar fragments, and recovering budget

- **Re-merging after a split is mostly impossible in a strict BSP.** Two fragments of one
  polygon are always separated by the plane of an ancestor, so they never share a node list.
  The real levers are:
  1. **Pre-merge before building (biggest lever).** Weld vertices. Group adjacent coplanar
     triangles or quads with the same material and the same flags, whose UVs are continuous
     (one affine UV map across the group). Merge them into **convex** n-gons with
     Hertel–Mehlhorn (triangulate the group, then drop diagonals while the polygon stays
     convex; at most 4× optimal) [m]. Quake's `qbsp` `faces.c` `TryMerge`/`MergePlaneFaces`
     do the same per plane [m]. This saves about `H + r·(shared verts)` per merged pair and
     reduces candidate planes. Parameters: max vertices per polygon (format limit), and
     planarity and UV tolerances.
  2. **Unsplit pass (bottom-up collapse).** After building, for each split node test whether
     the union of its two subtrees is conflict-free, or orderable as two blocks.
     - If so, replace the node with a static list.
     - If **all** fragments of an original polygon now sit in one list, swap them back for
       the original polygon and re-test acyclicity.
     - This recovers cuts made by greedy choices that later turned out unnecessary. With D's
       acyclic-stop it fires rarely, but it is cheap.
  3. **Shared split vertices.** Compute each new vertex from the edge's endpoints in a
     canonical order (lower index first), so the neighbouring polygon that shares the edge
     reproduces it bit for bit. Deduplicate by exact key. A cut through a mesh then adds one
     vertex per cut edge, not two.
  4. **Do not split order-insensitive polygons** (partial mode). A straddling opaque polygon
     under z-buffering can go to either subtree whole.

### 3.5 Intersections, cycles and robustness

- **Thick planes.** Classify vertices as front, back or on with `|dist| ≤ ε`. Choose ε
  relative to model scale, for example `1e-5·R_bound`, plus an absolute floor larger than the
  float32 ulp at the model extent. A polygon straddles only if it has vertices strictly
  beyond `+ε` and `−ε`.
  - The old code used `dist=0.05` in `bisect_plane` and `1e-2` in `FaceVisible`, in model
    units (Dark units are feet, so these are large values).
  - Source: Ericson, *Real-Time Collision Detection*, 2005, ch. 8.3 (thick planes, robust
    splitting) [m].
- **Planes once, from the written data.** Compute each plane with Newell's method on the
  float32 vertex coordinates that are actually written. Fragments inherit the plane. Never
  re-fit a plane to a fragment's vertices, because that is the classic cause of drift and
  cracks.
- **Non-planar input faces.** Triangulate faces whose deviation from their plane exceeds ε,
  before building.
- **Slivers.** Before committing a split, if a fragment's height or area is under a
  threshold, do not split: assign the whole polygon to its dominant side. This accepts a
  tiny potential ordering error, which the checker measures. Penalise such planes in the
  score, as qbsp's `epsilonbrush` does.
- **T-junctions.** A cut that ends on an edge shared with an unsplit neighbour leaves a
  T-vertex. A software rasteriser may show pixel cracks.
  - Optional fix: insert that vertex into the neighbour, which costs `r` bytes and no new
    polygon.
  - Default off. Measure in the engine, because sparkles may simply not be visible in Dark.
- **Intersecting polygons** show up automatically as 2-cycles (section 2) and get split by
  candidate D. Coplanar overlapping faces (z-fight in the source) keep input order.
- **Exact predicates.** Shewchuk's adaptive predicates (`orient3d`; DCG 18, 1997 [m]) and
  plane-based exact BSP construction (Bernstein & Fussell, "Fast, exact, linear booleans",
  SGP 2009 [m]; Campen & Kobbelt, EG 2010 [m]) solve robustness for CSG.
  - For ordering at our sizes this is overkill.
  - f64 arithmetic on f32 inputs, a thick plane, inherited planes and canonical edge
    intersection are sufficient. The checker catches residual errors.

### 3.6 Automated ordering checker

There are two layers, and both are recommended.

**(1) Static certificate.** Exact under the model and independent of viewpoint. Cost:
O(n·depth + Σ over leaves of conflict-graph size).

- For each split node, every polygon in the front subtree has all vertices at `dist ≥ −ε`,
  and the back subtree likewise. Node-own polygons are coplanar.
- For each static list, no conflict edge points backwards. Recompute `occ()` independently,
  with a separately written function or a tighter ε.
- Report violations as polygon pairs. This proves correctness relative to section 2's model,
  in milliseconds.

**(2) Viewpoint-sampled raster check.** Empirical. It catches mistakes in the model and the
traversal, and ε-band errors.

- **Viewpoints.** Fibonacci-sphere points at radii {1.1, 1.5, 3.0} × R_bound, 256 per radius
  (768 views), looking at the centre with a 90° FOV.
  - Add targeted views: for each split plane, one eye just in front of and one just behind
    its polygon, so both traversal orders of every node are exercised. Traversal changes only
    when the eye crosses a split plane, so distant views alone under-sample close-up errors.
  - Optional: a few eyes inside the bounding box for walk-through props.
- **Per view:**
  1. Simulate the engine traversal for that eye to get the draw index of every polygon. This
     is the only code shared with the engine model. It follows B1's semantics.
  2. Rasterise every polygon (triangle fan, edge functions, depth interpolated in 1/w) at
     256² into per-pixel fragment lists `(depth, draw_idx, poly_id, transparent)`, applying
     back-face culling as the engine does.
  3. Per pixel, sort by depth and count inverted pairs: a nearer fragment i drawn before a
     farther fragment j. Count only pairs that are **order-sensitive** under the engine
     model:
     - painter mode: every pair where the nearer fragment is opaque or transparent;
     - z-buffer + transparent mode: pairs where the nearer fragment is transparent, or the
       farther one is opaque drawn after a nearer transparent one.
     - Ignore pairs with `|Δdepth| < τ` (coplanar seams and intersection lines).
- **The rasteriser must not reuse the builder's plane classification.** It works on the
  final emitted geometry (after float32 rounding), with its own depth computation.
  Otherwise it confirms the builder's bugs.
- **Outputs:**
  - error pixels and error pairs per view;
  - the worst views, with eye position;
  - the offending polygon pairs, as a histogram over views;
  - optionally PNG dumps of the worst views.
- **Complexity.**
  - Per view: O(n) set-up plus O(F log k) for F fragments at depth complexity k.
  - At 256², F ≈ 65k × k with k ≈ 2–6, so about 130–400k fragments per view.
  - Rust: about 2–5 ms per view, so 768 views take about 2–4 s single-threaded and under 1 s
    with rayon.
  - Pure Python: at 1 µs or more per fragment operation, about 2–7 minutes. Not viable inside
    a benchmark loop.
- **Alternative considered: an analytic pair test.** Per view, project each candidate pair,
  intersect the two convex projections, cast one ray through a point of the intersection and
  compare depth order with draw order. It is resolution-free and exact, but O(n²) pairs per
  view unless you add a screen-space grid. It needs a 2D clipper, and it does not express
  "how many pixels are wrong". Keep it as a debug tool for a single reported pair.

### 3.7 Performance: Rust vs pure Python

**Measured this session.** The micro-benchmark classifies quads against 3000 planes. Scripts
were in a temp directory and not committed.

| Runtime | ns per polygon–plane classification |
|---|---|
| CPython 3.11.18 | 670 |
| CPython 3.13.14 | 715 |
| CPython 3.15.2 | 1260 (local default; slower, build likely differs) |
| Rust 1.100 `rustc -O`, naive scalar f64 | 12 |

Rust is about 55–60× faster than CPython 3.11/3.13. Rust could gain another 2–4× from SoA
layout and bounding-sphere early-outs.

**Operation-count model.** n = 3000 input polygons, about 4000 after splits, depth about 14.
The table uses c(Rust) = 12 ns and c(Py) = 0.7 µs per classification.

| Step | Classifications (about) | Rust | Python 3.11/3.13 |
|---|---|---|---|
| Greedy, all candidates: Σ m² ≈ 2N² | 32 M | 0.4 s | 22 s |
| Greedy, k = 32 sampled: N·k·depth | 1.8 M | 20 ms | 1.3 s |
| Lookahead depth 2, k = 16: k²·N·depth | 14 M | 0.2 s | 10 s |
| Restarts R = 200 of sampled greedy | 360 M | 4 s (under 1 s on 8 threads) | about 4 min |
| Annealing, 10k subtree rebuilds | about 1–5 G | 15–60 s | hours |
| Conflict graph: N² pairs × 2, before prefilter | 32 M | 0.4 s (prefiltered ≪) | 22 s |
| Raster checker, 768 views | (fragments, see 3.6) | 1–4 s | 2–7 min |
| Static certificate | N·depth plus leaf pairs | ms | under 1 s |

At n = 5000, multiply the quadratic rows by about 2.8.

**Verdict.**

- A Python-only greedy with sampled candidates is feasible, and is a fine reference or
  fallback.
- Search, the conflict graph on dense foliage, and the checker are where the project's
  value lies, and in Python they are 1–2 orders of magnitude too slow for interactive export
  or a benchmark loop.
- **Rust is justified.** The interface stays flat buffers in and out (PLAN.md).
- CPython 3.13's experimental JIT and free-threading do not change this picture [m].

---

## 4. Candidate approaches to implement and benchmark

Every candidate uses the same polygon model (section 2), the same byte-cost function, the
same pre-merge and the same checker. Candidate D is orthogonal and can wrap A, B or C. Run
the matrix {A, B, C} × {full, D-full, D-partial}.

### A. Greedy, byte-cost score (default)

- Score as in section 3.1: Δbytes, plus balance, plus coplanar bonus, plus sliver penalty.
  Free cuts first. Planes deduplicated. All candidates when m ≤ 512, otherwise k = 64
  sampled.
- Pros: deterministic, fast (under 0.5 s), simple.
- Cons: myopic, so it can paint itself into an expensive corner.
- **Ablation baselines:** the ported `rate()`, `K·splits + |F−B|` with K = 5 (qbsp-like),
  and pure least-crossed.

### B. k-step lookahead / beam on the same objective

- Depth-2 lookahead over the top k = 8–16 candidates. Optional beam B = 4–8.
- Pros: catches cascades, deterministic.
- Cons: 10–50× slower than A, with diminishing returns beyond depth 2.
- Expected: a few to roughly 15 % fewer bytes than A on hard models [m].

### C. Randomised restarts with optional annealing polish

- R seeds in parallel, softmax selection over the top-k at each node. Keep the best by the
  lexicographic objective (fits the limit, then bytes, then cuts, then depth).
- Polish with subtree re-optimisation under an SA acceptance rule.
- Pros: anytime behaviour (a time budget), trivially parallel, often the best results.
- Cons: non-deterministic unless seeded. Fix the seed and report it.

### D. Conflict-driven, partial order ("only what must be ordered")

- At each node, build the conflict graph restricted to **order-sensitive** polygons and
  compute SCCs.
  - Acyclic: emit a static list, or a free separating plane between blocks. Stop.
  - Otherwise, choose a plane among the planes of SCC members. Prefer cut-free planes
    (cost N). If there is none, rank by `(Δbytes_cuts + N) / edges broken`.
  - Only sensitive straddlers are split. Insensitive straddlers go whole to the side that
    holds most of their area.
- **Sensitivity set:**
  - **full painter mode:** every polygon;
  - **z-buffer + transparent mode:** transparent polygons, plus opaque polygons that can lie
    behind a transparent one.
  - Simplest valid layout in z-buffer mode: all opaque polygons first as one static list
    (z-buffer resolves them), then a BSP over the transparent polygons only. This is valid
    only if the engine z-buffers opaque objects (B1).
- Finish with the unsplit pass (section 3.4).
- Pros: potentially far fewer cuts, often zero on props made of convex parts. The tree is
  small, and transparent-heavy models are where it pays most.
- Cons: the O(m²) graph per node (fine in Rust), and correctness depends on the engine model.
  The checker is mandatory.
- Expected: on mostly-opaque props with some glass, D-partial should reduce cuts by a large
  factor compared with full BSP. That is a hypothesis to measure.

**Top recommendation:** ship **D + A**: the conflict-driven greedy, in partial mode if B1
confirms z-buffering, otherwise full. If the result exceeds the byte limit, automatically
escalate to **D + C** under a time budget (for example 5 s). Keep B as a benchmark arm. Adopt
it only if it beats C at equal time.

---

## 5. Metric set (per model × approach × seed)

| Metric | Notes |
|---|---|
| Polygon-chunk bytes / limit, and every other chunk against its limit | Primary feasibility test, pass or fail plus headroom |
| Total file bytes | |
| Faces in, after pre-merge, out | Fragmentation ratio = out / after-merge |
| Vertices (and UVs/normals) out; new vertices from splits | |
| Cuts (polygons split), split nodes, static-list leaves | |
| Tree depth: max and mean polygon depth | Balance |
| Runtime: build, checker; peak memory | Per phase |
| Certificate violations | Must be 0 |
| Raster errors: error pixels and inverted pairs, summed and in the worst view; % of views with errors | Under the engine model chosen by B1 |
| Slivers suppressed, T-junctions left | Robustness accounting |
| Seed and parameters | Reproducibility |

Test set:

- `DTrees292.blend` (recoverable from `e22311f`);
- synthetic cases:
  - a cube (expect 0 cuts and 0 nodes);
  - a room interior with inward normals (expect 0 cuts and 0 nodes);
  - two interpenetrating quads (expect 1 cut);
  - an "X" foliage card pair, double-sided (expect cuts);
  - two parallel double-sided panes (expect 1 node and 0 cuts);
  - a ring of glass panes;
  - a three-stick cyclic overlap;
  - a random triangle soup (the worst case);
  - a 1–5k-polygon prop;
- user models when available.

---

## 6. Open questions and uncertainties

1. **Engine model (B1):**
   - back-face culling, and the double-sided flag;
   - z-buffer use for opaque and transparent faces;
   - split-node draw order of node-own polygons;
   - arbitrary planes allowed;
   - raw or list nodes for static order;
   - the "sequence node" trick (3.3 (c)).

   D's partial mode is only valid under specific answers.
2. **Byte parameters** H, r, V, U, N, l, and which limit actually binds: 64 KB polygon chunk,
   vertex count, or index width. All byte numbers above are estimates.
3. **Quantitative literature claims** marked [m] (greedy vs search gains, sampled-candidate
   quality, Paterson–Yao constants) were not re-verified. Cassen et al. '95 and Naylor '93
   were opened only at abstract level.
4. **Visual impact** of T-junctions and sliver suppression in Dark is unknown. Measure it
   in-engine.
5. The micro-benchmark is a single kernel on synthetic data. The end-to-end constants (memory
   traffic, splitting, the PyO3 boundary) are extrapolated.

---

## References

- Fuchs, Kedem, Naylor. On visible surface generation by a priori tree structures. SIGGRAPH
  1980. [m]
- Thibault, Naylor. Set operations on polyhedra using BSP trees. SIGGRAPH 1987. [m]
- Naylor. Constructing good partitioning trees. GI 1993.
  <https://graphicsinterface.org/wp-content/uploads/gi1993-27.pdf> [v abstract]
- Naylor. A tutorial on binary space partitioning trees.
  <https://cgvr.cs.uni-bremen.de/teaching/geom_literatur/A%20Tutorial%20on%20Binary%20Space%20Partitioning%20Trees%20-%20Bruce%20F.%20Naylor.pdf>
- Paterson, Yao. Efficient binary space partitions for hidden-surface removal and solid
  modeling. DCG 5, 1990. [m]
- de Berg, Khosravi. Optimal binary space partitions for segments in the plane. IJCGA 22(3),
  2012. <https://doi.org/10.1142/S0218195912500045> [v summary]
- de Berg, de Groot, Overmars. Perfect binary space partitions. CGTA 1997. [m]
- Tóth. Binary space partitions: recent developments. MSRI Publ. 52, 2005. [m]
- Cassen, Subramanian, Michalewicz. Near-optimal construction of partitioning trees by
  evolutionary techniques. GI 1995.
  <https://graphicsinterface.org/wp-content/uploads/gi1995-31.pdf> [v title]
- Schumacker et al. Study for applying computer-generated images to visual simulation.
  AFHRL-TR-69-14, 1969. [m]
- Newell, Newell, Sancha. A solution to the hidden surface problem. ACM 1972. [m]
- Chen, Wang. The feudal priority algorithm on hidden-surface removal. SIGGRAPH 1996.
  <https://history.siggraph.org/?p=116981> [v abstract]
- Snyder, Lengyel. Visibility sorting and compositing without splitting for image layer
  decompositions. SIGGRAPH 1998.
  <https://www.microsoft.com/en-us/research/publication/visibility-sorting-and-compositing-without-splitting-for-image-layer-decompositions/>
  [v abstract]
- Eades, Lin, Smyth. A fast and effective heuristic for the feedback arc set problem. IPL 47,
  1993. [m]
- Hertel, Mehlhorn. Fast triangulation of simple polygons. FCT 1983 (convex partition,
  ≤ 4× optimal). [m]
- id Software. Quake 2 tools, qbsp3 `brushbsp.c` `SelectSplitSide`.
  <https://github.com/id-Software/Quake-2-Tools/blob/master/bsp/qbsp3/brushbsp.c> [v]
- Ericson. Real-Time Collision Detection, ch. 8, 2005. [m]
- Shewchuk. Adaptive precision floating-point arithmetic and fast robust geometric
  predicates. DCG 18, 1997. [m]
- Bernstein, Fussell. Fast, exact, linear booleans. SGP 2009. [m]
- Campen, Kobbelt. Exact and robust (self-)intersections for polygonal meshes. EG 2010. [m]
- Prior art in this repo: `origin/Developement---No-PIL`
  `DarkBinImportExport/testing/SortingHelper.py` (`FaceVisible`, `_FaceVisibleNPworks`,
  `getConflicts*`) and `SortingAlgorithms.py` (`kOpt*`).
