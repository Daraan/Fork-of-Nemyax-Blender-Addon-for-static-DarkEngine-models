# Status (owned by the orchestrator)

Updated: 2026-12-26

## Decisions
- Plan: `docs/PLAN.md` (gate 1 answered 2026-12-24).
- Stay local: no push, no CI for now. Linux and macOS wheels postponed.
- License: postponed. `SPDX:GPL-3.0-or-later` is a placeholder in the spike only.
- Blender: 4.5 LTS and 5.3 only for now (portable zips in `<tools>\blender\`).
  5.2 LTS later.
- Rust: install approved. No MSVC linker on this machine, so the GNU toolchain or cargo-xwin is
  the fallback. VS Build Tools need the user's OK.
- WIP branch `origin/Developement---No-PIL`: merge only if a review shows benefit. The code may
  be rebuilt from scratch.
- Test models: the user has none. Generate synthetic models; recover `DTrees292.blend` from
  `e22311f`.

## Resumed (2026-12-24)
The user said "continue" after the pause. S0's session is reused for A (the user asked for
this).

## Results
### S0 smoke test (done 2026-12-24; merged into the task branch as c869264, local only)
- The extension zip with a PyO3 abi3-py311 wheel installs headless (`extension install-file -e`)
  and imports in Blender 4.5.18 (py3.11, NumPy 1.26.4) and 5.3.1 (py3.13, NumPy 2.3.4). The buffer
  protocol works with array.array, bytes and NumPy (including non-contiguous arrays).
- Toolchain: rustup stable 1.100.1, host x86_64-pc-windows-gnu (no MSVC), maturin 1.17, PyO3 0.30.1.
  **Build workaround:** `PYO3_USE_RAW_DYLIB=0` plus `PYO3_CROSS_LIB_DIR=<uv py3.11>\libs`. The
  `.pyd` depends only on python3.dll and system DLLs.
- Blender: `<tools>\blender\README.txt`. Isolate runs with
  `BLENDER_USER_RESOURCES`.
- Unverified: GUI "Install from Disk" (the zip is attached to the task for the user), MSVC
  builds, Linux and macOS.
### WIP review (done 2026-12-24; static reading, nothing run in Blender)
- Verdict: **cherry-pick, do not merge** `origin/Developement---No-PIL`. Keep the ref as an archive.
- WIP is broken in every sort mode. Example: `super().counter += 1` in `Nodes.py:198` breaks any
  model with child subobjects. It also writes `.npy` files into the working directory and
  hot-reloads its own modules. Its exporter is 2389 lines (not 4144).
- WIP heuristic: buckets faces by normal, ZDist back-to-front, kOpt swap search on an O(N^2)
  "faces see each other" matrix, NodeMaker split nodes without cutting faces, depth capped at 4.
  It is the baseline to beat, not code to port.
- Main: a complete 2.83-era exporter. `do_bsp` cuts with `bisect_plane` but flattens the tree into
  one fixed order; split nodes only chain subobjects. Known 4.x breaks: Principled `'Emission'`
  socket renamed, `'Filmic Log'`, `__annotations__` in `draw`, absolute gif2png import, `bl_info`.
- Keep: the struct docs (W:io:1336-1478, 2028-2055, `Object structure.txt`); main's writer as the
  reference; from WIP the `encode_pgon` flags, the normal fixes, the `SplitNode.pack` layout and
  DBL/bright/TRANSP/ILLUM; the split-node parser from BinNodeExtractor rewritten as a bpy-free
  reader. Park: AI-mesh import, gif2png.
- Unknown: the sign of split-plane `d`; whether `do_bsp` handles indices correctly; whether string
  layers still exist in 5.x.

### B2 algorithms (done 2026-12-24; `docs/research/algorithms.md`, 649 lines)
- Core idea: a pairwise "can occlude" conflict graph. Any group of faces with no cycle in it gets
  one fixed list with no split. A cycle costs a split node (31 bytes); it costs a polygon cut only
  if no plane separates it without cutting.
- Candidates: A greedy byte-cost score; B 2-step lookahead or beam search; C randomised restarts
  plus annealing; D conflict-driven early stop (full, or partial over transparent faces only),
  combinable with A, B or C. Recommended start: D+A, then D+C if over budget. Baselines: a port of
  the old heuristic, a qbsp-style score, BSP.exe.
- Checker: an exact pairwise check plus an independent software rasteriser over about 800 views.
- Rust justified: a plane test takes 12 ns in Rust against about 0.7 µs in CPython (55-60x).
- Budget estimate: polygon record of 13 + 6 bytes per vertex, so about 1.8-2.1k polygons per
  64 KB before any split.
- Depends on B1: back-face culling, z-buffer use, the order inside split nodes, which limit binds.

### B1 format (done 2026-12-24; `docs/research/format.md`, 297 lines)
- **Binding limit = bytes.** Node polygon lists hold u16 byte offsets into the polygon chunk.
  Confirmed by code (`main:io_scene_dark_bin.py:785`, openDarkEngine, KCTools). Core budget:
  total polygon bytes <= 65535 (safe side of nemyax's "65535 + one face").
- Polygon v4 textured = 13 + 6n bytes (tri 31, quad 37). A cut adds about 37 bytes. Keep split
  pieces as n-gons; never triangulate.
- Second u16 budget: the node chunk (offsets for behind/front/call and the subobject node start).
  Node sizes: raw 19+2n, split 31+2n, call 23+2n, vcall 19, subobject 3.
- Runtime semantics **unverified** (they block the checker's exact model): which child is drawn
  first; the sign of `d`; where on-plane polygons go; how an empty child is encoded.
- Transparency hypothesis: probably true for NewDark (z-buffered opaque objects; RSoul82 labels
  low-split BSP.exe "opaque/alpha-keyed only"), false for the original software engine. Not
  confirmed. Proposed layout: opaque polygons first, then a BSP over translucent polygons only.
  `format.md` lists 7 DromEd tests.
- Licenses: nemyax is Public Domain (SourceForge), RSoul82 toolkit GPL-3.0, openDarkEngine
  GPL-2.0, KCTools MIT.
- Unverified: the TTLG threads were read only through search summaries (fetch blocked); whether
  translucent polygons write depth; the meaning of aux-material `trans`; translucent polygons
  across moving subobjects.

### A cleanup (done 2026-12-24; cleanup/a at 580a6d8, merged into the task branch)
- Extension `addon/dark_bin/`: bpy-free `writer.py` (IR in `docs/model_ir.md`), `binreader.py`
  (round trip + metrics), export/import ported to 4.5/5.3. Struct tables: `docs/format_structs.md`.
- Main needed 3 minimal fixes to run and be deterministic: A1 emission socket rename (4.0),
  A2 first-occurrence index order, A3 insertion-ordered do_bsp. Fixture exporter:
  `tests/fixtures/main_fixed/io_scene_dark_bin.py`.
- 41 fixtures + 4 REJECT (`tests/fixtures/expected.txt`, byte table in `tests/fixtures/README.md`),
  byte-identical 4.5.18 vs 5.3.1 (A's report).
- Old exporter baseline: never writes a real BSP tree; bsp mode over-cuts (nested boxes 12 to 24,
  foliage x7.5, DTrees 849 to 5515 polygons, over limit); big_over_total (65564 B) accepted
  because main only checks polygon starts.
- **Verified by me** (2026-12-24, on 580a6d8): plain Python 3.15 regression 45/45, binreader
  41/41, json models 10/10, generator reproduces JSON; Blender 4.5.18 and 5.3.1 regression 45/45,
  all exit 0. Not re-run by me: `tests/blender/test_extension.py` (A reports pass).
- Not verified: GUI install (zip `dark_bin-0.6.0.zip` attached to task), DromEd, reader on real
  split trees / vcall / v3 files. GIF import parked (blank image).
- Decision for the user: which WIP output-changing features to port (polygon type flags,
  double-sided, bright/self-illum, transparency fallback, normal fixes).

### C design (done 2026-12-24; `core/bsp:docs/design/core.md`, a6f4710 + c04fc6f) — waiting for gate 3 approval
- One `darkbsp.build(mesh, options) -> Result` call per model (both u16 budgets and offsets are
  model-global); trees are built per subobject. Flat buffers in, typed memoryviews plus a JSON
  report out. A pure-Python stub has the same API, so D can start.
- One `Traversal` config (preset H0) holds every unknown engine semantic. Only `emit.rs` and the
  checker read it, and results are labelled relative to the traversal model.
- Driver: conflict digraph, SCCs, a static list when acyclic; otherwise peel before/after and cut
  only the cyclic middle. Strategies: greedy (D+A), lookahead (D+B), restarts (D+C), auto;
  baselines baseline_old, baseline_qbsp, none. Modes: full (default) and partial.
- Checker crate independent of the builder: an exact certificate plus a rasteriser. Milestones
  M0-M7 (stub, kernel+none+wheel, checker, greedy+baselines, bench, lookahead/restarts, Blender
  smoke, round trip through A's reader).
- Review notes (orchestrator): the occlusion test is conservative (no projection-overlap check),
  which may over-cut foliage; the bench should show it. **Gap:** the Python writer must learn to
  encode real split nodes and interpolate fragments from the derivation table. Proposed owner: D.

### User answers to C's questions (2026-12-24)
1. The user can provide stock models (explained: they settle the traversal model without DromEd).
   Keep them outside the repo (game assets).
2. DromEd probes: later.
3. **Target: NewDark only.** (`partial` was to become the default once the z-buffer was confirmed; the 2026-12-24 DromEd probe showed no depth test inside an object, so full stays the default.)
4. Export may take 1-2 min on large models. A search budget of 5 s or more is fine.
5. Assume flat planar faces for now. A cheap wrapper-side repair is OK as an opt-out option.
6. Coplanar pre-merge stays with the user in Blender.

- Design amended with these answers (5a931d7 on core/bsp): `DEFAULT_MODE` in `_types.py` is the
  one-line full/partial switch, `Traversal.depth="auto"` follows the mode, time budget 0-120000 ms,
  stock files are read by path and never copied. No open question remains on the core side.
  Waiting: user approval of the design. D started 2026-12-24 at the user's request.

### D wrapper progress (2026-12-24, addon/wrapper; D's report, Blender runs not re-run by me)
- e100d0a encoder (`bsp_encode.py`, `bsp_adapter.py`, Result path in `writer.build_bin` with both
  u16 budgets), 5655881 fake + test_encode, 649b958 operator (sort "BSP tree (darkbsp)", sidebar
  report, `dark_bin.select_polys`, planar repair on by default), 7cc6c1e test_operator; cleanup/a
  merged in (4fd7cdf).
- D reports: none-path parity byte-identical on 13 IRs and 6 models in 4.5.18 + 5.3.1; hand-built
  split Result round-trips through binreader.
- Finding: DTrees quads are up to 0.008 off-plane; a 1e-4 planarity test repairs 140 faces. Asked C
  to define the NOT_PLANAR tolerance and expose it as an option. Answer (8c4c3ae, core.md 8.1):
  NOT_PLANAR when dev > max(eps, planar_tol x face diameter); `Options.planar_tol` default 0.01
  (DTrees worst face 0.27 %, so 0 repairs); tolerated faces are classified by their vertices within
  a band w = eps + dev(A) + dev(B), so order is only guaranteed outside that band (about 0.016 units
  on DTrees). New warning OFF_PLANE and `counts.max_off_plane`. The band rule is unverified reasoning.
- C answered D's contract questions (5728eee on core/bsp): the core builds the fork nodes, a full
  code list, fragments reuse the source normal index and d, output grouped by subobject.

### D wrapper (done 2026-12-24; addon/wrapper 456ce9d, merged into the task branch as 5416a6a)
- Follows the amended contract (forks, codes, light normals per corner, `planar_tol` 0.01).
  DTrees through the tree path with strategy none is byte-identical to `dtrees_3b_lod.none.bin`:
  0 faces repaired, OFF_PLANE 145, largest warp 0.007981 (D's report).
- **Verified by me** on 456ce9d (2026-12-24): plain Python 3.15 regression 45/45, binreader 41/41,
  json models 10/10, test_encode 0 failed; Blender 4.5.18 and 5.3.1 `tests/wrapper/test_operator.py`
  0 failed, exit 0. After the merge: regression 45/45 and test_encode pass.
- Review fixes (user-run code review in D's session): 5c5278c (bad child ids and out-of-range
  Result ids now raise EncodeError), becca6c (normal_update after repair, test for repair in child
  subobjects; finding #1 turned out a false positive). Merged as a9a871e. I verified test_encode, and
  test_operator in 4.5.18 + 5.3.1: exit 0. Zip install not re-run since 456ce9d.
- Not verified: zip install (D reports pass), the native core, the real stub, cuts through the
  operator in Blender, GUI drawing, the light-normal fallback (no dedicated test).

### C design refinement (2026-12-24, 07e30db on core/bsp, rebased onto the task branch; old tip 42d834e)
- The user wrote in C's session (build for smallest file: fewest new faces, then fewer splits,
  then balance). I wrongly took that as approval. The user then told C: "do not start with
  implementation now, design was not yet approved". C stopped; nothing was committed.
- C worked it into the design: objective order in 5.3; `greedy` uses a cut-free plane if one exists,
  else fewest added file bytes, then conflict edges, then balance. The cost model counts file bytes
  outside the budgets (about 28 B per edge crossed).
- Proposal "simple first", awaiting the user: version 1 builds only `none` and `greedy`
  (`auto` = greedy). lookahead/restarts/qbsp only if the benchmark needs them. The old exporter
  baseline is A's fixture column `bsp`, not a port.

### User decisions (2026-12-24, in my session)
1. "Approve the design; C can go ahead." Gate 3 passed. C is implementing (M0 first).
2. "Plan to build all": every strategy (none, greedy, lookahead, restarts, auto, baseline_qbsp,
   baseline_old port). The "simple first" proposal is rejected.
3. WIP output features: "all". D ports polygon type flags, DBL double-sided, bright,
   TRANSP/ILLUM fallback and normal fixes. Models that use none of them must stay byte-identical;
   a normal fix that changes existing fixtures goes back to the user. C was told about coplanar
   opposite-facing duplicates from DBL.

### D WIP port (done 2026-12-24; addon/wrapper 3f69c79, merged as 3891037)
- Switches, default on: `bright_faces` (type 0x03 for materials with a truthy `bright`),
  `double_sided` (DBL copies made in the IR before any sort or build, in every subobject),
  `custom_props` (TRANSP/ILLUM when the material has no Principled shader). The -0.0 fix
  (`writer.FIX_ZERO_NORMALS`) was off at the time; turned on 2026-12-24, see below.
- The new `features`/`features_off` fixtures come from our own exporter (identical in 4.5.18 and
  5.3.1). No existing .bin fixture changed.
- **Verified by me** on 3f69c79: plain Python regression 51/51, binreader 47/47, json 11/11,
  test_encode + test_features pass, generator reproduces; Blender 4.5.18 + 5.3.1 regression 51/51,
  test_operator 0 failed, all exit 0.
- -0.0 confirmed in the bytes: `00000080` vs `00000000`. Duplicate normal entries (for example
  nested_glass_boxes.bsp entries 5 and 6) exist only because of the sign bit.
- Not verified: DromEd drawing of DBL, bright and TRANSP; splits through DBL copies (fake core).

### C M0 + M1 (2026-12-24; core/bsp cdd8efe, merged into the task branch)
- The user gave the go-ahead in C's session. Commits: ecdf0b7 M0 stub package, dbde81c order_check
  certificate, a6f8e17 Rust crate (kernel, conflict graph, `none` + `greedy`, emit, report) and
  `bench/`, cdd8efe PyO3 binding `darkbsp._native` + `core/build_wheel.sh`.
- **Verified by me** (2026-12-24, C's worktree at cdd8efe): `cargo test` in tools/order_check 12
  passed; `cargo test --release` in core 12 + 16 passed; `bash core/build_wheel.sh` builds
  `darkbsp-0.1.0-cp311-abi3-win_amd64.whl`; `core/tests/test_darkbsp.py` on uv 3.11: 30 OK native,
  30 OK (7 skipped) with `--stub`. All exit 0.
- **Verified by me on the merged task branch** with `_native.pyd` copied into `core/python/darkbsp/`
  (git-ignored): regression 51/51, binreader 47/47, json 11/11, test_features and test_encode pass
  (fake), test_encode with darkbsp native in place of the fake 0 failed; Blender 4.5.18 and 5.3.1
  `tests/wrapper/test_operator.py` with `core/python` on sys.path: backend native, 0 failed, exit 0.
  Those operator runs use strategy `none`; greedy with cuts through the operator is not tested.
- C's numbers (unverified by me), faces old `bsp` fixture -> greedy, full mode, 0 certificate
  violations under H0: nested_glass_boxes 24 -> 12, crossing_planes 3 -> 3, cyclic_quads 6 -> 5,
  mixed 27 -> 21 (partial 18), foliage_cluster 374 -> 343, dtrees_3b_lod 5515 -> 5184 (still over
  both budgets: 189030 polygon bytes, 66240 node bytes). DTrees in partial mode: 849 faces, no cut,
  29721 bytes, fits (leaf material counts as opaque).
- C's findings: greedy gains only 8 % on dense foliage; conservative conflict test plus split planes
  limited to face planes force cuts between leaf cards that never touch. Levers: free separating
  planes, lookahead, restarts (M5). `none` skips the self-check (`self_check` null), to go into core.md
  3.3. SLIVER / T_JUNCTION not implemented (counts 0). Not done: baselines, lookahead, restarts,
  auto, raster check, checker CLI, bench generators, zip with wheel.
- C paused on a usage limit; resumes with lookahead and restarts.

### D on the real core (done 2026-12-24; addon/wrapper b17aaf0, merged into the task branch)
- Fake removed; tests use `core/python/darkbsp` (native, or stub with `DARKBSP_FORCE_STUB=1`).
  New `tests/wrapper/test_greedy.py`: greedy with cuts on cyclic_quads, mixed, foliage_cluster, a DBL
  pair cut (dbl_cross) and the light-normal fallback (ln_fallback); checks budgets against the
  written chunks, counts, normal index/d of fragments, unit light normals, DBL pairs cut alike.
- **Verified by me** in D's worktree at b17aaf0 (uv 3.11): regression 51/51, binreader 47/47, json
  11/11, test_features, test_encode, test_greedy 0 failed; Blender 4.5.18 and 5.3.1 test_greedy and
  test_operator 0 failed (backend native). All exit 0.
- D's report (not re-run by me): `tools/build_zip.py --wheels core/target/wheels` zip validates in
  both versions, installs, and `test_operator.py -- --installed` passes with the native wheel.
- Note: `budgets.verts` counts vertices before Python merges equal positions (mixed 40 vs 36 written).

### C strategies + checks, D review fixes (2026-12-24; core/bsp e634701 and addon/wrapper b1fec65, merged as 4bbdf95 / bafa32d)
- C: lookahead (obeys `time_budget_ms`, user decision in C's session; warning TIME_BUDGET_REACHED),
  restarts, baseline_qbsp, baseline_old, auto; opt-in free planes (`params.free_planes`, off);
  SLIVER / T_JUNCTION counted; order_check CLI (`bin2json.py`, `order_check OUT.json --sweep`) and raster
  check; seeded generators; 11 simple bench models in `bench/models/` with reasoned minimums.
- D (user's /code-review in D's session): cut-vertex pool keyed by subobject (core bug: cloned child
  subobjects shared cut vertices; C cherry-picked it as 68d3430), stub-only zip no longer ships a stale
  `_native.pyd`, test_greedy case `clones`.
- **Verified by me on the merged tree 4bbdf95** (uv 3.11, wheel rebuilt): core cargo 15+34+8+4,
  order_check 16+5, test_darkbsp OK, test_roundtrip OK, regression 51/51, binreader 47/47, json 11/11,
  test_features, test_encode, test_greedy 0 failed, `bench/models/gen_models.py --check` exit 0;
  Blender 4.5.18 + 5.3.1 regression 51/51, test_greedy and test_operator 0 failed; zip with the native
  wheel validates, installs, `test_operator.py -- --installed` (no `--factory-startup`) 0 failed, backend
  native. All exit 0.
- C's numbers (unverified): simple models greedy = reasoned minimum except shrub 26 vs 22 (lookahead 22)
  and bottles_in_crate 4 vs 0 (0 only with free planes). DTrees full mode does not fit with any strategy
  (greedy 5168 faces, lookahead at 2 min 5104); partial fits with no cut.
- User decisions (2026-12-24, my session): `auto` uses lookahead when greedy is over budget (C briefed);
  support free split planes ("afaik that is supported"; D briefed for encoder + operator option).
  Free-plane default (on/off) undecided, `False` for now. -0.0: the user looks at the demo first.

### auto = lookahead (2026-12-24; core/bsp 4456968, merged as 4e399ca)
- `auto`: greedy first; if over a budget, lookahead within `time_budget_ms`, better result kept; no restarts
  after (C's choice: shared deadline). C's numbers (unverified): gen:cards:60:1 2010 -> 1603 faces, fits;
  DTrees unchanged at 5 s (5168, TIME_BUDGET_REACHED).
- **Verified by me on 4e399ca**: core cargo 15+35+9+4, wheel, test_darkbsp, regression 51/51, test_encode,
  test_greedy, test_features; Blender 4.5.18 + 5.3.1 test_greedy and test_operator 0 failed; zip installs,
  `--installed` 0 failed in both. All exit 0.
- Test package for the user's other PC (attached to the task: `dark_bin_testpkg_2026-12-24.zip`): plugin
  zip, 25 `.blend` scenes, 49 `.bin` exports (auto, full + partial; dtrees full refused: 188474 B), the
  -0.0 demo, README with DromEd checks. Built by a throwaway script, not in the repo. All 49 `.bin` read
  back with binreader.

### Free split planes in the wrapper (2026-12-24; addon/wrapper 91758d0, merged as ec754e8)
- Encoder adds free-plane normals to the owning subobject's normal table (byte-wise de-dup), refuses bad
  planes; export option "Free split planes", default `bsp_adapter.DEFAULT_FREE_PLANES = False` (user undecided).
- **Verified by me on ec754e8**: regression 51/51, binreader 47/47, json 11/11, test_features, test_encode,
  test_greedy (order_check built, not skipped), test_roundtrip; Blender 4.5.18 + 5.3.1 test_greedy,
  test_operator, regression 0 failed; zip installs, `--installed` 0 failed in both. All exit 0.
- bottles_in_crate (greedy, full, Blender IR): 5609 B / 4 cuts without, 5053 B / 0 cuts with (also in my
  package export).
- -0.0 note: free-plane normals can be (-0,1,-0); `fix_zero_normals` only rewrites face normals, so they
  get their own entry either way. C asked to emit +0.0 for free-plane normals if cheap, and to fix stale
  core.md text.
- Test package v2 attached (`dark_bin_testpkg_2026-12-24_v2.zip`): adds `*.free.bin` exports and the plugin
  with the option. All 48 full + free files pass `order_check` (hard 0) via bin2json.

### Free planes without -0.0 (2026-12-24; core/bsp 9704026, merged)
- `add_free_planes` adds +0.0 to the plane values; test on bottles_in_crate; core.md 3.3 and 5.3 updated
  (free planes supported, default is the user's open decision).
- **Verified by me on the merge**: core cargo 15+35+9+5, wheel, test_darkbsp, test_encode, test_greedy;
  Blender 4.5.18 + 5.3.1 test_greedy and test_operator 0 failed. All exit 0. Zip not rebuilt.
- Test package v2 predates this: its `*.free.bin` files may carry an extra -0.0 normal entry.

### Census of further cut savings (2026-12-24; core/bsp 40417f1, merged; requested by the user in C's session)
- Measure-only: `params.census = 1` adds `internal.census`; off by default. core.md 7.3 has the table.
  C's numbers (unverified): pairwise-correct trees 2-64 % fewer cuts depending on model; extra plane
  candidates (parallel offsets, 13 fixed directions) up to 38 % on DTrees as an upper estimate; fork-per-cycle
  0 (dropped); vertex-cover bound proves 10 of 11 simple-model minimums.
- **Verified by me on the merge**: core cargo 28+5+35+9+5, wheel, test_darkbsp, regression 51/51, test_encode,
  test_greedy, test_roundtrip, bench check; Blender 4.5.18 + 5.3.1 test_greedy and test_operator 0 failed.
  Re-export of all 73 package files: 71 byte-identical to v2; the 2 that differ are `*.free.bin`, each
  12 bytes smaller (one -0.0 normal entry, from 9704026). So the census changes no output.
- Next (waiting for the user's word in C's session): build pairwise-correct trees and extra planes as
  opt-in. Orchestrator concern: pairwise-correct trees need the certificate in `tools/order_check` changed,
  so the ray check becomes the only unchanged independent judge for them.

### Doc ownership hiccup (2026-12-24)
- D edited core.md at the user's request (3bedc4e); it was superseded by C's 9704026 and stale on -0.0.
  Not merged; D reverted it (69e0b2f) and merged the task branch (2976707, tree identical to 4067a23).
  D's one missing sentence (EncodeError cases for malformed planes) is queued for C.
- **User decision (2026-12-24, in D's session):** implement the -0.0 fix, with a TODO for the user to check
  the files for differences. D is working on it.

### -0.0 fix on (2026-12-24; addon/wrapper c58971d, merged)
- `writer.FIX_ZERO_NORMALS = True`, with a `TODO(user)` at the flag: compare fix on/off in DromEd, then
  remove the TODO. Fixtures unchanged: `tests/blender/cases.py` OPTIONS pins `fix_zero_normals: False`, so
  fixture comparisons still use the old exporter's bytes (D's choice instead of recapturing).
- **Verified by me on the merge**: regression 51/51, binreader 47/47, json 11/11, test_features, test_encode,
  test_greedy; Blender 4.5.18 + 5.3.1 regression 51/51, test_greedy and test_operator 0 failed. All exit 0.
  Zip + `--installed` per D's report, not re-run by me.
- Test package v2 predates this: its plugin has the fix off by default and its `.bin` files were exported
  with the fix off.

### Sweep planes (2026-12-24; core/bsp 788047c, merged; user said "Yes build" in C's session)
- `params.sweep_planes` opt-in, off: level 1 = cut-free planes along 13 fixed directions, level 2 = also along
  the node's face normals; emitted like free planes. `keep_whole` (idea 1) tried and removed: no cut saved.
  core.md 3.3 now lists D's encoder refusals.
- C's numbers (unverified): greedy cuts, plain / level 1 / level 2 / level 1 + free: random triangles
  1818/1598/1538/1519, card clusters 3097/3067/3064/3049, foliage 293/282/282/280, DTrees 4319/4148/4123/4137.
  Time on DTrees greedy 1.7 s / 2.7 s / 7.8 s.
- **Verified by me on the merge**: core cargo 24+5+4+35+9+5, order_check 16+5, test_darkbsp, regression 51/51,
  binreader 47/47, json 11/11, test_features, test_encode, test_greedy, test_roundtrip, bench check; Blender
  4.5.18 + 5.3.1 regression 51/51, test_greedy and test_operator 0 failed. All exit 0.
- **Also checked by me** (throwaway script, not in the repo): sweep 0/1/2 x free 0/1, greedy, on
  bottles_in_crate, foliage_cluster, cyclic_quads, mixed, subobjects: built through bsp_adapter (params
  injected), `bsp_encode`, `binreader.read_bin` and `order_check`: 30 files, hard 0, structure 0.
  foliage: cuts 293 / 282 (sweep 1) / 280 (sweep 1 + free); bottles 4 / 0.
- Open for the user: expose sweep planes in the export dialog (which level, default)? Continue with search
  work (balance-aware greedy score, avoid rebuilding the graph at every node)?

### Sweep option, depth-test probe, test package v4 (2026-12-24; addon/wrapper 1c96e9f merged as d534453)
- User decisions (my session): sweep planes as a numeric export option 0-2, default 0 (D built it:
  `bsp_sweep_planes`, `bsp_adapter.DEFAULT_SWEEP_PLANES = 0`); build a wrong-order depth-test probe and add it
  to the zip (built by me).
- **Verified by me on d534453**: regression 51/51, binreader 47/47, json 11/11, test_features, test_encode,
  test_greedy; Blender 4.5.18 + 5.3.1 regression 51/51, test_greedy, test_operator 0 failed; zip installs,
  `--installed` 0 failed in both (report shows "sweep planes 1"). Level 2 not tested through the wrapper.
- Probe `zbuffer_probe/zprobe_{wrong,right}_order.{bin,blend}` (Sort = Don't sort, -0.0 fix on): left = opaque
  red square 1 unit in front of a large blue square, right = red square in front of a 50 % blue glass pane;
  wrong order draws the near face first. Read back: draw order, materials (red, blue, blueglass), normal
  (0,-1,0) as intended. Built by a throwaway script (`%TEMP%/pkgscript/zprobe.py`), not in the repo.
- Test package v4 attached (`dark_bin_testpkg_2026-12-24_v4.zip`): plugin from d534453, exports with -0.0 fix
  on, probe, README. 48 full/free files pass order_check; 77 files read back; only negzero_fix_off.bin has -0.0.
  v1-v3 are superseded (still attached; detaching owned uploads needs the user's OK).

### Test package v5 (2026-12-24)
- User: DromEd file names allow at most 15 characters. v5 = v4 with every .bin renamed (longest 14 incl.
  `.bin`; suffix _f full, _p partial, _x free), `names.txt` maps short to full names; README updated. Content
  unchanged (the header/subobject names come from object names, at most 8 bytes). Attached as
  `dark_bin_testpkg_2026-12-24_v5.zip`. Proposed to the user: exporter warning for file names over 15.

### DromEd result: depth-test probe (2026-12-24, user's test on another PC with v5 files)
- User report: zwrong left (opaque, near red drawn first): red square not visible from the front, "rendered
  behind and moves with the camera". zwrong right (wall first, glass behind drawn after): red square looks
  transparent, mixes with the background. zright: red square solid and visible. Right half missing texture:
  the glass pane, because no `blueglass` texture was installed (user), so not a bug.
- My reading: within one object NewDark draws faces in list order with no depth test between them, for
  opaque-opaque and translucent-over-opaque alike. **Partial mode is not safe; full mode is required.**
  Also confirms list order = draw order (first drawn first, later paints over), as H0 assumes.
- Consequence: DTrees (full: ~5100 faces, ~144 kB vs 65.5 kB; C's lower-bound estimate 62.7-78.5 kB) does
  not fit one model with any strategy; it needs a simpler or split model.
- **User decision (2026-12-24):** keep Partial as a weaker option, default stays full. D relabelled it (8d0e6aa, merged; test_operator 4.5.18 + 5.3.1, test_features, test_encode, test_greedy, regression 51/51 verified by me) in
  the dialog; C updated core.md and the `DEFAULT_MODE` comment (9542cc6, merged; cargo and test_darkbsp verified by me). Note from C: a partial self-check result means "what partial promises", not NewDark-correct; checking a partial tree with depth = painter counts what NewDark gets wrong.

### DromEd results 2 (2026-12-24, user)
- Look right: nestglas (all), bottles_f and bottles_x (free planes accepted by the engine), nzoff = nzon
  (user's remaining concern: shaded curved objects).
- **feat_f wrong:** "one of the lower faces renders on top of the middle one". My analysis: root call node
  has all 5 root faces before the call, so child `flap` is always drawn last; from the +y side it lies
  behind the middle card and overlaps it. order_check passed the file, so cross-subobject pairs seem
  unchecked. C briefed to confirm, fix (split around the child's swept volume), and extend the certificate
  and ray check. User has not yet said which face.
- C confirmed (2026-12-24): a child's call hangs on the parent leaf containing its anchor, before = all
  leaf polygons, after empty; certificate and ray check never compare across subobjects. Fix in progress:
  child = uncuttable point cloud (swept hull for joints) ordered by the conflict driver, call nodes with
  after-lists, forced cut-free free planes between children; checkers get children in rest pose.
  I approved optional Mesh fields `subobj_basis` f32[9S], `subobj_motion` u8[S], `subobj_range` f32[2S]
  (absent = identity, no motion). D passes them from the IR after C lands.
- Stock textures from the user: Blkglas (lantern glass), Book4, leaves1 (alpha channel). Package v6 attached
  (`dark_bin_testpkg_2026-12-24_v6.zip`): v5 with glass = Blkglas, flame/ghost = Book4, leaf/card = leaves1;
  same file sizes as v5, 48 full/free files pass order_check; README has the forest checklist and the
  feat known issue.

### Child-subobject order fix (2026-12-24; core/bsp 6f6ab31, merged)
- Children ordered as uncuttable items inside the parent's tree (call with after-lists, free planes between
  children), swept hulls for joints when the optional buffers are passed; warnings SUBOBJECT_MOTION and
  SUBOBJECT_UNORDERED; `params.child_order = 0` = legacy layout; `none` and baselines unchanged. Checkers
  follow calls ("across subobjects N").
- **Verified by me on the merge**: core cargo 95 passed, order_check 26, wheel, test_darkbsp, test_roundtrip,
  regression 51/51, binreader 47/47, json 11/11, test_features, test_encode, test_greedy, bench check;
  Blender 4.5.18 + 5.3.1 regression, test_greedy, test_operator 0 failed. All exit 0.
- New checker on v6 feat_f.bin: hard 2, across 2 (catches the DromEd bug). Fresh export (operator, greedy,
  full and free): features 0 / 0; subobjects and subobjects_joints 21 across, all door vs knob (the knob
  pokes through the door face in A's model, so unavoidable; SUBOBJECT_UNORDERED).
- D briefed to pass `subobj_basis` / `subobj_motion` / `subobj_range` and show the new warnings. Then
  package v7 for the user.

### Child joints passed, package v7 (2026-12-24; addon/wrapper 19f5a46, merged as 6992df1)
- D passes `subobj_basis` / `subobj_motion` / `subobj_range` (root identity), report names subobjects in
  warnings; encoder needed no change (after-lists, forced free planes confirmed). test_greedy runs every file
  through order_check with exact expected counts; new rotated_child case (across 0 with buffers, 1 without).
- **Verified by me on 6992df1**: regression 51/51, binreader 47/47, json 11/11, test_features, test_encode,
  test_greedy (no SKIP); Blender 4.5.18 + 5.3.1 regression, test_greedy, test_operator 0 failed. All exit 0.
- Package v7 attached (`dark_bin_testpkg_2026-12-24_v7.zip`): fresh operator exports, stock textures, short
  names, plugin from 6992df1 (installs, `--installed` 0 failed in both). order_check on 48 full/free files:
  40 clean, 8 = subobjects variants with the expected 21 knob/door pairs. Changed vs v6: subobjects family and
  doors (sizes), feat (order, same size).
- core.md free-plane sources fixed by C (74f2a6c, docs only, merged).

- **User decision (2026-12-24):** exporter warns (does not refuse) when the file name without extension is
  longer than 15 characters. D built it (676d032, merged; test_operator 4.5.18 + 5.3.1, test_features, test_encode, test_greedy, regression verified by me). Dialog hint untested with the GUI open.

- **User verdict feat v7 (2026-12-25):** f/x from the top: lower leaves correct. feat_p: lamp (top) behind
  all others (expected: partial assumes a depth test NewDark lacks). Open: flap (child, floats 0.5 above the
  floor in the model) drawn fully over the floor; ghost (Book4, one-sided, faces +x) always behind the card.
  Both correct for the model as built if the flap sits where Blender has it and the ghost's back is culled.
  Asked the user: does the flap touch the floor in DromEd; from which side is the ghost seen.

### Solid/translucent evaluation (C, 2026-12-25; asked by the user in C's session; no code change)
- Already used: FLAG_TRANSLUCENT (0 < material alpha < 1) in partial mode and the checker only; full mode
  ignores it (needed: no depth test inside an object). Lossless gain in full mode: none.
- Gap (wrapper): alpha-channel textures with material alpha 1.0 count as opaque (DTrees leaves3), so partial
  mode leaves them unordered. Full mode unaffected.
- Lossy option "faces of one translucent material need no order among themselves": foliage_cluster 293 to 0
  cuts (19649 to 1972 bytes), shrub 26 to 0, chandelier 12 to 0. DTrees: leaves unordered against all ~50 KB
  (fits); leaf-leaf free only ~157 KB (does not fit). Leaf-vs-bark order is the main cost.
- Proposals awaiting the user: (a) D treats alpha-channel / replacement textures as translucent; (b) core
  optional per-face "order-free group" (Mesh contract change); (c) first a DromEd look: shrub /
  foliage_cluster exported with Sort = Don't sort and leaves1.
- User chose (c) (2026-12-25). Package v7c attached (`dark_bin_testpkg_2026-12-25_v7c.zip`): shrub and
  foliage, `_s` sorted (tree, Full; byte-identical to v7 `_f`) and `_u` Don't sort, material leaves1.
  order_check: shrub_u hard 20, foliage_u hard 693, both `_s` hard 0.
- **User verdict v7c (2026-12-25):** shrub_u wrong from one side (back leaves over front); foliage_u fine.
  User rule: if order cannot be fully correct, outer leaves should be drawn later. User approved a
  measure + test-file step (not the contract change): C briefed to compare V0 sorted, V1 unsorted, V2
  outer-last, V3 BSP only where no cut, V4 = V3 + outer-last, and export v7d files to `%TEMP%\dark_bin_v7d`.
- **C v7d done (2026-12-25; scratch/order-free 5c61f24, local, not for merge; core/bsp unchanged).**
  Sidedness: centroid outer-last fails (foliage normals random; as bad as unsorted). Rule used instead:
  drawn later the more faces lie behind its plane. "BSP only where no cut" literally = no plane exists.
  Built: v2 one list, v4 tree without cuts (face across a plane stays whole), v5 cut only where faces
  really cross (+ 5 % min piece for DTrees). Wrong rays vs unsorted / polygon bytes: shrub(double) v4 63 %
  888, v5 0.6 % 1702; foliage v4 49 % 1850, v5 12 % 7104 (v0 10952-12691); DTrees v4 44 % 29721, v5 20 %
  60063 (fits; v0 188474 does not). Pair counts spot-checked by me (foliage v4/v5, dtrees v4, shrubd v5).
  Package v7d attached (`dark_bin_testpkg_2026-12-25_v7d.zip`); user to compare v0 / v4 / v5.
  Side findings, C briefed to fix on core/bsp: order_check ray check on .bin always 0 (winding;
  pair check unaffected); shrub.json back faces dropped by mesh.validate (generator fix).
- **C side fixes merged (a30cc20; core/bsp b538229 + 27837fd).** Ray check: raster.rs point-in-polygon
  accepted only CCW; .bin is CW, so every ray missed. Fixed, tests added. v7 rays: 40 files 0, 8 subobject
  files knob/door (known). Card models: each card side gets own vertices; 9 bench models had lost back faces
  in Blender (banners, chandelier, fence, lantern, potted_plant, shrub, tree_tiers, twin_doors, window).
  Bench unchanged except budgets.verts. **Verified by me:** core cargo 95, order_check 22+5, wheel,
  test_darkbsp, test_roundtrip, regression 51/51, binreader, json 11/11, test_features, test_encode,
  test_greedy; Blender 4.5.18 + 5.3.1 regression 51/51, test_greedy, test_operator 0 failed. All exit 0.
- Package v7e attached (`dark_bin_testpkg_2026-12-25_v7e.zip`): those 9 models re-exported (f/p/x + blend),
  replaces v7 files. All _f/_x: hard 0, ray errors 0.
- **User verdict (2026-12-25):** doors_p and banners_p wrong (lamp always on top; expected for partial).
  cyclic_p, cross, cube: all variants look identical. Joints and v7d not tested yet.
- **User verdict (2026-12-25, later):** mixedvg f/x ok, p lamp over solid (partial, expected). v7d: v0 and
  v5 ok, v4 slightly off in a central plane. subobj/subjoint: f = x, p bad, knob by design. **doors: all
  render incorrect in some way seen from below the door part** (checker: 0 pairs, 0 rays on v7e doors).
  Asked: v7 or v7e files, what exactly is wrong. Asked approval for proposal (b) with v5 as fallback.
- Doors detail (user): v7e files; the static frame's stone is painted over the moving leaf's frame, seen from
  below-front. Leaves sit flush in the frame (leaf top on the lintel bottom, sides on the posts). C briefed to
  diagnose: core order wrong + checker blind, or NewDark call/after-list semantics differ from H0 (then a probe).
- **User decision (2026-12-25):** build v5 (cut only where faces really cross) as automatic fallback when the
  full tree does not fit; warn with the count of possibly wrong pairs. Start AFTER C's doors report.
  C: core (new optional input as needed); D: wrapper. v4 rejected.
- User: D may start now. **Interface fixed by me** (no Mesh/API change): `params.cut_rule` 0 today / 1 crossing
  only; `params.min_part` [0, 0.5); report `cut_rule` + warning ORDER_RELAXED {pairs, polys}. D briefed:
  ladder strict, then cut_rule 1, then min_part 0.05, then cancel; only on PGON_BUDGET / NODE_BUDGET / encoder
  size error; WARNING + report line. C implements the core side after the doors report.

- **D merged (ff8ed07)**, relaxed-order ladder in the wrapper. Verified by me: plain-Python suite and
  Blender 4.5.18 + 5.3.1, all exit 0. Inert until the core side exists. Ladder tested only in Blender.
- **Doors root cause (C, 1fb3060):** the door was open in DromEd (user told C); v7e was ordered for the
  shut pose only, because a leaf corner grazes the lintel by 0.0025 and the whole swing was dropped.
  Fix: swept volume cut back to the child's rest side. **Merged 78293cf, verified by me:** core cargo 98,
  order_check 22+5, wheel, test_darkbsp, test_roundtrip 9, wrapper suite, Blender 4.5.18 + 5.3.1
  regression 51/51, test_greedy, test_operator. All exit 0. Extension zip not rebuilt.
- Waiting on user: DromEd look at `doors_f` vs `doors_bf` (`dark_bin_doors_fix.zip`); turn direction of
  a positive joint value unknown. Checker only so far.
- **v5 core briefed to C** (2026-12-25, interface above).

- **v5 core merged** (2026-12-25). Verified by me: core 108, order_check 30, wheel, core python, roundtrip,
  wrapper suite, Blender 4.5.18 + 5.3.1: all exit 0. DTrees fits only at min_part 0.05 (C's numbers, not
  rerun by me): 60063 polygon bytes, 7.9 % of face pairs may be wrong. Zip test files `dark_bin_v5.zip`;
  no DromEd check yet. "Outer faces later" not built (no gain measured on DTrees): user's call.
- Open bug (rule 0): a child subobject inside dense foliage can give SELF_CHECK_FAILED and cancel the export
  (C: 26 of 60 random placements). **User approved the fix (2026-12-25), C does it.** C is under review:
  send C nothing until C messages the orchestrator, then brief. **User (2026-12-25): "outer faces later" shall be built too, after the fix** (C, rule in relaxed lists).

- **D merged 6703cb2**, verified: wrapper suite, Blender 4.5.18 + 5.3.1 exit 0. Real-core DTrees ladder fits at
  step 3, about 18-23 s total at the 5 s budget (D's timing).
- Bug (E): installing a zip over an old one kept the old core. **Fixed (D 8974bda, merged):** wheel version from
  content hash. test_build_zip 0 failed, zip built + validated (both Blenders). GUI update while core loaded
  untested: restart Blender after updating. New zip attached.

- **E developer guide merged (squash d7c6eb7)**: docs/dev/ + tools/docs_media/; 53 links resolve. Open E findings:
  old sorts report cuts 0; sidebar truncates report lines; stale core.md section 4 / model_ir.md; user paths in
  tests/README.md. Proposal: viewport split-plane overlay (not approved).
- C is in its own code review (9 findings, fixes uncommitted); user talks to it. Still send C nothing until it messages.

- **C review fixes merged b32ccdc**, verified: core 113, wrapper suite, Blender 4.5.18 + 5.3.1 exit 0; order_check
  one unreproduced failure (29/1, then 8 clean runs; suspect shared temp file in cli.rs, told C). Zip rebuilt.
- Briefed: C foliage-child fix then outer-faces-later; D material slots. E follow-up after C's task 2: tree_tiers
  examples in results.md, tools.md, docs-media.md, export_variants.py are stale. v5 files tiers_r0, chandel_r0 obsolete.

- **C task 1 merged (4f1973f)**, verified: core 116, order_check 30, wrapper suite, Blender 4.5.18 + 5.3.1 exit 0.
  The foliage-child cancel bug is fixed. C now on outer-faces-later. F asked the user which "three shaders".

- **D material fix merged (28d955d)**, verified: wrapper suite, Blender 4.5.18 + 5.3.1 exit 0; zip rebuilt and attached.

- **C task 2 merged (1c1cfb9)**: outer faces later (cut_rule 1). Verified: order_check 32, core 118 on rerun (one unnamed core failure once under load; 12 reruns clean, not reproduced), wrapper suite, Blender 4.5.18 + 5.3.1, zip built + attached.
  Effect small (C). DromEd pairs: dark_bin_outer.zip. E to update guide relaxed examples.

- **F phase 1 merged** (docs/research/nonplanar.md, tools/nonplanar/). User (in F's session, 2026-12-25): the three
  shaders are FLAT/GOURAUD/PHONG and the used one must be written into the .bin. Phase 2 not approved; waits for
  DromEd probe round 1 (dark_bin_nonplanar_v2.zip; v1 superseded, detach needs user OK).
- **G plan merged** (docs/plans/bin-import.md); Section 5 filled. Implementation not approved.
- F side finding, fix assigned to F: planar_tol near 0.1 can give a wrong picture with a passing self-check.

- **Importer, user answers (in G's session):** undo cuts on by default; merge flat faces = import only, no export
  option (check against F's planned 'Flat only' export option); exporter may write custom normals; no GIF; no
  metadata record; samples searched online (441 public fan-mission models in %TEMP%). Not approved to build yet.

- **H View.exe merged** (docs/research/viewer.md, docs/dev/viewer.md). View.exe (1998, not NewDark) repeats 6 of the
  user's DromEd verdicts; checks order and joints quickly. Shader not in polygon type; >32 corners crashes it.
- Possible exporter bug (H): a moving child without @sNN in its name is written with joint -1; View.exe then reads
  outside its joint table and shows doors half open. Not confirmed for DromEd. Fix not approved.
- F planar_tol: root cause = warp margin also used for unrelated faces. F implementing B (report pairs + faces);
  C (cut more, changes sizes) is the user's call.

- **2026-12-25, user in G's session:** "For the importer make custom normals optional, else import flat. Build the
  importer". G builds plan stages 1, 2, 4 (as import options) plus the rule for foreign files; not stage 3.
- **H tools/viewer/shots.py merged** (user asked in H's session): contact sheets and pixel diff of .bin files in
  View.exe; works only with the one known build (SHA-256 check). Not run by me.

- **2026-12-26 merged:**
  - F: EPSILON_BAND now names face pairs drawn in any order because of warp (report only; DTrees full at default:
    58715 pairs, upper count). Real fix (changes cuts and bytes) not approved.
  - D, user's rule: an unnumbered moving part gets joint 0, root stays -1; equal numbers move together.
  - G: importer with Undo BSP cuts, custom normals, merge flat faces. Exporter did not yet write custom normals (it does now)
    or read `dark_joint` (plan stage 3).
  - H: non-planar probes round 1 in View.exe only (docs/research/nonplanar-view.md); Direct3D modes not run.
  - Root .gitignore added (user).

## Open questions
- Reference exporter: **main** (the WIP branch is broken). WIP pieces are cherry-picked.
- Can the user supply a stock Thief 2 `.bin` with translucency? It would settle the runtime node semantics.
- Decided 2026-12-26 (D to build): refuse a model without any material (import does not); check boxes for
  DBL and bright; usually harmless report entries grouped as INFO, still shown.
- Open: background export with Esc or *Fast* as default; clearer option names; the names
  *Double-sided* / *Unlit* (proposal). Determinism report: no bug, Blender's UV sphere primitive shuffles faces (test widened).
- 2026-12-26, user: the importer also reads .mtl and maps (what the exporter writes), verified on a full
  export / import / export cycle: branch addon/mtl-import.

- 2026-12-26, user: when the .mtl import passes the full cycle: start a reviewer and, in parallel, videos and
  screenshots of functionality and examples; update documentation and guidance. In parallel a Sonnet session
  sets up docs hosting (branch docs/hosting).

- 2026-12-26, user: clearer option names approved (D); GPL is fine if the parent's license allows it (hosting
  session checks); doc tools may be installed. Still open: background export with Esc.

- .mtl import done on addon/mtl-import (note:26975eda); review (note:8c124c92) found 5 must-fix, being fixed;
  media and docs follow once D is merged.

- Repo git identity set to Daraan (user). History rewritten 2026-12-26 (note:92000120): unpublished commit hashes changed; older hashes quoted here or in notes are stale.

- .mtl import merged (565350d). Running: media and docs refresh (branch docs/media-refresh).

- Media and docs refresh merged (c02457a). Its 6 UI wording findings are fixed and merged (4f09ec1); pictures retaken, full tests passed (33 steps). They were: cut button labels, code words,
  "errors below", raw pair message, merge hint after import, overlapping import nodes.

## Sessions
| ID | State | Branch | Notes |
|----|-------|--------|-------|
| WIP review | done | none | cherry-pick, do not merge |
| B1 | done | none | `docs/research/format.md` |
| B2 | done | none | `docs/research/algorithms.md` |
| S0 | done | spike/wheel-smoke | merged; the same session now runs A |
| A  | done (S0 session, stopped) | cleanup/a 580a6d8 | merged into task branch |
| C  | archived by the user (2026-12-25) | core/bsp (merged) | core work moves to other sessions |
| D  | done, session:986a2000-640b-4c23-a231-adc45f750a05 | addon/wrapper (merged) | deterministic search, Search effort presets; open: export cannot be cancelled |
| E  | done, session:1b493131-19e1-4eb3-abfd-28137db121ed | docs/dev-guide (squash-merged) | developer guide |
| F  | done, session:4aa942af-033e-4804-b991-96248415b661 | research/nonplanar (merged) | Merge faces Off/Flat/Folded; new warped-face rule in core, export option *Warped faces* |
| G  | done, session:88c8f80e-b7cc-4e77-94c4-576506726cd6 | plan/bin-import (merged) | importer + 9 review fixes; user guide docs/guide with examples and video |
| H  | idle, session:70fd15ae-18df-4a55-9fcc-753321b3d5d1 | research/viewer (merged) | takes all View.exe work on .bin files (user, 2026-12-26); tools/viewer/check.py merged |
| M  | module, export dialog and docs merged (e287236); M does screenshots and videos; review fixes, pictures and videos merged (1124ac6); UI/UX check in (note:c6b679c9), D does the small fixes; user decides renames, DBL/bright check boxes, no-material refusal, background export; documentation check running; session:962e3c03-35d4-4a31-b9d4-d073d8265394 | addon/materials | subtask: experimental NewDark .mtl export and map baking; no export-dialog wiring by M; then D adds a .mtl-only export (user, 2026-12-26), never overwriting .mtl silently |
.mtl pipeline (user, 2026-12-26): 1) M reports; 2) fresh reviewer session on M's branch, not given M's conclusions; 3) M fixes; 4) merge, then D wires the .mtl-only export with the overwrite rule; 5) review of the wiring, full tests, zip; 6) docs: developer, and a separate user guide docs/guide/materials.md for .mtl with screenshots, video links, example images and marked placeholders for in-game pictures the user fills in; the main guide only links to it (user, 2026-12-26); 7) videos of how it works and the results (Blender UI and the written files; no NewDark, so no in-game pictures); 8) then (user, 2026-12-26): second code review of what changed after the first one, a medium UI and UX check of the tools (easy to use and to understand), and a documentation check (aligned, correct, good to read).

- 2026-12-26, user: DTrees292.blend is theirs to share. The user takes the background export trial and the
  DromEd checks / in-game pictures. Open: scope of the overwrite question; the go-ahead to publish.
- 2026-12-26, user: docs site published by hand (mkdocs gh-deploy from 7d788b4, gh-pages b81f7b3). main not pushed; 5 links into
  source files on the site give 404 until it is.
- 2026-12-27, user: UI/UX checks stay open, the user does them (report note:c6b679c9, session:1d959d84 kept).
  Done sessions archived (media, .mtl import, M, two TTLG) and their worktrees removed. Kept: H (session:70fd15ae,
  research/viewer), D (session:986a2000, addon/wrapper; compacted, for follow-up wrapper work), docs hosting
  (waits for the user's style choice), poc/background-export (13 uncommitted files, user's trial).
- 2026-12-27, user (in session:1d959d84): background export goes in. Merged (fast-forward, 1bf40a6): export runs in
  the background with progress and Esc; `BACKGROUND` in export_run.py or the expert option switches it off; exports
  also switch off the Windows slowdown and restore it. All suites passed in 4.5.18 and 5.3.1 (that session's run).
  Not tried in DromEd; guide pictures and videos predate the option. Closes D's "export cannot be cancelled".
- 2026-12-27: D builds texture copy into txt16, GIF reading on import, batch export (user asked).
- 2026-12-27: D's work merged (28aa38c): "Copy textures" into txt16 (on by default, never replaces), GIF read on import
  (own decoder), "One file per model" batch export, merged with the background export. Full suite, zip and installed-zip
  tests pass in 4.5.18 and 5.3.1. Window tests: D ran gui_export_dialog only. Not tried in DromEd. Stale:
  docs/guide/media/export_dialog.png, ui_capture click positions below "Objects".
- 2026-12-29, user: the export gets an option "sort only see-through faces" (off by default). Proven in DromEd 1.27 with
  hand-made files; rules and limits: docs/dev/dromed-findings.md. It is built in another session.
