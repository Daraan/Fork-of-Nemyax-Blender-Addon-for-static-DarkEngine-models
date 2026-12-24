# Status (owned by the orchestrator)

Updated: 2026-12-24

## Decisions
- Plan: `docs/PLAN.md` (gate 1 answered 2026-12-24).
- Stay local: no push, no CI for now. Linux and macOS wheels postponed.
- License: postponed. `SPDX:GPL-3.0-or-later` is a placeholder in the spike only.
- Blender: 4.5 LTS and 5.3 only for now (portable zips in `C:\Users\DanielSperber\tools\blender\`).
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
- Blender: `C:\Users\DanielSperber\tools\blender\README.txt`. Isolate runs with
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

## Open questions
- Reference exporter: **main** (the WIP branch is broken). WIP pieces are cherry-picked.
- Can the user supply a stock Thief 2 `.bin` with translucency? It would settle the runtime node semantics.
- Target NewDark only?
- Scope of the old features (import, GIF, vhots, subobjects): unanswered. Default: keep export
  of static and subobject models; import is nice to have for verifying round trips.

## Sessions
| ID | State | Branch | Notes |
|----|-------|--------|-------|
| WIP review | done | none | cherry-pick, do not merge |
| B1 | done | none | `docs/research/format.md` |
| B2 | done | none | `docs/research/algorithms.md` |
| S0 | done | spike/wheel-smoke | merged; the same session now runs A |
| A  | running (S0 session) | cleanup/a | port main to 4.5/5.3 extension layout, fixtures, synthetic models, bpy-free reader |
| C  | design running (Fable 5.2, high, plan) | core/bsp | stops at gate 3; implementation after A is merged |
| D  | not started | addon/wrapper | after gate 3 |
