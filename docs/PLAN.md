# BSP tool for Thief 2 .bin export: plan (gate 1)

**History.** The plan of 2026-12-24, before the work began. For today's state see [the developer guide](dev/README.md).

Goal: a Blender extension that exports a Thief 2 / DromEd `.bin` with faces ordered by a BSP
tree so that transparency renders correctly. Priorities, in order: correct order, fit within
the format limits, as few and as cheap cuts as possible, a balanced tree.

## Findings from the repo

- `main` (= merge target) holds only the old exporter (`io_scene_dark_bin.py`, 1931 lines)
  and a GIF decoder. The WIP lives on `origin/Developement---No-PIL` (Jan 2021, 5 commits
  ahead, merge base `a02a8a5`): `DarkBinImportExport/` with a 4144-line exporter,
  `testing/SortingHelper.py`, `SortingAlgorithms.py`, `Nodes.py`, `BinNodeExtractor.py`,
  `extract_bin_struct.py`, `mesh_structs.py`, notebooks and backups. It targets Blender 2.83
  and uses `reload()` hacks.
- The format docs are thin. `testing/Object structure.txt` covers the `mds_model` header and
  `mds_subobj` only. The polygon, node and vertex layouts exist only in pack/unpack code.
  The limits are not documented anywhere in the repo.
- `gh-pages` is the Jekyll placeholder, so it holds no docs.
- Test models: none in the tree. `testing/DTrees292.blend` (5 MB) can be recovered from
  commit `e22311f`.
- Repo license: MIT (2020). The code derives from nemyax's addon, whose license is
  unchecked.
- Local tools: Python 3.15, uv, gh. **No Rust toolchain and no Blender.**
- Blender: 5.3 is the latest stable release (Nov 2026). 5.4 is in alpha. Targets: 4.5 LTS
  (py3.11), 5.2 LTS (py3.13), 5.3 (py3.13).

## Architecture check (no change proposed)

Rust core plus a Python layer, PyO3 and maturin, one `abi3-py311` wheel per platform. This
is plausible: abi3 covers 3.11 and 3.13 with one wheel per OS, and the extension manifest
takes a `wheels = [...]` list. Data crosses the boundary as flat buffers: `foreach_get` into
`array.array` or `bytes`, read in Rust through the buffer protocol. NumPy is never needed.
The PyO3, maturin and manifest details are to be verified with Context7. The S0 smoke test
is the proof.

One question for B2: the input is small (the polygon chunk is at most about 64 KB), so Rust
pays off only if the search is heavy (beam or lookahead, stochastic restarts, a viewpoint
checker). I expect it to be heavy, so I keep Rust unless B2 shows otherwise.

Split of roles: the core takes polygons (planes, vertex positions, flags: transparent or
opaque, material, subobject) and returns the tree, the splits and the face order. Python
keeps the `.bin` writing, which is the existing code and stays the reference.

## Sessions, order, ownership

| ID | What | Who | Branch | Owns | Starts after |
|----|------|-----|--------|------|--------------|
| 0 | Merge the WIP branch into the task branch; restore `DTrees292.blend` into `tests/models/` | me | `kepler/task-468f2bca` | n/a | approval |
| S0 | Wheel smoke test: minimal PyO3 abi3 wheel, manifest, zip, install from disk headless in 4.5 and 5.3 | sibling (edit) | `spike/wheel-smoke` | `spike/wheel_smoke/` | approval plus toolchain |
| B1 | Format research: every limit (bytes vs faces, 65535 rule), polygon and node layout from the code and public sources, how the engine draws opaque and transparent faces, the transparent-only hypothesis, upstream licenses | subagent | none (report goes to `docs/research/format.md`) | `docs/research/format.md` | approval |
| B2 | Algorithm research: split heuristics, lookahead or beam, stochastic search, ordering without splits, coplanar merge, cycles and intersections; whether Python is fast enough | subagent | none | `docs/research/algorithms.md` | approval |
| A | Cleanup: capture fixtures with the unchanged code first, then port to 4.5+ and restructure, output identical byte for byte | sibling (edit) | `cleanup/a` | `addon/` (the new home of the Python code), `tests/fixtures/`, `tests/test_regression.py` | 0, Blender runtime, models |
| C | Core: design (gate 3) from B1 and B2 including the interface; then implement at least 3 approaches, the viewpoint ordering checker and benchmarks | sibling, Fable, high, plan mode first | `core/bsp` | `core/` (Rust crate), `tools/order_check/`, `bench/` | B1 and B2 (design); A merged and gate 3 (implementation) |
| D | Wrapper: `blender_manifest.toml`, export operator, report (budget used, cuts, limits exceeded), `tools/build_zip.py`, against a stub of the core | sibling (edit) | `addon/wrapper` | `addon/` operator and UI files, manifest, `tools/build_zip.py` | gate 3 |
| I | Integration: merge, zip check on 4.5, 5.2 and 5.3, models for DromEd | me | task branch | `docs/STATUS.md` (always mine) | C, D |

Dependencies: A needs a Blender runtime and models. C's order checker needs B1's draw-order
model. D needs the interface from gate 3. A and D both touch `addon/`: A finishes and is
merged before D starts, so they never run in parallel.

Linux and macOS wheels: built by GitHub Actions with the maturin action after Windows works.
That needs a push (see question 6).

## Metrics (per approach and model)

Polygon-chunk bytes against the limit, faces, vertices, cuts, tree depth, runtime, and
ordering errors over N camera viewpoints. Baselines: the current heuristic, and BSP.exe
where you supply its output. In-engine correctness and Blender versions I could not run are
reported as unverified.

## Open questions (1 to 5 block the start)

1. **Base**: merge `origin/Developement---No-PIL` into the task branch and work from there?
   (Recommended: yes.)
2. **Reference exporter**: is the WIP exporter on that branch the reference, rather than the
   one on `main`? Which Blender did it last run in, and does it export correctly today?
3. **Blender runtime**: may I download portable Blender zips (no installer, about
   400 MB each) into a folder outside the repo? 2.83 LTS to capture fixtures with the
   unchanged code; 4.5, 5.2 and 5.3 for the port, the smoke test and integration. All of
   them run headless with `blender -b`. Without them you run every Blender step yourself.
4. **Rust toolchain**: may I install rustup (stable, MSVC target) and maturin through uv?
   If the MSVC Build Tools are missing, they need an installer run by you or with your OK.
5. **Test models**: DTrees292.blend can be recovered. Please supply more models: ones that
   fail today (too big, or rendering wrong), a simple transparent case and a large case,
   plus BSP.exe output for any of them if you have it.
6. **CI and push**: may I push branches and a GitHub Actions workflow to
   `Daraan/Fork-of-Nemyax-...` for the Linux and macOS wheels? Or do you want a new repo?
7. **License**: the repo says MIT, the manifest needs an SPDX id, and code that uses `bpy`
   is customarily GPL. Proposal: `GPL-3.0-or-later` for the extension, once B1 has checked
   nemyax's original license. OK?
8. **Old features**: the exporter also has import, GIF conversion, vhots and subobjects.
   Keep everything working (A preserves behaviour) or limit scope to export?
