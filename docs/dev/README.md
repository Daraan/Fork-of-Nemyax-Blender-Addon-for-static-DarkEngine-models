# Developer guide

This repository has two parts:

- `dark_bin`: a Blender extension that imports and exports Thief / DromEd static models (`.bin`).
- `darkbsp`: a Rust core that sorts a model's faces for the exporter.

This guide explains how they work and how to run them, and shows the results. See also:

- [User guide](../guide/README.md): how to use the add-on in Blender, with examples and a video.
- [Design document](../design/core.md): the reasons and the exact interface.
- [STATUS](../STATUS.md): the state of the work.

![A lantern unsorted, with only its glass sorted, and fully sorted; wrong pixels are magenta](media/lantern.png)

*Simulation by our order checker's draw rules, not DromEd. Top: the picture. Bottom: magenta where a
nearer face was painted before a farther one.* [Turntable clip](media/lantern_orbit.mp4).

## The problem

1. An object with the property Renderer > Transparency (alpha) is not depth-tested. NewDark paints its faces in file order,
   later over earlier. On an ordinary object opaque faces are depth-tested, and their order does not show. Glass and
   half-transparent textures need the order there too (DromEd, 2026-12-29; [table](../design/core.md)).
2. The file therefore needs an order that is right from every side. One fixed list usually cannot do that.
3. The format has a BSP tree for this. A *split node* holds a plane. The eye's position decides which side
   the engine draws first.
4. A face that lies across a split plane must be cut in two. Cuts cost bytes.
5. All polygons together must fit into 65535 bytes. The nodes have the same limit.

The core looks for a correct tree with few cuts.

## How the parts fit together

```
Blender scene
   │  export_bin.extract_ir()            addon/dark_bin/export_bin.py     needs Blender
   ▼
IR "dark-bin-ir/1" (plain dict)          docs/model_ir.md
   │
   ├── Draw order = Old exporter / By vertex group / Don't sort ┐ the old exporter's sorts
   │                                                         │
   │  Draw order = "Automatic (BSP tree)"                    │
   ▼                                                         │
bsp_adapter.build()   IR → flat buffers                      │
   ▼                                                         │
darkbsp.build()       Rust: validate, order, cut, emit, check│   core/
   │  Result: polygons, cut positions, nodes, report         │
   ▼                                                         ▼
bsp_encode.encode()   Result + IR → new IR + node bytes ─► writer.build_bin()
                                                             ▼
                                                          MODEL.bin ─► binreader (sizes for the report)
                                                             ▼
                                     tools/order_check: is the order right? (separate from the builder)
```

Everything after `extract_ir` runs without Blender, so most tests are plain Python or Rust.

| Path | What it is |
|---|---|
| `addon/dark_bin/` | The extension (files below) |
| `core/crates/darkbsp/` | The core as a Rust library |
| `core/crates/darkbsp-py/` | Python binding (PyO3) |
| `core/crates/newdark-mtl/` | Rules of NewDark `.mtl` files, for the add-on (`darkbsp.mtl`) and Viewer2 |
| `core/python/darkbsp/` | Python API, and a pure-Python stub that does not sort |
| `tools/order_check/` | Separate order checker and `.bin` inspection scripts |
| `tools/build_zip.py` | Builds and validates the extension zip |
| `tools/materials/` | Experimental: write `.mtl` files from a `.blend`, build the DromEd test package |
| `tools/nonplanar/` | Studies and reports about [merging faces](nonplanar.md) |
| `tools/docs_site/` | [The documentation site](../../tools/docs_site/README.md) |
| `tools/viewer/` | Pictures of `.bin` files in the original viewer, View.exe |
| `tools/viewer2/` | [Viewer2](viewer2.md), our own `.bin` viewer (Rust) |
| `tools/docs_media/` | Scripts for the pictures and examples of both guides |
| `bench/` | Benchmark; simple models in `bench/models/` |
| `tests/` | Test models, byte fixtures, Python and Blender tests |
| `docs/` | Design, format research, plan, status |

Files in `addon/dark_bin/`:

| File | Job |
|---|---|
| `__init__.py` | Operators and report panel |
| `export_bin.py` | Scene to IR |
| `export_run.py` | Runs the export in the background: progress, Esc |
| `full_speed.py` | Switches the Windows slowdown of background windows off during an export |
| `bsp_adapter.py` | Calls the core. Only `export_run.py` does too, to start a build |
| `bsp_encode.py` | Core result to node bytes |
| `textures.py` | Copies a model's textures into `txt16` on export, never over a file |
| `gifread.py` | GIF reader, no `bpy`: Blender cannot read GIF |
| `merge_faces.py` | Merges flat faces before the tree and folds faces after it (export option *Merge faces*) |
| `writer.py` | IR to `.bin` bytes |
| `material_files.py` | Experimental: NewDark `.mtl` files and maps ([page](material-files.md)) |
| `material_import.py` | Experimental: reads `.mtl` files and maps on import, also GIF pictures |
| `material_ui.py` | Experimental: dialog, question, progress and report of the `.mtl` export |
| `material_text.py` | Experimental: the `.mtl` of a material as a Blender text ([builder](material-files.md#material-builder)) |
| `material_builder.py` | Experimental: the builder's panel and operators |
| `material_preview.py` | Experimental: shows that text in the viewport |
| `binreader.py` | `.bin` bytes to a dict |
| `import_bin.py` | The importer: IR to scene |
| `bin_to_ir.py` | `binreader` dict to IR |
| `unsplit.py` | Undoes BSP cuts |
| `testmodel.py` | Test JSON to IR |

## Pages

- [The add-on](addon.md): export dialog, report, warnings, import, size limits
- [Shading](shading.md): flat, smooth, Gouraud, Phong and how Blender shading is exported
- [Material files](material-files.md): the experimental `.mtl` export and material builder, their rules and the Python
  interface
- [The BSP core](bsp-core.md): how it orders and cuts, strategies, parameters, joints
- [Results side by side](results.md): pictures, numbers, missing DromEd screenshots
- [What DromEd showed](dromed-findings.md): how the game draws, how sure we are, how to build test models
- [Helper tools](tools.md): checker, `.bin` inspection, benchmark
- [Checking a model with View.exe](viewer.md): the original 1998 `.bin` viewer as a quick look before DromEd
- [Checking a model with Viewer2](viewer2.md): our newer viewer, with textures, tabs and pictures by command line
- [Merging faces, n-gons and non-flat faces](nonplanar.md): the export option *Merge faces*, what it saves, what is
  still open
- [Build, test, package](build-and-test.md): all commands
- [Releases](release.md): how to cut one, what users can verify
- [How the pictures and clips were made](docs-media.md): scripts and their limits

## What is proven and what is not

"Correct" in this guide means: no error under the traversal model H0 ([core.md 2](../design/core.md)). H0 is
our description of how the engine walks the tree.

Seen in DromEd:

- There is no depth test inside an object that has the Transparency (alpha) property. An ordinary object has one, but its glass and
  half-transparent textures still need the right order.
- A plain list is drawn in file order.
- Trees with split nodes give the right picture: the `bottles` files, and a chair and a signpost with no wrong pixel in 48 views
  each. This fits H0.
- Open doors (`twin_doors`) are right within the limits of their joints.
- Models written with an allowed overhang: small errors, on plain walls visible.

All answers, how sure they are, and how to build a test model: [What DromEd showed](dromed-findings.md).

Not yet seen in DromEd:

- One fix that only our checker confirms: a child drawn over a nearer face (`features`). The user saw the error in DromEd.
- The relaxed order for models that are too big.
- Moving parts with glass on an object without the Transparency property.

Tested on Windows only, in Blender 4.2.23 LTS, 4.5.18 LTS and 5.3.1. 4.5 LTS is recommended.
