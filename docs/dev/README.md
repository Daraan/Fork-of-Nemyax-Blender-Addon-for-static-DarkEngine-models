# Developer guide

This repository holds a Blender extension, `dark_bin`, that imports and exports Thief / DromEd static
models (`.bin`), and a Rust core, `darkbsp`, that sorts a model's faces for it. This guide says how the
parts work, how to run them and what the results look like. The reasoning and the exact interface are in
the [design document](../design/core.md); the state of the work is in [STATUS](../STATUS.md).

![A lantern unsorted, with only its glass sorted, and fully sorted; wrong pixels are magenta](media/lantern.png)

*Simulation by our order checker's draw rules, not DromEd. Top: the picture. Bottom: magenta where a
nearer face was painted before a farther one.* [The same as a turntable clip](media/lantern_orbit.mp4).

## The problem in five sentences

1. NewDark does not depth-test the faces of one object against each other. It paints them in the order
   the file gives, later over earlier (DromEd test by the user, 2026-12-24).
2. So the file must hold an order that is right from every side. One fixed list cannot do that in general.
3. The format has a BSP tree for this: a *split node* holds a plane, and the engine draws the two sides in
   an order that depends on where the eye is.
4. A face that lies across a split plane has to be cut in two, and cuts cost bytes. All polygons together
   must fit into 65535 bytes, all nodes too.
5. The core therefore looks for a correct tree with as few cuts as it can find.

## How the parts fit together

```
Blender scene
   │  export_bin.extract_ir()            addon/dark_bin/export_bin.py     needs Blender
   ▼
IR "dark-bin-ir/1" (plain dict)          docs/model_ir.md
   │
   ├── Sort = BSP / By vertex group / Don't sort ────────────┐   the old exporter's sorts
   │                                                         │
   │  Sort = "BSP tree (darkbsp)"                            │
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

Everything after `extract_ir` runs without Blender. That is why most tests are plain Python or Rust.

| Path | What it is |
|---|---|
| `addon/dark_bin/` | The extension. `__init__.py` operators and panel, `export_bin.py` scene to IR, `bsp_adapter.py` the only module that calls the core, `bsp_encode.py` result to node bytes, `writer.py` IR to bytes, `binreader.py` bytes to dict, `import_bin.py` the importer, `testmodel.py` test JSON to IR |
| `core/crates/darkbsp/` | The core as a Rust library |
| `core/crates/darkbsp-py/`, `core/python/darkbsp/` | Python binding (PyO3), the Python API and a pure-Python stub that does not sort |
| `tools/order_check/` | Independent checker and `.bin` inspection scripts |
| `tools/build_zip.py` | Builds and validates the extension zip |
| `tools/docs_media/` | Scripts that made the pictures of this guide |
| `bench/` | Benchmark over models, strategies and modes; simple models in `bench/models/` |
| `tests/` | Test models, byte fixtures, Python and Blender tests |
| `docs/` | Design, format research, plan, status |

## Pages

- [The add-on](addon.md): export dialog, report, warnings, size limits, the relaxed-order fallback, the
  `.bin` writer.
- [The BSP core](bsp-core.md): how it orders and cuts, with pictures of the split planes and cuts;
  strategies, parameters, child subobjects and joints.
- [Results side by side](results.md): what each sort and strategy gives, and the list of DromEd
  screenshots that are still missing.
- [Helper tools](tools.md): checker, `.bin` inspection, benchmark.
- [Build, test, package](build-and-test.md): commands, and what to know when updating an installed extension.
- [How the pictures and clips were made](docs-media.md): scripts, and what worked and what did not.

## How far the results are proven

- "Correct" in this guide means: no error under the traversal model **H0**
  ([core.md 2](../design/core.md)), our description of how the engine walks the tree. DromEd confirmed two
  parts of it: no depth test inside an object, and a plain list is drawn in file order.
- Which side of a split node the engine draws first has no test of its own yet. The files with split nodes
  that the user looked at in DromEd and found right (`bottles`, with and without free planes) fit H0.
- Seen wrong in DromEd and fixed since, by our checker's result only: a child drawn over a nearer face
  (`features`), and open doors (`twin_doors`). The new files still need a look in DromEd.
- The relaxed order for models that are too big has not been looked at in DromEd.
- Tested in Blender 4.5.18 LTS and 5.3.1 on Windows only.
