# Helper tools

- Run the commands in Git Bash, from the repository root.
- `$B53` is the path of a Blender 5.3 `blender.exe` ([setup](build-and-test.md#what-you-need)).

Export the example models first:

```bash
OUT="$(cygpath -m "$TEMP")/dark_bin_docs"; mkdir -p "$OUT"
"$B53" -b --factory-startup --python-exit-code 1 --python tools/docs_media/export_variants.py -- "$OUT"
```

## order_check: is the order in this file right?

A separate Rust crate that checks every pair of faces.

- It shares no code with the part that builds the tree, so it can find mistakes there.
- The export's self-check uses the same pair check, on the core's result.
- This program checks the written file. It also has a second method, the ray check.

```bash
(cd tools/order_check && cargo build --release)
OC=tools/order_check/target/release/order_check
python -I tools/order_check/bin2json.py "$OUT/lantern.full.bin" "$OUT/lantern.json"
$OC "$OUT/lantern.json" --rays
```

```
50 polygons, 8 nodes, 1 subobjects
d_sign +1  behind-first  list forward  painter : hard 0  band 0  structure 0  across subobjects 0  wrong pairs 0  ray errors 0 (0 of 64 views)
```

| Field | Meaning |
|---|---|
| hard | Violations inside a subobject. Must be 0 for a strict file. A relaxed file has some |
| band | Violations smaller than the tolerance |
| structure | Errors in the node table. Must always be 0 |
| across subobjects | Wrong pairs between a child and its parent or another child |
| wrong pairs | All face pairs that can be drawn in the wrong order from some side. For a relaxed file this equals `pairs` in the export report |
| ray errors | Only with `--rays`. Rays from fixed eye points outside the model compare the paint order with the real distance |

Exit code: 0 = right, 1 = wrong, 2 = unreadable file.

| Option | Meaning |
|---|---|
| `--sweep` | Tests all eight combinations of plane sign, child order and list order. Run it on stock files to find the engine's convention |
| `--d-sign -1`, `--front-first`, `--list-reverse` | Select one combination |
| `--zbuffer-opaque` | Treats opaque faces as depth-tested. *Partial* assumes this. NewDark does it only for objects without the Transparency (alpha) property; see-through faces need the order there too |
| `--epsilon X` | Tolerance |
| `--verbose` | Lists the violations |

The checker looks at joints in the rest pose. Use `bin_look.py pose` for other poses.

### How wrong does it look?

`wrong pairs` also counts pairs that hardly show. `--look` counts wrong pixels instead, from 44 views, with the holes of the textures:

```bash
"$B53" -b --python tools/order_check/masks.py -- MASKS TEXTURE_FOLDER
python -I tools/order_check/bin2json.py MODEL.bin model.json --look MASKS
$OC model.json --look
```

Per view: `covered`, `wrong` (a face shows that lies behind the right one), `material` (the part with another material) and
`patch` (the largest connected patch). A texture that is not in MASKS counts as solid.

`compare.py OUT MASKS ORDERS MODEL...` exports a model with several draw orders and measures each file: time, cuts, bytes, wrong pixels.

## bin2json.py: .bin to checker input

`python -I tools/order_check/bin2json.py MODEL.bin [OUT.json]`

It reads the file with the add-on's reader and writes `order-check-model/1` JSON. Files from other tools work
too, if the reader understands them.

## bin_look.py: look into a .bin

Plain Python, no Blender.

```bash
python -I tools/order_check/bin_look.py nodes "$OUT/twin_doors.full.bin"
python -I tools/order_check/bin_look.py pose  "$OUT/twin_doors.full.bin" $OC 0,0 0.4,0.4 1.0,0
python -I tools/order_check/bin_look.py eyes  "$OUT/bottles_in_crate.relaxed0.bin" 100000
python -I tools/order_check/bin_look.py paint "$OUT/potted_plant.full.bin" "$OUT/plant.png" 5,-7,5
```

| Command | What it gives |
|---|---|
| `nodes` | One line per node: type, links, plane, polygon list, bounds |
| `pose` | Runs the checker with turned joints (radians, one value per child). This found the open-door error |
| `eyes` | Tries the given number of random eye positions (default 1000000, the same on every PC) for one that sees a wrong pair. Every pair it reports is real, but it can miss some. Eyes on a split plane are left out |
| `paint` | A picture under the draw rules, root blue, children red. Slow; `tools/docs_media/simulate.py` is the fast version |

## binreader.py: sizes and round trip

```bash
python addon/dark_bin/binreader.py --roundtrip tests/fixtures/subobjects.vgs.bin
```

- Prints sizes and counts, for example polygon bytes and nodes.
- Checks that reading and writing the file gives the same bytes.

## overlap.py: faces that cover each other in one plane

`python -I tools/order_check/overlap.py MODEL.bin` (or a folder)

It lists pairs of polygons that share area in the same stored plane. Pieces of a cut face must never do that. Two
faces of the model itself may, for example a decal in the plane of its wall.

## nonplanar/merge_report.py: what would "Merge faces" save?

`python -I tools/nonplanar/merge_report.py [--tree] [--flat-shading] [MODEL.bin | MODEL.json ...]`

It prints faces and polygon bytes before and after merging, and with `--tree` the tree without merging and the one
the export would write. It changes nothing. See [Merging faces](nonplanar.md#report-without-exporting).

## viewer/shots.py: pictures from the original viewer

`python -I tools/viewer/shots.py --viewer PATH/View.exe --out sheet.png OLD.bin NEW.bin`

It takes pictures of models in View.exe and counts the pixels that differ. Windows only; View.exe is not in this
repository. See [Checking a model with View.exe](viewer.md#pictures-by-script).

## bench: strategies against each other

```bash
(cd bench && cargo run --release -- --strategies greedy,lookahead --modes full --param census=1 \
    --out "$OUT/bench" models/lantern.json models/shrub.json gen:ring:8)
python -I bench/census_table.py "$OUT/bench/results.jsonl"
```

The benchmark builds every model with every strategy and mode. It checks each result with `order_check` and
prints a table: faces, cuts, bytes, depth, violations, time and a lower bound for the cuts.

`results.jsonl` also has two ray counts under `check`:

- `inside_errors`: wrong rays seen from inside the model's bounding box.
- `top_errors`: wrong rays from outside where the nearest face is not the last one painted. These are wrong even if
  every face is opaque.

| Argument | Meaning |
|---|---|
| Model | A JSON file, a folder, or a generated model: `gen:soup:N:SEED`, `gen:cards:N:SEED`, `gen:ring:N` |
| `--param NAME=VALUE` | Sets a [core parameter](bsp-core.md#parameters), for example `--param cut_rule=1` |
| `--work N` | Search work limit (`Options.work_limit`), default the core's 250 million |
| `--time MS` | Wall-clock cap for the search, default 0 = none; a reached cap makes results depend on the PC |

`census_table.py` prints the extra counters of a run with `census=1`.

Which models to use:

- [bench/models](../../bench/models/README.md): small, clean models with a reasoned best result. Judge a change of
  the core by these first.
- DTrees: the stress case.

```bash
python bench/models/gen_models.py --check    # build them all, compare with the claimed results
```

## Pictures for the docs

See [How the pictures were made](docs-media.md) for `tools/docs_media/`.
