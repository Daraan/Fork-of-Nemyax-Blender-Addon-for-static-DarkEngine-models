# Helper tools

Commands are for Git Bash, from the repository root. `$B53` is the path of a Blender 5.3 `blender.exe`; see
[Build and test](build-and-test.md#what-you-need). Models exported for the examples:

```bash
OUT="$(cygpath -m "$TEMP")/dark_bin_docs"; mkdir -p "$OUT"
"$B53" -b --factory-startup --python-exit-code 1 --python tools/docs_media/export_variants.py -- "$OUT"
```

## order_check: is the order in this file right?

A separate Rust crate. It shares no code with the part that builds the tree, so a mistake there does not hide
itself. It knows the node table and the traversal model and checks every pair of faces. The export's own
self-check calls the same pair check on the core's result. The program here adds two things: it judges the
written file, and it has the ray check as a second method.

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
| structure | Broken node table. Must always be 0 |
| across subobjects | Wrong pairs between a child and its parent or another child |
| wrong pairs | All face pairs that can be drawn in the wrong order from some side. For a relaxed file this equals `pairs` in the export report |
| ray errors | With `--rays`: a second, independent method. Rays from fixed eye points, comparing the paint order with the real distance |

Exit code 0 = right, 1 = wrong, 2 = unreadable file. Other options:

| Option | Meaning |
|---|---|
| `--sweep` | All eight combinations of plane sign, child order and list order. For stock files, to find out the engine's convention |
| `--d-sign -1`, `--front-first`, `--list-reverse` | One such combination |
| `--zbuffer-opaque` | Judge as if opaque faces were depth-tested (what *Partial* assumes; not true in NewDark) |
| `--epsilon X`, `--verbose` | Tolerance; list the violations |

The checker looks at joints in the rest pose. For other poses use `bin_look.py pose`.

## bin2json.py: .bin to checker input

`python -I tools/order_check/bin2json.py MODEL.bin [OUT.json]`. Reads the file with the add-on's reader and
writes `order-check-model/1` JSON. It works on any `.bin` the reader understands, not only ours.

## bin_look.py: look into a .bin

Plain Python, no Blender. `paint` is a slow reference; for pictures use `tools/docs_media/simulate.py`.

```bash
python -I tools/order_check/bin_look.py nodes "$OUT/twin_doors.full.bin"
python -I tools/order_check/bin_look.py pose  "$OUT/twin_doors.full.bin" $OC 0,0 0.4,0.4 1.0,0
python -I tools/order_check/bin_look.py eyes  "$OUT/tree_tiers.relaxed0.bin" 5
python -I tools/order_check/bin_look.py paint "$OUT/potted_plant.full.bin" "$OUT/plant.png" 5,-7,5
```

| Command | What it gives |
|---|---|
| `nodes` | One line per node: type, links, plane, polygon list, bounds |
| `pose` | Runs the checker with the joints turned (radians, one value per child). This found the open-door error |
| `eyes` | Looks for eye positions that see a wrongly drawn pair, for the given seconds. It never invents a pair but can miss some |
| `paint` | A picture under the draw rules, root blue, children red |

## binreader.py: sizes and round trip

```bash
python addon/dark_bin/binreader.py --roundtrip tests/fixtures/subobjects.vgs.bin
```

Prints polygon bytes, node counts and so on, and checks that reading and writing the file back gives the same
bytes.

## bench: strategies against each other

```bash
(cd bench && cargo run --release -- --strategies greedy,lookahead --modes full --param census=1 \
    --out "$OUT/bench" models/lantern.json models/shrub.json gen:ring:8)
python -I bench/census_table.py "$OUT/bench/results.jsonl"
```

Builds every model with every strategy and mode, checks each result with `order_check` and prints a table:
faces, cuts, bytes, depth, violations, time, and a lower bound for the cuts. A model is a JSON file, a
folder, or a generated one (`gen:soup:N:SEED`, `gen:cards:N:SEED`, `gen:ring:N`). `--param NAME=VALUE` sets a
[core parameter](bsp-core.md#parameters), for example `--param cut_rule=1`; `--time MS` sets the search
budget. `census_table.py` prints the extra counters of a run with `census=1`.

The models in [bench/models](../../bench/models/README.md) are small and clean, with a reasoned best result
for each. Judge a change of the core by these first; DTrees is the stress case.

```bash
python bench/models/gen_models.py --check    # build them all, compare with the claimed results
```

## Pictures for the docs

`tools/docs_media/` has its own page: [How the pictures were made](docs-media.md).
