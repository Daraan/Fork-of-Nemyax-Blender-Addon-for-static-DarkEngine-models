# How the pictures and clips were made

Everything was made with Blender 5.3.1 (the example models with 4.5.18) and the scripts in `tools/docs_media/`, on
2026-12-25 and 2026-12-26. The scripts use NumPy, which Blender ships. They need no ffmpeg and no other packages.

| Script | Makes |
|---|---|
| `export_variants.py` | The `.bin` files behind the comparisons |
| `simulate.py` | Painted pictures of `.bin` files side by side, wrong pixels marked, and frames for clips. The "not DromEd" label is part of the picture |
| `mtl_pictures.py` | The [chest](../guide/materials.md) with and without its maps, and the maps, from the written `.mtl` files |
| `split_planes.py` | Split planes, cut faces and new edges, from the core's result |
| `make_examples.py` | The example models of the [user guide](../guide/README.md#examples), with painted textures |
| `ui_capture.py` | Screenshots of a real Blender window, with simulated clicks |
| `ui_clip.py` | Clip frames from those screenshots: pointer, click ring, caption |
| `crop.py` | A cropped PNG |
| `encode_clip.py` | An MP4 from PNG frames, with Blender's video output |

## Simulation and split planes

Build the core and set the variables from [Build and test](build-and-test.md#what-you-need) first.

```bash
OUT="$(cygpath -m "$TEMP")/dark_bin_docs"; mkdir -p "$OUT"
media() { "$B53" -b --factory-startup --python-exit-code 1 --python "tools/docs_media/$1.py" -- "${@:2}"; }

media export_variants "$OUT"
media simulate "$OUT/lantern.png" --eye 3,-4.5,2.2 --mark "Don't sort=$OUT/lantern.unsorted.bin" \
    "Partial=$OUT/lantern.partial.bin" "Full=$OUT/lantern.full.bin"
media simulate "$OUT/bottles.png" --worst 1 --mark --size 300 \
    "Full=$OUT/bottles_in_crate.full.bin" "Relaxed=$OUT/bottles_in_crate.relaxed0.bin"

media split_planes "$OUT/sp_plant.png" bench/models/potted_plant.json --eye 5,-7,5
media split_planes "$OUT/sp_levels.png" bench/models/lantern.json --levels --size 300 --eye 3,-4.5,2.2
media split_planes "$OUT/sp_free.png" bench/models/bottles_in_crate.json --free 1 --eye 4,-6,6
media split_planes "$OUT/sp_shrub.png" bench/models/shrub.json --compare baseline_qbsp,greedy,lookahead --eye 3,-9,16

media split_planes "$OUT/orbit" bench/models/potted_plant.json --frames 48 --size 300 --eye 5,-7,5
media encode_clip "$OUT/orbit" "$OUT/orbit.mp4" 12 1
```

Doors picture:

- The two files came from the test packages. One was written before the fix.
- Turned joints: `--angles 0.6,0.6`
- Swing: `--frames 48 --angles 1.4,1.4`

Built-in checks:

- `simulate.py` follows the rules of `bin_look.py paint`. `--selfcheck MODEL.bin EYE` compares the two (slow). There
  was no differing pixel on `twin_doors` and `mixed`.
- `split_planes.py` asserts that every subtree lies on its side of the plane it draws.

## Screenshots of the user interface

These commands open a Blender window for some seconds. Before you start:

1. Use a throwaway profile with the extension installed ([package](build-and-test.md#package)).
2. Point `TEMP` to another folder. Blender writes its session recovery file there.
3. Save the `.blend` in a neutral folder. The file browser shows that path.
4. Delete an old `.bin` next to it.

```bash
DEMO="C:/Users/Public/dark_bin_demo"; mkdir -p "$DEMO/plant" "$OUT/ui" "$OUT/tmp"
capture() {  # SCENARIO MODEL.blend HEIGHT
  TEMP="$(cygpath -w -l "$OUT/tmp")" TMP="$(cygpath -w -l "$OUT/tmp")" \
    "$B53" --enable-event-simulate --window-geometry 60 40 1280 "$3" "$2" \
    --python tools/docs_media/ui_capture.py -- "$OUT/ui" "$1"
}
"$B53" -b --factory-startup --python tests/blender/load_model.py -- bench/models/potted_plant.json "$DEMO/plant/plant.blend"
capture export "$DEMO/plant/plant.blend" 880
media ui_clip "$OUT/ui/export_timeline.json" "$OUT/uiframes" 10
media encode_clip "$OUT/uiframes" "$OUT/ui_export.mp4" 10
media crop "$OUT/ui/export_05.png" "$OUT/dialog.png" 0 80 1280 770
```

Install video (`../guide/media/install.mp4`): use an **empty** profile (no extension), and a folder that holds only an empty
`start.blend` and the zip as `dark_bin-0.6.0.zip`. If the install fails, the script prints a traceback and writes no timeline.

```bash
capture install "$DEMO/install/start.blend" 800
media ui_clip "$OUT/ui/install_timeline.json" "$OUT/installframes" 10
media encode_clip "$OUT/installframes" docs/guide/media/install.mp4 10
```

For the user guide:

```bash
"$B45" -b --factory-startup --python-exit-code 1 --python tools/docs_media/make_examples.py -- "$DEMO/examples"
# save an empty scene as $DEMO/examples/vase/my_vase.blend, then:
capture cuts     "$DEMO/examples/vase/my_vase.blend" 800   # the only .bin there must be vase.bin
capture shading  "$DEMO/examples/vase/my_vase.blend" 800
capture material "$DEMO/examples/lantern/lantern.blend" 800
capture joint    "$DEMO/examples/doors/doors.blend" 800
capture usage    "$DEMO/examples/vase/my_vase.blend" 880   # writes my_vase.bin
```

- The pictures of [materials.md](../guide/materials.md):
  `"$B53" -b --factory-startup "$DEMO/examples/chest/chest.blend" --python-exit-code 1 --python
  tools/docs_media/mtl_pictures.py -- "$OUT/mtl"`. Copy `chest_look.png` and `chest_maps.png` to `mtl_look.png` and
  `mtl_maps.png`.
- The `.mtl` screenshots and videos use the scenarios `mtl`, `mtl_files` and `mtl_alpha` of `ui_capture.py`, with
  `--factory-startup` and a window of 1280 x 800. They register the add-on of this repository, so the profile can be
  empty. `mtl` needs a copy of the chest with only the three textures in `txt16`, `mtl_files` a fresh copy with
  everything: it edits `iron.mtl`. The crops: `mtl_06.png` 0 80 1280 690, `mtl_files_15.png` 610 543 662 229,
  `mtl_alpha_00.png` 840 300 430 296.
- `usage` becomes the video, with `ui_clip` and `encode_clip` as above.
- A `.blend` can hold the path of your Documents folder: the default screens have a file browser. `make_examples.py`
  overwrites it. Look for your user name in every `.blend` before you commit it. It is compressed (Zstandard).

## What works in Blender and what does not

| What | Works? | Notes |
|---|---|---|
| Screenshots in 5.3.1 | yes | `bpy.ops.screen.screenshot` in a normal window, not with `-b` |
| Screenshots in 4.5.18 | no | One try gave an empty grey picture. The cause was not investigated |
| Simulated clicks | yes | `--enable-event-simulate` and `Window.event_simulate` |
| Screen recording | no | Blender has no recorder. The UI clip is a sequence of screenshots with a painted pointer |
| MP4 clips | yes | Blender's video output (H.264). Most Markdown viewers do not play them in the page, so the guide links them |
| DromEd pictures | no | See the [list of missing ones](results.md#dromed-screenshots-still-missing) |

The click positions in `ui_capture.py` are pixels for one window size and display scale. Measure them again if
Blender's menus or the scaling change.

Check every picture before you commit it: no user name, no private folder. The left panel of the file browser lists
the user's own folders, so it is folded away in these pictures.
