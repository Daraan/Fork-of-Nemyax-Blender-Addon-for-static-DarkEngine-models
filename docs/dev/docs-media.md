# How the pictures and clips were made

Everything was made with Blender 5.3.1 (the example models with 4.5.18) and the scripts in `tools/docs_media/`, on
2026-12-25 to 2026-12-27. The scripts use NumPy, which Blender ships. They need no ffmpeg and no other packages.

| Script | Makes |
|---|---|
| `export_variants.py` | The `.bin` files behind the comparisons |
| `simulate.py` | Painted pictures of `.bin` files side by side, wrong pixels marked, and frames for clips. The "not DromEd" label is part of the picture |
| `mtl_pictures.py` | The [chest](../guide/materials.md) with and without its maps, and the maps, from the written `.mtl` files |
| `split_planes.py` | Split planes, cut faces and new edges, from the core's result |
| `make_examples.py` | The example models of the [user guide](../guide/README.md#examples), with painted textures |
| `ui_capture.py` | Screenshots of a real Blender window, with simulated clicks |
| `builder_pictures.py` | The screenshots of the [material builder](../guide/material-builder.md) |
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
media simulate "$OUT/foliage.png" --worst 1 --mark --size 300 "Full=$OUT/foliage_cluster.greedy.bin" \
    "Relaxed=$OUT/foliage_cluster.relaxed0.bin" "Relaxed, min part 5 %=$OUT/foliage_cluster.relaxed5.bin"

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

These commands open a Blender window, for half a minute up to two. Before you start:

1. Build the core (`bash core/build_wheel.sh`). The script registers the add-on of this repository, so the profile stays
   empty. Only `install` needs a zip ([package](build-and-test.md#package)).
2. Use a fresh, empty profile and `TEMP` folder for every run, as `capture` below does. Blender saves its settings and a
   session recovery file on exit.
3. Save the `.blend` in a neutral folder. The file browser shows that path.
4. Delete `my_vase.bin` and `plant.bin` of an earlier run, also between `usage` and `cuts` or `shading`: those two take
   the first `.bin` in the folder.
5. Run at most two at once. On a busy PC they need several minutes, or stop at the time limit.

```bash
DEMO="C:/Users/Public/dark_bin_demo"; mkdir -p "$DEMO/plant" "$DEMO/empty" "$OUT/ui"
capture() {  # SCENARIO MODEL.blend HEIGHT
  local run="$OUT/run_$1"; rm -rf "$run"; mkdir -p "$run/profile" "$run/tmp"
  local win; win="$(cygpath -w -l "$run")"
  BLENDER_USER_RESOURCES="$win\\profile" TEMP="$win\\tmp" TMP="$win\\tmp" timeout 540 \
    "$B53" --enable-event-simulate --window-geometry 60 40 1280 "$3" "$2" \
    --python tools/docs_media/ui_capture.py -- "$OUT/ui" "$1"
}
clip() {  # SCENARIO OUT.mp4
  media ui_clip "$OUT/ui/$1_timeline.json" "$OUT/frames_$1" 10 && media encode_clip "$OUT/frames_$1" "$2" 10
}
"$B45" -b --factory-startup --python-exit-code 1 --python tools/docs_media/make_examples.py -- "$DEMO/examples"
"$B53" -b --factory-startup --python tests/blender/load_model.py -- bench/models/potted_plant.json "$DEMO/plant/plant.blend"
```

Then save an empty scene as `$DEMO/empty/empty.blend`, as `my_vase.blend` beside a copy of `vase.bin` and its `txt16`, as
`my_scene.blend` beside a copy of `chest.bin` and its `txt16`, and as `start.blend` beside a copy of the zip named
`dark_bin-0.6.0.zip`. Nothing else may lie in these folders, because the script clicks on the first file.

| Scenario | Start with | Height | Becomes (crop: x y width height) |
|---|---|---|---|
| `usage` | `my_vase.blend` | 880 | `usage.mp4`; `import_dialog.png` = 04: 984 88 296 268; `export_dialog.png` = 11: 984 88 296 578; `report.png` = 15: 0 90 1280 790 |
| `cuts`, `shading` | `my_vase.blend` | 800 | `undo_cuts.png`, `custom_normals.png` = 00: 312 190 660 430 |
| `material` | `lantern.blend` | 800 | `material.png` = 00: 0 60 1280 712 |
| `joint` | `doors.blend` | 800 | `joint.png` = 00: 0 60 1280 712 |
| `install` | `start.blend` | 800 | `install.mp4`, `install_menu.png`, `install_done.png` |
| `mtl` | a copy of the chest, only the three textures in `txt16` | 800 | `mtl_export.mp4`; `mtl_dialog.png` = 06: 0 80 1280 690 |
| `mtl_files` | a fresh copy of the whole chest: it edits `iron.mtl` | 800 | `mtl_files.mp4`; `mtl_question.png` = 15: 610 543 662 229 |
| `mtl_alpha` | `chest.blend` | 800 | `mtl_alpha.png` = 00: 884 137 384 258 |
| `mtl_import` | `my_scene.blend` | 800 | `mtl_import.png` = 05: 250 90 1000 610; `mtl_import_oak.png` = 06: 300 110 680 615; `mtl_import_rune.png` = 07: 290 125 700 585 |
| `export` | `plant.blend` | 880 | developer guide: `ui_export.mp4`; `ui_export_dialog.png` = 05: 0 80 1280 770 |
| `report` | `empty.blend` | 800 | `ui_report_doors.png` = 00: 240 95 1010 630 |
| `error` | `empty.blend` | 800 | `ui_error.png` = 00: 200 95 1050 525 |
| `relaxed` | `empty.blend` | 880 | `ui_relaxed.png` = 00: 240 95 1010 640 |

```bash
capture usage "$DEMO/vase/my_vase.blend" 880
clip usage docs/guide/media/usage.mp4
media crop "$OUT/ui/usage_04.png" docs/guide/media/import_dialog.png 984 88 296 268
```

- `usage` changes the vase and writes `my_vase.bin`. The number of faces in its caption comes from the files.
- If a scenario fails, the script prints a traceback and writes no timeline.
- The rendered pictures of [materials.md](../guide/materials.md):
  `"$B53" -b --factory-startup "$DEMO/examples/chest/chest.blend" --python-exit-code 1 --python
  tools/docs_media/mtl_pictures.py -- "$OUT/mtl"`. Copy `chest_look.png` and `chest_maps.png` to `mtl_look.png` and
  `mtl_maps.png`.
- A `.blend` can hold the path of your Documents folder: the default screens have a file browser. `make_examples.py`
  overwrites it. Look for your user name in every `.blend` before you commit it. It is compressed (Zstandard).

## Material builder pictures

One window, about half a minute, with the core built. It copies the chest to `C:/Users/Public/dark_bin_demo/mtl_builder`
and writes `mtl_builder_*.png`:

```bash
run="$(cygpath -w -l "$TEMP")\\dark_bin_docs_builder"; mkdir -p "$run"   # not your profile, nor your quit.blend
BLENDER_USER_RESOURCES="$run" TEMP="$run" TMP="$run" timeout 300 "$B53" --factory-startup \
  --enable-event-simulate --no-window-focus --window-geometry 60 40 1280 800 \
  --python tools/docs_media/builder_pictures.py -- docs/guide/media
```

Read every picture afterwards. The place of *Add a line* is in pixels (`ADD` in the script).

## What works in Blender and what does not

| What | Works? | Notes |
|---|---|---|
| Screenshots in 5.3.1 | yes | `bpy.ops.screen.screenshot` in a normal window, not with `-b` |
| Screenshots in 4.5.18 | with `--gpu-backend vulkan` | Otherwise the picture is empty and grey. The clicks here are measured in 5.3.1 only |
| Simulated clicks | yes | `--enable-event-simulate` and `Window.event_simulate` |
| Screen recording | no | Blender has no recorder. The UI clip is a sequence of screenshots with a painted pointer |
| Progress of an export | not in these clips | The export runs in the background, but these models take under a second. `ui_capture.py` waits for the end |
| MP4 clips | yes | Blender's video output (H.264). Most Markdown viewers do not play them in the page, so the guide links them |
| DromEd pictures | no | See the [list of missing ones](results.md#dromed-screenshots-still-missing) |

The scripts set `ui_scale` 0.62, which is right for a 200 % display. On a 100 % display set 1.24 in `ui_capture.py` and
`builder_pictures.py`. The pictures of the *Dark BIN* panel with its *BSP split planes* menu and of the report were
retaken that way with Blender 5.2.6, as were `ui_export.mp4` and `ui_export_dialog.png`. The File menu of 5.2.6 differs:
for it `EXPORT` is (100, 379) and `DARK_ENGINE` (420, 618).

The click positions in `ui_capture.py` are pixels for one window size and display scale. Measure them again if
Blender's menus or the scaling change.

Check every picture before you commit it: no user name, no private folder. The left panel of the file browser lists
the user's own folders, so it is folded away in these pictures.
