# How the pictures and clips were made

All of it with Blender itself and the scripts in `tools/docs_media/`; no ffmpeg, no other packages. The scripts
use NumPy, which Blender ships. Made with Blender 5.3.1 on 2026-12-25.

| Script | Makes |
|---|---|
| `export_variants.py` | The `.bin` files behind the comparisons |
| `simulate.py` | Painter pictures of `.bin` files side by side, wrong pixels marked, frames for clips. The "not DromEd" label is part of the picture |
| `split_planes.py` | Split planes, cut faces and new edges, from the core's result |
| `ui_capture.py` | Screenshots of a real Blender window, driven by simulated clicks |
| `ui_clip.py` | Frames for a clip from those screenshots: pointer, click ring, caption |
| `crop.py` | Cuts a rectangle out of a PNG |
| `encode_clip.py` | PNG frames to MP4 with Blender's video output |

## Simulation and split planes

Variables as in [Build and test](build-and-test.md#what-you-need); the core must be built.

```bash
OUT="$(cygpath -m "$TEMP")/dark_bin_docs"; mkdir -p "$OUT"
media() { "$B53" -b --factory-startup --python-exit-code 1 --python "tools/docs_media/$1.py" -- "${@:2}"; }

media export_variants "$OUT"
media simulate "$OUT/lantern.png" --eye 3,-4.5,2.2 --mark "Don't sort=$OUT/lantern.unsorted.bin" \
    "Partial=$OUT/lantern.partial.bin" "Full=$OUT/lantern.full.bin"
media simulate "$OUT/tiers.png" --worst 1 --mark --size 300 \
    "Full=$OUT/tree_tiers.full.bin" "Relaxed=$OUT/tree_tiers.relaxed0.bin"

media split_planes "$OUT/sp_plant.png" bench/models/potted_plant.json --eye 5,-7,5
media split_planes "$OUT/sp_levels.png" bench/models/lantern.json --levels --size 300 --eye 3,-4.5,2.2
media split_planes "$OUT/sp_free.png" bench/models/bottles_in_crate.json --free 1 --eye 4,-6,6
media split_planes "$OUT/sp_shrub.png" bench/models/shrub.json --compare baseline_qbsp,greedy,lookahead --eye 3,-9,16

media split_planes "$OUT/orbit" bench/models/potted_plant.json --frames 48 --size 300 --eye 5,-7,5
media encode_clip "$OUT/orbit" "$OUT/orbit.mp4" 12 1
```

`simulate.py` follows the rules of `bin_look.py paint`, which it can compare itself with
(`--selfcheck MODEL.bin EYE`, slow): no differing pixel on `twin_doors` and `mixed`.
`split_planes.py` asserts that every subtree lies on its side of the plane it draws.

For the doors picture the two files came from the test packages (one written before the fix). Turned joints:
`--angles 0.6,0.6`; the swing: `--frames 48 --angles 1.4,1.4`.

## Screenshots of the user interface

These open a Blender window for some seconds. Use a throwaway profile with the extension installed
([package](build-and-test.md#package)), and point `TEMP` away as well, because Blender writes its session
recovery file there. The file browser shows the folder of the `.blend`, so save it in a neutral place, and
delete an old `.bin` next to it.

```bash
DEMO="C:/Users/Public/dark_bin_demo"; mkdir -p "$DEMO" "$OUT/ui" "$OUT/tmp"
"$B53" -b --factory-startup --python tests/blender/load_model.py -- bench/models/potted_plant.json "$DEMO/plant.blend"
TEMP="$(cygpath -w -l "$OUT/tmp")" TMP="$(cygpath -w -l "$OUT/tmp")" \
  "$B53" --enable-event-simulate --window-geometry 60 60 1280 800 "$DEMO/plant.blend" \
  --python tools/docs_media/ui_capture.py -- "$OUT/ui" export
media ui_clip "$OUT/ui/export_timeline.json" "$OUT/uiframes" 10
media encode_clip "$OUT/uiframes" "$OUT/ui_export.mp4" 10
media crop "$OUT/ui/export_05.png" "$OUT/dialog.png" 0 80 1280 690
```

## What works in Blender and what does not

- **Screenshots work**: `bpy.ops.screen.screenshot` in a normal window, not with `-b`. Not in 4.5.18: the
  one try gave an empty grey picture, and it was not looked into. All UI pictures are from 5.3.1.
- **Clicks work** with `--enable-event-simulate` and `Window.event_simulate`. The click positions in
  `ui_capture.py` are pixels for one window size and display scale; measure them again if Blender's menus or
  the scaling change.
- **There is no screen recorder in Blender.** The UI clip is a sequence of screenshots with a painted pointer.
- **Clips work** through Blender's video output (H.264). Most Markdown viewers do not play an MP4 inside the
  page, so the guide links them next to a still picture.
- **DromEd pictures cannot be made this way.** The list of missing ones is in
  [Results](results.md#dromed-screenshots-still-missing).

Before committing a picture: no user name, no private folder. The file browser's left panel lists the
user's own folders, which is why it is folded away in the pictures here.
