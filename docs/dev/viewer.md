# Checking a model with View.exe

View.exe is Looking Glass's own `.bin` viewer from 1998. It paints a model in file order, like DromEd,
so it shows sorting mistakes in seconds. It is **not** NewDark: a model that looks right here still needs
a look in DromEd. What was tested, and how: [research/viewer.md](../research/viewer.md).

We also have our own [NewDarkViewer](ndv.md), a newer viewer with the same way of painting.

## Start

1. Put `View.exe` in a folder of its own, outside this repository.
2. Put the `.bin` and its textures together in one folder.
3. Run `View.exe path\to\MODEL.bin`. It runs on Windows 11 as it is. Dragging the `.bin` onto `View.exe`
   should do the same, but was not tried.
4. If it asks for a texture file, press Cancel, once per texture. The model then shows a pattern
   like coloured noise. Press `m` once for solid colours.

It asks when there is no file with exactly the material's name. Our test models always ask: their material
names have no extension. A Blender material with an image exports the image's name, for example `wood.png`.
Textures that load (tested): `.pcx` and uncompressed `.tga` (in Blender the file format *Targa Raw*). Blender's
compressed *Targa*, `.png` and `.bmp` give the noise pattern without a question. The program also lists `.gif`,
`.tif`, `.lbm` and `.cel`. They are searched in the folder of the `.bin`. Solid colours always work.

## If it closes while showing a model

A textured face may name a texture slot that has no material record. View.exe does not check this and crashes
when it draws such a face: the file can open and close only after you turn it. Solid and wireframe mode still
work. `shots.py` warns about such a file.

`tools/viewer/crash.py` finds the faulting function of any other crash:

```bash
python -I tools/viewer/crash.py --viewer PATH/View.exe MODEL.bin
```

## Keys

| Key | Does |
|---|---|
| arrows, or `i` `k` `j` `l` | turn the model |
| `w` `s`, `a` `d`, `q` `e` | move the model; `+` / `-` zoom |
| `m` | next draw mode: textured, solid (one colour per polygon), wireframe, a fourth step that looks like wireframe |
| `[` | textures: perspective / linear. Linear draws polygons as triangle fans |
| `` ` `` | reverse the drawing order |
| `x` | move the joints: off, limits from the file, fixed range |
| `7` | lighting on / full bright |
| `1` `2`, `3` `4`, `5` `6` | light: harder / softer, heading, pitch. It is on when a model opens |
| `b` / `v` | background colour |
| `r` | 640x480 or 800x600 |
| `P` | screenshot `viewNNN.pcx` in the current folder |
| `y` | extra information (vhots, light vectors, bounding box, UVs) |
| `h` | next model, when several files were given |

`View.exe -h` in a console prints the full list.

## Higher resolution

Put `res 800 600` in a text file `view.cfg` in the folder you start from. 1024x768 and 1600x1200 work too.
Another file name: `View.exe -cNAME MODEL.bin`.

Direct3D (full screen) is unstable and shows nothing more, so we do not use it. If you want it anyway, put
`res 800 600` and then `display d3d 0` in the file, and leave out `-dd3d`. Higher sizes and the `r` key fail there.

## What to look at

1. **Order.** Press `m` once for solid colours. Turn the model all the way round, also from above and below.
   A far part painted over a near part is a sorting mistake.
2. **Is it the order?** Press `` ` ``. If the picture changes, order matters in this view. Press it again:
   the normal order must be the right one.
3. **Doors and other joints.** Press `x` and turn the model while it moves. The order must hold in every position.
4. **Shading.** Go back to textured mode. Flat materials must show facets, smooth ones must not.

Do not trust it for:

- Glass. It is drawn opaque.
- Polygons with 32 corners or a few less. They can crash the viewer when the screen edge cuts them. More than 32
  always do in the filled modes. That says nothing about NewDark.
- Joints without a number (`@s01...` in the object name). They have no value of their own in the file, so
  the viewer may show them half open even at rest.

## Where it fits in our work

| Step | Tool | Finds |
|---|---|---|
| 1. every change | tests and `tools/order_check` | order mistakes, from many views, by number |
| 2. change to writer, nodes, joints or normals | **View.exe** or [NewDarkViewer](ndv.md) | files the original loader rejects (View.exe only), wrong node or joint data, wrong look |
| 3. before a release, or a new engine question | DromEd, by the user | the real answer |

Rules for step 2:

- Either viewer will do. When they disagree, View.exe is the reference.
- Compare two files, old and new, from the same views. Include one known-bad file, so that a clean picture
  means something. `zwrong.bin` / `zright.bin` are such a pair
  (in `dark_bin_testpkg_2026-12-24_v7.zip`). The zips are not in the repository; ask the maintainer.
- Write "seen in View.exe", never "works in the engine".
- If View.exe and DromEd disagree, DromEd wins. Note the case in `research/viewer.md`.
- If View.exe and `order_check` disagree, one of them has a wrong rule. Find out which before going on.
- A crash or a rejected file is a reason to look, not proof of a bad file.

For agents:

- Use `tools/viewer/shots.py` for pictures and `tools/viewer/check.py` for numbers (next sections).
  Look at the picture, not only at the numbers.
- Do not commit or upload the program or parts of it.

## Pictures by script

```bash
python -I tools/viewer/shots.py --viewer PATH/View.exe --out sheet.png OLD.bin NEW.bin
python -I tools/viewer/shots.py --viewer PATH/View.exe --out doors.png OLD.bin NEW.bin --joints 0 0.5 1 \
    --views="25,-20 0,-20 205,20"
```

- The sheet has a row per model and joint position, and a column per view.
- It prints how many pixels differ from the first model, per view. 0 = the same picture.
- A difference is not an error by itself: the new file may be the better one. A real cut can also move a few pixels.
- `--mode solid` shows single polygons. `--reverse` draws in the wrong order on purpose, as a counter-check.
- `--joints 0 0.5 1` are parts of the joint range in the file. Without it all joints stand at 0.
- Exit code 1: a model crashed the viewer or did not load. Its row is magenta and the reason is printed.

The script works on copies in the temp directory and gives every material a placeholder texture, so no file
dialog appears. Viewer windows open for a few seconds. It accepts only the known build of View.exe, because
it sets the camera directly in the running program.

It finds both known faults: `doors_f` v7e against the fixed file differs only with the doors open, seen from
below. `banners_p` against `banners_f` differs seen from the post's side (`--views="-90,5"`).

## Example set for normals

`tools/viewer/normals_demo.py` builds four shapes in Blender, exports them flat, smooth, with sharp edges,
with custom normals and per material, takes pictures in View.exe and packs a zip with `.bin`, textures, `.blend`
and a README.

```bash
python tools/viewer/normals_demo.py --blender PATH/blender.exe --viewer PATH/View.exe --out C:/Users/Public/demo
```

- It needs the native core (`bash core/build_wheel.sh`).
- Choose an `--out` folder without private names: the `.blend` stores its path.
- It stops if a file does not have the normals its name says, if View.exe cannot read a texture, or if
  Gouraud and Phong stop giving identical bytes.

`tools/viewer/showcase.py` takes the same arguments. It builds effects for few faces: round shading on a
six-sided column, a leaf crown lit as one ball, stone relief from bent normals, an emblem with normals taken
from a detailed model, and glowing panes (material property `bright`).

## Counting wrong pixels

Small errors are easy to miss by eye. `tools/viewer/check.py` compares every pixel of View.exe's picture
with a depth-correct rendering of the same file.

```bash
python -I tools/viewer/check.py --viewer PATH/View.exe --out worst.png --count 200 OLD.bin NEW.bin zright.bin zwrong.bin
```

- **order**: a nearer polygon is painted over.
- **culled**: the nearest polygon is hidden by its stored plane. On a closed model that is a hole. On faces
  with one side only it is normal.
- **overlap**: polygons in one plane that cover the same area. This comes from the file, not from the viewer.
- Compare the numbers for patches. Single wrong pixels are mostly edge rounding.
- Keep the two control files in the run. `zwrong.bin` must give order patches in many views, `zright.bin` in
  next to none. `zright.bin` is only right seen from the front: in a few side views its far pair paints
  over the near one (2 of 200 views at distance 2.0).
- It handles models with one part only (no sub-objects). Viewer windows open for up to a minute per model.

## Reading the program

When a run cannot answer a question, `tools/viewer/disasm.py` shows the code. It runs nothing.

```bash
python -I tools/viewer/disasm.py --viewer PATH/View.exe --symbols "(?i)scrn|joint"
python -I tools/viewer/disasm.py --viewer PATH/View.exe _CommandDispatch 404c80-404d00
```

- Where to start: `_AppMain@8` handles the keys, the table `_commands` names the `:` commands, `_md_...` draws models.
- A line in `view.cfg` is run like a command typed after `:`.
- The output is part of the program: keep it outside the repository.

