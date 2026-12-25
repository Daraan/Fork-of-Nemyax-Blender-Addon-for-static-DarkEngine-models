# Checking a model with View.exe

View.exe is Looking Glass's own `.bin` viewer from 1998. It paints a model in file order, like DromEd,
so it shows sorting mistakes in seconds. It is **not** NewDark: a model that looks right here still needs
a look in DromEd. What was tested, and how: [research/viewer.md](../research/viewer.md).

## Start

1. Put `View.exe` in a folder of its own, outside this repository.
2. Put the `.bin` and its textures together in one folder.
3. Run `View.exe path\to\MODEL.bin`. It runs on Windows 11 as it is. Dragging the `.bin` onto `View.exe`
   should do the same, but was not tried.
4. If it asks for a texture file, press Cancel, once per texture. The model then shows a pattern
   like coloured noise. Press `m` once for solid colours.

It asks when there is no file with exactly the material's name. Our test models always ask: their material
names have no extension. A Blender material with an image exports the image's name, for example `wood.png`.
Textures can be `.pcx` (tested), or `.gif`, `.tga`, `.tif`, `.lbm`, `.cel` (listed in the program). `.png` and
`.bmp` give the noise pattern without a question. Solid colours always work.

## Keys

| Key | Does |
|---|---|
| arrows, or `i` `k` `j` `l` | turn the model |
| `w` `s`, `a` `d`, `q` `e` | move the model; `+` / `-` zoom |
| `m` | next draw mode: textured, solid (one colour per polygon), wireframe, texture page |
| `` ` `` | reverse the drawing order |
| `x` | move the joints: off, limits from the file, fixed range |
| `7` | lighting on / full bright |
| `1` `2`, `3` `4`, `5` `6` | light: harshness, heading, pitch |
| `b` / `v` | background colour |
| `y` | extra information (vhots, light vectors, bounding box, UVs) |
| `h` | next model, when several files were given |

`View.exe -h` in a console prints the full list.

## What to look at

1. **Order.** Press `m` once for solid colours. Turn the model all the way round, also from above and below.
   A far part painted over a near part is a sorting mistake.
2. **Is it the order?** Press `` ` ``. If the picture changes, order matters in this view. Press it again:
   the normal order must be the right one.
3. **Doors and other joints.** Press `x` and turn the model while it moves. The order must hold in every position.
4. **Shading.** Go back to textured mode. Flat materials must show facets, smooth ones must not.

Do not trust it for:

- Glass. It is drawn opaque.
- Polygons with more than 32 corners. They crash the viewer. That says nothing about NewDark.
- Joints without a number (`@s01...` in the object name). They have no value of their own in the file, so
  the viewer may show them half open even at rest.

## Where it fits in our work

| Step | Tool | Finds |
|---|---|---|
| 1. every change | tests and `tools/order_check` | order mistakes, from many views, by number |
| 2. change to writer, nodes, joints or normals | **View.exe** | files the original loader rejects, wrong node or joint data, wrong look |
| 3. before a release, or a new engine question | DromEd, by the user | the real answer |

Rules for step 2:

- Compare two files, old and new, from the same views. Include one known-bad file, so that a clean picture
  means something. `zwrong.bin` / `zright.bin` are such a pair
  (in `dark_bin_testpkg_2026-12-24_v7.zip`, attached to the task).
- Write "seen in View.exe", never "works in the engine".
- If View.exe and DromEd disagree, DromEd wins. Note the case in `research/viewer.md`.
- If View.exe and `order_check` disagree, one of them has a wrong rule. Find out which before going on.
- A crash or a rejected file is a reason to look, not proof of a bad file.

For agents:

- Run a scratch copy in the temp directory. Do not commit or upload the program or parts of it.
- Capture only the viewer's own window. Stop only the process you started.
- Textures: give each material a placeholder image, in a patched copy of the `.bin` whose material names
  end in `.pcx`. Without that, file dialogs block the run.
- The capture script used for the research is not in the repository. It takes fixed views of many models in
  under a minute. It could become a tool under `tools/`; that is not decided.
