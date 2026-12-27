# Checking a model with Viewer2

Viewer2 (`tools/viewer2`, Rust) is our new version of [View.exe](viewer.md). It reads static `.bin` models
(versions 3 and 4) and paints them in file order with no depth buffer, so sorting mistakes show. It is **not**
View.exe and **not** NewDark: a picture proves nothing about the game. Write "seen in Viewer2".

## Build

```bash
cd tools/viewer2
cargo build --release
```

The result is `target/release/viewer2.exe`. It needs Rust 1.85 or newer. `build.rs` is for the Windows GNU
toolchain without an installed MinGW: it supplies a missing system library (`imm32`).

## Start

- Command line: `viewer2 MODEL.bin`
- Drag one or more `.bin` files onto `viewer2.exe`, or use "Open with" in Explorer.
- Drop files on the open window, or press `ctrl+o`.

Several models open as tabs. `h` or `tab` goes to the next one, `ctrl+w` closes one.

## Textures

For each texture material, Viewer2 searches for a file with the material's name. Case and the extension of the
material name do not matter: `wood.png` also finds `WOOD.dds`.

1. Folders, in this order: `txt16`, `txt`, the model's own folder. The first two are inside the model's folder.
2. In one folder, the first of: `dds`, `png`, `tga`, `bmp`, `pcx`, `gif`, `jpg`, `jpeg`.

- **Dialog.** If a file is not found, a file dialog asks for it. After you choose one, the other missing textures
  are also searched in that folder. Cancel ends the questions for this model.
- **Panel.** `t` lists all materials with slot, file and size. Click a row to choose a file. Right click goes back
  to the automatic search.
- A texture that is missing or cannot be read is drawn as a magenta checker pattern.

## Keys

Drag with the mouse to turn, and use the wheel to zoom. `F1` shows the keys in the window.
"Same" and "new" compare with the keys on the [View.exe page](viewer.md#keys).

| Key | Does | View.exe |
|---|---|---|
| arrows, `i` `k` `j` `l` | turn | same |
| `u` `o` | bank | not on that page |
| `w` `s`, `a` `d`, `q` `e` | move closer and away, sideways, up and down | same |
| `+` `-` (also `z` `Z`) | zoom | same (`z` `Z` not on that page) |
| `c` | reset the view | not on that page |
| `m` | textured / solid by polygon / by part / by material / wireframe | "by part", "by material" new |
| `` ` `` | reverse the painting order | same |
| `r` | the same as the backtick | new: in View.exe `r` changes the resolution |
| `0` | depth buffer on / off | new |
| `g` | paint back faces too | new |
| `space` | blend translucent materials on / off | new |
| `x` | joints: off / range in the file / fixed range | same |
| `X` | hold the joints where they are, or let go | new |
| `y` | overlay: parts and joints / vhots / corner normals / bounds | same key; "parts and joints" new |
| `1` `2`, `3` `4`, `5` `6` | light: harder / softer, heading, pitch | same |
| `7` | light on / full bright | same |
| `b` `v` | background colour | same |
| `t` | texture panel | new |
| `h`, `tab` | next model | `h` same |
| `ctrl+o`, `ctrl+w` | open, close | new |
| `p` | screenshot `name_view001.png` beside the model; numbers restart with each run | `P` writes `.pcx` |
| `F1`, `esc` | key list, quit | not on that page |

## Overlay

`y` steps through:

1. **Parts and joints**: axes per part (the joint axis is red), and a list with parent, type, range and the
   current value.
2. **Vhots**: their places and numbers.
3. **Corner normals**, as short lines.
4. **Bounds**: bounding box and radius sphere.

## Warnings

Warnings show at the top of the window and are printed in the console.

- `TOO LARGE FOR THE DARK ENGINE`: polygons or nodes start after byte 65535 of their chunk. The engine cannot
  reach them; Viewer2 shows such polygons last, so out of order.
- A missing or unreadable texture, with its material name.
- Textured polygons that name a slot without a material record. View.exe crashes on them.
- Polygons that are in no node. The engine never draws them; Viewer2 draws them last.
- Broken parts of a file, such as a reference that points at nothing.

## For scripts and agents

`--shot` and `--turntable` write a file and end. They never open a dialog, but a window still shows for a short
time. `viewer2 --help` lists all options.

```bash
# one picture from a fixed side
viewer2 --heading 25 --pitch -20 --shot front.png PATH/MODEL.bin
# single polygons in solid colours
viewer2 --mode solid --shot solid.png PATH/MODEL.bin
# joints held at the end of their range (0 = start, 1 = end)
viewer2 --joint-pos 1 --shot open.png PATH/MODEL.bin
# turning once; .mp4 instead of .gif needs ffmpeg in PATH
viewer2 --size 600x450 --frames 48 --turntable turn.gif PATH/MODEL.bin
# counter-check: the wrong order on purpose
viewer2 --heading 25 --pitch -20 --reverse --shot reversed.png PATH/MODEL.bin
```

- A shell may not wait for the program. In PowerShell add `| Out-Host`, in `cmd` use `start /wait`.
- Exit code 1: a model did not load or the output was not written. 2: wrong options.
- A missing texture does not change the exit code. Read the `texture` and `warning` lines of the output.
- `--shot` and `--turntable` use the first model only.
- `--texture NAME=FILE` sets a texture without a dialog; `--no-dialog` stops the questions in the window.
- `--swing DEG` turns left and right instead of a full circle. `--ui` adds tabs, warnings and status line to the
  output; `--panel` needs it. `--keys` adds the key list.
- Joints move in a turntable only with `--joints file` or `--joints fixed`.

## Differences from View.exe

- Translucent materials are blended, with `trans` as opacity. View.exe's normal display draws them opaque.
- More texture formats: `dds`, `png`, `bmp`, `jpg` and compressed `tga`.
- No palette, no `:` commands, no Direct3D, no `.cmp` files.
- Textures are always perspective-correct; there is no linear mode (`[`).
- Back faces are found by the stored plane only. A test by corner order is not done.

When the two viewers disagree, View.exe is the reference. When View.exe and DromEd disagree, DromEd wins.

## Limits, not done

- Palette index 0 of `pcx` and `gif` textures is not made transparent as a colour key.
- `vcall` nodes (models attached by the game) are skipped.
- Phase 2, the NewDark hardware-renderer material maps, is not built.

## Kept in step with the checker

`tools/order_check` has its own node walk. The test `same_order_as_order_check` (`cargo test --release` in
`tools/viewer2`) compares both on every fixture, from 24 eye points. Files with dummy splits are left out:
those splits only branch to child parts and store normal number 0 with d = 0. The checker gives them no order.
Viewer2 follows View.exe: it orders the children by that plane, seen from the part that owns the normal.
What NewDark does is open (DromEd probe `fork_a` / `fork_b`).
