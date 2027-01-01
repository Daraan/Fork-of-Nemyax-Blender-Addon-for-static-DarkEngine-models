# Checking a model with NewDarkViewer

NewDarkViewer (NDV, `tools/ndv`, Rust) is our new version of [View.exe](viewer.md). It reads static `.bin` models
(versions 3 and 4) and paints them in file order with no depth buffer, so sorting mistakes show. It is **not**
View.exe and **not** NewDark: a picture proves nothing about the game. Write "seen in NDV".

This page is for developers and agents. What the window offers, with pictures: [user guide](../guide/ndv.md).

## Build

```bash
cd tools/ndv
cargo build --release
```

The result is `target/release/NewDarkViewer.exe` (Linux, macOS: `NewDarkViewer`). On Linux the build needs `pkg-config` and
`libwayland-dev`. It needs Rust 1.85 or newer. `build.rs` puts the commit into the program
(`SOURCE_COMMIT` if set, else git's HEAD, with `-dirty` for local changes) and, for the Windows GNU toolchain without
an installed MinGW, supplies a missing system library (`imm32`).

## Tests

```bash
cd tools/ndv
cargo test --release
```

The `.mtl` rules are in the crate `core/crates/newdark-mtl`, which the Blender add-on uses too. Their tests run in the
core's workspace, from the repository root:

```bash
(cd core && cargo test --release --locked -p newdark-mtl)
```

| Test | Guards |
|---|---|
| `reads_every_fixture_as_the_header_says` | the reader, on every file in `tests/fixtures` |
| `same_order_as_order_check` | the draw order does not drift from `tools/order_check` ([below](#kept-in-step-with-the-checker)) |
| `palette_colour_0_is_a_hole_in_pcx_and_gif` | those pixels are see-through, by number and not by colour |
| `renaming_a_material_changes_only_its_name` | edit mode touches the 16 name bytes and nothing else |
| `doors_open_a_quarter_turn` | joint posing |
| `a_face_shows_only_if_plane_and_corner_order_agree` | hidden faces: every face of the fixtures shows from its front only; a folded face |
| `half_transparent_pictures_wait_until_another_covers_them` | the draw order of `--depth` for half-transparent pictures |
| `many_corners_give_a_warning` | the warning above 64 corners (128 crash DromEd) |
| `broken_files_do_not_panic` | damaged `.bin` files |
| `a_cut_off_file_says_so` | a shortened `.bin` loads with a warning |
| `highlight_takes_a_part_a_joint_or_a_slot` | `--highlight`, parts that share a joint id |
| `stacked_labels_do_not_cover_each_other` | the overlay names |
| `dragging_moves_the_near_side_with_the_mouse` | turning by mouse, from every side |
| `the_window_stays_above_the_taskbar` | the place and size of the window at the start (Windows) |
| `a_drag_is_seen_before_and_after_the_drop` | the OLE drop target (`drag.rs`), called as OLE does |
| `newdark-mtl`: `mtl::tests` (8) | `.mtl` reading (`.ifdef`, `include`, byte order mark, both kinds of reflections), writing back only what changed, hostile text, the gloss exponent, `tile_factor` |
| `saving_keeps_backups_and_changes_only_what_was_edited` | the list of changes, where a dropped file goes, the save plan: backups, save as, a file changed by someone else, no temporary files left; which picture in `tex/envmaps` is taken; the builder's and the side panel's changes in one save |
| `newdark-mtl`: `matdoc::tests` (10) | every parameter of the table written, read back and passing its own check; a text kept byte for byte, an edit changing only its line; the HWTL / other parts and the split; the problems per line; presets; a list of pictures and a first normal map; values taken from nodes; hostile text |
| `builder::tests` (1) | a typed value follows its own line when the click elsewhere moved lines |
| `smaller_copies_halve_down_to_one_pixel_and_keep_the_colour_of_holes_out`, `distant_copies_come_from_a_dds_or_are_made` | the mipmaps: halving, holes, a `.dds` with and without its own |
| `a_node_that_calls_itself_ends`, `lost_polygons_before_a_call_leave_the_rest_after_it` | damaged node tables |
| `a_typed_texture_name_stops_at_sixteen` | the rename field |
| `keys_by_place_and_print` | letter keys follow what the keyboard prints (Windows) |
| `saving_waits_for_a_short_lock_and_reports_a_lasting_one` | saving a file that a virus scanner holds for a moment (Windows) |
| `names_are_found_in_any_case` | `TXT16/IRON.PCX` is found for `iron.pcx`, also as a path with `\`; says something only on Linux |

`ci.yml` runs them on Windows and Linux. On Linux it also takes a `--shot` on a virtual screen (`xvfb-run`): the only
test there that opens a window. It checks that a picture comes out, not what is on it.

## Scripts

In `tools/ndv/scripts/`. Each one opens windows behind the others.

| Script | Does |
|---|---|
| `ui_states.py --ndv EXE --out DIR` | pictures of the UI states, to compare before and after a UI change |
| `hwtl_check.py --ndv EXE --out DIR` | functional check of `--hwtl` on the example chest, PASS / FAIL, exit code 1 on failure. Pictures count as the same if at most 64 values are up to 2 steps apart: the same command does not always give the same picture |
| `compare_viewexe.py --viewer View.exe --ndv EXE --out sheet.png --views="25,20 205,-40" MODEL.bin` | pixel comparison with View.exe from the same camera (Windows) |
| `docs_shots.py --ndv EXE --out docs/guide/media [--testpkg DIR] [--blender EXE]` | the pictures and clips of the [user guide](../guide/ndv.md), except `ndv_builder_{add,channels,layer,new,parts}.png` |

`docs_shots.py --testpkg` wants the unzipped test package `dark_bin_testpkg_2026-12-24_v7.zip` (not in the repository;
ask the maintainer) for the wrong / right order pictures.

## Speed

With the environment variable `NDV_TIMES` set (to anything), NDV prints where the time goes: the steps of the
start, and every 120 frames the mean time of a frame. For that it draws without waiting for the screen and without the
waiting described below.

```bash
NDV_TIMES=1 NewDarkViewer --background --no-dialog PATH/MODEL.bin
# time     0.0 ms: start
# time   696.3 ms: window open
# time   718.5 ms: models read
# time   784.1 ms: first frame
# time per frame: keys and files 0.09 ms, model 0.45 ms, panel and texts 0.55 ms, all with the graphics card 1.26 ms
```

Measured on 2026-12-31 (Core i5-3450, GeForce GTX 980, Windows 10; a tree of 1660 polygons with two textures):

- A frame takes 1 to 2 ms, with the key list open 3 ms. Neither the model nor the panel is worth making faster.
- The window and its OpenGL context take about 0.7 s (miniquad and the graphics driver). Reading the model and its textures
  takes 0.04 s; 37 models take 0.6 s.
- `--version`, `--help` and wrong options open no window (`window_conf`).
- A file dialog shows 0.38 to 0.41 s after the one before it was closed. That is Windows: its dialog in a PowerShell
  script took 0.2 to 0.5 s here. So the way to be faster is to ask less often: `CHOSEN` in `main.rs` keeps the folders
  pictures were chosen from, and later models look there first.
- **A virus scanner can cost more than all of this.** AVG ran `NewDarkViewer.exe` from `target/release` in its sandbox at each
  start (`C:\ProgramData\AVG\Antivirus\log\autosandbox.log`, "Sandboxing"): about 0.6 s before the first line of the
  program. After many starts in a minute it held new ones back altogether: processes with no CPU time that could not be
  stopped. Copies in folders on its exception list started at once. If a script that takes many pictures hangs, look there
  before looking at the code.

**Windows draws a frame only when something happens** (`blocking_event_loop` in `window_conf`, the end of the loop in
`main`): an open window that nobody touches takes no processor time. Before, it took a fifth of one core. What asks for
frames:

- macroquad, for mouse moves, buttons, the wheel, key presses and a new window size,
- `wake` in `drag.rs`, for what macroquad does not report or we take first: a released key, the close button, an
  uncovered window, files dragged over or dropped,
- the loop itself, while something moves on its own: joints that swing, a key or mouse button held down, a message that
  goes away after some seconds, a key that a click asked for, `--shot` and `--turntable`. After anything else it draws
  three more frames, because a click shows its result a frame or two later and a typed letter comes after its key.

A new kind of animation has to be added to `changing` there, or it stands still until the mouse moves. Linux and macOS
draw every frame as before: waiting was not tried there.

## Command line

`NewDarkViewer [options] MODEL.bin [MORE.bin ...]`. `NewDarkViewer --help` lists all options, `NewDarkViewer --version` prints version
and commit. `--shot` and `--turntable` write their output and end. They never open a dialog, use the first model only,
and their window opens behind the others (Windows), as with `--background`.

```bash
# one picture from a fixed side
NewDarkViewer --heading 25 --pitch -20 --shot front.png PATH/MODEL.bin
# the whole window, with panel and warnings
NewDarkViewer --ui --level detail --shot window.png PATH/MODEL.bin
# one colour per polygon
NewDarkViewer --mode solid --shot solid.png PATH/MODEL.bin
# joints held at the end of their range (0 = start, 1 = end)
NewDarkViewer --joint-pos 1 --shot open.png PATH/MODEL.bin
# counter-check: the wrong order on purpose
NewDarkViewer --heading 25 --pitch -20 --reverse --shot reversed.png PATH/MODEL.bin
# NewDark rendering, one channel
NewDarkViewer --hwtl --channel normal --shot normals.png PATH/MODEL.bin
# the window with the material builder open for the texture oak
NewDarkViewer --ui --builder oak --shot builder.png PATH/MODEL.bin
# a texture by hand
NewDarkViewer --texture wood=PATH/oak.png --shot wood.png PATH/MODEL.bin
# which part has which joint id: one colour per joint, fixed parts grey
NewDarkViewer --mode joint --shot joints.png PATH/MODEL.bin
# outline everything that moves with joint 1 (or one sub-object: part=2), with the PARTS list
NewDarkViewer --ui --highlight joint=1 --shot joint1.png PATH/MODEL.bin
```

### Turntable

```bash
# a GIF, once round; joints only move with --joints
NewDarkViewer --size 600x450 --frames 48 --fps 12 --joints file --turntable turn.gif PATH/MODEL.bin
# left and right by 30 degrees, nodding 20 degrees to show top and underside
NewDarkViewer --swing 30 --tilt 20 --turntable nod.gif PATH/MODEL.bin
```

| Option | Meaning | Without it |
|---|---|---|
| `--frames N` | frames | 48 |
| `--fps N` | speed, 1 to 60 | 15 |
| `--swing DEG` | left and right and back instead of a full circle | full circle |
| `--tilt DEG` | also nod up and down | no |
| `--tumble N` | also N full turns over the second axis | no |

Two ways to an `.mp4`:

```bash
# 1. with ffmpeg in PATH
NewDarkViewer --turntable turn.mp4 PATH/MODEL.bin
# 2. without ffmpeg: a name without extension gets numbered PNG frames, Blender makes the video
NewDarkViewer --frames 90 --turntable frames PATH/MODEL.bin
blender -b --factory-startup --python-exit-code 1 --python tools/docs_media/encode_clip.py -- frames turn.mp4 15
```

`encode_clip.py` has its own frame rate (12 if not given); `--fps` does not reach it.

### Notes

- A shell may not wait for the program. In PowerShell add `| Out-Host`, in `cmd` use `start /wait`.
- Exit code 1: a model did not load or the output was not written. 2: wrong options.
- A missing texture does not change the exit code. Read the `texture` and `warning` lines of the output.
- The start view and key `c` turn a model around the middle of its bounding box, if that is more than 1% of the radius
  away from the origin. A window wider than the default 1100x800 keeps the picture's height and shows more at the sides.
- `--level`, `--panel` need `--ui` to show in the picture. `--edit --ui` shows edit mode; nothing is saved.
- `--no-dialog` stops the texture questions in the window.

## Keys

"Same" and "new" compare with the keys on the [View.exe page](viewer.md#keys). The panel and the top bar offer the
same functions by mouse. Letters, `+` and `-` go by what the keyboard prints (Windows, `labelled` in `main.rs`); other
systems go by the key's place on a US keyboard.

| Key | Does | View.exe |
|---|---|---|
| arrows, `i` `k` `j` `l` | turn (up and down around the model's own axis; the mouse turns what faces the viewer) | same |
| `u` `o` | bank | not on that page |
| `w` `s`, `a` `d`, `q` `e` | move closer and away, sideways, up and down | same |
| `+` `-` (also `z` `Z`) | zoom | same (`z` `Z` not on that page) |
| `c` | reset the view | not on that page |
| `m` | textured / solid by polygon / by part / by material / wireframe / by joint | "by part", "by material", "by joint" new |
| `` ` `` | reverse the painting order | same |
| `r` | the same as the backtick | new: in View.exe `r` changes the resolution |
| `0` | depth buffer on / off | new |
| `g` | paint back faces too | new |
| `space` | blend translucent materials on / off | new |
| `x` | joints: off / range in the file / fixed range | same |
| `X` | hold the joints where they are, or let go | new |
| `y` | overlay: parts and joints / vhots / corner normals / bounds | same key; "parts and joints" new |
| `1` `2`, `3` `4`, `5` `6` | light: ambient less / more (harder / softer), heading, pitch | same; ambient stops at 0 and 1 |
| `7` | light on / full bright | same |
| `b` `v` | background colour | same |
| `n`, `f2`, `f3` | NewDark rendering on / off, next channel, green up / down | new |
| `t` | open or close TEXTURES | new |
| `h`, `tab` | next model | `h` same |
| `ctrl+o`, `ctrl+w` | open, close | new |
| `f4`, `f7` | side panel on / off, advanced content (`--level minimal`, `normal`, `detail`) | new |
| `f5` | read the shown model, textures and `.mtl` again, keeping the view (asks if there are unsaved changes) | new |
| `f6`, `ctrl+s` | edit mode, save | new |
| `ctrl+z` | undo in the material builder | new |
| `p` | screenshot `name_view001.png` beside the model, never over an existing one | `P` writes `.pcx` |
| `F1`, `esc` | key list; `esc` closes it, then dismisses error messages, then closes the material builder, then quits (asks if there are unsaved changes) | not on that page |

## Differences from View.exe

- Translucent materials are blended, with `trans` as opacity. View.exe's normal display draws them opaque.
- More texture formats: `dds`, `png`, `bmp`, `jpg` and compressed `tga`.
- No palette, no `:` commands, no Direct3D, no `.cmp` files.
- Textures are always perspective-correct; there is no linear mode (`[`).

When the two viewers disagree, View.exe is the reference. When View.exe and DromEd disagree, DromEd wins.

## Material files (.mtl)

What NewDark does with these lines: [research](../research/newdark-hwtl.md). Writing them from Blender:
[material files](material-files.md). With `--hwtl` or key `n`, NDV looks for `name.mtl` beside the texture in use,
then in `txt16`, `txt` and the model's folder. Maps are looked up by base name in the folder of the `.mtl` and the
texture folders: a path in the file is not followed. Files of 1 MB or more are not read.

| In the file | NDV |
|---|---|
| `shader map normal`, `shader map specular` | drawn (normal: RGB, height in alpha; specular: strength, gloss, reflection, glow) |
| `shader normal`, `height`, `specular`, `gloss`, `illumination`, `diffuse` | drawn |
| `tile_factor` | drawn: 4 shows a quarter of the picture, -4 repeats it 4 times (seen in DromEd, NewDark 1.27) |
| `force_opaque` | drawn |
| `force_alpha_key`, `force_full_alpha` | followed, also without `--hwtl` (`Tab::soft`, `Tab::picture`). Both seen in the game. With both, `force_full_alpha` counts |
| `.ifdef HWTL` / `.ifndef` / `.else` / `.endif`, `include` | followed (HWTL set, DX6 and variables not; include 4 deep) |
| `shader environment`, `shader map environment`, `shader use_location_envtex` | drawn, [below](#reflections) |
| `env_map` | drawn like `shader environment` with only a strength, if there are no `shader` lines; of several, the last one |
| `render_pass`, `illum_map` | counted and reported, not drawn |
| other lines | reported as not drawn |

The formulas for strength, gloss exponent and highlight come from NewDark's `hwtl_variant.txt`. These are **our own
guesses**, not from any document:

- tangent directions from the picture's screen derivatives,
- one parallax step for the height,
- glow added to the light,
- the viewer's one sun as the only light,
- green in a normal map points up (switch: `f3`, `--mtl-green down`),
- how reflections blur and are added to the light ([below](#reflections)).

### Reflections

What the game does: [research](../research/newdark-hwtl.md#reflections). NDV has no mission, so the place around the object is a
picture, the **surroundings**. For each material the first of these counts:

1. a reflection map chosen by hand for the material,
2. the surroundings, if the material wants a map of the mission first (`use_location_envtex`, `env_map A S *`) and there
   are some besides the plain sky,
3. the picture the `.mtl` names, looked up by base name beside the `.mtl`, in the texture folders and in `tex/envmaps`,
4. the surroundings.

The surroundings are the picture chosen by hand or with `--env FILE`, else the only picture in `tex/envmaps` (beside the
model or up to three folders above; the name is just the example in NewDark's documents), else a plain sky and floor.
`.mis` files are not read.

- A **cube map** is a picture six times as high as wide, which is how `image_dds` gives the six sides. The shader
  (`around` in `HWTL_FRAGMENT`) picks the side as Direct3D does. **Seen in DromEd** (NewDark 1.27, `env_map`, 2026-12-29): X+
  lies toward -y, X- toward +y, Z+ toward +x, Z- toward -x, Y+ up. The surroundings stand still when the model turns, like the light.
- `env_map` takes **one normal per face**, also on a smooth face: each facet of a ball mirrors nearly one spot, as in DromEd.
  `shader environment` takes the smooth normals and the normal map, which is **our guess**.
- A **2D picture** is laid along one axis per face. With `n` the face's normal and `r` the mirrored direction (both in the
  world, z up): `i` is the one of x and z with the smaller `|n|` (z if equal), `j` the one of the other two with the smaller
  `|n|`, then `u = 0.5 + 0.5 * scale * r[i]` and `v = 0.5 - 0.5 * scale * r[j]`, repeated outside 0 to 1. **Read from DromEd pictures**
  (NewDark 1.27) of a ball that mirrors a colour ramp: 353 views of faces, at most 0.02 off. The rule for `j` when y is the largest is the
  simplest one that fits; the ball has no face that could tell it from a fixed limit for `|n.z|`.
- **Blur** is the mean of 32 directions in a cone as wide as `blur * (1 - gloss)`. **Our guess**: the document says only
  that both matter.
- The reflection is added to the lit colour. For `env_map` DromEd shows it, for `shader environment` it is **our guess**.
- Pictures are made smaller to 256 pixels a side (2D: 1024), the game's own default for live surroundings.
- `--channel reflection` shows the reflection alone.

Edit mode lists the `.mtl` numbers only in *Adv*. It writes a `.mtl` back line by line: only changed `shader` numbers and map names are rewritten, a missing line goes into the
`.ifdef HWTL` block, and a file that is not UTF-8 cannot be edited. The first line with the add-on's checksum stays, so
the add-on sees a file edited by hand.

## Material builder

The `edit` chip on a texture's `.mtl` line (also on `no .mtl`, which shows in edit mode, in *Adv* and with NewDark rendering) opens a panel for that file; the arrow beside it opens the
file in the user's own program. `--builder NAME` opens it at the start (with `--ui --shot` for pictures) and switches
NewDark rendering on.

**The table** is `PARAMS` in `core/crates/newdark-mtl/src/matdoc.rs`: every parameter of `material-format.txt` and of the HWTL part of
`hwtl_variant.txt`. An entry has the words that start the line, its group (general, older layer, `shader`, inside
`render_pass`), the arguments with their types, what a new line says, what applies without it, a help line, where it
applies, why the add list does not offer it, whether NDV draws it and whether several such lines are meant. The
controls, the add list and the checks are made from it. `matdoc.rs` uses no window. The
[Blender builder](material-files.md#material-builder) is made from the same table.

**To add a parameter:** one entry in `PARAMS`. `every_parameter_is_written_read_back_and_passes_its_check` then covers it.
A new argument type also needs a case in `check` and in `Builder::arguments` (Blender: [change something](material-files.md#change-something)). If NDV is to draw it, read it in
`Mtl::read` and set `.drawn()`.

**The text is the truth.** `scan` reads the lines, the edits (`set`, `set_arg`, `insert`, `remove`, `move_layer`,
`split_renderers`, `set_word`, `add`, `follow`) give a new text and keep every byte they need not change: comments, unknown lines, line ends, byte
order mark, `.ifdef` blocks, `include`. An edited line keeps its spacing, its `;` comment and the words that stay.
`Mtl::update`, which edit mode's numbers and maps use, writes through the same functions.

**One state** (`Shading` in `main.rs`): `base` is the file's text or what the builder left, `mtl` the numbers and maps of
the side panel; `out()` puts both together. The dirty mark, the list of changes, Save with `.bak` and Discard are those of
edit mode. The list shows numbers and maps as `gloss 1 -> 0.75`, anything else as lines that went (`-`) and came (`+`).
A picture picked or dropped is copied beside the `.mtl` by Save, if a line still names it then. One that lies in
`tex/envmaps` is named there and not copied. Undo (`ctrl+z`) takes back the builder's changes one by one: `before` keeps the
texts (200 at most) until the builder is closed, or the files are saved or read again.

**Map boxes** (`NORMAL_MAP`, `SPECULAR_MAP` in `builder.rs`): the thumbnails of a map's channels. *A: none* is
`Shading::relief` false (no pixel with alpha below 255). In `HWTL_FRAGMENT` a specular channel scales its number as
`intensity * mix(1, channel, factor)`; without a specular map the channel counts as 1.

`ndv_builder_{add,layer,parts}.png` need clicks: they were taken by posting window messages to a `--background`
window and pressing `p`; `new` and `channels` are crops of `--shot` pictures.

**Parts.** *All* is what stands outside `.ifdef HWTL`, *HWTL* what is inside it, *Without HWTL* (`Side::Other`) its `.else` (or `.ifndef HWTL`).
A block is added where there is none. Lines under other conditions (`DX6`, config variables) are shown with the
condition and read as NDV reads them: not set. On *Without HWTL* the model is drawn with `Mtl::parse_for(.., false)`: no
`HWTL`, no `shader` lines.

**Checks**, shown under the line and in the file view: unknown line or word, arguments missing or too many, not a number,
outside a range the documents give, `terrain_scale` not a power of two, set twice, exclusive `uv_mod` pairs, unclosed
blocks, a file that is not found, a map without its strength, layers and `shader` lines for one renderer (with the
offer to split). Where the documents give no range, none is checked; the steppers then stop at a usual range, and a
typed value may lie outside it.

**Not drawn:** `ani_*`, `terrain_scale`, `legacy_chroma_key`,
`chroma_key_to_alpha`, `force_local_pal`, `uv_clamp`, `edge_padding`, `render_material_only`,
`render_pass` with all inside it, `illum_map`, `shader water`. `env_map` is drawn only if no `shader` line is read, and
of several the last one. `terrain_scale` is not offered: an object does not use it. Files of more than 2000 lines are not
opened in the builder. Checked against the game (1.27) are only `tile_factor`, `env_map`, `force_alpha_key` and `force_full_alpha`.

## Code map

| File | Holds |
|---|---|
| `src/lib.rs` | reader, size limit and model warnings, `rename_material`, joint posing, `draw_order` (the node walk); re-exports `matdoc` and `mtl` |
| `core/crates/newdark-mtl/src/mtl.rs` (from the root) | `.mtl` reading (`parse`), writing back (`update`), gloss exponent |
| `core/crates/newdark-mtl/src/matdoc.rs` (from the root) | the parameter table, a `.mtl` as lines (parts, `render_pass` blocks), edits, checks, presets |
| `src/builder.rs` | the material builder's panel |
| `src/main.rs` | options and key texts (`USAGE`, `KEYS`), texture lookup, material loading, save plan, painting and overlays (`draw_model`), side panel and top bar, the shader (`HWTL_VERTEX`, `HWTL_FRAGMENT`), drop rules, shot and turntable |
| `src/drag.rs` | Windows: files dragged over and dropped on the window, the wheel |
| `build.rs` | commit id, `imm32` |

## Known limits

- `vcall` nodes (models attached by the game) are skipped.
- Smaller copies for distance (mipmaps), as far as we know the game's way: a `.dds` brings its own, other pictures
  get theirs made by halving (colour weighted by alpha), a DXT `.dds` without any has none. Trilinear and 16x
  anisotropic, as in the game's `cam_ext.cfg`; `no_mipmap` in a `.mtl` turns them off. The game's edge padding of the
  picture itself (`tex_edge_padding`) is not done.
- Linux and macOS builds have not been tried by hand. [What Linux lacks](../guide/ndv.md#linux) follows from the
  code of miniquad 0.4.11 and rfd 0.15. miniquad takes a drop only as plain text paths, not as `text/uri-list`, and we
  use its X11 side only: under Wayland the window goes through XWayland.
- The place of a drop, and that files are over the window before the drop, is only known on Windows. Elsewhere a dropped picture goes to the material of the
  same name, or to the only one without.
- Tried in the real window with posted window messages (2026-12): tabs, keys, panel clicks, wheel scroll, renaming, the
  save box and `.bak` files, the discard question, `p`, dropped files (posted `WM_DROPFILES`), F5.
- **Not tested:** real mouse and keyboard input and a real drag from Explorer on an unlocked screen, and display scaling
  other than that of the one machine it was tried on.
- `drag.rs` goes around miniquad 0.4.11 on Windows: it takes `WM_DROPFILES` first (miniquad never reports the files and
  panics on a folder), registers an OLE drop target for the feedback while dragging, and adds up the wheel messages of a
  frame. Look at it again when miniquad is updated.
- A texture chosen by hand or dropped is for the session. So is a map, unless edit mode is on (`name_map`).

## Checked in DromEd

NewDark 1.27, Direct3D, 2026-12-29. The same in NDV and in the game:

- which texture wins: `txt16` before `txt`, before the file type; `png` with alpha; a 48 x 48 picture,
- colour 0 of a `pcx` and a `gif` is a hole, of an 8-bit `png` it is not (8-bit `bmp` and `tga`: not tested),
- the opacity of a material (0 and 1 are both solid), the lit bits of the polygon type,
- the directions in which doors and drawers move,
- the size limit: a polygon that starts before byte 65,535 and ends after it is drawn.

**Depth buffer.** With `Renderer > Transparency (alpha)` set, also to 1.0, the faces of an object are drawn in file order. Without it
they were depth-tested, in the editor and in the game. The test of 2026-12-24 (`zwrong`) saw file order because
that object had the property set. The order of an ordinary object (`gl_good`, `gl_bad`), which `--depth` follows:

- a material with opacity below 1 writes depth like a solid one and hides what is stored after it,
- a picture with alpha 0 or 255 leaves holes open, in any order,
- one pixel with a value between them (`Slot::soft`) is enough, and the whole face hides what is drawn after it, holes
  included (`lf_good`, `lf_bad`). Such faces are not drawn in file order. `held_back` keeps each one until another
  see-through face (such a picture or glass) covers one of them on the screen, or the end. The first face drawn never waits:
  in `cv_none` (a soft face, then a solid one behind it) the solid one is gone. **Inferred** from pictures: this gives the
  game's picture for `gl_*`, `lf_*`, `pl_*`, `tx_u`, `lv_bad` (`lf_bad` with two faces moved), `cv_*`, `cs_*` and `cg_*`. **Not the only
  rule that does:** a solid face inside the outline of a waiting one could end the waiting instead, or the object could have
  too few faces. `models_soft_order_127.zip` is made to tell them apart. Refuted: waiting for another picture (`lv_bad`), at most
  two faces wait (`tx_u`), one batch per texture (`tx_u`, `lf_bad`), plain file order (`lf_bad`). Not known: how the game
  measures "covers" (here: bounding rectangles), and whether glass ends the waiting of faces it does not cover,
- without such a pixel, a pixel of the picture is drawn fully or not at all. The limit, alpha 0.5, is **our guess**,
- `dds` in DXT3, DXT5 and without compression, and `tga` with 32 bits, behave like `png`. A DXT1 picture is solid unless its `.mtl` has `force_alpha_key` (seen) or
  `force_full_alpha` (seen). `force_alpha_key` also makes a soft picture count as one with plain holes, `force_full_alpha` a hard one
  as soft. With both lines `force_full_alpha` wins (`dex1b`). Seen with `models_dds_alpha_127.zip` in DromEd and `Thief2.exe`, and with
  `models_ndv_alpha2.zip` in DromEd. The game's dark fringes around DXT1 holes are not drawn. In file
  order (Transparency) a keyed picture still blends here; the order is that of the game (`ddx3k`), its edges were not compared.

DromEd's Joint Positions has Joint 1 to Joint 6 (joints 0 to 5 of the file).

NDV starts without a depth buffer because it is there to find sorting mistakes.

## Kept in step with the checker

`tools/order_check` has its own node walk. The test `same_order_as_order_check` (`cargo test --release` in
`tools/ndv`) compares both on every fixture, from 24 eye points. Files with dummy splits are left out:
those splits only branch to child parts and store normal number 0 with d = 0. The checker gives them no order.
NDV follows View.exe: it orders the children by that plane, seen from the part that owns the normal.
NewDark 1.27 does the same (`fork_a` / `fork_b` in DromEd, 2026-12-29).

The checker hides faces by the stored plane only. NDV also hides each triangle that appears counter-clockwise (`fan`
in `lib.rs`), as View.exe and NewDark 1.27 do (`np_cull`). Wireframe goes by the stored plane only, as in View.exe. For the exporter's flat faces both give the same picture.
