# Viewer2: look at your model before DromEd does

Viewer2 opens a Thief 2 / Dark Engine object model (`.bin`). It paints the polygons in the order the file stores them,
with no depth buffer. A sorting mistake that Blender's viewport hides is on the screen, before you load the model in
DromEd. It also shows textures, moving parts, warnings and NewDark material maps. It is our new version of Looking
Glass's View.exe of 1998.

![Viewer2 with the example chest and its side panel](media/viewer2_hero.png)

Viewer2 is **not** NewDark. A picture from it proves nothing about the game. Say "seen in Viewer2", and check the model
in DromEd.

**[Video: the chest turning and nodding, NewDark rendering on (6 s)](media/viewer2_chest.mp4)**

Contents: [Start](#start) · [Reading the picture](#reading-the-picture) · [Parts and joints](#parts-and-joints) ·
[Textures](#textures) · [NewDark material maps](#newdark-material-maps-experimental) · [Edit mode](#edit-mode) ·
[Pictures and clips by command line](#pictures-and-clips-by-command-line) · [Keys](#keys) · [Limits](#limits)

## Start

Viewer2 comes as a zip with one program, `viewer2.exe`. Unpack it anywhere. There is nothing to install.
If you took it from a release, you can [verify your download](README.md#verify-your-download). Windows may warn you,
because the file is not signed. You can also [build it from the source](../dev/viewer2.md#build).

Open a model in one of these ways:

- Drag the `.bin` onto `viewer2.exe`, or right click it and use "Open with".
- Start `viewer2.exe` and drop `.bin` files on the window. A dropped folder only gives a message.
- Press **Open** or the **+** after the last tab (`ctrl+o`).

Several models open as tabs. `h` or `tab` goes to the next one. `ctrl+w` or the `x` on the tab closes one.

Drag with the mouse to turn the model: the side that faces you follows the mouse. Use the wheel to zoom. `F1` shows all keys.

After a new export, press `F5`. Viewer2 reads the model, its textures and `.mtl` files again and keeps your view. If you
have unsaved changes, it asks first.

A window wider than the start window keeps the height of the picture and shows more at the sides. A model whose middle
is away from its origin is shown centred and turns about its middle.

![A wide window](media/viewer2_wide.png)

## Reading the picture

### File order

The polygons are painted one after the other. What is painted later covers what is there. So the order in the `.bin`
has to be right from every side. A far part painted over a near part is a fault of the file.

Below is one small test model: a red square in front of a blue one, and on the right a red square behind a glass pane.
The squares got plain colour textures for these pictures.

| Wrong file order | Right file order | Wrong file, depth buffer on |
|---|---|---|
| ![The red square is missing on the left and dimmed on the right](media/viewer2_order_wrong.png) | ![Both red squares in front](media/viewer2_order_right.png) | ![The wrong file looks right](media/viewer2_order_depth.png) |

In the wrong file the near red square is painted first, and the far face covers it. With a depth buffer, as in the
third picture, the fault is invisible.

Two switches in the panel help:

- **Depth buffer** (`0`): how the model would look with perfect sorting. If the picture of an opaque model changes when
  you switch it on, the file order is wrong in this view. Glass and other see-through materials also change with it,
  because a depth buffer hides what lies behind them.
- **Reverse paint order** (`` ` `` or `r`): paints the polygons backwards. If the picture changes, order matters in this
  view.

Turn the model all the way round, also from above and below, and open its doors.

### The panel

The side panel has these sections: **MODEL** (name, size, how much of the engine limit is used), **VIEW** (what you can
switch), **WARNINGS** (only if there are some), **PARTS** and **TEXTURES**. Click a header to open or close a section.
The key of a setting stands in brackets beside it. The line at the bottom explains what is under the mouse.

**Panel** (`f4`) shows or hides the side panel. **Adv** (`f7`) switches the advanced content on or off:

| Panel off | Panel on (at start) | Panel and Adv on |
|---|---|---|
| ![No panel](media/viewer2_level_minimal.png) | ![The panel](media/viewer2_level_normal.png) | ![The panel with numbers](media/viewer2_level_detail.png) |

- **Panel off:** the model and the tabs. Warnings become a small button that opens the panel.
- **Panel on:** MODEL, VIEW and WARNINGS are open.
- **Adv on:** all sections are open, with numbers of the file and settings for light and background.

A setting that is not the usual one, for example *Reverse paint order*, also shows as a coloured button over the model.
Click it to set it back.

### What the polygons show

**Show** (`m`) steps through:

| Textured | Colour per polygon | Colour per part |
|---|---|---|
| ![Textured](media/viewer2_mode_textured.png) | ![One colour per polygon](media/viewer2_mode_solid.png) | ![One colour per part](media/viewer2_mode_sub.png) |
| **Colour per material** | **Wireframe** | **Colour per joint** |
| ![One colour per material](media/viewer2_mode_material.png) | ![Wireframe](media/viewer2_mode_wire.png) | ![One colour per joint](media/viewer2_mode_joint.png) |

### Overlays

**Overlay** (`y`) draws one of these over the model:

| Parts and joints | Vhots |
|---|---|
| ![Part names and joint axes](media/viewer2_overlay_parts.png) | ![A vhot in the lantern](media/viewer2_overlay_vhots.png) |
| **Normals** (of the corners, as the file has them) | **Bounds** (box and radius sphere) |
| ![Corner normals on the vase](media/viewer2_overlay_normals.png) | ![Bounding box and sphere](media/viewer2_overlay_bounds.png) |

The names keep clear of each other. In a narrow window they are shortened to number and name.

### Warnings

- **FILE CUT OFF:** the file is shorter than its header says. Parts of the model are missing. Export or copy it again.
- **TOO LARGE:** polygons or nodes start after byte 65535 of their part of the file, where the game cannot reach them.
  Reduce polygons. *Engine limit: N% used* under MODEL shows how close you are.
- A texture that is missing or cannot be read.
- Other faults of the file, such as polygons that are in no node.

![A file that was cut off](media/viewer2_cut_off.png)

Only the newest error message is shown, with "(and N more)". Its `x` or `esc` dismisses all error messages.

## Parts and joints

A model is made of parts (sub-objects). Each part has a number, starting at 0. A moving part also has a **joint id**.
Several parts can have the same joint id. They belong to the same joint and move together.

Open **PARTS** to see which is which. Each row shows the part number, its name, `joint N` (moving parts only) and how it
moves. In the [add-on](README.md#moving-parts), `@s01door` is joint 1.

- Move the mouse over a row: that part gets a yellow outline and the rest is dimmed. Click to keep it. Click again to stop.
- Do the same on `joint N`: all parts with that joint id are highlighted.
- A **HIGHLIGHT** button over the model also stops it.

The first picture highlights one part, part 2 of the [doors example](README.md#examples). The second shows a changed
copy of the doors, made for this picture, in which both leaves are on joint 1.

![Part 2 highlighted](media/viewer2_highlight_part.png)

![Both leaves highlighted by joint 1](media/viewer2_highlight_joint.png)

**Show: Colour per joint** (`m`) gives all parts with the same joint id the same colour. Fixed parts are grey. The
colours in PARTS and in the overlay names change with it. With the overlay *Parts and joints* you also see each part's
number and name on the model.

| The doors: joints 1 and 2 | The changed copy: both on joint 1 |
|---|---|
| ![Two colours for two joints](media/viewer2_joints_own.png) | ![Both leaves one colour, swinging](media/viewer2_joints_shared.gif) |

### Moving them

Set **Joints** (`x`) to *Model's range* and the moving parts swing between the limits stored in the file. *Test range*
uses a fixed range instead. **Hold** (`X`) stops them. Hold does nothing while Joints is *Off*.

Viewer2 swings **all** moving parts at once, each through its own range. So the motion does not tell you which parts
share a joint. Use the colours or `joint N` for that.

![The doors swinging while the model turns a little](media/viewer2_doors.gif)

## Textures

The `.bin` holds only the names of its textures. Viewer2 looks for a file of that name in the folders `txt16` and
`txt` beside the model, then in the model's own folder. In one folder it takes the first of `dds`, `png`, `tga`, `bmp`,
`pcx`, `gif`, `jpg`, `jpeg`. The extension in the material name does not matter: `wood.png` also finds `WOOD.dds`.

A missing or unreadable texture is painted as a magenta checker, and the panel warns:

| One texture missing | All found |
|---|---|
| ![Checker pattern and a warning](media/viewer2_textures_missing.png) | ![All three textures](media/viewer2_textures_found.png) |

- When you open a model in the window, a file dialog asks for a missing texture. The other missing ones are then also
  looked up in the folder you chose. *Cancel* ends the questions.
- Press `t` to get to **TEXTURES**. Click a row to choose another file, or drop a picture onto the row. While
  you drag a file over the window, a border shows where it would go. Right click goes back to the automatic
  search. This changes no file. It lasts until you close the model.
- Put the mouse on a row to see where the material is used on the model, and the whole path of the file in use. Shift+click
  keeps the highlight, again to stop.

![The iron of the chest highlighted](media/viewer2_highlight_slot.png)

## NewDark material maps (experimental)

NewDark 1.29 can draw bumps, highlights and glow from a [material file](materials.md) `name.mtl` beside the texture.
Switch on **NewDark rendering** (`n`) to see them on the model. Viewer2 has its own shader for this. **It has not been compared with the
game.** Use it to check that the files and maps are found and do roughly what you meant.

| Rendering off | Rendering on | Channel *normal* |
|---|---|---|
| ![The chest without maps](media/viewer2_maps_off.png) | ![The chest with maps](media/viewer2_maps_on.png) | ![The chest showing its normals as colours](media/viewer2_maps_normal.png) |

Under each texture the panel shows the `.mtl`, its maps and the values in it, also while the rendering is off. Click the file name for another `.mtl`, or
drop one onto the row. Click a map line for another map, or drop a picture onto that line. Like a changed texture, this
lasts until you close the model; only [edit mode](#edit-mode) writes a map into the `.mtl`. Right click the file name or a map line to go back to the automatic one. If there are unsaved
changes, Viewer2 asks first.

Two buttons stand at the right of a `.mtl` line:

- **edit** opens the [material builder](#material-builder) inside Viewer2.
- The **arrow** opens the file in the program you use for `.mtl` files. If you have none, Windows asks which one to take.
  Save there, then press `F5` in Viewer2.

![Material rows with maps and values](media/viewer2_material.png)

- **Drawn:** normal and specular maps, the `shader` lines for strength, gloss, glow, diffuse and height, `tile_factor`,
  `force_opaque`, and reflections (`shader environment`, also the older `env_map`), see [below](#reflections).
- **Only read, with a note:** other material layers (`render_pass` and others) and lines
  Viewer2 does not know.
- **Channel** (`f2`) shows one input alone. **Green points up** (`f3`) flips the green direction of the normal map. Try it
  if bumps look like dents. Both are in the panel with *Adv* on.

### Reflections

The game reflects the real place around the object, a map of the mission, or a picture that the `.mtl` names. Viewer2 has no mission. If the
`.mtl` names no picture, it reflects the **Surroundings**, the row under the list of textures:

- **plain sky (stand-in)**: a built-in sky and floor.
- **found in envmaps**: the only picture in a folder `tex\envmaps` beside the model or up to three folders above it. If
  there are several, Viewer2 takes none.
- **chosen**: click the row, or drop a picture onto it, for example the environment map of your mission. Right click goes back to the
  automatic one. On the command line it is `--env FILE`.

A cube map (`dds`) is drawn with all six sides. An ordinary picture works too, but looks more like a mirrored ball. The
row **reflection map** of a material names its own picture.

![The iron bands reflect the plain sky](media/viewer2_reflection.png)

The exact list is on the [developer page](../dev/viewer2.md#material-files-mtl).

## Material builder

The builder writes `.mtl` files for you. It knows every line that NewDark's documents describe, what each value means and
which values are allowed. Click **edit** on a `.mtl` line. A texture without a file shows *no .mtl* there in edit mode, with
*Adv* on, or while NewDark rendering is on; the builder then makes a new file.

![The builder beside the model](media/viewer2_builder.png)

**1. Choose the renderer.** NewDark 1.29 can draw with its new renderer (HWTL) or without it, and one file can serve both:

| Part | Read by | Use it for |
|---|---|---|
| *All* | every renderer | general settings, such as `force_opaque` or `tile_factor` |
| *HWTL* | only the new renderer | `shader` lines: bumps, highlights, reflections, glow |
| *Without HWTL* | only the older renderers | material layers: `env_map`, `illum_map`, `render_pass` |

The model shows the part you are in. NewDark does not support layers and `shader` lines for the same renderer. If a file
mixes them, the builder says so, and **Split by renderer** moves each kind to its part.

![A file that mixes both kinds, with the offer to split it](media/viewer2_builder_mix.png)

**2. Start or add.** *Start from* gives you a set of lines: **bumps and highlights**, **reflecting metal**, or **glow**.
**+ add a line** lists everything that fits the part, each with a short explanation.

**3. Set the values.**

- `<` and `>` change a number, with Shift in smaller steps. Click the number to type one. Clicking elsewhere or Enter sets it, Esc
  drops it.
- **pick** chooses a picture, or drop one onto the row. You see it small, and for normal and specular maps also what each
  colour channel does.
- `x` removes a line. `^` and `v` move a layer.
- **undo** (`ctrl+z`) takes back one change after the other.

**4. Read the file.** The lower part shows the text as it will be saved. Lines with a problem are orange, with the reason
under them. Click a line to go to its settings.

**5. Save.** **Save…** and **Discard…** are those of [edit mode](#edit-mode): you see every change first, and the old file stays as
`.bak`. Pictures from another folder are copied beside the `.mtl`; those in `tex\envmaps` stay where they are.

Good to know:

- Comments and lines the builder does not know stay as they are.
- Some lines cannot be shown on the model, among them `render_pass`, `illum_map` and animations. The builder says so at each.
- "No problems found" means that the file follows NewDark's documents. It has **not** been checked in the game.
- `esc` or **close** goes back to the panel. Unsaved changes stay until you save or discard them, but undo does not reach
  further back than the opening.

## Edit mode

**Edit** (`f6`) can change three things:

- **Rename** a texture inside the `.bin`: at most 16 characters with the extension, plain ASCII, no spaces. Only the name
  changes. No picture file is renamed. Viewer2 then looks for the texture under the new name.
- **Tune the numbers of a `.mtl`** with `<` and `>` (steps of 0.05, with Shift 0.01). Switch NewDark
  rendering on to see the effect. A texture without a `.mtl` gets a new one when you save.
- **Give a `.mtl` another normal, specular or reflection map:** click the map line or drop a picture onto it. Saving writes the name
  into the `.mtl` and copies a picture from another folder beside it. Viewer2 refuses names with spaces, `jpg` files, and
  a name that another picture beside the `.mtl` already has. A first map also gets strength 1, or it would do nothing.
  A reflection map must be a cube map (`dds`). A `.mtl` with only older layers (`env_map`, `render_pass`) has no
  numbers here: use the [material builder](#material-builder) for it.

![Edit mode with the values of the chest](media/viewer2_edit.png)

The picture shows your changes at once, but no file is written while you try things out. The bar at the bottom of the
panel counts the changes. **Save…** (`ctrl+s`) opens a box that lists every change and the files, and waits for your
answer. **Discard…** lists them too and, after your answer, reads the files again. For a renamed texture you choose between a new `.bin` and
overwriting the old one. A file that is overwritten is first copied to `.bak` (`.bak1`, `.bak2`, ...). A file that somebody
else changed in the meantime is not overwritten. Closing with unsaved changes asks first.

A `.mtl` edited here counts as changed by hand for the Blender add-on: its export
[does not replace it unless you tell it to](materials.md#files-already-there) ([details](../dev/material-files.md)).

## Pictures and clips by command line

Viewer2 can write a picture or a turning clip and end. It asks no questions then, and its window opens behind the others.

```bash
# one picture from a fixed side
viewer2 --heading 25 --pitch -20 --shot front.png chest.bin
# the window with its panel, one colour per joint
viewer2 --ui --mode joint --shot joints.png doors.bin
# outline all parts of joint 1 (or one part: part=2, or one material: slot=1), with the list
viewer2 --ui --highlight joint=1 --shot joint1.png doors.bin
# once round, nodding 20 degrees to show top and underside
viewer2 --tilt 20 --turntable turn.gif chest.bin
# left and right by 30 degrees while the joints move
viewer2 --joints file --swing 30 --turntable doors.gif doors.bin
```

In PowerShell add `| Out-Host` to wait for the program. A `.mp4` needs ffmpeg; without it, see the
[developer page](../dev/viewer2.md#turntable). `viewer2 --help` lists all options.

## Keys

| Key | Does |
|---|---|
| arrows, `i` `k` `j` `l`, mouse drag | turn (`u` `o` bank) |
| `w` `s`, `a` `d`, `q` `e` | move closer and away, sideways, up and down |
| `+` `-`, `z` `Z`, wheel | zoom |
| `c` | reset the view |
| `m` | what the polygons show |
| `` ` `` or `r`, `0` | reverse paint order, depth buffer |
| `g`, `space` | paint back faces too, blend see-through materials |
| `x`, `X` | joints, hold |
| `y` | overlay |
| `1` `2`, `3` `4`, `5` `6`, `7` | light: ambient less and more, heading, pitch, full bright |
| `b` `v` | background colour |
| `n`, `f2`, `f3` | NewDark rendering, next channel, green up or down |
| `t` | textures |
| `h`, `tab` | next model |
| `ctrl+o`, `ctrl+w` | open, close |
| `f4`, `f7` | side panel, advanced content |
| `f5`, `f6` | read the files again, edit mode |
| `ctrl+s` | save |
| `p` | screenshot beside the model; no file is overwritten |
| `F1` | key list |
| `esc` | closes the key list, then dismisses error messages, then quits (asks if there are unsaved changes) |

## Limits

- Not NewDark and not DromEd: no mission lights, no game settings, nothing about how the game loads files.
- View.exe also hides faces by the order of their corners on the screen. Viewer2 does not. A wrongly wound face that
  View.exe hides stays visible in Viewer2. What the game does here has not been checked.
- One model at a time, without the models the game attaches to it.
- All joints move at once. You cannot move one joint alone.
- Colour index 0 of `pcx` and `gif` textures is not made transparent.
- The NewDark rendering is experimental, as said above.
- Only the Windows build has been tried by hand.
