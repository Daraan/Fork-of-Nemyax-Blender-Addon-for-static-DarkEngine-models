# NewDarkViewer: look at your model before DromEd does

NewDarkViewer (NDV for short) opens a Thief 2 / Dark Engine object model (`.bin`). It paints the polygons in the order the file stores them,
with no depth buffer. A sorting mistake that Blender's viewport hides is on the screen, before you load the model in
DromEd. It also shows textures, moving parts, warnings and NewDark material maps. It is our new version of Looking
Glass's View.exe of 1998.

![NDV with the example chest and its side panel](media/ndv_hero.png)

It is named after the engine you model for, but NDV is **not** NewDark: a picture from it proves nothing about the game. Say "seen in NDV", and check the model
in DromEd.

**[Video: the chest turning and nodding, NewDark rendering on (6 s)](media/ndv_chest.mp4)**

Contents: [Start](#start) · [Reading the picture](#reading-the-picture) · [Parts and joints](#parts-and-joints) ·
[Textures](#textures) · [NewDark material maps](#newdark-material-maps-experimental) · [Edit mode](#edit-mode) ·
[Pictures and clips by command line](#pictures-and-clips-by-command-line) · [Keys](#keys) · [Limits](#limits)

## Start

NDV comes as a zip with one program: `NewDarkViewer.exe` for Windows, `NewDarkViewer` for [Linux](#linux) and Macs with Apple
Silicon. Unpack it anywhere. There is nothing to install.
If you took it from a release, you can [verify your download](README.md#verify-your-download). Windows may warn you,
because the file is not signed. You can also [build it from the source](../dev/ndv.md#build).

Open a model in one of these ways:

- Windows: drag the `.bin` onto `NewDarkViewer.exe`, or right click it and use "Open with".
- In a terminal: `NewDarkViewer MODEL.bin` (Linux and macOS: `./NewDarkViewer MODEL.bin`).
- Start the program and drop `.bin` files on the window. A dropped folder only gives a message.
- Press **Open** or the **+** after the last tab (`ctrl+o`).

If the window takes seconds to appear, or does not appear at all, look at your virus scanner first. Some of them test an
unsigned program each time it starts. Put the folder of `NewDarkViewer.exe` on the scanner's list of exceptions.

Several models open as tabs. `h` or `tab` goes to the next one. `ctrl+w` or the `x` on the tab closes one.

Drag with the mouse to turn the model: the side that faces you follows the mouse. Use the wheel to zoom. `F1` shows all keys.

After a new export, press `F5`. NDV reads the model, its textures and `.mtl` files again and keeps your view. If you
have unsaved changes, it asks first.

A window wider than the start window keeps the height of the picture and shows more at the sides. A model whose middle
is away from its origin is shown centred and turns about its middle.

![A wide window](media/ndv_wide.png)

### Linux

The Linux file is for x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12). It needs OpenGL, X11 or XWayland, `libXi`,
`libxkbcommon` and `libwayland-client`, which desktops have. Files of the game are found whatever the case of their
names (`TXT16/IRON.PCX` for `iron.pcx`). What differs from Windows:

- Dropping files works only if the file manager hands over plain paths. If nothing happens, use **Open**.
- Nothing is highlighted while you drag. A dropped picture goes to the material of the same name, not to the row under
  the mouse.
- File dialogs come from `xdg-desktop-portal` or `zenity`. With neither, **Open** does nothing: name the files on the
  command line.
- With `--shot` and `--turntable` the window opens in front, not behind the others.
- `+` works only where it shares a key with `=`. Else zoom with `z`, `Z` or the wheel.
- The text is sharper if the font DejaVu Sans Mono is installed.

## Reading the picture

### File order

The polygons are painted one after the other. What is painted later covers what is there. So the order in the `.bin`
has to be right from every side. A far part painted over a near part is a fault of the file.

**When you see it in the game** (DromEd, NewDark 1.27, tested 2026-12-29):

- An object with **Renderer > Transparency (alpha)** set is drawn in file order, also with the value 1.0. Every sorting
  mistake shows.
- An ordinary object is drawn with a depth buffer. Mistakes between its solid faces do not show, and leaf textures with plain
  holes are right in any order. **Glass still needs the right order:** it hides what the file stores after it.
- **Leaf textures with soft edges** need it too. If a single pixel has an alpha between 1 and 254, the whole face can hide
  what comes after it, also in its holes. Use only 0 and 255 where you can, or put `force_alpha_key` into the texture's
  `.mtl`.
- A **DXT1** picture (`dds`) has holes only with `force_alpha_key` or `force_full_alpha` in its `.mtl`. Without it the holes
  are solid, mostly black.

Below is one small test model: a red square in front of a blue one, and on the right a red square behind a glass pane.
The squares got plain colour textures for these pictures.

| Wrong file order | Right file order | Wrong file, depth buffer on |
|---|---|---|
| ![The red square is missing on the left and dimmed on the right](media/ndv_order_wrong.png) | ![Both red squares in front](media/ndv_order_right.png) | ![The wrong file looks right](media/ndv_order_depth.png) |

In the wrong file the near red square is painted first, and the far face covers it. With a depth buffer, as in the
third picture, the fault is invisible.

Two switches in the panel help:

- **Depth buffer** (`0`): how the game draws an ordinary object, and how the model would look with perfect sorting. If the picture of an opaque model changes when
  you switch it on, the file order is wrong in this view. Something missing behind glass or behind a soft-edged
  texture is missing in the game too.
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
| ![No panel](media/ndv_level_minimal.png) | ![The panel](media/ndv_level_normal.png) | ![The panel with numbers](media/ndv_level_detail.png) |

- **Panel off:** the model and the tabs. Warnings become a small button that opens the panel.
- **Panel on:** MODEL, VIEW and WARNINGS are open.
- **Adv on:** all sections are open, with numbers of the file and settings for light and background.

A setting that is not the usual one, for example *Reverse paint order*, also shows as a coloured button over the model.
Click it to set it back.

### What the polygons show

**Show** (`m`) steps through:

| Textured | Colour per polygon | Colour per part |
|---|---|---|
| ![Textured](media/ndv_mode_textured.png) | ![One colour per polygon](media/ndv_mode_solid.png) | ![One colour per part](media/ndv_mode_sub.png) |
| **Colour per material** | **Wireframe** | **Colour per joint** |
| ![One colour per material](media/ndv_mode_material.png) | ![Wireframe](media/ndv_mode_wire.png) | ![One colour per joint](media/ndv_mode_joint.png) |

### Overlays

**Overlay** (`y`) draws one of these over the model:

| Parts and joints | Vhots |
|---|---|
| ![Part names and joint axes](media/ndv_overlay_parts.png) | ![A vhot in the lantern](media/ndv_overlay_vhots.png) |
| **Normals** (of the corners, as the file has them) | **Bounds** (box and radius sphere) |
| ![Corner normals on the vase](media/ndv_overlay_normals.png) | ![Bounding box and sphere](media/ndv_overlay_bounds.png) |

The names keep clear of each other. In a narrow window they are shortened to number and name.

### Warnings

- **FILE CUT OFF:** the file is shorter than its header says. Parts of the model are missing. Export or copy it again.
- **TOO LARGE:** polygons or nodes start after byte 65535 of their part of the file, where the game cannot reach them.
  Reduce polygons. *Engine limit: N% used* under MODEL shows how close you are.
- **More than 64 corners:** DromEd crashed on a polygon with 128 corners; 64 worked. Split such faces.
- A texture that is missing or cannot be read.
- Other faults of the file, such as polygons that are in no node.

![A file that was cut off](media/ndv_cut_off.png)

Only the newest error message is shown, with "(and N more)". Its `x` or `esc` dismisses all error messages.

## Parts and joints

A model is made of parts (sub-objects). Each part has a number, starting at 0. A moving part also has a **joint id**.
Several parts can have the same joint id. They belong to the same joint and move together.

Open **PARTS** to see which is which. Each row shows the part number, its name, `joint N` (moving parts only) and how it
moves. In the [add-on](README.md#moving-parts), `@s01door` is joint 1.

**DromEd counts from 1:** its *Joint 2* moves joint 1 of the file. PARTS shows both numbers, for example `joint 1` and
*DromEd: Joint 2*. DromEd has *Joint 1* to *Joint 6*. A moving part with joint -1, or with joint 6 or more, cannot be moved there.

- Move the mouse over a row: that part gets a yellow outline and the rest is dimmed. Click to keep it. Click again to stop.
- Do the same on `joint N`: all parts with that joint id are highlighted.
- A **HIGHLIGHT** button over the model also stops it.

The first picture highlights one part, part 2 of the [doors example](README.md#examples). The second shows a changed
copy of the doors, made for this picture, in which both leaves are on joint 1.

![Part 2 highlighted](media/ndv_highlight_part.png)

![Both leaves highlighted by joint 1](media/ndv_highlight_joint.png)

**Show: Colour per joint** (`m`) gives all parts with the same joint id the same colour. Fixed parts are grey. The
colours in PARTS and in the overlay names change with it. With the overlay *Parts and joints* you also see each part's
number and name on the model.

| The doors: joints 1 and 2 | The changed copy: both on joint 1 |
|---|---|
| ![Two colours for two joints](media/ndv_joints_own.png) | ![Both leaves one colour, swinging](media/ndv_joints_shared.gif) |

### Moving them

Set **Joints** (`x`) to *Model's range* and the moving parts swing between the limits stored in the file. *Test range*
uses a fixed range instead. **Hold** (`X`) stops them. Hold does nothing while Joints is *Off*.

NDV swings **all** moving parts at once, each through its own range. So the motion does not tell you which parts
share a joint. Use the colours or `joint N` for that.

![The doors swinging while the model turns a little](media/ndv_doors.gif)

## Textures

The `.bin` holds only the names of its textures. NDV looks for a file of that name in the folders `txt16` and
`txt` beside the model, then in the model's own folder. In one folder it takes the first of `dds`, `png`, `tga`, `bmp`,
`pcx`, `gif`, `jpg`, `jpeg`. The extension in the material name does not matter: `wood.png` also finds `WOOD.dds`.

Far away, a texture is drawn from smaller copies of it (mipmaps), as far as we know the way the game does it. A `.dds`
brings its own copies, so a DXT `.dds` without any stays grainy. `no_mipmap` in a `.mtl` switches them off
([details](../dev/ndv.md#known-limits)).

A missing or unreadable texture is painted as a magenta checker, and the panel warns:

| One texture missing | All found |
|---|---|
| ![Checker pattern and a warning](media/ndv_textures_missing.png) | ![All three textures](media/ndv_textures_found.png) |

- When you open a model in the window, a file dialog asks for a missing texture. Its title names the model and the texture,
  and the file name is filled in (some Linux dialogs show only the title). Another format with the same name is fine too.
  The other missing ones are then also looked up in the folder you chose, and so are the textures of every model you
  open later, until you close the program. *Cancel* leaves out only the texture asked for: it gets the
  placeholder, and the next missing one is asked for.
- Press `t` to get to **TEXTURES**. Click a row to choose another file, or drop a picture onto the row. While
  you drag a file over the window, a border shows where it would go. Right click goes back to the automatic
  search. This changes no file. It lasts until you close the model.
- Put the mouse on a row to see where the material is used on the model, and the whole path of the file in use. Shift+click
  keeps the highlight, again to stop.

![The iron of the chest highlighted](media/ndv_highlight_slot.png)

## NewDark material maps (experimental)

NewDark 1.29 can draw bumps, highlights and glow from a [material file](materials.md) `name.mtl` beside the texture.
Switch on **NewDark rendering** (`n`) to see them on the model. NDV has its own shader for this. **It has not been compared with the
game.** Use it to check that the files and maps are found and do roughly what you meant.

| Rendering off | Rendering on | Channel *normal* |
|---|---|---|
| ![The chest without maps](media/ndv_maps_off.png) | ![The chest with maps](media/ndv_maps_on.png) | ![The chest showing its normals as colours](media/ndv_maps_normal.png) |

Under each texture the panel shows the `.mtl`, its maps and the values in it, also while the rendering is off. Click the file name for another `.mtl`, or
drop one onto the row. Click a map line for another map, or drop a picture onto that line. Like a changed texture, this
lasts until you close the model; only [edit mode](#edit-mode) writes a map into the `.mtl`. Right click the file name or a map line to go back to the automatic one. If there are unsaved
changes, NDV asks first.

Two buttons stand at the right of a `.mtl` line:

- **edit** opens the [material builder](#material-builder) inside NDV.
- The **arrow** opens the file in the program you use for `.mtl` files. If you have none, Windows asks which one to take.
  Save there, then press `F5` in NDV.

![Material rows with maps and values](media/ndv_material.png)

- **Drawn:** normal and specular maps, the `shader` lines for strength, gloss, glow, diffuse and height, `tile_factor`,
  `force_opaque`, and reflections (`shader environment`, also the older `env_map`), see [below](#reflections).
- **Always used**, also with NewDark rendering off: `force_alpha_key` and `force_full_alpha`.
- **Only read, with a note:** other material layers (`render_pass` and others) and lines
  NDV does not know.
- **Channel** (`f2`) shows one input alone. **Green points up** (`f3`) flips the green direction of the normal map. Try it
  if bumps look like dents. Both are in the panel with *Adv* on.

### Reflections

The game reflects the real place around the object, a map of the mission, or a picture that the `.mtl` names. NDV has no mission. If the
`.mtl` names no picture, it reflects the **Surroundings**, the row under the list of textures:

- **plain sky (stand-in)**: a built-in sky and floor.
- **found in envmaps**: the only picture in a folder `tex\envmaps` beside the model or up to three folders above it. If
  there are several, NDV takes none.
- **chosen**: click the row, or drop a picture onto it, for example the environment map of your mission. Right click goes back to the
  automatic one. On the command line it is `--env FILE`.

A cube map (`dds`) is drawn with all six sides, for `env_map` as in the game (compared with NewDark 1.27). So is an ordinary
picture: each face shows a part of it, so it breaks at the edges of a round shape. The row **reflection map** of a material names its own picture.

![The iron bands reflect the plain sky](media/ndv_reflection.png)

The exact list is on the [developer page](../dev/ndv.md#material-files-mtl).

## Material builder

The builder writes `.mtl` files for you. It knows every line that NewDark's documents describe, what each value means and
which values are allowed.

![The builder beside the model](media/ndv_builder.png)

### Open and close

- Click **edit** at the right of a texture's `.mtl` line.
- A texture without a `.mtl` shows *no .mtl* there in edit mode, with *Adv* on, or while NewDark rendering is on. Its
  **edit** starts a new file beside the texture. Nothing is written until you save.
- The texture needs a picture file. A file that is not UTF-8, is 1 MB or more, or has more than 2000 lines is not opened.
  Edit such a file with the **arrow** chip, in your own editor.

Opening the builder switches NewDark rendering on. **close** or `esc` goes back to the panel; so do `t`, `F4`, `F6` and
another model. Unsaved changes stay until you save or discard them.

### Choose the renderer

NewDark 1.29 can draw with its new renderer (HWTL) or without it, and one file can serve both. The three parts at the top
show the lines of one kind, with their number:

| Part | Read by | Use it for |
|---|---|---|
| *All* | every renderer | general settings, such as `force_opaque` or `tile_factor` |
| *HWTL* | only the new renderer (inside `.ifdef HWTL`) | `shader` lines: bumps, highlights, reflections, glow |
| *Without HWTL* | only the older renderers (its `.else`) | material layers: `env_map`, `illum_map`, `render_pass` |

The model shows the part you are in. A missing `.ifdef HWTL` block is made when you add a line. A line under another
condition, such as `.ifdef DX6`, says so; NDV takes it as not set.

![The part Without HWTL after "reflecting metal", with unsaved changes](media/ndv_builder_parts.png)

NewDark does not support layers and `shader` lines for the same renderer. If a file mixes them, the builder says so, and
**Split by renderer** moves the `shader` lines into the HWTL part and the layers into the other one.

![A file that mixes both kinds, with the offer to split it](media/ndv_builder_mix.png)

### Start or add

**Start from** adds a set of lines. A line the part already has is left out.

| Set | HWTL | Without HWTL |
|---|---|---|
| **bumps and highlights** | normal map, `shader normal`, `specular`, `gloss` | nothing |
| **reflecting metal** | `shader specular`, `gloss`, `environment` | `env_map` with the mission's map |
| **glow** | specular map, `shader illumination` | `illum_map` |

![A new file: nothing in it yet, with the add button and the three sets](media/ndv_builder_new.png)

**+ add a line** lists what fits the part, each with a short explanation. The line at the bottom of the window shows what
would be written. A line that may stand only once leaves the list when it is there. A new line has starting values. A new
picture line names a file after the texture, for example `oak_n`; the builder says if there is no such file. A first
normal map also gets `shader normal 1`, or it would do nothing.

![The add list of the HWTL part](media/ndv_builder_add.png)

| Group | Lines |
|---|---|
| General | `include`, `tile_factor`, `force_opaque`, `force_full_alpha`, `force_alpha_key`, `force_local_pal`, `edge_padding`, `no_mipmap`, `uv_clamp`, `render_material_only`, `legacy_chroma_key`, `chroma_key_to_alpha`, `ani_rate`, `ani_frames`, `ani_mode`, `force_ani_settings` |
| Older layers | `env_map`, `illum_map`, `render_pass` |
| HWTL | `shader` + `normal`, `height`, `specular`, `gloss`, `environment`, `illumination`, `diffuse`, `water`, `use_location_envtex`; `shader map` + `normal`, `specular`, `environment` |
| Inside a `render_pass` | `texture` (one picture or an animation), `blend`, `shaded`, `alpha`, `rgb`, `replace_alpha`, `uv_source`, `uv_clamp`, `use_location_envtex`, `uv_mod` (scale, offset, rotate, scroll, spin, pivot, waves), `rgb func`, `alpha func`, `ani_rate`, `ani_mode`, `mipmap_bias` |

`terrain_scale` is not offered: an object does not use it.

### Layers

A `render_pass` is a block. Its lines stand indented under it, and **+ add to this layer** lists what may go inside.
`^` and `v` move a layer (`env_map`, `illum_map`, `render_pass`) above or below the next one. `x` removes a line; on a
`render_pass` it removes the whole block.

![A render_pass with its lines, and a value that is wrong](media/ndv_builder_layer.png)

### Set the values

- **Numbers:** `<` and `>` change one step, with Shift a fifth of a step. Click the number to type one. Enter or a click
  elsewhere sets it, Esc drops it. Leaving an optional value empty removes it.
- **On / off and words:** click the box, or step through the words with `<` and `>`.
- **Pictures:** click the name to type it, click **pick** to choose a file, or drop a picture onto the row. You see it
  small. Under it stands the file found, *no file found*, or *given by the game* for `$TEXTURE` and `$LIGHTMAP`. An
  animation has **+ frame** and **- last frame**.
- **undo** (`ctrl+z`) takes back one change after the other, up to the last save or `F5`, or to where you opened the
  builder.

`<` and `>` stop at a usual range. A typed value may lie outside it. The usual ranges of the HWTL lines:

| Line | Values |
|---|---|
| `shader normal` | strength 0 to 1 |
| `shader height` | scale -1 to 1 (1 = one game unit), centre 0 to 1 |
| `shader specular` | intensity, factor, metal: 0 to 1 |
| `shader gloss` | intensity, factor: 0 to 1 |
| `shader environment` | intensity, factor, incidence, blur: 0 to 1 |
| `shader illumination` | intensity, factor: 0 to 1 |
| `shader diffuse` | intensity 0 to 2, factor 0 to 1 |

### The boxes under a map

A map packs several things into the colour channels of one picture. The builder shows each thing alone, as grey.

- **Normal map, two boxes:** *RGB normal* is one box, because red, green and blue together are one direction, the bumps.
  *A height* is the alpha channel, used by `shader height`. *A: none* with an empty box means that the picture has no
  alpha, or a fully opaque one: it has no height.
- **Specular map, four boxes:** each channel is a grey map of its own. *R strength* belongs to `shader specular`,
  *G gloss* to `shader gloss`, *B reflect* to `shader environment`, *A glow* to `shader illumination`.

The specular map only scales the numbers of its `shader` lines, and only as much as the line's *tex factor* says. With
factor 1, white means the full number and black means nothing. With factor 0, the channel is not used. A white box
means that this channel lowers the number nowhere. It does not switch anything on: without its `shader` line, the number
is 0.

![The specular map of the rune: only the alpha channel, the glow, has a pattern](media/ndv_builder_channels.png)

### Read the file

The lower part shows the text as it will be saved. Lines with a problem are orange, with the reason under them: for
example an unknown word, a missing or wrong value, a line set twice, or a missing file or `}`. Lines of other parts are
grey. Click a line to go to its settings.

### Save

**Save…** (`ctrl+s`) and **Discard…** are those of [edit mode](#edit-mode): you see every change first, and the old file
stays as `.bak` (`.bak1`, ...). Textures that share a `.mtl` change together.

A picture picked or dropped from another folder is copied beside the `.mtl` by Save; one in `tex\envmaps` stays where it
is. NewDark's formats are accepted (png, dds, tga, bmp, pcx, gif; a cube map only as `dds`). A name with spaces is
refused, and so is one that another picture beside the `.mtl` already has.

### Good to know

- Comments and lines the builder does not know stay as they are.
- Some lines cannot be shown on the model, among them `render_pass`, `illum_map`, `shader water` and animations. The
  builder says so at each.
- "No problems found" means that the file follows NewDark's documents. It has **not** been checked in the game.

## Edit mode

**Edit** (`f6`) can change three things:

- **Rename** a texture inside the `.bin`: at most 16 characters with the extension, plain ASCII, no spaces. The field takes no more than 16
  and counts them as you type. Only the name changes. No picture file is renamed. NDV then looks for the texture under the new name.
- **Tune the numbers of a `.mtl`** with `<` and `>` (steps of 0.05, with Shift 0.01). The list shows only with
  *Adv* on (`f7`); the [material builder](#material-builder) has the same numbers. Switch NewDark
  rendering on to see the effect. A texture without a `.mtl` gets a new one when you save.
- **Give a `.mtl` another normal, specular or reflection map:** click the map line or drop a picture onto it. Saving writes the name
  into the `.mtl` and copies a picture from another folder beside it. NDV refuses names with spaces, `jpg` files, and
  a name that another picture beside the `.mtl` already has. A first map also gets strength 1, or it would do nothing.
  A reflection map must be a cube map (`dds`). A `.mtl` with only older layers (`env_map`, `render_pass`) has no
  numbers here: use the [material builder](#material-builder) for it.

![Edit mode with Adv on: the values of the chest](media/ndv_edit.png)

The picture shows your changes at once, but no file is written while you try things out. The bar at the bottom of the
panel counts the changes. **Save…** (`ctrl+s`) opens a box that lists every change and the files, and waits for your
answer. **Discard…** lists them too and, after your answer, reads the files again. For a renamed texture you choose between a new `.bin` and
overwriting the old one. A file that is overwritten is first copied to `.bak` (`.bak1`, `.bak2`, ...). A file that somebody
else changed in the meantime is not overwritten. Closing with unsaved changes asks first.

A `.mtl` edited here counts as changed by hand for the Blender add-on: its export
[does not replace it unless you tell it to](materials.md#files-already-there) ([details](../dev/material-files.md)).

## Pictures and clips by command line

NDV can write a picture or a turning clip and end. It asks no questions then, and on Windows its window opens behind the others.

```bash
# one picture from a fixed side
NewDarkViewer --heading 25 --pitch -20 --shot front.png chest.bin
# the window with its panel, one colour per joint
NewDarkViewer --ui --mode joint --shot joints.png doors.bin
# outline all parts of joint 1 (or one part: part=2, or one material: slot=1), with the list
NewDarkViewer --ui --highlight joint=1 --shot joint1.png doors.bin
# once round, nodding 20 degrees to show top and underside
NewDarkViewer --tilt 20 --turntable turn.gif chest.bin
# left and right by 30 degrees while the joints move
NewDarkViewer --joints file --swing 30 --turntable doors.gif doors.bin
```

In PowerShell add `| Out-Host` to wait for the program. A `.mp4` needs ffmpeg; without it, see the
[developer page](../dev/ndv.md#turntable). `NewDarkViewer --help` lists all options.

## Keys

On Windows and Linux the letter keys are the ones printed on your keyboard: on a German keyboard `y` is the key marked
y. The same goes for `+` and `-` on Windows ([Linux](#linux)). On macOS all are where a US keyboard has them.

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
| `ctrl+s`, `ctrl+z` | save; undo in the material builder |
| `p` | screenshot beside the model; no file is overwritten |
| `F1` | key list |
| `esc` | closes the key list, then dismisses error messages, then the material builder, then quits (asks if there are unsaved changes) |

## Limits

- Not NewDark and not DromEd: no mission lights, no game settings, nothing about how the game loads files.
- One model at a time, without the models the game attaches to it.
- All joints move at once. You cannot move one joint alone.
- The NewDark rendering is experimental, as said above.
- Only the Windows build has been tried by hand.
