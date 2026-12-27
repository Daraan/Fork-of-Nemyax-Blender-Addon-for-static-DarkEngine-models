# Viewer2: look at your model before DromEd does

Viewer2 opens a Thief 2 / Dark Engine object model (`.bin`) and paints its polygons in the order the file stores them,
with no depth buffer, as the engine does inside a model. A sorting mistake that Blender never shows is there on the
screen, before you load the model in DromEd. It is our modern version of Looking Glass's View.exe of 1998, with
textures, moving parts, warnings and pictures by command line.

![Viewer2 with the example chest and its side panel](media/viewer2_hero.png)

Viewer2 is **not** NewDark. A picture from it proves nothing about the game: say "seen in Viewer2", and check the model
in DromEd.

**[Video: the chest turning, with NewDark maps on (6 s)](media/viewer2_chest.mp4)**

## Get it and start it

Viewer2 comes as a zip with one program, `viewer2.exe`. Unpack it anywhere; there is nothing to install.
[Verify your download](README.md#verify-your-download) if you took it from a release. Windows may warn you, because the
file is not signed. It can also be [built from the source](../dev/viewer2.md#build).

Then open a model, in any of these ways:

- Drag the `.bin` onto `viewer2.exe`, or right click it and use "Open with".
- Start `viewer2.exe` and drop files on the window, or press **Open** (`ctrl+o`).

Several models open as tabs. `h` or `tab` goes to the next one, `ctrl+w` or the `x` on the tab closes one.

Drag with the mouse to turn the model and use the wheel to zoom. `F1` shows all keys.

## File order: what you are looking at

The engine paints the polygons of a model one after the other. What is painted later covers what is there. The order in
the `.bin` therefore has to be right from every side. A far part painted over a near part is a real fault of the file.

Below is one small test model: a red square in front of a blue one, and on the right a red square behind a glass pane.
The squares got plain colour textures for these pictures.

| Wrong file order | Right file order | Wrong file, depth buffer on |
|---|---|---|
| ![The red square is missing on the left and dimmed on the right](media/viewer2_order_wrong.png) | ![Both red squares in front](media/viewer2_order_right.png) | ![The wrong file looks right](media/viewer2_order_depth.png) |

In the wrong file the near red square is painted first, and the far face covers it. A viewer with a depth buffer, such
as Blender's viewport, looks at distances instead and shows the third picture: the fault is invisible there.

Two checks in the panel help:

- **Depth buffer** (`0`): how the model would look with perfect sorting. If the picture of an opaque model changes when
  you switch it on, the file order is wrong in this view. Glass and other see-through materials also change with it,
  because a depth buffer hides what lies behind them.
- **Reverse paint order** (`r`): paints the polygons backwards. If the picture changes, order matters in this view, so
  the normal order had better be right.

Turn the model all the way round, also from above and below, and open its doors.

## The panel

The side panel has these sections: **MODEL** (name, size, how much of the engine limit is used), **VIEW** (everything
you can switch), **WARNINGS** (only if there are some), **PARTS** and **TEXTURES**. Click a header to open or close a
section. The line at the bottom explains what is under the mouse.

**Panel** (`f4`) steps through three levels:

| Minimal | Normal (at start) | Detail |
|---|---|---|
| ![No panel](media/viewer2_level_minimal.png) | ![The panel](media/viewer2_level_normal.png) | ![The panel with numbers and light settings](media/viewer2_level_detail.png) |

- **Minimal:** the model and the tabs. Warnings become a small button that opens the panel.
- **Normal:** MODEL, VIEW and WARNINGS open.
- **Detail:** all sections open, with numbers of the file, light and background settings.

A setting that is not the usual one, for example *Reverse paint order*, also shows as a coloured button over the model.
Click it to set it back.

**Show** (`m`) changes what the polygons show:

| Textured | Colour per polygon | Colour per part | Colour per material | Wireframe |
|---|---|---|---|---|
| ![Textured](media/viewer2_mode_textured.png) | ![One colour per polygon](media/viewer2_mode_solid.png) | ![One colour per part](media/viewer2_mode_sub.png) | ![One colour per material](media/viewer2_mode_material.png) | ![Wireframe](media/viewer2_mode_wire.png) |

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
- In **TEXTURES** (`t`), click a row to choose another file, or drop a picture onto the row. Right click goes back to
  the automatic search. This lasts until you close the program; no file is changed.

## Moving parts

Set **Joints** (`x`) to *Model's range* and the parts swing between the limits stored in the file; *Test range* uses a
fixed range instead. **Hold** (`X`) stops them. The overlay *Parts and joints* draws the axes, and **PARTS** says for
each part how it moves and where it is now.

![Doors held half open, with joint axes and the parts list](media/viewer2_doors.png)

![The doors swinging while the model turns a little](media/viewer2_doors.gif)

## Overlays

**Overlay** (`y`) draws one of these over the model:

| Parts and joints | Vhots |
|---|---|
| ![Part names and joint axes](media/viewer2_overlay_parts.png) | ![A vhot in the lantern](media/viewer2_overlay_vhots.png) |
| **Normals** (of the corners, as the file has them) | **Bounds** (box and radius sphere) |
| ![Corner normals on the vase](media/viewer2_overlay_normals.png) | ![Bounding box and sphere](media/viewer2_overlay_bounds.png) |

## Warnings

- **TOO LARGE:** the game reaches polygons and nodes only up to a fixed place in the file (byte 65535 of their part of
  it). Anything after that cannot be drawn. Reduce polygons. *Engine limit: N% used* under MODEL shows how close you are.
- A texture that is missing or cannot be read.
- Polygons the engine would never draw, textured polygons without a material record, and broken parts of a file.

## NewDark material maps (experimental)

NewDark 1.29 can draw bumps, highlights and glow from a [material file](materials.md) `name.mtl` beside the texture.
Switch on **NewDark maps** (`n`) to see them. Viewer2 has its own shader for this. **It has not been compared with the
game**, so use it to check that the files and maps are found and roughly do what you meant.

| Maps off | Maps on | Channel *normal* |
|---|---|---|
| ![The chest without maps](media/viewer2_maps_off.png) | ![The chest with maps](media/viewer2_maps_on.png) | ![The chest showing its normals as colours](media/viewer2_maps_normal.png) |

Under each texture the panel shows the `.mtl`, its maps and the values in it. Click the file name for another `.mtl`, or
drop one onto the row.

![Material rows with maps and values](media/viewer2_material.png)

- **Drawn:** normal and specular maps, the `shader` lines for strength, gloss, glow, diffuse and height, `tile_factor`,
  `force_opaque`.
- **Only read, with a note:** reflections (`shader environment`), material layers (`render_pass` and others) and lines
  Viewer2 does not know.
- **Channel** (`f2`, at level *Detail*) shows one input alone. **Green points up** (`f3`) flips the green direction of
  the normal map: try it if bumps look like dents.

The exact list is on the [developer page](../dev/viewer2.md#material-files-mtl).

## Edit mode

**Edit** (`f6`) can change two things:

- **Rename** a texture inside the `.bin`: at most 16 characters with the extension, no spaces. Only the name changes;
  no picture file is renamed. Viewer2 then looks for the texture under the new name.
- **Tune the numbers of a `.mtl`** with `<` and `>` (steps of 0.05, with Shift 0.01). The picture changes at once. NewDark
  maps must be on. A texture without a `.mtl` gets a new one when you save.

![Edit mode with the values of the chest](media/viewer2_edit.png)

Nothing is written while you try things out. When there are changes, **Save…** (`ctrl+s`) appears. It opens a box that
lists the files and waits for your answer. For a renamed texture you choose between a new `.bin` and overwriting the
old one. A file that is overwritten is first copied to `.bak` (`.bak1`, `.bak2`, ...). A file that somebody else changed
in the meantime is not overwritten. Closing with unsaved changes asks first.

A `.mtl` edited here counts as changed by hand for the Blender add-on: its export
[does not replace it unless you tell it to](materials.md#files-already-there) ([details](../dev/material-files.md)).

## Keys

| Key | Does |
|---|---|
| arrows, `i` `k` `j` `l` | turn (`u` `o` bank) |
| `w` `s`, `a` `d`, `q` `e` | move closer and away, sideways, up and down |
| `+` `-`, wheel | zoom |
| `c` | reset the view |
| `m` | what the polygons show |
| `r`, `0` | reverse paint order, depth buffer |
| `x`, `X` | joints, hold |
| `y` | overlay |
| `t` | textures |
| `n` | NewDark maps |
| `f4`, `f6` | panel level, edit mode |
| `p` | screenshot beside the model |
| `F1`, `esc` | all keys, quit |

All keys: `F1`, or the [table for developers](../dev/viewer2.md#keys).

## What it is not

- Not NewDark and not DromEd: no mission lights, no game settings, nothing about how the game loads files.
- It shows one model at a time, without the models the game attaches to it.
- Colour index 0 of `pcx` and `gif` textures is not made transparent.
- The NewDark maps view is experimental, as said above.
- Only the Windows build has been tried by hand.

For scripts, screenshots and turning clips see [the developer page](../dev/viewer2.md#command-line).
