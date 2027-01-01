# NewDarkViewer

A viewer for Thief / Dark Engine static object models (`.bin`). It paints a model in file order with no depth
buffer, so sorting mistakes show. Despite its name it is not NewDark: check the model in DromEd too.

## Open a model

- Windows: drag the `.bin` onto `NewDarkViewer.exe`, or right click it and use "Open with".
- Or run `NewDarkViewer MODEL.bin [MORE.bin ...]` (Linux and macOS: `./ndv`). Several models open as tabs.
- Or start it and press **Open** (`ctrl+o`), or drop files on the window.

`F5` reads the files again after a new export.

## Linux

The file is for x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12). It needs OpenGL, X11 or XWayland, `libXi`,
`libxkbcommon` and `libwayland-client`, which desktops have. File dialogs need `xdg-desktop-portal` or `zenity`.
Some file managers cannot drop files on the window: use **Open**.
[What else differs](https://github.com/Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models/blob/main/docs/guide/ndv.md#linux)

## Parts and joints

Open **PARTS** to see which part has which number and joint id. Hover a row or its `joint N` to highlight it.
`m` steps to "Colour per joint": parts that share a joint id share a colour.

## Textures

They are searched in `txt16`, then `txt`, then the model's own folder. A dialog asks for a missing one.
Press `t` to see and change them; you can also drop a picture onto a row or a map.

**edit** on a `.mtl` line opens the material builder: every line a NewDark material file can have, explained and shown on
the model. The arrow beside it opens the file in your own editor.

## Help

- `F1` shows the keys.
- `NewDarkViewer --help` lists the command-line options (screenshots, turntable).
- `NewDarkViewer --version` prints the version and the commit it was built from.
- Guide with pictures: <https://github.com/Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models/blob/main/docs/guide/ndv.md>

## License

GPL-3.0-or-later
