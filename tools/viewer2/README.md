# Viewer2

A viewer for Thief / Dark Engine static object models (`.bin`). It paints a model in file order with no depth
buffer, so sorting mistakes show. It is not NewDark: check the model in DromEd too.

## Open a model

- Drag the `.bin` onto `viewer2.exe`, or right click it and use "Open with".
- Or run `viewer2 MODEL.bin [MORE.bin ...]`. Several models open as tabs.
- Or start `viewer2.exe` and drop files on the window.

`F5` reads the files again after a new export.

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
- `viewer2 --help` lists the command-line options (screenshots, turntable).
- `viewer2 --version` prints the version and the commit it was built from.
- Guide with pictures: <https://github.com/Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models/blob/main/docs/guide/viewer2.md>

## License

GPL-3.0-or-later
