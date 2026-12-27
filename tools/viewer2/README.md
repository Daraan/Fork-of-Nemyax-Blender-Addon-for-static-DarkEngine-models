# Viewer2

A viewer for Thief / Dark Engine static object models (`.bin`). It paints a model in file order with no depth
buffer, so sorting mistakes show. It is not NewDark: check the model in DromEd too.

## Open a model

- Drag the `.bin` onto `viewer2.exe`, or right click it and use "Open with".
- Or run `viewer2 MODEL.bin [MORE.bin ...]`. Several models open as tabs.
- Or start `viewer2.exe` and drop files on the window.

## Textures

They are searched in `txt16`, then `txt`, then the model's own folder. A dialog asks for a missing one.
Press `t` to see and change them.

## Help

`F1` shows the keys. `viewer2 --help` lists the command-line options (screenshots, turntable).
Full page: <https://github.com/Daraan/Fork-of-Nemyax-Blender-Addon-for-static-DarkEngine-models/blob/main/docs/dev/viewer2.md>

## License

GPL-3.0-or-later
