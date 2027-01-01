# Dark Engine Static Model: import and export for Blender

A Blender extension that reads and writes Thief / DromEd object models (`.bin`). It needs Blender 4.2 or newer; 4.5 LTS is recommended. Release zips have the BSP core for Windows, Linux x64 and macOS arm64; only Windows is tried by hand.

- **[User guide](docs/guide/README.md)**: install, import, export, examples and videos
- **[NewDarkViewer](docs/guide/ndv.md)** (NDV): see sorting mistakes of a `.bin` before DromEd does
- Downloads are under *Releases* on GitHub: [check that yours was built from this code](docs/guide/README.md#verify-your-download)
- [Developer guide](docs/dev/README.md): how it works, how to build and test it

What it adds to nemyax's exporter: a real BSP tree, so that faces are drawn in the right order from every side (checked with our own tools, only partly in DromEd); more than six moving parts; and an importer that joins the cut faces again.

Based on nemyax's *Dark Engine model importer-exporter* 0.4.20161124 ([original source](https://sourceforge.net/p/blenderbitsbobs/wiki/Dark%20Engine%20model%20importer-exporter/)). The old single-file add-on `io_scene_dark_bin.py` is still in this folder for comparison.
