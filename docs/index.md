# Dark Engine Static Model

A Blender add-on that brings Thief / DromEd object models (`.bin`) into Blender and writes them again. On export it
orders the faces with a BSP tree, so that transparency is drawn correctly.

It builds on nemyax's *Dark Engine model importer-exporter*.

- [User guide](guide/README.md): install, import, export, examples and videos
- [Building models that draw right](guide/modelling.md): fewer cuts, leaves and glass, checks in DromEd
- [Material files](guide/materials.md): normal, glow and specular maps for NewDark
- [Material builder](guide/material-builder.md): write a `.mtl` in Blender, with and without HWTL
- [NewDarkViewer](guide/ndv.md) (NDV): our model viewer; see sorting mistakes, parts and joints of a `.bin`
- [Developer guide](dev/README.md): how the add-on and the BSP core work
- [Design notes](design/core.md) and [format research](research/format.md): background

Licence: GPL-3.0-or-later.
