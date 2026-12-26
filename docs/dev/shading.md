# Shading: smooth, flat and custom normals

How light falls on a model in the game depends on one direction per face corner, the *light
normal*. The `.bin` file stores it, and the exporter decides what goes in. This page explains how
Blender shows shading, what the exporter writes, and what is not known yet.

## Shading in Blender

Blender computes a normal for every corner of a face. These tools decide it:

| In Blender | Where | What you see |
|---|---|---|
| Shade Flat | Object > Shade Flat (or Face > Shade Flat in Edit Mode) | Each face is evenly lit. Edges between faces are visible |
| Shade Smooth | Object > Shade Smooth | Light runs smoothly across faces. The mesh looks round |
| Mark Sharp | Edit Mode, Edge > Mark Sharp | On a smooth mesh, this edge stays a hard edge |
| Shade Auto Smooth | Object > Shade Auto Smooth | Adds the modifier *Smooth by Angle*: edges sharper than an angle (30° by default) become hard, the rest smooth |
| Custom split normals | Data properties > Normals, Edit Mode tools, the *Normal Edit* or *Weighted Normal* modifiers, or our importer | Each corner gets a direction you set yourself |

None of this changes the shape. Only the light changes.

## What the exporter writes

The export dialog has the option **Shading**:

| Shading | Light in the game |
|---|---|
| Smooth (default) | Everything smooth, as if the whole mesh had *Shade Smooth*. Edges marked sharp (also by *Smooth by Angle*) stay hard |
| Flat | Every face evenly lit, even if Blender shows it smooth |
| From Blender (expert) | Exactly what Blender shows: flat and smooth faces, sharp edges, *Smooth by Angle*, custom normals |

*Smooth* is close to what the old exporter wrote. On the test models the files have the same size
and mostly the same bytes. The differences:

- Edges marked sharp (also by *Smooth by Angle*) now stay hard. The old exporter ignored them.
- With the old *BSP* sort, corners made by a cut get the light of the cut edge, as with the BSP tree,
  so a cut does not change the shading. The old exporter gave them a new average (on `mixed` 16 of 108 corners
  changed, on `nested_glass_boxes` 56 of 104).
- Rounding: a few corners differ by one step of 1/256 (the DTrees tree: 7 of 3114).

Use *From Blender* when you have set up the shading in Blender and want to see it in the game as it is.

A material can use its own shading instead: **Material Properties > Dark BIN > Shading**.

| Material shading | Its faces |
|---|---|
| Follow export option (default) | As the export dialog says |
| Flat | Flat |
| Gouraud | Smooth: across this and the other smooth faces, even if Blender shows them flat. Sharp edges stay hard |
| Phong | The same as Gouraud |
| From Blender | What Blender shows |

Faces of a flat material never smooth their neighbours: the edge between them stays hard.

The settings change only the file. The Blender mesh stays as it is.

## Flat, Gouraud and Phong

These are three ways a renderer lights a face:

- **Flat**: one brightness for the whole face.
- **Gouraud**: brightness at each corner, blended across the face. Fast, but a highlight in the
  middle of a big face can vanish.
- **Phong**: the direction is blended across the face and the light is computed per pixel. Smooth
  highlights, more work.

## What is not proven

- **Gouraud and Phong write the same bytes.** No field of the `.bin` format is known to choose
  between them ([viewer research, section 5](../research/viewer.md)). The names say what you
  intend; the game decides how it draws.
- **Flat in NewDark has not been seen yet.** The file gets one light normal per face, as the
  format allows. Nobody has checked yet in DromEd that the game then lights the face evenly.
- Flat and *From Blender* make the light table bigger. Each face corner may need its own entry, so
  a flat cube needs 24 entries instead of 8. On the test models: `cube_opaque` 779 → 907 bytes,
  `subobjects` 4582 → 5478, the DTrees tree (`dtrees_3b_lod`) 73198 → 82878.

## Imported models

The importer stores the file's light normals as custom normals and sets the materials it creates to
**From Blender**. An export with the default settings writes the same light normals again. Very
rarely a value comes back one step (1/256) off: the file's value is not exactly of length 1, and
Blender keeps a custom normal that is within a fraction of a degree of its own smooth normal as that
smooth normal. On the test files: 4 of 488 corners.

With the import option *Custom normals* off, the mesh is shaded flat and the materials stay on
*Follow export option*: the export dialog then decides.

## For developers

- `export_bin.get_mesh` takes the corner normals of the evaluated mesh (`Mesh.corner_normals`, so modifiers count)
  and `light_normals` overwrites Flat and smooth faces. Cut faces (BSP sorts) get their light normals interpolated
  from the cut edge. A mirrored object (negative scale) has its faces turned so they still face outwards.
- Smooth means: per corner, the angle-weighted average of the face normals around its vertex, across edges
  that are not sharp and have two smooth faces.
- The hidden operator option `vertex_normals` writes the old exporter's vertex normals. The fixture tests use it
  (`tests/blender/cases.py`). Tests: `tests/blender/test_light.py`.
