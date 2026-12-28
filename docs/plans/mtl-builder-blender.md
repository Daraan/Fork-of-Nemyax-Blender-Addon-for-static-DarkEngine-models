# The material builder in Blender

Plan of 2026-12-28. Goal: users build a NewDark `.mtl` in Blender, with and without HWTL, as in
[Viewer2](../guide/viewer2.md#material-builder). It is saved by the exporters or as a plain file, and Blender's
viewport shows it.

## What is there

| Piece | Today |
|---|---|
| `tools/viewer2/src/matdoc.rs`, `mtl.rs` | Table of every parameter, a `.mtl` as lines that keep their bytes, edits, checks per line, starting points. No window. |
| `tools/viewer2/src/builder.rs` | Viewer2's panel over it. macroquad only. |
| `addon/dark_bin/material_files.py` | `.mtl` and maps **from the nodes**; asks before it replaces a file that is not ours |
| `addon/dark_bin/material_import.py` | nodes **from a `.mtl`**, only during a `.bin` import; lines Blender has no place for are kept or lost |
| `core` (wheel `darkbsp`) | Rust, already inside the extension's zip |

Missing: any way to see or edit the `.mtl` itself in Blender, the older layers, and lines without a node.

## Decisions

### 1. One rule book: the Rust code moves into a crate of its own

`matdoc.rs` and `mtl.rs` move to `core/crates/newdark-mtl` (no dependencies). Viewer2 and the add-on's native module
both use it, so table, checks, edits and presets are the same code. `darkbsp.mtl` is the thin Python side (JSON for what
is read, text in and text out for edits).

- Against a Python port: 800 lines of rules twice, which drift apart.
- Against a shared JSON table: shares the table, but not scan, edits and checks, where the mistakes are.
- Cost: the builder needs the native core, as the BSP tree does. With the stub the panel says so; the `.mtl` can still
  be edited as text. Two small rules that are in `builder.rs` today (a word in a list of pictures; a first normal map
  gets `shader normal 1`) move into the crate too.

### 2. The text is the truth, and it is a Blender Text

A material points to a Text data-block (`Material.dark_mtl_text`). So it is in the `.blend`, Undo works, the Text Editor
can edit it, and two materials can share one.

- **No text (as today):** the exporters write the `.mtl` from the nodes.
- **With a text:** the text decides. The nodes only give the maps that the text names (`<texture>_n`, `<texture>_s`).
  *Alpha in .mtl* is then a line of the text, and its menu is grey.

There is always exactly one owner, and unlinking the text goes back to the nodes.

**Text and file.** A `.mtl` is read as UTF-8 (else refused, as in Viewer2). Byte order mark and our two header lines are
taken off, CRLF becomes LF and is remembered. Writing puts the header on again, in UTF-8, with the file's own line ends.

**A built file is precious.** Its header has a mark of its own ("built"). An export from nodes, or from another text,
treats such a file as `FOREIGN` and asks. The text knows the checksum of the file it was opened from or last
wrote: that file it replaces without a question, the first time (somebody else's file) with a `.bak1`.

**Home folder.** Blender does not know where a material belongs. The text keeps the path it was opened from or saved to;
else the folder of the Base Color image counts. Without either, files are "not checked", not "missing". No
`Text.filepath`: the Text Editor's own Save would write over the original without a backup.

### 3. Where it lives

*Material Properties > Dark BIN > Material file (.mtl)*: the material's other game settings are there. The same panel
is in the Shader Editor's sidebar, tab *Dark BIN*.

```
Material file (.mtl)
 [ oak.mtl          2 v | x ]        data-block selector, with the number of users
 [ All (0) | HWTL (6) | Without HWTL (1) ]
 shader map normal                 x     name: tooltip with help, default and note
   [obj/txt16/oak_n        v][folder]    loaded images, or a file
   (picture) (RGB normal) (A height)
 shader normal                     x
   strength  [====== 1.0 ]
 ! what is wrong with a line, below it
 [+ Add a line v] [Start from v]
 [x] Show in viewport
 [Open in Text Editor] [Save] [Save as]
```

Without a text: *From this material* (what the export would write today), *Empty*, *Open file*, the presets, and for
an imported material its own `.mtl`. A `.mtl` dropped on Blender opens for the active material (file handler).

The controls are RNA properties made from the shared table, with `get`/`set` on the text: real sliders with names,
ranges and tooltips, and nothing to keep in step. Tried in 4.5.18 and 5.3.1: nested groups on a Text, set, undo, redo.
Unknown lines and values that are no number show as the raw line, editable. Lines past 400 are for the Text Editor.
Everything Viewer2's panel does is there: nested `render_pass` lines with their own add list, moving layers, *Split by
renderer*, clearing optional values, conditions, problems of the whole file.

### 4. Both ways between `.mtl` and nodes

- **`.mtl` to viewport:** *Show in viewport* adds a marked part to the node tree: image nodes, one group (*NewDark HWTL*
  or *NewDark layers*) and its own Material Output, which becomes the active one. The user's nodes are not changed;
  off removes the part and gives back the active output. The part follows the tab: *Without HWTL* shows `env_map` and
  `illum_map`. Number changes only set sockets, so a slider stays fluid. Edits sync at once, in the same undo step; a
  timer follows only typing in the Text Editor. The values mean the same as in the importer (gloss = 1 - roughness, and so
  on). Lines Blender does not show say so. It is also in renders; a user output with a target of its own wins in
  that engine, and the panel says so.
- **Nodes to `.mtl`:** *From this material* writes the text from the nodes through `material_files.recipe`.
  *Values from nodes* later sets only the `shader` lines that the nodes give and keeps every other line.

The exporters must not see the preview. One test decides: the `.bin` and the `.mtl` plan are equal with preview on and off,
also for an imported material, a renamed Principled BSDF, and a material without nodes.

### 5. Saving

- *File > Export > Material files*: a material with a text goes through the same plan / make / write, so the question
  before a foreign file is replaced, the backups and the report stay.
- *File > Export > .bin*: new expert option *Built .mtl files*, on. It writes the `.mtl` files **of materials that have
  a text** into `txt16` beside the `.bin`, with the maps that are missing there and can be copied. It never bakes and never
  replaces a map or a file that is not this text's own; a file that stays is a warning. Without texts nothing changes.
- *Save* / *Save as* in the panel: only this text, as a file; an old file that is not ours becomes `.bak1`.
- Pictures chosen from another folder are copied beside the `.mtl` when it is written, never over a file.

## Order

1. Crate `newdark-mtl`, Viewer2 on it: the moved tests run in the core's suite, Viewer2's picture stays the same.
2. Binding and `darkbsp.mtl`, with a plain-Python test.
3. `material_text.py`: text of a material, header, open, pictures, state for the panel. No UI.
4. Exporters: `material_files`, `.bin` option. Tests: built files are safe, maps, no text = as before.
5. `material_builder.py`: properties, panel, operators. Early look in a real window (slider undo, thumbnails).
6. `material_preview.py`: groups, sync, timer.
7. Tests in 4.5.18 and 5.3.1, headless and in a window.
8. Pictures and guide (subagents), developer page. Then a review of everything, and refinement.

## Unsure

- **Does a slider's drag make one undo step?** Headless undo works; the window decides.
- **Speed** with `get` called for each control on each redraw. The parsed state is cached by text.
- **The look:** Blender's Principled BSDF is not NewDark's shader, and neither was compared with the game. The 2D
  reflection layout is Viewer2's guess. DDS cube maps have no node: shown as a plain reflection of the world.
- **Default on** of the `.bin` option: right if a text means "I want this file". To be confirmed by the user.
- **Imports:** an imported material keeps its node way; its file is offered in the panel. Should an import attach the
  text by itself? It would keep every line, but then changed nodes would no longer reach the `.mtl`. Left to the user.
- Nothing is tested in the game.

## Not in this plan

`render_pass` in the viewport, parallax, reading socket changes of the preview back into the text, a `.mtl` for all
materials at once from the panel.

## Review of this plan

An independent review (2026-12-28) found, by running it, that the first version let an export from nodes overwrite a built
file without a question, and that the preview could change the `.bin`. Sections 2, 4 and 5 are the corrected version.
