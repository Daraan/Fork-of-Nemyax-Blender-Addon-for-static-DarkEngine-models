# H: what View.exe tells us

Date: 2026-12-25. Branch `research/viewer`. How to use the program: [dev/viewer.md](../dev/viewer.md).

**Everything here is about View.exe, not NewDark.** Each answer has a label:

- **[seen]**: a picture or a run showed it.
- **[code]**: read in the program, not seen running.
- **[files]**: read in `.bin` files.
- **[guess]**: a conclusion that is not proven.

## 1. Summary

- It runs on Windows 11, and it loads every `.bin` of ours that we tried.
- It has no depth test in its normal display. It walks the node tree exactly as `format.md` describes.
- It repeats all six DromEd verdicts of the user that we compared (section 3).
- It hides back faces by **both** tests: the stored plane and the corner order.
- Triangle fans start at the **first stored corner**. The textured mode it starts in does not
  use a fan at all; after `[` (linear) it does. Details: [nonplanar-view.md](nonplanar-view.md).
- The shader (FLAT, GOURAUD, PHONG) is **not** in the polygon type. It is in the corner normals.
- `trans` in the material is opacity. This agrees with our exporter.
- Side finding: our exporter writes joint number -1 for moving parts without a number (section 8).

## 2. What it is

- "BSP Viewer" by Looking Glass, built 1998-10-15, 32-bit, 868416 bytes, not signed. SHA-256 starts `6BC3FC99`.
- It contains the model library of that time, and a software renderer. A Direct3D 6 display is optional.
- The symbols are still in the file, so its functions could be found by name. No source was used.
- Command line **[seen]**: `View.exe [options] a.bin [b.bin ...]`. `-h` prints the help.
- Other options **[code]**: `-ppal.gif` or `-upal.gif` palette, `-m`, `-dd3d` Direct3D, `-cFILE` command file.
- Commands typed after `:` or read from `view.cfg` **[code]**: load, fov, range, model, display, alpha, sun and others.
- Textures **[seen]**: it looks beside the `.bin` and in the folder named by the variable `RAW`. If one is missing,
  it opens a file dialog. After Cancel it draws a built-in pattern that looks like coloured noise.
- Texture formats **[seen]**: `.pcx` works. `.png` and `.bmp` do not, although the help lists `.bmp`. They give the
  built-in pattern without a question. `.gif`, `.tga`,
  `.tif`, `.lbm` and `.cel` are accepted by **[code]**.
- Versions: 3 and 4 load **[seen]**. Below 3 is rejected **[code]**.

Direct3D was tried later, with the user's permission (section 10).

## 3. Drawing order

- Normal display: painter, no depth test **[seen, code]**. Reversing the order spoils the picture.
- Node rules **[code]**, the same as in `format.md`:
  - raw: polygons in list order.
  - call: polygons before, called subtree, polygons after.
  - split: polygons before, far child, near child, polygons after. "In front" means n·p + d ≥ 0.
- `bottles_f`, `bottles_x` and `cross_f` are right in normal order and wrong in reversed order **[seen]**.
- Five foreign models look right too, one of version 3, four of them with split nodes **[seen]**.
- A display with a depth buffer exists (`zd3d`) **[code]**. We did not run it.

Compared with the user's DromEd verdicts:

| Files | DromEd | View.exe |
|---|---|---|
| `zwrong` / `zright` | wrong / right | the same |
| `feat` v6 / v7 | flap painted over card / right | the same |
| `shrub_u` / `shrub_s` | wrong / right | the same |
| `mixedvg_p` / `mixedvg_f` | wrong / right | the same |
| `banners_p` / `banners_f` | lamp always on top / no complaint | the same: in `_p` a banner covers the nearer post, seen from the post's side |
| `doors_f` v7e | frame painted over the open leaf, seen from below | the same, at 45° and 90° |
| `doors_f`, `doors_bf` from `dark_bin_doors_fix.zip` | no verdict yet | right at 0°, 45° and 90° (`_bf` also at -90°), 4 views each |

## 4. Polygons with more than three corners

- **Back faces [seen]:** `np_cull` shows only the pieces where the stored plane *and* the corner order face the eye.
- **Folded polygons [seen]:** `np_fold` at 100°: the merged polygons vanish as a whole when the stored plane turns away.
- **Fan [seen]:** `np_crown` in solid mode: only piece 1 is right. The fan starts at the first stored corner.
- **Textured mode [seen]:** no piece of `np_crown` is right. The outline is filled as if it were convex.
  After `[` (linear textures) it is a fan like in solid mode.
- **Direct3D [seen]:** `np_cull` hides the same pieces as the software display (front and back view), and
  `np_crown` has the same shapes. So: both tests, and a fan from the first stored corner.
- **Corner limit [seen]:** 32 corners work until the screen edge cuts the polygon: that adds corners.
  Every size we tried from 33 to 128 crashes the filled modes. Wireframe still draws 64.
- **Merged round shapes [seen]:** `np_ball_m` has gaps in its outline in textured mode. `np_cyl_m` looks fine.

For the non-planar plan: this program is one more reason to keep faces planar and convex. It does not
decide what NewDark does.

## 5. Shader

Question: where does a `.bin` store FLAT, GOURAUD or PHONG?

- **[code]** The program only asks whether the type has a light bit (`type & 0x18`). If so, it lights each
  corner by that corner's own normal. If not, the polygon is unlit.
- **[seen]** `0x1B`, `0x13` and `0x0B` look the same. `0x03` is unlit. A ball of type `0x1B` with face normals
  in its corners looks flat.
- **[files]** 441 public fan-mission models have 64941 polygons. All are `0x1B`, except 30 of `0x59` (no texture).
- **[files]** 17 materials there have a face normal in every corner, so they are flat. Their type is still
  `0x1B`. 214 materials are smooth and 149 are partly smooth.
- **[files]** About 20 models came with their source. All use PHONG and have shared corner normals.

Conclusion:

- FLAT is written as face normals in the corners **[guess, strong]**. No source file with FLAT was there to prove it.
- GOURAUD and PHONG share corner normals. We found nothing in the file that tells them apart **[guess]**.
  An importer cannot restore that choice. A flat or smooth guess from the normals is possible.

How the light is computed (2026-12-26):

- **[code]** One directional light, fixed in the world. Corner brightness = ambient + diffuse * max(0, normal . light).
  Both are 0.5 at start. Key `1` moves 0.1 to diffuse, `2` moves it back. No highlights.
- **[seen, code]** The brightness is blended across the face (Gouraud). There are 16 steps from black to the
  texture colour, in a 256-colour palette. So gentle gradients show bands.
- **[seen]** Flat, smooth, sharp-edged and custom normals from Blender all look different
  (`tools/viewer/normals_demo.py`).

Textures and slots (2026-12-26):

- **[code, seen]** A textured face holds a slot number (`data`, u16). View.exe fills its texture table only from
  material records, by each record's slot byte. It reads the table without a check: drawing a face with a slot
  that no record has crashes it (`_r3_use_g2`, read of address 0, called from `_md_render_pgon`). The extra
  material byte after the face's UVs does not matter.
- **[code, seen]** It stops reading texture records at the first record that is not a texture (type byte not 0).
  A texture record behind it is not loaded. Our writer writes type 0 only.
- **[files]** `writer.build_bin` passes a material number that is not in the material list through, without an
  error. `tools/nonplanar/solids.py` gives cylinder and barrel caps material 1, and `merge_report.solid` lists one
  material, so those two solids crash. The add-on export did not produce such a face in any file tried, also not
  for a mesh without a material.
- Not known: what NewDark does with such a face.

## 6. Transparency

- The software display draws glass opaque **[seen]**.
- The Direct3D code uses `trans` as opacity, and blends only if `trans` is above 0 **[code]**. So 0 means
  "not translucent".
- openDarkEngine uses 1 - `trans` instead. The original code supports our exporter.
- `trans` and `illum` are read only from version 4 files, and only when the header flags say so **[code]**.

## 7. Joints

- Rotation turns the part around its local x axis. Slide moves it along that axis **[code; turning also seen]**.
- A positive angle turns by the right-hand rule: with the axis along +x, the top (+z) moves towards -y **[seen]**.
  This is the axis our design assumes. Whether NewDark turns the same way is still open.
- The leaves of `twin_doors` therefore fold down around their lower edge, like a drawbridge. The test model
  has its x axis lying flat. For a normal door the part's own x axis must point up, along the hinge.
- `subjoint_f`: joints 1 to 6 each follow their own value **[seen]**.

## 8. Side finding: joint number -1

- `export_bin.py` writes joint -1 for a moving child without a number in its name. `testmodel.py` does the same.
  The leaves of `twin_doors` and of all `doors_*` files are such children.
- View.exe uses the number as an index without a check. It reads the slot before its table of joint values.
  Both leaves share that slot, and at start it held a leftover value of about 74° **[seen]**. The doors
  therefore look open while joints are off.
- The doors were open in the user's DromEd test too. Either the user opened them, or the cause is the same
  **[guess]**.
- To settle it: export the doors with numbers (`@s01...`, `@s02...`) and look again in DromEd. If they are
  then shut at rest, the exporter should give a number or warn.

## 9. Which DromEd questions it can answer

It can check in advance:

- order mistakes in lists, split nodes, calls and child parts, also with moving joints
- whether the original loader accepts a file
- flat, smooth and unlit shading

It cannot decide for NewDark:

- the back-face rule, the fan start and concave outlines (`np_cull`, `np_fold`, `np_fan`, `np_crown`)
- the corner limit (`np_ngon*`)
- translucency, texture alpha and clipping
- which way a positive joint value turns a door in the game
- anything about NewDark's hardware renderer, including a depth test (what its documents
  say: [newdark-hwtl.md](newdark-hwtl.md))

Its answers to the first two groups are a good first guess, because NewDark comes from the same code base.
The DromEd probes stay necessary.

## 10. Direct3D

Run on 2026-12-26, then stopped at the user's request: the display takes over the whole screen and interrupts
work. **Not worth repeating.** It gave no new answer, and it is not NewDark's renderer.

- **Start [seen]:** `-dd3d` gives 640x480. It needs about 4 seconds. The desktop came back after every run,
  also after crashes.
- **Resolution [seen]:** a command file with `res 800 600` and then `display d3d 0`, without `-dd3d`, gave
  800x600 in 3 of 4 starts. The fourth stopped with "Failed to load device texture from sysmem texture".
  1024x768 and 1600x1200 crashed or quit. So did the `r` key.
- **Unstable [seen]:** some starts show an "Assertion Failed" box about texture memory. Cancel ignores it.
- **Textures [seen, one file]:** textured mode drew our placeholder textures black. Solid mode works.
- **Screenshot [seen]:** the `P` key writes `viewNNN.pcx`, also in Direct3D.

## 11. Pixel-exact check (run 2026-12-26)

`tools/viewer/check.py` compares solid-mode pictures with its own depth-correct rendering.

- **[code]** In solid mode a polygon's colour comes from the low byte of its record's address.
- **[seen]** In the script's 480x478 crop the projection has focal length 320 and centre 239.5 / 238.5.
  Where the order is right, the rendering matches the viewer up to single edge pixels.
- **[seen]** On closed models with warped polygons, the stored-plane test leaves holes.
- The rendering draws every fan triangle. It does not model the culling by corner order.
- **[seen]** A polygon can have any palette colour, the background's too. So the script takes every view
  with two background colours and counts what changes between them as background.

## 12. Not checked

- In Direct3D: depth buffer (`zd3d`), corner limit, translucency.
- `.cmp` files, slide joints in a picture.
- Drag and drop itself. A start with a full path from another folder worked, which should be the same.
