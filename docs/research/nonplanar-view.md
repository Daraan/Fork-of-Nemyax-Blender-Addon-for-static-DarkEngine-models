# Round 1 of the non-planar probes in View.exe

Date: 2026-12-25. Branch `research/viewer`. Files: `dark_bin_nonplanar_v2.zip`. Probes and plan:
[nonplanar.md](nonplanar.md). The program: [viewer.md](viewer.md).

**Every result here is about View.exe (1998) only. It is not NewDark, and nothing here says what NewDark does.**

## 1. Summary

| Probe | Question | Verdict, View.exe only |
|---|---|---|
| `np_cull` | what hides a back face | **both tests**: stored plane and corner order |
| `np_fan` | which diagonal a folded quad gets | the one through the **first stored corner**, except in the default texture mode |
| `np_crown` | centre of the fan | **first stored corner** (piece 1), except in the default texture mode: no piece is right |
| `np_crown`, extra step | concave shape cut by the screen edge | **breaks**, also up close |
| `np_fold` | hidden as a whole or by triangle | both: as a whole by the stored plane, then triangle by triangle |
| `np_ngon*` | corner limit | **32 after cutting**. The 32-corner disc crashes when the screen edge cuts off exactly one corner |

Two findings that the probe list does not ask about:

- The screen edge also breaks **folded** pieces with a **convex** outline (section 5).
- The corner limit counts the corners that the screen edge adds (section 7).

## 2. Modes

| Mode | Keys | How it fills a polygon |
|---|---|---|
| textured, perspective | start mode | as one convex outline, no fan |
| textured, linear | `[` | triangle fan |
| textured, full bright | `7` | outlines as in the start mode |
| solid, lit or full bright | `m` once | triangle fan; `7` changes nothing |
| wireframe | `m` twice | outline only |
| fourth step of `m` | `m` three times | same picture as wireframe |

- All modes above were run on all seven files. Linear and solid always gave the same outline.
- Lighting changes the brightness only, never the shape.
- **Not run:** the Direct3D modes (`-dd3d`, `:display d3d`, `:display zd3d`). They always take over the whole
  screen (read in the program). Also read there, not seen: a fan from the first corner. What hides back faces
  there is open.

Method: whole files first. Then each piece alone, with the same camera as its control piece, and the
differing pixels counted. "Same" below means 0 differing pixels in the outline.

## 3. np_cull: back faces

Sheet `np_view_cull.png`. Rows: textured, solid, wireframe. Columns: front high, back high, front low.

| Rule | Front, high | Back, high | Front, low |
|---|---|---|---|
| expected: stored plane | 1 3 4 | 2 4 | 1 3 |
| expected: corner order | 1 2 4 | 3 | 1 2 4 |
| expected: both | 1 4 | nothing | 1 |
| expected: none | 1 2 3 4 | 1 2 3 4 | 1 2 3 4 |
| **seen: all filled modes** | **1 4** | **nothing** | **1** |
| **seen: wireframe** | **1 3 4** | **2 4** | **1 3** |

- **Verdict (View.exe only): both.** Wireframe shows the stored-plane test alone. Filling adds the corner-order test.

## 4. np_fan and np_crown: the fan

Sheet `np_view_fan.png`. Rows 1 to 4: start mode, pieces 1, 2, 3 (roof), 4 (gutter). Rows 5 to 8: the same in linear mode.

| Expected | Meaning |
|---|---|
| 1 like 3, 2 like 4 | diagonal through the first stored corner |
| 1 like 4, 2 like 3 | the other diagonal |
| 1 and 2 the same | the program picks the diagonal |

- **Linear and solid:** 1 is the same as 3, and 2 the same as 4, in all 5 views. In linear mode the texture is the
  same too, to the pixel: it bends along the fold.
- **Start mode:** 1 and 2 match neither control. From the side they show gaps and missing parts.
- From above all pieces have the same outline, in every mode.
- **Verdict (View.exe only): first stored corner** in linear and solid. The start mode cannot tell: it uses no fan.

Sheet `np_view_crown.png`. Rows: control, pieces 1 to 6. Columns: start mode, linear, solid.

- **Expected:** piece 1 right = first corner, piece 6 = last corner, 2 to 5 = another corner, all = real
  triangulation, none = no simple fan.
- **Linear and solid:** only piece 1 is the same as the control. 2, 4 and 6 are a full triangle, 3 and 5 are lopsided.
- **Start mode:** no piece is right, not even piece 1.
- **Verdict (View.exe only): fan from the first stored corner**, as KCTools does it. Concave outlines are not safe,
  because the start mode breaks them.

## 5. Cut by the screen edge (np_crown, extra step)

Sheet `np_view_screen_edge.png`, linear mode. Row 1: crown control. Row 2: crown piece 1. Columns: cut left, right,
top, camera close. Row 3: controls. Row 4: merged pieces. Columns: `np_fold` piece 2 not cut, cut at the bottom,
cut further, `np_fan` piece 1 cut left.

- **Expected:** shape stays = concave outlines allowed. Shape breaks = convex only.
- **Crown piece 1:** cut left or at the bottom, it stays right. Cut right or at the top, or with the camera close, it
  breaks: spikes get filled.
- **Folded quads with a convex outline break too.** The cut polygon starts at another corner, so the fold runs
  along another line. The outline jumps while the object moves across the edge.
- Flat convex polygons are safe: any fan of them gives the same shape.
- **Verdict (View.exe only): shape breaks.** Convex is not enough. Only flat *and* convex is safe at the edge.
- The probes are folded by 71° (`np_fan`) and 80° (`np_fold`). At small angles the jump is smaller. We did not measure it.

## 6. np_fold: a strongly folded face

Sheet `np_view_fold.png`. Rows 1 to 3: start mode, control, pieces 2, 3. Rows 4 to 6: linear. Columns: 0°, 70°, 85°, 100°.

- **Expected at 70°:** piece 2 like the control = first corner. Piece 3 = last corner.
- **Seen, linear and solid:** piece 2 is the same as the control from 0° to 85°. Piece 3 is not, except at 0°.
- **Expected at 100°:** near half still visible = hidden triangle by triangle. Gone = hidden by the stored plane.
- **Seen, all modes:** pieces 2 and 3 are gone at 95°, 100° and 120°. The control still shows its near half.
- The corner-order test works per triangle. `np_fan` shows it: from the side, one half of piece 1 faces away and
  would stick out past the other. It is not drawn, exactly as in the control.
- **Verdict (View.exe only): confirms `np_cull`.** One plane hides the whole polygon, then each triangle is tested.

For the error estimate in `nonplanar.md`: with both tests, a part seen from behind is never painted. Only the other
error is left: a part goes missing when the eye is behind the stored plane.

## 7. np_ngon: number of corners

Sheet `np_view_ngon.png`. Rows: start mode, linear, solid.

| Corners | Filled modes | Wireframe |
|---|---|---|
| 8, 16, 32 (`np_ngon`) | round and complete | complete |
| 64 (`np_ngon64`) | crash | complete |
| 128 (`np_ngon128`) | crash | crash |

- A screen edge that cuts off exactly one corner puts two in its place: one more than before. A deeper cut removes
  more corners and does no harm, so the crash comes and goes with the position. We made more discs and cut them so:

| Disc | Not cut | One corner cut off | Two corners, by two edges |
|---|---|---|---|
| 30 corners | fine | fine | fine |
| 31 corners | fine | fine | **crash** (33 corners) |
| 32 corners | fine | **crash** (33 corners) | not run |

- **Verdict (View.exe only): 32 corners after cutting.** Four edges and the near plane can add five, so 27 would be
  the safe number here (calculated, not tested).

## 8. What is left for DromEd

All of round 1 is still open for NewDark. But the run can be shorter:

| Order | Look at | Why it matters | Time saved |
|---|---|---|---|
| 1 | `np_cull`, **front high only** | back-face rule: decides the angle limit | one view is enough, each rule gives another answer: 1 3 4, 1 2 4, 1 4, or all |
| 2 | `np_crown` from the front | fan centre: a wrong one breaks every merged face | |
| 3 | `np_crown`, the right piece pushed over **all four** screen edges, then very close | concave and folded faces at the edge | only right and top failed here, so one edge is not enough |
| 4 | `np_ngon`, the 32-corner disc moved slowly over a screen edge | corner limit | **save first: it may crash.** Load `np_ngon64` and `128` only if this works |

Can be skipped at first:

- `np_fan`: only needed if in `np_crown` no piece or every piece is right.
- `np_fold`: only needed if `np_cull` says "corner order". Then view b) tells whether it works per triangle.

Matters most: 1 and 2. They set the two constants the whole plan depends on. Then 3: it can rule out folded faces
that look right everywhere else.

View.exe shows two answers to the same question in two of its own modes. So NewDark may differ between its
renderers as well. If there are two, look at 1 to 3 in both.

## 9. Not checked

- Direct3D modes (full screen). By hand: `View.exe -dd3d FILE.bin`.
- Rounds 2 and 3.
- How large the jump at the screen edge is for merges of 12° or 25°.
