# Results side by side

No picture on this page is from DromEd. Except for the shrub, which shows cuts from the core's result, each is a
**simulation by our order checker's draw rules**, drawn from the exported `.bin` file by
`tools/docs_media/simulate.py`: faces in the order the file gives for that
eye, later over earlier, no depth test. Where there is a second row, magenta marks pixels where a nearer face
was painted before a farther one. Thin lines are the polygons as written, so cuts are visible.

## Unsorted, partial, full

![Lantern in three sorts](media/lantern.png)

*`lantern`.* [Turntable clip (5 s)](media/lantern_orbit.mp4). Unsorted, the glass is painted over the posts
and the lid. *Partial* sorts the glass and the flame but draws all opaque faces before them, so the far
glass covers the near post. *Full* is right.

![Mixed test model in three sorts](media/mixed.png)

*`mixed`, a box with two crossing panes.* *Full* cuts the panes where they cross and where they pass the box.

## The numbers

Exported by the add-on (`export_variants.py`), counted by `order_check --rays` on the written file. *Wrong
pairs*: face pairs that can be drawn in the wrong order from some side. *Views with errors*: of the
checker's fixed eye points, those from which a ray sees a wrong order.

| Model (faces) | Sort | Polygons written | Polygon bytes | Node bytes | Wrong pairs | Views with errors |
|---|---|---|---|---|---|---|
| lantern (48) | Don't sort | 48 | 1776 | 118 | 323 | 64 of 64 |
| | BSP tree, partial | 50 | 1850 | 172 | 337 | 64 of 64 |
| | BSP tree, full | 50 | 1850 | 272 | 0 | 0 |
| mixed (17) | Don't sort | 17 | 629 | 56 | 6 | 34 of 64 |
| | BSP (old exporter's sort) | 27 | 999 | 76 | 46 | 40 of 64 |
| | BSP tree, partial | 18 | 666 | 108 | 9 | 34 of 64 |
| | BSP tree, full | 21 | 777 | 264 | 0 | 0 |
| potted_plant (16) | Don't sort | 16 | 640 | 54 | 48 | 64 of 64 |
| | BSP (old exporter's sort) | 21 | 825 | 64 | 26 | 45 of 64 |
| | BSP tree, full | 20 | 788 | 162 | 0 | 0 |
| twin_doors, shut (74) | Don't sort | 74 | 2738 | 226 | 847 | 192 of 192 |
| | BSP tree, full | 78 | 2886 | 530 | 0 | 0 |
| foliage_cluster (50) | BSP (old exporter's sort) | 374 | 13844 | 770 | 30762 | 57 of 64 |
| | baseline_qbsp | 786 | 29082 | 18094 | 0 | 0 |
| | greedy | 343 | 12691 | 6958 | 0 | 0 |
| | lookahead | 296 | 10952 | 5564 | 0 | 0 |
| | relaxed | 192 | 7104 | 4256 | 1190 | 49 of 64 |
| | relaxed, min part 5 % | 169 | 6253 | 3960 | 1338 | 50 of 64 |

The old sort cuts faces and still writes one fixed list, so it cannot be right from every side. *Full*
usually costs a few polygons and some node bytes.

## Cuts of different strategies

![Shrub with three strategies](media/sp_shrub.png)

*`shrub`, from the core's result.* More of these pictures, with the split planes, are on the
[core page](bsp-core.md).

## Doors: shut pose or whole swing

![Open doors before and after the fix](media/doors.png)

*`twin_doors`, both leaves turned by 0.6 rad, seen from below.* [Clip of the swing (6 s)](media/door_swing.mp4).
Left, a file from before commit `1fb3060`: ordered for the shut pose, so the frame is painted over the open
leaves. The user saw this in DromEd. Right, a file with the fix: ordered for the whole swing. That one has
not been confirmed in DromEd yet.

## Relaxed order

This is what the fallback for models that are too big costs ([when it is used](addon.md#models-that-are-too-big)).
Both models here would fit without it; they were exported relaxed on purpose.

![Foliage strict and relaxed](media/relaxed_foliage.png)

*`foliage_cluster`, 343 polygons strict, 192 relaxed, 169 with min part 5 %.* The eye is the one with the most
wrong pixels that the script found. In a dense bush of one texture the errors are hard to see without the
magenta.

![Tree tiers strict and relaxed](media/relaxed_tiers.png)

*`tree_tiers`, 28 and 27 polygons.* On a simple shape the same errors are easy to see, and the rule saves
almost nothing. That is why it is only a fallback.

## DromEd screenshots still missing

Only the user can take these. When a picture exists, put it into `docs/dev/media/` under the name given,
cropped, without file paths or names in it, and replace the row by the picture. File names for DromEd must
have at most 15 characters, so rename files that `export_variants.py` wrote.

| Placeholder | What to show | Files |
|---|---|---|
| **[missing]** `dromed_lantern.png` | Lantern from slightly above a corner: unsorted, partial, full. Same view as the first picture here | `lantern.unsorted`, `lantern.partial` and `lantern.full` from `export_variants.py`, renamed (the test packages have no unsorted lantern) |
| **[missing]** `dromed_doors.png` | Twin doors half open, from the front and below: before and after the fix | `doors_f` in test package v7e (before) and `doors_f` in `dark_bin_doors_fix.zip` (after) |
| **[missing]** `dromed_door_turn.png` | The same doors with a positive joint value: which way do they turn? If `doors_f` is wrong when open and `doors_bf` is right, the engine turns the other way than the exporter assumes | `doors_f`, `doors_bf` (ordered for both directions) in `dark_bin_doors_fix.zip` |
| **[missing]** `dromed_features.png` | `features` from the +y side: is the flap still drawn over the middle card? | a fresh full export of `tests/models/features.json` |
| **[missing]** `dromed_dtrees.png` | DTrees with the relaxed order, near and far: how visible are the errors? | a full export of DTrees, the fallback runs by itself |
| **[missing]** `dromed_foliage.png` | Foliage strict next to relaxed | `foliage_cluster` greedy, relaxed0 and relaxed5 from `export_variants.py` |
