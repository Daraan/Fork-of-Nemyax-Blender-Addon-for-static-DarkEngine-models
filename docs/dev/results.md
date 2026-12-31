# Results side by side

No picture on this page is from DromEd.

- The shrub picture shows cuts from the core's result.
- All others are simulations by our order checker's draw rules. `tools/docs_media/simulate.py` draws them from
  the exported `.bin` file.

How to read the simulations:

- Faces are painted in the file's order for that eye, later over earlier, without a depth test.
- Thin lines are the edges of the written polygons, so cuts are visible.
- Magenta in the second row marks pixels where a nearer face was painted before a farther one.

## Unsorted, partial, full

![Lantern in three sorts](media/lantern.png)

*`lantern`.* [Turntable clip (5 s)](media/lantern_orbit.mp4).

- Unsorted: the glass is painted over the posts and the lid.
- Partial (*Only see-through faces*): glass and flame are sorted, but all opaque faces come first. The far glass covers the near
  post. The game shows this only on an object with the property Transparency (alpha).
- Full: right.

![Mixed test model in three sorts](media/mixed.png)

*`mixed`, a box with two crossing panes.* *Full* cuts the panes where they cross and where they pass the box.

## The numbers

`export_variants.py` exported the files with the add-on. `order_check --rays` counted the errors in them.

- Wrong pairs: face pairs that can be drawn in the wrong order from some side.
- Views with errors: how many of the checker's fixed eye points see a wrong order.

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
| | relaxed | 173 | 6401 | 3918 | 1004 | 51 of 64 |
| | relaxed, min part 5 % | 121 | 4477 | 2814 | 1582 | 54 of 64 |

- The old sort cuts faces but writes one fixed list. It cannot be right from every side.
- *Full* usually costs a few more polygons and some node bytes.

## Cuts of different strategies

![Shrub with three strategies](media/sp_shrub.png)

*`shrub`, from the core's result.* The [core page](bsp-core.md) has more of these pictures, with split planes.

## Doors: shut pose or whole swing

![Open doors before and after the fix](media/doors.png)

*`twin_doors`, both leaves turned by 0.6 rad, seen from below.* [Clip of the swing (6 s)](media/door_swing.mp4).

- Left: a file from before commit `1fb3060`, ordered for the shut pose. The frame is painted over the open
  leaves. The user saw this in DromEd.
- Right: a file with the fix, ordered for the whole swing. DromEd shows it right, shut and at 40 and 90 degrees (2026-12-29).

## Relaxed order

The [fallback](addon.md#models-that-are-too-big) for models that are too big. Both models here fit without it and were
exported relaxed on purpose.

![Foliage strict and relaxed](media/relaxed_foliage.png)

*`foliage_cluster`: 343 polygons strict, 173 relaxed, 121 with min part 5 %.*

- The script chose the eye with the most wrong pixels it found.
- In a dense bush with one texture the errors are hard to see without the magenta.

![Bottles in a crate strict and relaxed](media/relaxed_bottles.png)

*`bottles_in_crate`: 66 polygons strict, 62 relaxed (no cuts).*

- On a simple shape the errors are easy to see: the bottles are painted over the front rim of the crate.
- 24 face pairs can be drawn in the wrong order. 11 of the checker's 64 views show an error.
- The rule saves only 4 polygons here, so it is only a fallback.

Where no order is right, the core draws [outer faces later](bsp-core.md#list-order-under-the-relaxed-rule).
The gain is small. Wrong rays in the written files, before and after that rule (600 eyes, 64 x 64 rays each,
from [core.md](../design/core.md)). Measured when the rule was built (2026-12-25); later changes of the core are not
in these numbers:

| Model | Seen from outside | Seen from inside the bounding box |
|---|---|---|
| DTrees | 25384 to 24509 | 63548 to 61468 |
| bottles_in_crate | 910 to 891 | 268 to 419 |
| subobjects | 6496 to 4216 | 5477 to 8896 |
| foliage_cluster | 13003 to 13047 | 36868 to 36952 |

The file sizes are the same with and without the rule.

## Order by what is seen

Measured 2026-12-30 with `compare.py`: wrong pixels in %, mean / worst of 44 views. Times on a PC with 4 cores
and other work running. Four models were checked [in DromEd](#in-dromed).

| Model | Overhang, Normal | Fast | Normal | By what is seen | No cuts | Time, Normal / seen |
|---|---|---|---|---|---|---|
| 4aTreeS4 | does not fit | cannot be written | cannot be written | 1.6 / 3.7 | 2.2 / 5.6 | 180 / 16 s |
| 1aLeavesS1 | 5.0 % | 4.1 / 5.6 | 4.1 / 5.4 | 3.5 / 7.1 | 3.7 / 6.8 | 346 / 100 s |
| 2aLeavesS2 | 4.1 % | 3.2 / 4.8 | 3.1 / 4.8 | 2.7 / 6.3 | 3.0 / 5.7 | 359 / 60 s |
| 1bTreeS1 | 3.1 % | 1.0 / 1.5 | 1.1 / 1.6 | 0.9 / 2.7 | 1.4 / 2.8 | 431 / 20 s |
| 4bTreeS4 | 2.6 % | 1.3 / 1.9 | 0.9 / 1.3 | 1.0 / 6.0 | 2.2 / 6.9 | 257 / 20 s |
| house_u | 2.6 % | 2.2 / 4.9 | 1.2 / 2.8 | 1.1 / 6.7 | 6.1 / 15.3 | 49 / 10 s |
| cart_n | 1.4 % | 1.0 / 6.1 | 1.0 / 4.4 | 0.6 / 4.6 | 1.0 / 7.9 | 312 / 13 s |
| 3aTreeS3 | 0.6 % | 0.3 / 0.7 | 0.1 / 0.3 | 0.3 / 1.1 | 1.4 / 2.7 | 149 / 14 s |
| wagon_o | 0.4 % | 0.2 / 1.2 | 0.0 / 0.1 | 0.9 / 3.8 | 4.6 / 25.8 | 100 / 17 s |

- Of 27 models that do not fit in exact order it has less wrong than Normal on 8, and on 18 less than Fast. The worst view is
  mostly worse than with Normal.
- It pays where nothing fits, and for some models with an overhang over 1 %. The overhang alone does not tell which (next table).
- 36 models fit in exact order. There the BSP tree is right and this order is not (chair_ok: 1.9 / 52 %). Do not use it there.
- 1aTreeS1, 2aTreeS2, 2bTreeS2 and 3bTreeS3 are over the limit before any cut. No order helps.

A second set, 2026-12-31: 75 models as the add-on gives them to its core. 11 of them do not fit in exact order. Three exports at once.

| Model | Overhang, Normal | Normal | By what is seen | Time, Normal / seen |
|---|---|---|---|---|
| DLeaves3b | 2.6 % | 1.2 / 2.3 | 1.5 / 6.5 | 282 / 14 s |
| house_l | 2.6 % | 1.2 / 2.8 | 1.1 / 6.7 | 75 / 6 s |
| 4aTree | 2.1 % | 1.3 / 1.9 | 1.8 / 5.4 | 278 / 15 s |
| DCart2 | 1.4 % | 1.3 / 3.9 | 0.5 / 3.8 | 373 / 6 s |
| DCart2_m | 1.1 % | 0.9 / 2.6 | 0.4 / 2.0 | 338 / 6 s |
| the other 6 | under 1 % | 0.0 to 0.2 | 0.3 to 1.0 | 105 to 305 / 1 to 14 s |

- With an overhang over 1 %, built models (cart, house) gain and trees lose. These are only five models.
- house_l without the views from below the ground: 1.15 with Normal, 0.88 with this order.
- After the cuts, 74 % of what is wrong in house_l is between faces that do not cross. In 4aTree it is 42 %.
- Tried without a clear gain (mean of 11 models 0.77 before): each wrong pixel counts once, shared between its faces (0.93), and bad views
  count more (0.87).
- Split planes chosen together with the cuts they need: 0.76 instead of 0.82 on four built models.
- 12 cutting rounds and a smaller least gain (`visible_cut_rounds` 12, `visible_gain` 2) help built models: house_l 0.98, wagon_m 0.70
  instead of 0.97, skelc2 0.26 instead of 0.51. SyrKitFL gets much worse (2.2 instead of 0.3).

So the order is now built both ways and the one with the better estimate is kept (`visible_both`). The tables above are from before that.

| | Before | Both ways |
|---|---|---|
| 11 models that do not fit in exact order, mean / worst view | 0.77 / 4.2 | 0.69 / 3.9 |
| 63 that fit | 0.22 / 3.3 | 0.16 / 2.8 |
| Time, all 74 builds added up | 146 s | 553 s |

- Today's export stays better on 8 of the 11 (their mean with Normal: 0.56).
- Later the same day the search was made faster. All 74 files stayed the same, byte for byte. All builds added up: 365 s instead of 553 s,
  three at once. One export at a time: 4aTree 48 to 11 s, DBush3 21 to 8 s, DCart2 19 to 9 s, house_l 25 to 12 s.
- One model got worse: DWeed9 shows a wrong patch of 35 % in one of 44 views. The estimate does not see it. This model fits in exact order.

### Automatic fallback

Measured 2026-12-31. *Automatic (BSP tree)* builds this order by itself if a model fits only with an overhang over 1 %, or not at all
([the steps](addon.md#models-that-are-too-big)). "Estimated" is `report["rating"]`, wrong pixels in %, mean / worst view. "Measured" is
`compare.py`, as in the tables above. Two exports at once, Normal.

| Model | Quick tree, estimated | Final tree, estimated | By what is seen, estimated | Final tree, measured | By what is seen, measured | Written | Time before / now |
|---|---|---|---|---|---|---|---|
| 4aTreeS4 | does not fit | does not fit | 2.2 / 4.9 | cannot be written | 1.6 / 3.7 | by what is seen | 155 / 26 s |
| DCart2_m | 1.5 / 3.6 | 1.1 / 3.2 | 0.4 / 3.3 | 0.9 / 2.6 | 0.4 / 2.0 | by what is seen | 313 / 69 s |
| DCart2 | 1.6 / 5.1 | 1.5 / 5.1 | 0.6 / 3.3 | 1.3 / 3.9 | 0.5 / 4.2 | by what is seen | 336 / 74 s |
| house_l | 2.5 / 6.2 | 1.3 / 3.8 | 0.8 / 15.5 | 1.2 / 2.8 | 1.0 / 4.7 | overhang | 52 / 61 s, alone |
| 1aLeavesS1 | 4.3 / 8.1 | 4.3 / 8.1 | 3.3 / 9.2 | 4.1 / 5.4 | 3.5 / 7.1 | overhang | 347 / 443 s |
| 2aLeavesS2 | 2.7 / 3.8 | 2.9 / 4.8 | 2.2 / 5.1 | 3.1 / 4.8 | 2.7 / 6.3 | overhang | 362 / 420 s |
| 1bTreeS1 | 1.2 / 1.8 | 1.2 / 1.8 | 0.9 / 2.6 | 1.1 / 1.6 | 0.9 / 2.7 | overhang | 421 / 438 s |
| DLeaves3b | 1.3 / 2.3 | 1.2 / 5.4 | 1.0 / 4.5 | 1.2 / 2.2 | 1.5 / 6.7 | overhang | 233 / 243 s |
| 4bTreeS4 | 1.4 / 2.1 | 1.2 / 1.8 | 1.1 / 3.5 | 0.9 / 1.2 | 1.0 / 6.0 | overhang | 251 / 296 s |
| crown of DLeaves3b with a leaf texture | 0.6 / 0.9 | 0.5 / 1.4 | 0.5 / 1.8 | 0.4 / 0.8 | 0.5 / 2.2 | overhang | 221 / 289 s |
| 4aTree | 1.7 / 2.6 | 1.4 / 2.3 | 1.8 / 7.9 | 1.3 / 1.9 | 1.8 / 5.4 | overhang | 238 / 226 s |

- The three that switch take 169 s together instead of 804 s, because the searched builds are left out. The seven trees that keep the
  overhang take 14 % longer. All files that keep the overhang stay the same, byte for byte.
- The lower estimate alone is not enough: on DLeaves3b and 4bTreeS4 it is lower, but measured the overhang is better. Hence the
  limit of 0.7. Three trees are at 0.76; there the mean is better by what is seen and the worst view is worse.
- Under 1 % overhang (6 models) the exact strategies were always clearly better, so nothing extra is built and nothing changes.
- **The worst view must not be worse** (user decision, 2026-12-31). This decides on one model only, house_l: by what is seen it has fewer
  wrong pixels, but 15.5 % in its worst view, and in DromEd a broken chimney and larger jumps (below). Many small errors
  are less of an issue. A smaller `SEEN_BETTER` would not do: 0.34 of the quick tree is under `SEEN_SURE` too, as with the carts.
- 11 more trees over 1 % (smaller versions and crowns of the DTrees set) all keep the overhang: by what is seen they show 0.86
  times what the final tree shows, or more.
- **The evidence is thin.** Of the models over 1 % overhang only three are not trees, and two of these are the same cart (DCart2_m has its
  flat faces merged). The other four models that are not trees and do not fit (wagon_m, yard_large, SyrKitFL, skelc2) stay under 1 %.

### In DromEd

Checked 2026-12-31 in DromEd (Thief 2, NewDark 1.27, game mode), 33 views per model. Wrong pixels in %, mean / worst. The views and the
measure are not those of the tables above.

| Model | Unsorted | Overhang | By what is seen | To the eye |
|---|---|---|---|---|
| 4aTreeS4 | 16.5 / 25.5 | cannot be written | 1.2 / 2.6 | Small flaws you must look for; unsorted is disturbing |
| 4bTreeS4 | 14.5 / 30.1 | 1.7 / 4.0 | 1.5 / 3.7 | No difference between the two |
| house | 60.4 / 100 | 1.0 / 2.7 | 0.6 / 2.4 | Mixed, see below |
| cart | 14.7 / 26.2 | 0.5 / 2.1 | 0.2 / 1.6 | By what is seen is slightly better |
| crown of DLeaves3b with a leaf texture | 9.3 / 27.7 | 0.4 / 2.2 | 0.5 / 2.0 | No difference, both look right |

- House: with the overhang, beam ends show through the roof as dark squares. By what is seen these are gone, but chimney pots are partly
  painted over and a line shows at the ridge.
- Jumps: the largest patch that changes when the camera crosses a split plane is 768 pixels on the house by what is seen and 87 with the
  overhang (800 x 650 picture). On the trees and the cart it is about 100 or less. The estimate does not see jumps.
- No gaps or lines at cuts.
- Not checked: the game itself, real lighting, a person watching it move.

## DromEd screenshots still missing

Only the user can take these. For each picture:

1. Rename the exported files. DromEd allows at most 15 characters.
2. Take the screenshot and crop it. It must not show file paths or names of people.
3. Save it in `docs/dev/media/` under the name below.
4. Replace the table row by the picture.

| Missing picture | What to show | Files |
|---|---|---|
| `dromed_lantern.png` | Lantern from slightly above a corner: unsorted, partial, full. Same view as the first picture here | `lantern.unsorted`, `lantern.partial`, `lantern.full` from `export_variants.py`. The test packages have no unsorted lantern |
| `dromed_doors.png` | Twin doors half open, from the front and below, before and after the fix | Before: `doors_f` in test package v7e. After: `doors_f` in `dark_bin_doors_fix.zip` |
| `dromed_door_turn.png` | The same doors with a positive joint value. Which way do they turn? | `doors_f` and `doors_bf` (ordered for both directions) in `dark_bin_doors_fix.zip` |
| `dromed_features.png` | `features` from the +y side. Is the flap still drawn over the middle card? | A new full export of `tests/models/features.json` |
| `dromed_dtrees.png` | DTrees with its allowed overhang, near and far. How visible are the errors? | A full export of DTrees. The overhang is raised by itself |
| `dromed_foliage.png` | Foliage strict next to relaxed | `foliage_cluster` greedy, relaxed0 and relaxed5 from `export_variants.py` |

The zips are not in the repository; ask the maintainer.

For `dromed_door_turn.png`: if `doors_f` is wrong when open and `doors_bf` is right, the engine turns the other way
than the exporter assumes.
