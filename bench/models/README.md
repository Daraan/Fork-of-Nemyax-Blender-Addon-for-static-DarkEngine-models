# Simple benchmark models

Schema `dark-bin-test-model/1` (`tests/models/README.md`). Clean geometry with few, deliberate
intersections.

```
python -I bench/models/gen_models.py           # write the JSON files
python -I bench/models/gen_models.py --check   # build them with darkbsp (native), compare with claims
```

A **cut** is one polygon split once. A double-sided sheet is two polygons, so cutting it costs 2.
Each side has its own four vertices: Blender's `mesh.validate` drops a second face on the same vertices
(until 2026-12-25 both sides shared them, and the back faces were lost on the way through Blender).
"full" orders all faces, "partial" only the transparent ones. "Faces" below counts polygons.

**The "perfect tree" column is my own reasoning, not verified.** It is the fewest cuts I can argue
for when split planes are input face planes. The same numbers are in `CLAIMS` in the script.

| File | Faces | Transparent | Object | Perfect tree (own reasoning, not verified) |
|---|---|---|---|---|
| `potted_plant.json` | 16 | 6 | 8-sided pot, three leaf cards crossing on its axis | 4 in both modes: the pot's top plane separates pot and cards for free; the three cards share one line, so two of them must be cut there. |
| `window.json` | 26 | 2 | four frame boxes, one pane | 0: the inner face planes of the posts, then of the bars, separate every part. |
| `lantern.json` | 48 | 12 | four posts, two plates, four glass walls, two flame cards | 2: the plate, post and wall planes separate everything for free; only the X of the flames needs one card cut. |
| `fence.json` | 12 | 12 | five parallel panes crossed by one long pane | 10: five separate crossing lines, each needs one sheet cut (splitting on the long pane's plane cuts the five short ones). |
| `bottles_in_crate.json` | 62 | 32 | crate (floor and four wall slabs), four 6-sided bottles | 0, but only with a split plane that is no face's plane (`params.free_planes = 1`): the builder then needs no cut. With face planes alone it needs 4 in full mode; whether fewer is possible that way is open. Partial mode needs none. |
| `glass_table.json` | 38 | 14 | glass slab top on four legs, one bottle | 0: the slab's two large faces separate bottle, top and legs; box faces separate the legs. |
| `tree_tiers.json` | 20 | 12 | 6-sided trunk, three tiers of two crossing cards through it | full 8: split x=0 (one card of each tier, 6 cuts; trunk corners lie on it), then y=0 cuts the two trunk sides it passes through. partial 6: the three card crossings only. |
| `banners.json` | 10 | 4 | pole, two banners crossing at 30 degrees | 2: the pole's side face x=0.1 separates the pole for free; one banner is cut at the crossing. |
| `chandelier.json` | 68 | 24 | 6-sided hub, six arms, six flames of two cards each | 12: the plane z=1 separates the flames and hub faces separate the arms; six separate crossing lines cost one sheet cut each. |
| `twin_doors.json` | 74 | 8 | door frame and two identical door leaves (child subobjects) with an X of panes | 4: per leaf the border's inner faces separate for free and the X needs one sheet cut. |
| `shrub.json` | 24 | 24 | 12 upright leaf cards, random yaw, 11 crossing pairs | at least 22 (lower bound only): two per crossing pair. |

Choices that matter for the numbers:

- `chandelier`: the hub is wide (radius 1.0) so that its side faces have the neighbouring arms
  behind them. With a narrow hub no free separating face plane exists.
- `tree_tiers`: all tiers use the same two vertical planes. A 6-sided trunk can have corners on
  only one of them, hence the 2 extra cuts in full mode (an 8-sided trunk would need none).
- `shrub`: the cards are turned about Z only, so every quad stays exactly planar.
