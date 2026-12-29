# Choosing split planes: what we measured

Measured 2026-12-28 with prototypes of our core, on 13 models cleaned of old cuts, 4 more that were not used for tuning, and
random ones, unless a section says otherwise. "Cuts" are faces added by cuts. Wrong rays and wrong areas come from a
simulated painter's view, not from DromEd, unless a table says "engine". The original program: [bsp-exe.md](bsp-exe.md).

## 1. Result

- **Score.** Our old rule takes the plane with the fewest cuts now, however uneven the split. `BSP.exe` accepts more cuts for
  a more even split and does better at the start of a tree. Better than both is an estimate of the cuts still to come:
  `cuts + 0.5 × (front^1.5 + back^1.5)`, lowest wins ("expected cuts").
- **Close crossings.** `BSP.exe` also ignores crossings under 0.1 % of the model's size. The grazing rule (section 2) does the same
  without losing the order of decals.

Search at normal effort with free planes and sweep level 1, exact order, 13 models:

| Score | Cuts |
|---|---|
| Lexicographic: cuts, corners, new planes, coplanar faces, balance | 3259 |
| Old rule | 3184 |
| Weighted, size-dependent | 2995 |
| Cut bytes per conflict resolved | 2781 |
| `BSP.exe`'s score | 2770 |
| cuts - 0.5 × coplanar faces + 0.1 × abs(front - back), shortlist by score | 2635 |
| **Expected cuts, shortlist by score** | **2624** |

- On the 4 unseen models "expected cuts" needs 0.64 times the cuts of the old rule (geometric mean), on the 13 tuned ones 0.90.
- Charging 0.1 cut per split node saves 14 % of the split nodes at about the same cuts.
- The old rule still wins on sanduhr, so both are worth building.
- A later score that tells needed cuts from wasted ones does better still (section 5).
- A search width of 16 is the best trade; 32 saves at most 4 % more in twice the time.
- Models over the size limit: raising the grazing limit until the file fits worked for all 7, with limits from 0.03 % to 2 % of the
  size and 0 to 3.3 % wrong rays. Limiting the area instead of the depth does better (section 4).

## 2. Thick planes and the grazing rule

Our core cuts a face that reaches 1e-5 of the bounding radius across a plane. `BSP.exe` ignores
anything under 1e-3 of the model's size. Real models are full of such tiny crossings: rounded
coordinates, parts that do not quite meet, edges left by earlier cuts.

**Grazing rule.** Keep today's thin plane for every test. Only where a face
lies across a plane, and its shorter side reaches at most g beyond it, count the face as wholly on its
deeper side. g = 0.001 x size.

Faces added by cuts. Models cleaned of old cuts, our `greedy` with free planes and sweep level 1, warp
tolerance 0.1:

| Model (faces) | Today | Thick planes as in `BSP.exe` | Grazing rule | Rays with a wrong nearest face, of 196608: today / thick / grazing |
|---|---|---|---|---|
| sanduhr (243) | 102 | 3 | 4 | 0 / 5 / 5 |
| cs-Krug-TR1 (963) | 403 | 79 | 128 | 0 / 0 / 0 |
| erwall (681) | 554 | 194 | 223 | 0 / 8 / 2 |
| batcar01 (71) | 36 | 15 | 17 | 0 / 0 / 0 |
| shieldop (117) | 40 | 22 | 28 | 0 / 0 / 0 |
| jofanf (514) | 209 | 143 | 152 | 0 / 0 / 0 |
| beermug (415) | 257 | 186 | 192 | 0 / 0 / 0 |
| DHouse5 (1016) | 312 | 284 | 283 | 0 / 1 / 0 |
| DWeed9 (258) | 340 | 326 | 324 | 0 / 1 / 0 |
| DMossSeed (228) | 378 | 358 | 368 | 48 / 50 / 48 |
| foliage_cluster (50) | 280 | 284 | 280 | 0 / 0 / 0 |
| bvile4 (52) | 1 | 1 | 1 | 0 / 0 / 0 |
| **Sum** | **2912** | **1895** | **2000** | |

- With `auto` the rule helps too: sanduhr 93 to 4, shieldop 28 to 15, batcar01 16 to 10, jofanf 174 to
  136, DWeed9 274 to 252, DMossSeed 301 to 294. The others were not run with `auto`.
- Fewer cuts also shorten the search: sanduhr took 33 s with `auto`, 3 s with the rule.
- SyrKitFL is over the size limit today and falls back to the relaxed rule. With thick planes it fits without
  it (measured separately: 10 wrong rays against 175).
- On the sample files as they came, the effect looks far larger (beermug 56 to 1, cs-Krug-TR1 269 to 4,
  DCart2 5043 to 2451), probably because old cuts leave edges that miss
  their plane by rounding [I]. A model imported
  from a `.bin` and exported again gains that much.
- The 11 bench models do not change: they have no grazing faces.
- g = 0.0003 x size gave much less on the sample files (cs-Krug-TR1 181 and erwall 192, against 4 and 1).

Rays: 48 views of 64 x 64, hits closer than 2e-4 of the radius are not compared. DMossSeed has strongly
warped faces, which cost wrong rays in every variant.

The ray counts are a lower bound: the strips are at most 0.1 % of the model deep, the ray grid is coarser.
The strict certificate still lists hundreds to thousands of pairs (jofanf 547, cs-Krug-TR1 4585).

**Thick planes alone are not safe.** A decal 0.0005 of the wall's size in front of it lies "on" the
wall's plane and gets no order. Listed first, it is painted over: 2433 wrong rays. `BSP.exe` itself
writes that wrong order (decal, then wall) [T].

With the grazing rule the decal stays right (0 wrong rays at gaps of 0.0015, 0.0005 and 0.0001). What
the rule gives up: a strip up to g deep can be in the wrong order. Measured across the plane, the wrong
rays on sanduhr and erwall were at most 0.37 g deep. Checker and report need the same rule.

**Why not the relaxed cut rule we have** (`params.cut_rule` 1, `core.md` 5.3)? It cuts less, but keeps faces
whole however far they reach across. The same 12 models, wrong rays summed:

| | Cuts | Wrong nearest face |
|---|---|---|
| Today | 2912 | 48 (all DMossSeed) |
| Grazing rule | 2000 | 55 (48 of them DMossSeed) |
| `cut_rule` 1 | 1105 | 1796 |
| `cut_rule` 1, `min_part` 0.05 | 885 | 2136 |

All subobjects were taken as one body, without joints.

**Warped faces.** `BSP.exe` cuts them as they are, without splitting them into triangles first [T]. Our core
rejects them above `planar_tol` 0.01 and the add-on then triangulates them. On DMossSeed that costs us:
448 cuts from 274 faces, against 364 from 228 at a very thin plane. Given the same 228 faces and the
strict band (`planar_tol` 0.1, `warp_band` 0) our `auto` needs 347 to 351.

## 3. `BSP.exe` against our search

**Real models, same faces for all.** 13 models without old cuts, merging off in `BSP.exe`, plane thickness
1e-5 x size and `warp_band` 0 for all. "Balance score" is `BSP.exe`'s score ([bsp-exe.md](bsp-exe.md)) for nodes where every plane
cuts, tried in a prototype of our core; "+" is with free planes and sweep level 1. Faces added by cuts:

| Model | `BSP.exe` | greedy | auto | greedy, balance score | auto, balance score | auto + | auto +, balance score |
|---|---|---|---|---|---|---|---|
| DHouse5 | 417 | 363 | 275 | 399 | 279 | 244 | 246 |
| DMossSeed | 364 | 474 | 351 | 349 | 302 | 347 | 290 |
| DWeed9 | 270 | 342 | 274 | 266 | 238 | 274 | 232 |
| batcar01 | 37 | 37 | 19 | 33 | 24 | 16 | 21 |
| beermug | 269 | 310 | 267 | 232 | 223 | 178 | 177 |
| bvile4 | 5 | 1 | 1 | 1 | 1 | 1 | 1 |
| cs-Krug-TR1 | 403 | 670 | 571 | 379 | 317 | 360 | 248 |
| dtree_3d_lod2, repaired | 821 | 922 | 773 | 729 | 592 | 758 | 556 |
| erwall | 518 | 563 | 486 | 478 | 400 | 411 | 380 |
| foliage_cluster | 288 | 293 | 246 | 298 | 260 | 241 | 233 |
| jofanf | 203 | 226 | 196 | 230 | 196 | 174 | 191 |
| sanduhr | 204 | 141 | 127 | 187 | 126 | 119 | 122 |
| shieldop | 60 | 49 | 32 | 60 | 43 | 32 | 42 |
| **Sum** | **3859** | **4391** | **3618** | **3641** | **3001** | **3155** | **2739** |

- `greedy` with the balance score matches today's `auto` in at most 0.2 s, against up to 19 s.
- It is not better everywhere: on small models it can lose (shieldop 32 to 43, batcar01 19 to 24).
- With the grazing rule of section 2 on top, `auto` + needs 1935.
- Why: `greedy` takes the plane with the fewest cuts now, however uneven, and pays further down.

**Merging helps too.** On dtree_3d_lod2 `BSP.exe` with merging starts from 751 faces instead of 940 and needs
666 cuts instead of 821. On those 751 faces our `auto` needs 624 (553 with free planes and sweep).
On the whole merging is mixed: erwall got worse (518 to 592).

**Random models** hide the effect of the score:

Sums over 25 random models each, faces added by cuts:

| Group | `BSP.exe` | greedy | auto (today's export) | auto + free planes | auto + free + sweep 1 | auto + free + sweep 2 |
|---|---|---|---|---|---|---|
| 10 triangles | 168 | 156 | 131 | 102 | 89 | 88 |
| 25 triangles | 1126 | 1117 | 907 | 778 | 736 | 723 |
| 10 crossing cards | 168 | 146 | 134 | 92 | 72 | 72 |
| 25 crossing cards | 1178 | 1152 | 1020 | 782 | 698 | 672 |

- Adding free and sweep planes to `auto` (level 2) cost cuts in none of the 100 models. On 11 of
  the 13 sample files, as they came (DCart2 not run, DMossSeed rejected), level 1 was at most one cut worse (shieldop 24 to 25)
  and at best a third better (cs-Krug-TR1 300 to 204).
- Split nodes: free planes alone lower them for the cards (397 to 380 for 25) and raise them a little for
  the triangles (514 to 535). Sweep planes raise them further (589), and on two bench models they add nodes without saving a cut
  (chandelier 12 to 17, tree_tiers 3 to 7).
- On these the balance score changes `auto` by less than 2 % either way.

## 4. Models that are too big: limit the area, not the depth

Measured 2026-12-29. Sections 1 and 2 limit how deep a face may reach across a plane uncut. What is seen wrong is an
area, and a shallow piece can be very wide. The area rule leaves a face whole if its smaller piece is no larger than a
square with side g. The core uses this rule now (`params.graze`, `core.md` 8.1).

Quick trees without search, g as small as the byte limit allows (65535):

| Model | Wrong area, depth rule | Wrong area, area rule | Largest wrong patch, depth / area rule |
|---|---|---|---|
| 4aTree | 3.30 % | 1.77 % | 1.09 / 0.23 % |
| DLeaves3b | 1.86 % | 1.56 % | 0.40 / 0.32 % |
| DCart2 | 1.34 % | 1.01 % | 1.89 / 0.57 % |
| dtree_3b_lod | 0.68 % | 0.30 % | 0.36 / 0.14 % |
| DBush3 | 0.07 % | 0.09 % | 0.13 / 0.11 % |
| skelc2, SyrKitFL_flat | under 0.01 % | under 0.01 % | 0.07 / 0.04 % and 0 / 0 % |

Wrong area is the share of the model's picture over 64 views, the patch the share of its silhouette in the worst of 24.

- A mix of both measures (the square root of depth times the piece's width) lies between the two rules.
- The number of wrong face pairs says little about the picture: on dtree_3b_lod it is about the same with both rules
  (24472 and 25798), the wrong area falls to less than half.
- The size of the file jumps near the limit. With the depth rule 4aTree fits at 1.750 %, not at 1.753 or 1.80 %, and again
  at 1.85 %.
- Seven times the search work gave the same tree on 4aTree (783 cuts, 5 times as long) and on skelc2.
- Two ideas for the export of these models that are **not** worth it (11 models, simulated, 2026-12-29):
  - Thorough with the shallow searches of Normal added. They never won. Normal's full search won on two models, by at most 6
    cuts of 294.
  - 11 overhang steps instead of 4. A smaller overhang then fits on 4 of the 10 models that need one, but only where the wrong
    area was under 0.15 % already (wagon_m 0.08 to 0.03 %). house_l, 4aTree, DLeaves3b and DCart2 stay the same.
- On those four the smallest overhang that fits also has the smallest wrong area, so the export need not simulate the picture to
  choose.

All engine tests below: DromEd, object with the property Renderer > Transparency (alpha) = 1.0. The same report says that
without this property the engine depth-tests opaque faces, and then errors between them do not show. Glass and half-transparent
textures need the order there too ([core.md, section 2](../design/core.md)).

**In the engine, depth rule** (NewDark 1.27, simple models): a chair in exact order had no wrong pixel in 48 views. At
0.5 % it had hairlines, at 1 and 2 % visible strips, at the faces the simulation names.

**In the engine, area rule** (NewDark 1.27, 48 views each, search effort Normal unless named, judged from still pictures; edge noise of
one pixel removed):

| Model | Overhang | Wrong area, engine / simulated | Largest patch, engine / simulated | Verdict |
|---|---|---|---|---|
| wagon_m | 0.54 % | 0.00 / 0.08 % | 0.04 / 0.08 % | right |
| yard_large | 0.45 % | 0.01 / 0.08 % | 0.06 / 0.07 % | right |
| DBush3 | 0.87 % | 0.01 / 0.07 % | 0.04 / 0.10 % | right |
| DCart2 | 1.4 % | 0.44 / 0.9 % | 0.40 / 0.26 % | small spots at the wheel hubs, hard to see |
| 4aTree | 2.1 % | 0.87 / 1.3 % | 0.67 / 0.23 % | acceptable: slivers between leaves |
| house_l | 3.4 % | 2.1 / 3.1 % | 0.78 / 0.7 % | not acceptable near the player: rafters show through the roof |
| house_l, Thorough | 2.6 % | 0.73 / 1.4 % | 0.30 / 0.3 % | acceptable near the player; one board under the gable looks broken from one low side (slightly other views, Normal had 1.85 % there) |

The house and the tree have patches of about the same size. A regular pattern on a plain surface stands out more than slivers
between leaves, so the numbers alone do not tell a good result from a bad one.

## 5. Needed and wasted cuts

Measured 2026-12-29, simulated, not checked in DromEd. If two faces really cross, one of them has to be cut on the line their
planes share, in every correct tree. "Expected cuts" counts such a cut like any other, also like the cut of a face that
the plane only meets far outside the face that gave it. The score `Needed` tells them apart:

`cuts - 1.5 × needed cuts + 0.3 × (front^1.5 + back^1.5)`, lowest wins.

The weights come from 12 models; 17 others were only used to check them. Quick trees, exact order, cuts against
"expected cuts" (geometric mean, best and worst model):

| Weight of a needed cut (a wasted one: 1) | Balance factor | 12 tuned models | 17 unseen models |
|---|---|---|---|
| 0.1 | 0.5 | 0.93 (0.85 to 1.00) | 0.92 (0.71 to 1.00) |
| 0.1 | 0.3 | 0.92 (0.81 to 1.00) | 0.89 (0.67 to 1.00) |
| **-0.5** | **0.3** | **0.88 (0.74 to 0.99)** | **0.87 (0.66 to 1.02)** |
| -1.5 | 0.3 | 0.87 (0.74 to 0.98) | 0.89 (0.64 to 1.16) |

`auto` uses it next to the other scores. Exact order, 22 models:

| | Cuts, new / old | Best | Worst | Time, all models, old / new |
|---|---|---|---|---|
| Quick trees only | 0.88 | 0.66 | 1.00 | 3 / 4 s |
| Search effort Normal | 0.95 | 0.88 | 1.04 (28 to 29 cuts) | 124 / 127 s |

Ten models over the size limit, the whole export with Normal (which goes on as Thorough): four fit with a smaller overhang, six
stay the same, none gets worse.

| Model | Overhang, old / new | Wrong area, old / new |
|---|---|---|
| wagon_m | 0.54 / 0.45 % | 0.078 / 0.043 % |
| yard_large | 0.41 / 0.37 % | 0.043 / 0.020 % |
| dtree_3b_lod | 0.81 / 0.73 % | 0.137 / 0.110 % |
| skelc2 | 0.09 / 0.05 % | 0.006 / 0.006 % |

- In place of "expected cuts", not next to it, the new score made DLeaves3b (wrong area 1.26 to 1.59 %) and DBush3 worse. The
  searches of Thorough have to differ from each other.
- **Not worth it:** reordering the faces inside the lists so that the pairs which the overhang leaves wrong cover the least area
  (the idea of the old Python exporter's `kOpt`, a minimum feedback arc set, here weighted by area, with a local search). It
  removes 0 to 4 % of the wrong area: nearly all wrong pairs lie on the two sides of a split plane, not in one list.
- **Not worth it:** a subtree of its own for each group of faces that conflict in a circle. It would save 0 to 4 cuts on 15 models.
