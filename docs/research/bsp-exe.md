# BSP.exe: command line and inner workings

`BSP.exe` is the original LGS converter from `.e` (text) to `.bin`. 32-bit Windows program, linked 2000-02-24,
sha256 `c8f1e1ce…b450`. Analysed 2026-12-28 for interoperability, described in our own words. The program, its
disassembly and decompiled text are not in this repository and must not be added.

**[T]** = tried, output checked. **[R]** = read in the program's code only. Nothing here was seen in DromEd.
How it compares with our core, and what we took from it: [plane-choice.md](plane-choice.md).

## Command line

`bsp input [output] [options]`, for example `bsp chest.e chest.bin -V -ee0.002`

- Options start with `-` or `/`. The value follows **without a space**: `-ee0.002`. Capital and small letters differ:
  `-l` and `-L`, `-n` and `-N` are different options.
- Without `output` the name is the input's with `.bin`, or `.cmp` with `-C` [T].
- `input` may hold wildcards. `@file` reads options from a file, at most 32, `;` starts a comment [R].
- The environment variables `RAW` and `IDATA` add search paths [R].
- Most models need no option except `-V`. The ones worth knowing are `-ee`, `-ep` and `-M`.

### Two kinds of values

**A share of the model's size** (`-ee`, `-et`, `-ev`). Size is the longest side of the model's bounding box. For a chest 4 units
long, `-ee0.001` means 0.004 units. The effect is the same however large the model is.

**A cosine instead of an angle** (`-ep`, `-el`, `-M`). Close to 1 means "nearly the same direction". The angle is the one
between two directions, 0 = parallel:

| Value | 0.9999 | 0.999 | 0.985 | 0.866 | 0.5 | 0 | -0.5 | -1 |
|---|---|---|---|---|---|---|---|---|
| Angle | 0.8° | 2.6° | 10° | 30° | 60° | 90° | 120° | 180° |

### Tree and cuts

**`-l<0..3>`, tree on or off. Default 3.** The help calls it "level of optimization", but there are only two results [T]:
`-l1`, `-l2` and `-l3` build the same full tree; `-l0` builds none. With `-l0` the file is smallest and faces are drawn in the
reversed order of the input, which looks wrong on nearly every model. Leave it at 3.

**`-N`, no sorting. Default off.** For models whose opaque faces need no order. If a material is transparent (`TRANSP 1` to
`99`), opaque faces are written first, unsorted, and only the transparent ones are ordered behind them [R]. The game does not
sort the faces of one object by depth (seen in NewDark), so opaque models come out wrong [T]. Not recommended.

**`-ee<share>`, plane thickness. Default 0.001.** The most important setting. When the tree splits the model along a plane, faces
that cross the plane must be cut in two. `-ee` says how far a face may poke through before it counts as crossing.

- Larger (0.003): fewer cuts, smaller file. Faces that poke through by less are drawn as if they did not, which can show as thin
  wrong strips. Faces closer together than this lose their order altogether.
- Smaller (0.0001): more exact, more cuts.
- What it does in numbers: see the table below.

**`-es<factor>`, size of moving parts. Default 1.** A moving part (door, lid) is ordered as one block: a hull around every
position it can reach. The factor scales this hull. Below 1 the block is smaller than the part, meant for parts that sit so tight
that the hull hits the parent. In our test every value other than 1 (0.5, 0.9, 1.2) brought "atomic … cuts" warnings; 0.5 also
saved the one cut [T]. Keep 1 unless a part does not fit.

**`-A<n>`, avoid the hulls of moving parts as split planes. Default 0.** The tree may also split along a side of such a hull. `-A5`
rates each of these planes as if it cut 5 more faces, so other planes are preferred [R]. No difference on our small test, up to
`-A1000` [T]. The help prints it without its dash.

### Merging and cleaning, before the tree

`BSP.exe` joins neighbouring flat faces into larger ones, for example the two triangles of a square. Fewer faces mean a smaller file.
Two neighbours are joined only if they have the same material, equal UVs at the shared corners, and the result is convex. Three options say
how strict it is:

| Option | Default | Question it answers | Example |
|---|---|---|---|
| `-ep<cos>` | 0.999 (2.6°) | May these two faces be joined, or is the edge between them too bent? | A 3° fold stays with the default. **`-ep1.1` turns merging off** [T] |
| `-et<share>` | 0.001 | Is the joined face still flat enough as a whole? | A 3° fold needs `-ep0.99` **and** `-et0.1` to be joined [T] |
| `-el<cos>` | 0.9999 (0.8°) | Is this corner still needed, or does it lie on a straight edge? | A 1.1° bend keeps its corner; `-el0.9` drops it [T] |

Loosening them saves faces but flattens the shape. Turn merging off if shading or textures change after the export.

**`-ev<share>`, weld vertices. Default 0.0001.** Vertices closer together than this become one. Raise it a little if a model has small
gaps between parts that should touch. Too large, and corners of small details melt together: `-ev0.5` took 4 of the 16 corners of two boxes [T].

### Shading

**`-M<cos>`, which edges look smooth. Default -0.5 (120°).** Only for smooth materials (`GOURAUD`, `PHONG`, `METAL`). An edge is
shaded smooth if the two faces differ by less than the angle; sharper edges stay hard. The default is so generous that even the
90° edges of a box are smoothed. Six-sided column, 60° edges [T]:

| | `-M-1` to `-M0` | `-M0.6` to `-M0.99` |
|---|---|---|
| Looks | round | six hard edges |

Useful values: `-M0.866` smooths up to 30°, `-M0.5` up to 60°. `-M1` fails without a file; for all hard edges use `-M0.999` [T].

### Position, size, rotation

All happen before the tree is built. Use one option per axis: `-tx5 -ty3`; in `-tx5y3` the second axis is ignored [T].

| Option | Effect | Watch out |
|---|---|---|
| `-s<n>`, `-sx<n>` … | Scale everything, or one axis. Several multiply: `-s2 -sx3` gives 6 along x [T] | |
| `-tx<n>` … | Move | **The sign is reversed**: `-tx5` moves by -5. **Whole numbers only**: `-tx1.5` moves by 1 [T] |
| `-rx<n>` … | Rotate, in degrees. x is done before z, whatever the order on the command line [T] | **Whole numbers only.** Directions differ: `-rz90` turns +x to +y, `-rx90` turns +y to -z, `-ry90` turns +x to -z [T] |
| `-o` | Put the model's centre at the origin [T] | |
| `-ox+`, `-ox-` … | Same, but the axis' highest (`+`) or lowest (`-`) point goes to 0. `-oz-` stands a model on the ground [T] | Each axis needs its sign: `-ox-z-`. `-ox` alone stops with an error |

### Materials

`<m>` is the material's number from the `.e` file, **not its name**; a name is read as 0 and does nothing. `@` means all materials.

| Option | Effect |
|---|---|
| `-b<m>` | Double-sided: every face is written twice, the second time reversed. Doubles the faces, so check the size [T] |
| `-w<m>` | Drawn as wireframe [T] |
| `-c<m>,<n>` | Writes n (0 to 255) as the material's slot number, which is the palette colour for untextured materials [T]. Without the comma the program crashes |
| `-v<m>` | Marks the material as "virtual", probably one whose colour or texture the game fills in later. No change in our test file, except that `-v@` adds an empty material `zero` [T] |
| `-f<file>` | Reads fixed material numbers from a text file. Each line: `"name" number` and `L` or `V` (V = virtual), `/` starts a comment [R] |

### Output and debugging

| Option | Effect |
|---|---|
| `-V` | Prints what happens: parts, faces, cuts, warnings. Recommended |
| `-n<name>` | Name stored in the file. Otherwise the input file's name is used [T] |
| `-d<level>,<n>` | Paints the faces in n different colours to show the result in the game. Level 0 each face, 1 each node, 2 all one colour, 3 merged faces, 4 clusters, 5 cut faces, 6 hulls of moving parts, 7 without hulls, 8 slivers, 9 and 10 bad tiling in u and v. Example: `-d5,50` shows what was cut. Levels 0, 2 to 10 ran, level 1 crashes, and so does a missing `,<n>` [T] |
| `-mo` | Writes file version 5, "mesh output" [T]. What it is for was not studied; our reader cannot open it |
| `-C` | "Compound" header, extension `.cmp` [T]. Purpose not studied |
| `-L`, `-i` | No visible effect on a `.bin` [T]; left over from an older output format (see Leftovers) |
| no arguments | Prints the help. `-h` printed nothing in our test [T] |

`-a<n>` belongs to joints: it is the number that stands for a full turn in an axle's name. With the default 100, range `25` is a
quarter turn, 90°. With `-a360` the range is in
degrees (25 gives 25° [T]), but the name only has room for two digits.

`-D` and `-^` are accepted and do nothing [R]. **An unknown or mistyped option is ignored without a
message** [T], so check with `-V` that a setting took effect.

### What `-ee` does to real models

Three real models without old cuts, merging off. Wrong rays: test rays from 48 views that hit a face which should be
hidden, of 196608, in a simulated painter's view [T].

| `-ee` | beermug (415 faces): cuts / wrong rays | cs-Krug-TR1 (963) | jofanf (514) |
|---|---|---|---|
| 0.00001 | 269 / 0 | 403 / 0 | 203 / 0 |
| 0.0001 | 249 / 0 | 352 / 0 | 195 / 0 |
| **0.001** (default) | 215 / 0 | 116 / 0 | 165 / 0 |
| 0.003 | 188 / 1 | 73 / 2 | 151 / 3 |
| 0.01 | 182 / 16 | 18 / 11 | 81 / 97 |
| `-l0`, no tree | 0 / 4539 | 0 / 683 | 0 / 1421 |

The default is a good choice for most models. A strict check still finds wrong pairs at 0.001, but they are too thin to
show up in these rays.

### Recipes

| Goal | Options |
|---|---|
| Normal export | `-V`, and check the file size (see Traps) |
| Fewer cuts for a model that is a little too big | `-ee0.003`, then look for faces that show through |
| Order as exact as possible | `-ee0.00001`. On some models the program stops without a file |
| Keep the faces exactly as modelled | `-ep1.1` |

**Reading `-V`.** One line per part: `630 polygons, 215 split, 128 split planes`. Polygons are the faces after cutting,
hull faces and `TRANSP 100` faces included. The two split numbers are running totals over all parts, not per part [T].

## Input file

Sections: `COMMENT`, `BEGIN "name"`, `MATERIALS`, `POINTS`, `PARTS`, `PART_MAPPINGS`, `END`.

- Space, tab and comma separate; `;` or the line's end finishes a line. Lines over 160 characters fail [T].
- `MATERIALS` comes before `PARTS`. Material 0 is taken, start at 1 [T].
- `PARTS`: corner count, `N`, id, material **in hexadecimal**, corners. Ids run from 0 without gaps, at most 256 corners.
- Corners run counter-clockwise seen from outside; the `.bin` stores them the other way round [T]. v is stored as 1 - v [T].
- Material words: `FLAT`; `GOURAUD`, `PHONG`, `METAL` (all just "smooth"); `DBL` (double-sided); `WIRE`;
  `TMAP "file",slot`; `TRANSP n`; `RGB r,g,b`; `ILLUM n`.
- **`TRANSP 100` is a cutting plane**: the face offers its plane for splitting and is not written [T].
- **`TRANSP n` from 0 to 99 is written as n / 100, not reversed**: 1, 2, 30, 50, 70, 99 gave 0.01, 0.02, 0.3, 0.5, 0.7, 0.99 in
  the `.bin`; 0.3 gave 0 [T, 2026-12-30]. NewDark draws that value as opacity, and 0 as solid ([What DromEd
  showed](../dev/dromed-findings.md)). So despite the name a higher number is more solid.

Names carry the hierarchy (a rotating lid was tried, the rest read):

| Name | Meaning |
|---|---|
| `@s##xx…` | Moving part; `##` joint number, `xx` first two letters of the parent |
| `@x##xxPPNN` | Axle of a rotating joint, two points. Range +PP to -NN, in 1/100 turn (`-a`) |
| `@z##xxPPNN` | Axle of a sliding joint. Range in 1/100 of the axle's length |
| `@h…`, `@v…`, `@c…` | Attachment point, virtual call, not studied |
| `hid_…` | Skipped |

Example: `body`, axle `@x01bo2500`, lid `@s01li` gives joint 1 from 0 to 90 degrees.

### Traps

All seen in runs [T]:

- **The size limit is not checked.** References to faces are 16-bit. Once the polygon data passes 64 KB they wrap round and
  point at the wrong place. DCart2 gave 117 KB of polygon data, 1723 of 4203 references pointed at no face at all, and the program
  still ended normally with exit code 0 and no warning. Always check the size yourself.
- Numbers with an exponent (`1e-07`) are misread without a message.
- Concave faces can open an "Assertion Failed" window that waits for a click, so a script seems to hang.
- A decal close to a wall can end up behind it (see Weak points).

### Limits

| What | Limit |
|---|---|
| Corners per face in the input | 256 |
| Textured face in the output | warning above 28 corners |
| Line length | 160 characters |
| Names | 31 characters; 8 bytes in the `.bin` |
| Objects per file | about 255 |
| Neighbours merged at once | 20 |
| Options in an `@file` | 32 |
| Polygon data | 64 KB, **not checked** |

### Messages

| Message | Meaning |
|---|---|
| `It's a freakin invisible pgon at n` | Flag `X` or `3` in `PARTS`; the program stops |
| `Data set no verts! Loser!` | An object without points |
| `mat n already exists, loser` | Material number used twice, or 0 |
| `accesses NULL material n` | A face uses a material that is not defined. Often a number that is not hexadecimal |
| `Yo, part s has no axle to hook to` | A moving part without its `@x` or `@z` axle |
| `axle n out of range, yell at jaemz` | Joint number too high |
| `Warning: atomic … cuts …` | A part's hull meets faces of the parent; hull faces are dropped |
| `only n polys, must be a convex hull` | A part with too few faces for a hull |
| `Hey only n verts, can't have normal` | Shown in the assertion window; a face collapsed |
| `Bad normal!  Get James!` | A face without a usable normal |

## How it works

1. **Read.** Drop degenerate faces, write double-sided ones twice, scale, rotate, move, centre.
2. **Clean.** Weld vertices. Merge flat neighbours with one material and equal UVs at shared corners, as long as the
   result is convex. Compute smooth normals.
3. **Hulls.** For each moving part: sweep its points over the joint's range and take the convex hull. The hull joins the
   parent's faces as a group that must not be cut.
4. **Tree.** See below. Cut faces get interpolated UVs and normals.
5. **Write.** Drop hulls and `TRANSP 100` faces, warn about textured faces with over 28 corners.

### The tree

**Which face must come first?** For two faces A and B:

- no rule, if one lies on the other's plane or neither can hide the other;
- one before the other, if only one can hide the other;
- both rules at once, if each lies across the other's plane. Only a cut or a plane between them solves that.

**At each node:**

1. Take out, again and again, every face that nothing has to follow. It goes to the *after* list.
2. Take out, again and again, every face that nothing has to precede. It goes to the *before* list.
3. If faces are left, choose a split plane, cut, and do the same for both sides.

**Choosing the plane.** Only planes of the node's own faces are tried (*before* list and the rest). `front` and `back`
count the faces on each side; a face lying across counts on both and as a cut. The lowest score wins:

| Case | Score |
|---|---|
| Nothing on one side, or the plane crosses a hull | not allowed |
| No cuts | -99 × min(front, back) / (front + back) |
| Cuts | 10000 - 99 × (min(front, back) - 2 × cuts) / (front + back + cuts) |
| `TRANSP 100` plane with cuts | number of cuts |

Example with 100 faces: plane A cuts 1 face and leaves 3 / 98, score 9999. Plane B cuts 4 and leaves 52 / 52, score 9960.
B wins, although it cuts more: its halves are small, so fewer cuts follow.

So a plane without cuts always wins, the best balanced first. Otherwise the program accepts more cuts for a more even
split. It looks one step ahead only and never tries a plane that no face lies on.

**Placing the faces.** Faces on the plane go into a child: same direction into *behind*, opposite into *front*. The
new corner of a cut is also put into the neighbour across that edge, so no gap can open.

**Moving parts.** A leaf that holds only a hull becomes the call to that part. If real faces cross a hull, the program
warns and drops hull faces; the order is then not guaranteed.

This description is complete enough to rebuild the program's trees: a small script gave the same tree node by node on
41 of 41 models [T]. The script did not cover hulls, `TRANSP 100` and `-N`.

### Leftovers and history

- **Cutting planes by itself.** One routine looks for flat closed loops of edges through the model and adds invisible cutting
  planes there. Nothing calls it [R].
- **Assembler output.** The program can write a model as 386 assembler source (`.asm`, `.inc`), with drawing commands such as
  `solid_pgon` and `axle_rot`. The switch for it is fixed to `.bin`, so it cannot be reached [R]. It explains options that do
  nothing visible today: `-i` ("includeable") and `-L` ("no lighting"). Models seem to have been program code once, not data.
- **Two graphs.** At every node a second drawing order is computed and thrown away [R].

### Weak points

- Thick planes ignore the order of faces closer together than 0.1 % of the size. A decal that close in front of a
  wall is drawn behind it if it comes first in the file [T].
- Every node compares every face with every other. Still fast enough: 0.4 s for 415 faces, 1.5 s for 963, 4.5 s for 1016
  that need more cuts, on a 2026 PC [T].
- No size check (see Traps).

## What its files say about the `.bin` format

From 11 models built with `-l3` [T]. It shows what LGS wrote, not how the engine reads it.

| Question | Answer |
|---|---|
| Sign of d | n·p + d = 0, for polygons and split nodes |
| Child order | Eye in front of the plane: *behind* is drawn first |
| Lists on a split node | *before*, children, *after*, each in file order |
| Empty child | Never written |
| Node sphere | Tight around the faces of that subtree |

A few header bytes are never set, so two runs on one input can differ in some bytes.

## Not checked

Sliding joints, several moving parts, `@c` objects, the removal of slivers before the tree is built.
