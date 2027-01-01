# What DromEd showed, and how to test there

What we know about how the game draws a `.bin`, how sure it is, and how to build test models that give a clear answer. For model
makers: [Building models that draw right](../guide/modelling.md).

All results are from DromEd with NewDark 1.27, Direct3D, game mode, fullbright, December 2026. One computer. NewDark 1.29 with HWTL
has not been tested.

- **Seen**: compared in the game's picture.
- **Inferred**: a rule that fits all pictures so far. Do not build on it without need.
- **Open**: nobody has looked.

## How faces are drawn

| Question | Answer | How sure |
|---|---|---|
| Object with *Renderer > Transparency (alpha)*, also 1.0 | Faces are painted in file order, later over earlier. No depth test inside the object | Seen |
| Object without it | Solid faces are depth-tested, in the editor and in the game. Their order does not show | Seen |
| Glass (material opacity below 1) on such an object | It hides what is stored after it, solid faces too | Seen |
| When is glass drawn? | At once, without waiting, and it writes depth | Inferred |
| A material whose transparency value in the `.bin` is 100 or 0 | Drawn solid, the same pixels as 1.0, with and without the property (2026-12-30, DromEd 1.27 only) | Seen |
| Texture with only alpha 0 and 255 | Right in any order, near and up to 80 units away | Seen (PNG, DXT3, TGA, uncompressed DDS; the last two only up to 25 units) |
| Texture with one or more texels of alpha 1 to 254 | The whole face can hide what is drawn after it, holes included, at every distance | Seen (PNG, DXT3, DXT5; TGA and uncompressed DDS only up to 25 units) |
| The same with `force_alpha_key` in its `.mtl` | Counts as a texture with only 0 and 255: right in any order | Seen (DXT3) |
| DXT1 texture with holes | Solid: the holes show their colour, mostly black | Seen |
| DXT1 with `force_alpha_key` | Holes, right in any order, with dark fringes around them | Seen |
| When is such a soft face drawn? | Not in file order. It waits until another see-through face covers a waiting one on the screen, or until the end. The first face of an object seems not to wait | Inferred, and at least one other rule fits too ([NewDarkViewer](ndv.md#checked-in-dromed)) |
| Soft leaves and half-transparent pictures behind glass | Visible, if the order is right | Seen |
| Two overlapping solid faces in one plane | Can speckle on an ordinary object | Seen |
| `force_full_alpha` in the `.mtl` | Counts as a soft texture, also with hard edges. DXT1 gets holes, without black fringes. With `force_alpha_key` as well, `force_full_alpha` wins | Seen (PNG, DXT1) |
| Object with *Transparency (alpha)* and `force_alpha_key` | The line does not help: file order | Seen |
| Opacity from a `.mtl`, animated opacity | | Open |

So a face needs sorting if the object has the property, **or** the material's opacity is below 1, **or** its texture has any
texel between 1 and 254 and its `.mtl` has no `force_alpha_key`, **or** its `.mtl` has `force_full_alpha`. "The object never turns transparent" is not enough to skip sorting.

A file that is sorted correctly from back to front does not depend on the inferred rule.

## Solid faces first, only see-through faces sorted

On an ordinary object this order is enough: all solid faces first, uncut, then the see-through faces, sorted and cut among
themselves. Compared with full sorting in 48 views and a full circle for each model:

| Model | Cuts, full / this order | Bytes of the faces | Result |
|---|---|---|---|
| Cabinet with crossing glass | 37 / 6 | 3637 / 2490 | same picture |
| The same, glass only as a texture | 37 / 6 | 3637 / 2490 | same picture |
| Mug with see-through beer | 198 / 0 | 17425 / 10393 | same, at most 62 faint pixels |
| Wall lamp | 389 / 0 | 39476 / 26121 | same picture |
| Room with window and lamp | 247 / 0 | 15599 / 6460 | glass right; a door and a trim in one plane speckle |

Layout in the file: subobject node, a call node with all solid faces in its before-list, and as the called node the tree of the
see-through faces. A call node inside a single part works in the game.

Limits:

- With the Transparency property such a file looks wrong. The exporter cannot know the property, so full sorting must stay the
  default.
- Counting soft textures as solid is wrong: the glass behind them disappeared.
- Moving parts with glass have not been tested.
- `order_check` uses the painter rule and reports the solid pairs of such a file. Only pairs with a see-through face count here.

The export option is *Faces to sort* > *Only see-through faces* ([add-on reference](addon.md#only-see-through-faces)). Its files
were checked with the cabinet of the first row: no difference to full sorting in 124 views. This check and the next one used a
test build; the export has a new plane score since, so its trees differ.

## Hidden faces left out

*Leave out hidden faces* ([add-on reference](addon.md#leave-out-hidden-faces)), checked 2026-12-29 with a house, a yard, a wagon,
a gate with four moving parts and a cabinet with door and drawer, 56 to 124 views for each model and pose:

- **No hole** was seen from outside, also not behind parts that move. A search with up to 1000 points for each
  removed face found none that can be seen from outside either.
- With Transparency (alpha) 1.0 the wagon has no order error and the yard a few specks. The house has 0.20 % wrong pixels on
  average; an earlier export with all its faces had 0.73 %.
- Very close (0.2 to 0.85 units) the game sometimes paints a farther face of an ordinary object over a nearer one. Buried
  faces then show through the surface, so the file without them is mostly the better picture. Why it does that is open.
- From inside a closed body its walls are missing. So it is not for a house that the player can get into if its body is one
  closed box.

The finished option was checked the same day with a skeleton (`skelc2`) and two small models with a narrow gap between boxes:

- Skeleton: no missing surface was found. With Transparency (alpha) 1.0, 5 of 48 views have wrong pixels, 0.01 % on average.
- Narrow gaps (0.05 and 0.07 units): an earlier build left out a face that is visible through the gap, and the background
  showed as a line 2 pixels wide. With the finished option the face is there.
- Such a line shows only within a few degrees, so pictures from standard views can miss it. Search the file for removed
  surface that can be seen from outside as well.

## Faces and the tree

| Question | Answer | How sure |
|---|---|---|
| Order inside a raw list | File order | Seen |
| Trees with split nodes, built under H0 | A chair and a signpost in exact order: 0 wrong pixels in 48 views each, with the Transparency property | Seen |
| Split nodes with a zero plane (`fork_a`, `fork_b`) | As in View.exe | Seen |
| Trees built with split planes set by hand, see-through faces (2026-12-30) | Right from every side, with and without the plane's face in the model: 140 views each | Seen |
| How is a face with many corners filled? | As a fan from the first stored corner | Seen |
| When is a face hidden? | If its stored plane **or** the order of its corners on the screen points away. The whole face goes at once | Seen |
| Concave or folded face cut by the edge of the screen | Changes its shape. Triangles stay right | Seen |
| Corners per face | 64 work, 128 crash DromEd. Nothing between was tried | Seen |
| Size limit | A face that starts at byte 65527 and ends at 65564 is drawn | Seen |
| A face that starts beyond byte 65535 | Its address does not fit into the file's 16 bits | Not tested |

## Joints

| Question | Answer | How sure |
|---|---|---|
| Axis | The part's own x axis, for turning and sliding | Seen |
| Numbers | DromEd's *Joint N* is joint N-1 of the file. The dialog has *Joint 1* to *Joint 6* | Seen |
| Units in the dialog | Degrees and world units | Seen |
| Order while a door is open | Right within its limits (shut, 40 and 90 degrees), wrong outside them (-40 degrees) | Seen |
| Two moving parts that pass each other | Can be in the wrong order in some positions (lamp, arm over shade) | Seen |

## How visible is an allowed overhang?

| Model | Overhang | In the game |
|---|---|---|
| Yard, wagon, bush | below 1 % | right |
| 4aTree | 2.1 % | acceptable: thin slivers between leaves |
| House, Normal | 3.4 % | not acceptable: rafters show through the roof in a regular pattern |
| House, Thorough | 2.6 % | acceptable; one gable board is worse |

The percentages are of the add-on's present rule, which limits the area. Earlier tests limited the depth; their numbers cannot be
compared. Tested with the Transparency
property. In camera steps past the house and the tree the errors did not flicker. More numbers: [plane-choice.md](../research/plane-choice.md).

## Building a test model

Lessons from the tests of December 2026. Several "errors" were in our test models, not in the exporter.

1. **One question per file.** Write down what each possible answer would look like before anyone starts DromEd, including
   "something else".
2. **Ship a control that must look wrong.** If the control looks right too, that view proves nothing. A mug's wrong file looked
   right from the side; only the views from above counted.
3. **Change one thing only.** Two files with the same faces, and only the order different. Then compare pixels at the same camera
   position. Two shots of the same file show how much difference is noise.
4. **Give every face a pattern or its own colour.** One bush had a single texture coordinate for all faces: one flat colour, and
   no error could ever show.
5. **Say which property the object needs.** With and without *Transparency (alpha)* are two different tests. Our first probe
   of December 24 had the property set, which came out later. For five days we believed that no object is depth-tested.
6. **Look at the model from where the interesting face can be seen.** The glass of one large model was not visible in any
   of our six views, so the comparison proved nothing.
7. **Order by hand only if you check it.** Run `order_check` on the reference too. One hand-sorted reference was wrong
   between two neighbours and looked like an exporter bug.
8. **One case that looks right is not a rule.** A half-transparent picture was right in front of a solid face in one file and
   wrong in the next.
9. **Test a rule on files it was not made from.** Our first rule for soft faces matched every picture we had. The next
   reordered copy refuted it.
10. **Names:** `.bin` names of at most 8 letters are easy to type, texture names have at most 16 with the extension. Give each package its
    own texture names, or two packages replace each other's pictures.
11. **Joints:** move every part to both limits and the middle, and write DromEd's number (*Joint 2*) beside the file's
    (`@s01`).

What to put into the package: the models in `obj`, textures in `obj/txt16`, a README with camera side, question and expected
picture for each file, and pictures of a simulation, marked as such.

## Reading the numbers

- **Wrong pairs** (`order_check`) is strict. It counts pairs that hardly show. Use it to prove that a tree is right, not to say how
  bad a tree looks.
- **Wrong area** and the **largest connected patch** say how bad it looks. One large hole and many slivers can have the same area.
- Compare **per model**. A sum over all models is decided by the biggest one.
- The checker sees leaves as solid rectangles and looks from outside. It says nothing about texture alpha.
- If two very different files have almost the same number of errors, suspect the checker first.
