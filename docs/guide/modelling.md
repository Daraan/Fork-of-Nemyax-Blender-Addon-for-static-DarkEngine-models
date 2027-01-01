# Building models that draw right

How to build a model that looks right in the game and fits into the file. The add-on sorts and cuts the faces for you; these
rules make its work easier.

Contents: [The short list](#the-short-list) · [Does the order matter for my model?](#does-the-order-matter-for-my-model) ·
[Parts that touch](#parts-that-touch) · [Faces in the same plane](#faces-in-the-same-plane) ·
[Leaves, grates and glass](#leaves-grates-and-glass) · [Moving parts](#moving-parts) · [Size](#size) ·
[Check it in DromEd](#check-it-in-dromed)

## The short list

1. Let parts **end at** each other. Do not push them through each other.
2. Delete faces that nobody can see.
3. Never put two visible faces of different materials into the same plane.
4. Give leaf and grate textures **only alpha 0 and 255**, no soft edges.
5. Use few see-through faces, and do not let them cross without need.
6. Keep flat areas as one face with up to 64 corners. Do not triangulate the model yourself.
7. Put the origin of a moving part on its hinge, and tick the axis it moves on in its limit constraint.
8. Try the exported model in DromEd, once with *Renderer > Transparency (alpha)* if it will have that property.

## Does the order matter for my model?

The game draws objects in two ways (seen in DromEd, NewDark 1.27):

| Your object in DromEd | What the game does | What needs the right order |
|---|---|---|
| Has the property *Renderer > Transparency (alpha)*, even with the value 1.0 | Paints the faces in the order of the file | Every face |
| Does not have it | Compares the depth of solid faces | See-through faces, against each other and against solid ones |

A face is **see-through** if one of these is true:

- its material has an *Alpha* below 1 (glass),
- its texture has a single pixel with an alpha between 1 and 254.

A solid texture, or one with only alpha 0 and 255, is not see-through in this sense: holes stay open in any order.

The `.bin` does not say which property the object will get in DromEd. That is why the export sorts every face by default. Keep
it that way unless you are sure.

If you are sure that the object will never get the property, *Expert options* > *Faces to sort* > **Only see-through faces**
gives a much smaller file: solid faces are not cut at all.

## Parts that touch

Where two parts run through each other, faces must be cut. Each cut makes the file bigger, and each piece can be cut again.
The same fence (5 posts, 3 rails), built in three ways:

| How the rails are built | Faces in Blender | Cuts | Size of the faces |
|---|---|---|---|
| Three long rails run through the posts | 48 | 82 | 4810 bytes |
| Short rails end at the posts | 102 | **0** | 3774 bytes |
| The same, hidden end faces deleted | 78 | **0** | **2886 bytes** |

More faces in Blender can therefore give a smaller file.

- **Long part through many others:** divide it at the others.
- **Hidden faces:** delete ends inside a wall, the underside of a floor plate, the back of a sign on a wall. They cost bytes
  even without a cut. A garden shed went from 277 to 233 cuts when its hidden faces were removed, although it had gained some
  cloths and posters.
- *Expert options* > **Leave out hidden faces** does this for you, also for the hidden part of a face. It needs closed parts: a
  box without its bottom hides nothing. Not for a closed body that the player can get into, and not for an object that
  becomes see-through in the game.
- **Do not divide without a reason.** The same shed with every box divided into two halves that touch or slightly overlap needed 477 cuts.
- **Crossing leaf cards** need cuts and that is fine: 2, 4 and 6 cuts for 2, 3 and 4 double-sided cards through one line.

## Faces in the same plane

If two faces lie in exactly the same plane and overlap, the game cannot say which one is in front. They can speckle or
flicker. Sorting does not help an object that is drawn with a depth buffer.

Seen in DromEd: a door and the skirting in front of it shared one plane, and the skirting became a mix of both colours in some
views.

- Move the front one out by a small step, or
- cut the hidden area out of the rear face, or
- put both into one texture.

A sign or stain on a wall also needs a small distance from the wall.

## Leaves, grates and glass

**Save leaf and grate textures with hard edges.** If all pixels have alpha 0 or 255, leaves are right in any
order, near and far, on an object without the Transparency property.
One single pixel with a value in between is enough to spoil it: the whole face can hide what lies behind it, also in its
holes. Even a solid part with alpha 254 did so.

This happens easily:

- a brush or scaling with smooth edges,
- *feather* or *anti-alias* on a selection,
- a tool that saves 254 instead of 255.

**DDS and TGA:** the same holds for `tga`, for DDS without compression, and for DXT3 and DXT5. Most leaf pictures in these formats have soft edges. **DXT1** is drawn solid, so
its holes become dark cards. One line in the texture's `.mtl` helps in both cases:

```
force_alpha_key
```

Then the picture counts as one with hard edges, and even an unsorted tree looks right. DXT1 pictures can get dark fringes around
the holes; DXT3 looked cleaner. Seen in DromEd and `Thief2.exe` 1.27. The line does not help on an object
with the Transparency property. Do not add `force_full_alpha`: it wins, and the edges count as soft again.

If you want soft edges, the export must sort these faces. Both settings of *Faces to sort* do.

**Glass** hides whatever is stored after it, solid things too. The default export takes care of that. Give a pane a front and a
back face only if both sides can be seen, and avoid panes that cross.

If one texture is used for glass and for solid parts, use two materials.

## Moving parts

- A part turns around, or slides along, **one axis of its own**: the one ticked in its *Limit Rotation* or *Limit
  Location*. A door that turns about a flat axis tips over instead of swinging.
- **DromEd counts joints from 1, the file from 0.** `@s01door` is joint 1 of the file and *Joint 2* in DromEd. DromEd has
  *Joint 1* to *Joint 6*, so the numbers 0 to 5 can be moved.
- The order is right only **within the limits** you set. Opened the other way, a tested door was drawn wrong.
- Two moving parts whose paths cross can cover each other wrongly in some positions. Keep their paths apart.
- *Joint Positions* in DromEd puts a part into a position at once. Good for looking, not a test of the movement.

## Size

All faces together have 65535 bytes. A face costs 13 bytes and 6 more for each corner:

| | Bytes |
|---|---|
| One square | 37 |
| The same square as two triangles | 62 |
| One face with 8 corners | 61 |
| The same as six triangles | 186 |

- Leave flat areas as one face. *Merge faces* Flat (Expert options) joins triangulated ones at the export.
- **At most 64 corners.** DromEd crashed on a face with 128 corners; 64 worked.
- **Flat and convex** faces are safe. A hollow (concave) face changed its shape in the game when the edge of the screen cut it.
  *Repair bad faces* splits those for you.
- If the model does not fit, look for parts that cross before you remove detail, or try *Leave out hidden faces*.

If the export allows an **overhang** to make a model fit, small pieces may be drawn in the wrong order. How bad that looks
depends on the model:

- Errors stand out most on plain walls, roofs and boards. A house with 3.4 % did not look acceptable.
- Leaves hide them better. A tree with 2.1 % was acceptable.

More: [A model that is too big](README.md#a-model-that-is-too-big).

## Check it in DromEd

1. Place the object. Turn on fullbright, so that light does not hide mistakes.
2. Without *Transparency (alpha)*, look through every glass and every leaf. Is something behind it missing?
3. If the object will have *Transparency (alpha)*: set it to 1.0. Now each mistake in the order shows, while the colours stay
   the same. Compare the solid parts with the object without the property. For glass and soft-edged textures that picture is no
   safe reference: it can be wrong too.
4. Look from all sides, from above and below, and from close by. A mistake often shows from a few directions only.
5. Move each joint to both limits and to the middle.
6. If a texture must show an error, it needs a pattern. On one plain colour a wrong order cannot be seen.

[NewDarkViewer](ndv.md) shows most of this without DromEd. The game has the last word, above all for soft-edged textures.

How these rules were found, and what is still unknown: [What DromEd showed](../dev/dromed-findings.md).
