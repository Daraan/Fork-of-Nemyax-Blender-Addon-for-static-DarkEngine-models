Non-planar faces: DromEd test files (research phase 1, 2026-12-25)
==================================================================

Goal: find out how NewDark draws a polygon with more than 3 corners.
No source we could read says it. Each file answers one question.
Built by tools/nonplanar/probes.py. Texture on every face: Book4.
Every file is one object with one face list, not sorted (no BSP tree).
Folder "expected": pictures from OUR OWN simulation, one strip per possible rule. Not the engine.
Compare OUTLINES with those pictures, not brightness: the simulation shades every triangle by its
own slope, the game will not.

Please note which program you test with. A web source says NewDark 1.29 has a second renderer
(Thief2_hwtl.exe). We could not check that. If you have both, a look at np_cull and np_crown in
both is enough.

"Front" below = the side from which the small flag triangle is on the LEFT.
Pieces are counted from the flag piece, left to right, seen from the front.


ROUND 1: the rules (5 minutes)
------------------------------

1. np_cull.bin   What hides the back of a face?
   Four flat squares. Square 1 (flag) is normal. The others lie on purpose:
     square 2: stored normal points backwards, corners are right
     square 3: corners run backwards, stored normal is right
     square 4: stored normal points straight up, corners are right
   Look from the front, camera higher than the squares. Then from the back. Then from the front
   with the camera lower than the squares, looking up.
     front, high   back, high   front, low    meaning
     1 3 4         2 4          1 3           the STORED PLANE decides (normal and d in the file)
     1 2 4         3            1 2 4         the CORNER ORDER on screen decides
     1 4           nothing      1             both tests
     1 2 3 4       1 2 3 4      1 2 3 4       no back-face test at all
   Pictures: expected/np_cull_*.png, top strip = stored plane, bottom strip = corner order.

2. np_fan.bin   Which diagonal does a folded quad get?
   Four pieces lying flat, seen from above and from the side. Pieces 1 and 2 are the same folded
   quad (two corners high, two low); only the first stored corner differs.
   Piece 3 = control "roof" (ridge between the high corners), piece 4 = control "gutter".
     1 looks like 3, 2 looks like 4   the fan uses the diagonal through the first stored corner
     1 looks like 4, 2 looks like 3   the other diagonal (fan from the second or last corner)
     1 and 2 look the same            the engine picks the diagonal itself
   Also: does the texture bend along the fold line, or is it stretched some other way?

3. np_crown.bin   Which corner is the centre of the fan?
   Seven pieces. Piece 0 (flag) is the control: a crown with three spikes, made of triangles.
   Pieces 1 to 6 are the same crown as ONE polygon with 6 corners; the corner list is turned by
   one step from piece to piece. Only a fan from the crown's bottom corner gives the right shape.
   Which piece looks exactly like piece 0?
     piece 1          fan from the first stored corner (what KCTools assumes)
     piece 6          fan from the last stored corner (what openDarkEngine assumes)
     piece 2 to 5     fan from the second to fifth corner
     all of them      the engine triangulates properly; any shape works
     none             no simple fan
   Wrong pieces show a filled triangle or a lopsided crown (expected/np_crown_front.png: top
   strip = fan from the first corner, bottom strip = from the last).
   Extra: fly so close to the right piece that the screen edge cuts it, or the camera almost
   touches it. Does its shape change or flicker?

4. np_fold.bin   A strongly folded face (80 degrees), stored normal in the middle
   Three diamonds with the ridge towards the front. Piece 1 (flag) = control, two triangles.
   Pieces 2 and 3 = one quad each, different first corner.
   a) From the front all three look the same. Walk to the right, about 70 degrees from the front
      (almost side-on). Which of 2 and 3 has the same outline as piece 1?
      (expected/np_fold_az70.png: top strip = fan from the first corner, bottom = from the last)
   b) Walk on, a little behind the pieces (about 100 degrees from the front).
      Piece 1 still shows its near half. Does the piece from a) show it too?
        yes   faces are hidden triangle by triangle
        no    the whole polygon is hidden by its one stored plane
   Pictures: expected/np_fold_az100.png, top strip = stored plane, bottom strip = corner order.

5. np_ngon.bin, np_ngon64.bin, np_ngon128.bin   How many corners may a polygon have?
   Flat discs with 8, 16, 32 corners (np_ngon), 64 and 128 corners. Load them in this order.
   Each disc should be round and complete. A missing or broken disc, or a crash, gives the limit.
   (The file format allows 255.)


ROUND 2: realistic objects (place the "a" and the "m" file side by side)
-------------------------------------------------------------------------
   "a" = as modelled, every face flat.  "m" = faces merged into folded polygons (fans, parts up to
   25 degrees off the stored normal). The "m" files assume the fan starts at the FIRST stored corner.
   If np_crown says otherwise, "m" will show dents and holes: tell me, I rebuild them.

     np_cyl_a / np_cyl_m     cylinder, 16 sides     18 faces ->  10,   810 -> 610 polygon bytes
     np_ball_a / np_ball_m   sphere, quads         128 faces ->  37,  4544 -> 2269
     np_ico_a / np_ico_m     sphere, triangles     320 faces ->  86,  9920 -> 4070

   Walk around each pair. Look at the outline (silhouette) most of all.
     - thin gaps or flicker at the outline of "m" where "a" is closed?
     - patches of "m" painted over nearer parts?
     - brightness or texture different between "a" and "m"?
   Our simulation says: corner-order rule = "m" looks exactly like "a". Stored-plane rule = about
   1 to 2 % of the pixels wrong, near the outline, up to 5 % from the worst side.


ROUND 3: shading (FLAT / GOURAUD / PHONG)
-----------------------------------------
   We do not know yet how the three shaders are written into a .bin. The exporter always writes
   polygon type 0x1B (textured, lit by the corner normals). These files try the other values of
   the two "lit" bits on the same sphere. Please say how each one looks (smooth, faceted, flat
   bright, black, ...), and whether "m" differs from "a".

     np_ball_a   / np_ball_m      type 0x1B   (what we write today; same files as round 2)
     np_ball_a13 / np_ball_m13    type 0x13
     np_ball_a0b / np_ball_m0b    type 0x0B
     np_ball_a03 / np_ball_m03    type 0x03   (what we write for "bright" materials)
     np_ball_afl / np_ball_mfl    type 0x1B, every corner lit with its polygon's stored normal
                                  (our guess at how a FLAT face could be stored)

   Best help of all: three small .bin files made by BSP.exe from the same model with a FLAT, a
   GOURAUD and a PHONG material. We read the difference straight from the bytes.


What to send back: for each file the row or answer that fits, and the program you used.
