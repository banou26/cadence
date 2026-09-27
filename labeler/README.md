# Layer labeller

A local page for labelling a shot's layers by hand, one pixel at a time where it matters and one paint region at a
time where the ink allows. It is the owner's tool for the reference the pipeline is measured against
(`tests/reference/`), so what it writes is exactly what `tests/reference/sheet.ts` and `tests/reference/score.ts` read.

```sh
node --import tsx labeler/server.ts market-pan      # then open http://127.0.0.1:4610/
```

Frames are made ready as raw RGBA at start (all 117 of market-pan in 24 s) and the page keeps the 8 ahead and 4 behind
loaded, so stepping shows a frame in a few milliseconds and a jump to a far one in about 0.2 s. Scripted checks start
their own server on another port with a labels directory of their own (the fourth argument), never the owner's.

It needs the shot's frames (`work/shots/<shot>/`) and its reference data (`work/reference/<shot>/`: `camera/`, the change
map in `motion/`, a plate in `plate2/` or `plate1/`). Labels are saved a moment after every edit to
`work/reference/<shot>/manual/f<frame>.labels.bin`: one byte a pixel in frame coordinates, 1 scenery, then the layers
(2 woman, 3 girl, 4 green, 5 red, 6 armored, 7 hood on market-pan, 8 animated: any figure). Nothing leaves the machine: the server listens on
127.0.0.1 only.

## Working a shot

The camera is solved, so the page can hold the scene still (`G`, on by default): flipping frames with the arrows,
scenery and anything standing still stay put on screen and only what moves moves. A drawing is held on threes (every
redraw lasts three frames) and a still figure holds its pose longer, so a drawing is labelled once and carried:

1. Pick the layer (`1` to `6`), fill its paint regions (`F`, one click per region; the fill stops at the ink and
   claims the outline with it), and brush (`B`) or lasso (`L`) what the fill cannot reach. The right button erases.
   A character's shadow on the ground is part of its layer: it moves with it.
2. `J` carries the layer to the next frame and goes there (`Shift+J` to the previous one): that frame's copy of the
   layer is replaced by this one's, moved through the world, with protect on never over another layer. Where the
   drawing held it is copied as it is; where it was redrawn or walked, each pixel takes the label of the patch it
   came from (`labeler/app/flow.ts`), so a redrawn arm or a walker's next drawing is mostly there already. The message
   says when the layer is redrawn there (`C` shows what changed). Press it again for the frame after.
3. `A` adds the layer, or the part of it selected with the move tool, to every other frame where it still shows: a
   shadow or a held body labelled once is given to the whole shot, to the sub-pixel, and nowhere it was redrawn or
   walked over. `Shift+A` takes the last spread back from every frame.
4. `H` takes the layer from the nearest earlier frame that has it (`Shift+H` from a later one), the start for a
   drawing that moved.

`P` starts the current layer on this frame from the proposal, `Shift+P` every frame that has none of it yet (`Shift+A`
takes a whole-shot start back): masks the extraction methods make, by default where the anime segmenter and SAM 2.1
agree (`work/reference/<shot>/combine/e-and`; `PROPOSAL=<dir>` on the server names another, `f<t>.mask.bin` a frame).
Layer `7`, animated, holds everything a composited layer holds whichever figure it is: with it the reference becomes
correcting the proposal (the background a figure frames, the soft edge, ground shadows) rather than drawing.

`I` starts the current layer from the earlier reference labels where a key frame has them (12, 24, ... 116; `Shift+I`
every layer; undo takes it back). `V` moves the current layer on the frame: drag it (a live preview, one undo step), or first right-drag a lasso round
the part to move (a weapon that moved), `Esc` drops that selection. `Alt+arrows` nudge it a pixel, `Alt+Shift+arrows`
ten. With protect on, what lands on another layer leaves it be and is dropped (the message counts it).

`Delete` (or `Backspace`, or `X`) clears the current layer from the frame, `Shift+Delete` every layer; undo brings it
back. `Q` protects the other layers: painting only takes scenery, erasing only removes the current layer.

## Views

`T` tint, `O` outlines, `S` the current layer alone over a checkerboard, `D` what is off the reference plate (where the
plate knows the scenery, a pixel over the wand's threshold is tinted: what differs is a drawing), `C` what changed
since the previous frame, `N` the previous frame faintly over this one. The wheel zooms at the cursor, the middle
button or Space with a drag pans, `Z` fits the frame. The timeline below has a row per layer, filled where a frame
has it; blue marks key frames with earlier labels, green frames saved, orange frames waiting to save.

## Tools

- **Fill** (`labeler/app/bucket.ts`): the 4-connected region of the clicked colour (within `tolerance` of it) that no
  ink crosses, then up to `edge` pixels of its outline: the anti-aliased ramp darkening towards the line, then the
  line; once a path is in the ink it takes only ink, so the far side's ramp stays its neighbour's. Ink is a pixel under
  `ink` luma at least 20 darker than the brightest within 2 of it, so a line is ink and the inside of a black coat is
  not.
- **Wand**: the connected region off the reference plate by more than its threshold, the plate's unknown counting as
  off it. Best on a figure over scenery the plate knows.
- **Carry** (`labeler/app/flow.ts`): around the layer, each pixel that the change map says changed looks for the
  5x5 patch of the frame before that fits it best within 8 pixels (and within 8 of the layer's own motion, found over
  its inner pixels), and takes the label there. A pixel whose own colour did not change keeps the plain copy, and a
  match adds the layer only where it fits at least twice as well as staying put: at the edge of a held figure beside
  a redrawn neighbour a patch straddles both, and its best fit would drag one's label onto the other. Measured on the
  owner's woman over 23 frames where she is redrawn: 18,443 pixels left to fix against the plain copy's 23,551, and
  under half on the first ones (the raised arm at 14 to 29); where her arm moves off the dark sleeve behind it (77)
  it takes part of the sleeve, which is the case to look at. On a held frame it is the plain copy, at once; on a
  redraw about half a second. The note reads the held share, the part of the layer whose world point did not change
  densely (5 or more of its 3x3 changed), so the one pixel lines the camera's sub-pixel phase leaves along still edges
  do not count: 99 to 100% between redraws of the woman, 93 to 96% where her weapon is redrawn.
- **Spread** (`spreadLayer` in `labeler/app/propagate.ts`): a pixel of the layer goes to another frame where that
  frame's pixel and its four neighbours are each within 14 of this frame read at the same world point, bilinearly.
- **Alignment**: each frame is drawn where the solved camera puts it, to the sub-pixel, so what holds still in the
  scene holds still on screen; drawn smoothed (`M`, on by default) it is still to the code (market-pan's frames 88 and
  89 at 6x: 1.7 codes apart, 6 as pixel squares, 10 with one frame a pixel off). Labels stay on each frame's pixels,
  and a carry moves them by the difference of the two frames' whole-pixel places in the world, so a layer carried
  through the whole shot stays within a pixel of where it was drawn. Rounding each step's shift instead drifted 4
  pixels over market-pan's pan, which the owner was nudging back by hand at frames 31, 35, 38, 52, 62, 82 and 93.

`window.labeller` exposes the live state for scripted checks.
