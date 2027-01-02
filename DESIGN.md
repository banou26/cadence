# Cadence design

24000/1001 fps anime to 60000/1001 fps (or any rate). Where the whole picture moves as one image (a pan, a
tilt, a zoom) it is resampled continuously; drawings stay on the animator's timing; no output pixel blends
two drawings. Other compositing motion (a backdrop under held drawings, paintings at different speeds) is
converted only when asked for: automatic mode plays it as the original (section 6).

This file is the contract between the modules. Change it in the same commit as the code it describes.

## 1. Principles

1. **Stay on the source frame.** An output frame at time `t` (in source frames) is built from the one source
   frame nearest to it, `n = round(t)`, moved. Nothing is ever moved by more than half a frame of motion, and at
   a whole `t` on a track that moves every frame the output equals the source frame. (Every drawing changes
   half a source frame, 21 ms, earlier than a plain repetition would show it.)
2. **Only relative motion needs a decomposition.** Content that shares a transform track is never separated:
   it moves as one image. A layer is split from what lies behind it only where the two move differently, which
   is exactly where the frames carry the evidence to split them.
3. **Evidence is gated.** A pixel counts for one reading over another only where the two readings predict
   values that differ by more than twice the noise threshold (the tracker compares means over 3 x 3, so grain
   averages out; the layers stage compares the two readings at the pixel).
   Everywhere else grain would pick a side (on encoded footage it picks "held still"), so the pixel is
   undecided by construction and takes the label of the region it sits in. An undecided region renders the
   same under either reading, as long as it is kept whole.
4. **Do no harm.** Where no confident model exists the content keeps its source timing (identity track). A
   motion that is drawn (a redraw that carries the travel) is animation and is never smoothed.
5. **Measured, never eyeballed.** Every stage is scored on synthetic shots with exact ground truth and on real
   shots by predicting source frames the stage did not read.

## 2. Conventions

- Time `t` is in source frames. Source frame `n` is shown on `[n - 0.5, n + 0.5)`.
- Pixel `(row i, column j)` has its centre at `x = j`, `y = i`.
- Images are `torch.float32` tensors `(C, H, W)` or `(N, C, H, W)` in `[0, 1]`, gamma encoded RGB as stored
  (compositing is modelled in the stored values). A whole shot stays on the GPU as `uint16`.
- A transform is a `3 x 3` matrix in homogeneous pixel coordinates. A track matrix `M(n)` maps track
  coordinates `u` (the layer's own still space) to screen coordinates at frame `n`: `x ~ M(n) u`.
- To render at time `t` from frame `n`, an output pixel `x_t` reads frame `n` at `x_n = M(n) M(t)^-1 x_t`.
- "Codes" are 8 bit units (1 code = 1/255), used for thresholds and reports.

## 3. Shot model

A shot is `N` frames `I_n`, a set of **tracks** and, per frame, one **layer** per track.

**Track** `g`: a matrix `M_g(n)` per source frame and a continuous `M_g(t)`. A track is a rigid compositing
motion: the camera, a multiplane painting, a sliding cel, or the identity (content that holds still on screen).
Motion models, simplest that fits: translation, similarity, homography. A track is only reported when its
motion is rigid: the same content, moved. Motion that comes with a redraw of most of its support is animation
and stays on the identity track.

**Stepped tracks.** Some shots move the camera on twos or threes: the content holds for 2 or 3 frames, then
steps rigidly. The frames of a hold carry exactly equal matrices (decided by a test on the frames before any
refinement, never by comparing refined numbers), and the continuous track passes through each hold at its
centre time. A hold longer than 4 frames is a rest: the track stays on it, and enters and leaves it so that
the step beside it takes as long as the other steps. Footage often carries a small shake on ones on top of
everything (a fraction of a pixel, the same for every track). It is not measured: a track on ones keeps it in
its motion; a stepped track drops it, so its holds stay exactly equal and the shake stays in the source pixels
as it was (holds are found because the interval test tolerates it).

**Layer** of track `g` at frame `n`: premultiplied colour `P_g^n` and transmission `T_g^n` (per channel, 1 where
the layer lets everything behind it through), both on frame `n`'s pixel grid. Tracks have one depth order per
shot, index 0 at the back. The frame is the over composite

```
I_n = P_top + T_top * (P_next + T_next * (... P_0))
```

and the decomposition is exact: recomposing frame `n` returns `I_n` to float rounding. Grain belongs to the
paint under it and moves with its layer. Structure that no layer explains (a flake of snow, a spark, paint
whose plane was not found) is not moved by a layer it does not belong to: it stays on the identity layer and
keeps its source timing.

**Render** at `t`, `n = round(t)`: warp each layer's `P` and `T` by `M_g(t) M_g(n)^-1` and composite in the
same order. A back layer is **completed** first where a front layer covers it at `n`: from the nearest source
frames that surely show that point of its track uncovered (no front label within 3 px, the frame's own transmission over its hold letting everything
through, and like the plate or proven to move with the track to both their neighbours), then from the median of every frame that surely shows it. Where the frame's own back pixels within 8 px lie, at their mean, over 24 codes from that median's, the frame is under a light the plate does not hold, and the median is shown under it: their mean and their one gain on it, pulled to 1 (ep-a304, ep-a328, shot 326: hairlines and cracks of unlit paint through trees). Under 24 codes it is the plate's own error and a neighbour's pixel completes better. A pixel that would show a
point no frame surely shows holds still with the layer in front: it steps as the source does. A pixel that
moved with the backdrop to both neighbours, while the backdrop carries it 2 px or more, never holds, and a
pocket holding one is not held whole: proof of motion outranks the plate and every hold.

**Transmission** covers three cases with one formula: an opaque cel (`T = 0`, `P = I`), an antialiased or
defocused edge (`0 < T < 1`), and a light, a glow or a translucent layer (`P = I - T * B`, one T for three channels; a screen with one value fits none of the measured lights). The layer type carries it per
channel; the layers stage solves one value for the three channels (a per channel glow rule measured the same
with and without on the footage at hand, and was dropped).

**Lighting.** A low frequency difference between a frame and what the tracks predict (a flash, a glow's halo, a
slow darkening) is carried by the identity layer as an additive field, so it stays where it was on screen and
never makes moving paint look like a mismatch.

## 4. Stages

```
frames -> tracks -> layers (plates, planes) -> render -> encode
                                        \-> evaluate
```

In automatic mode layers and planes are not made: a shot is moved as one image or plays as the original
(4.5, Mode per shot).

### 4.1 Tracks (`cadence.tracks`)

1. Candidate motions per pair of frames: the peaks of the phase correlation of high passed luma on overlapping
   bands and tiles (planes a few pixels apart merge into one peak on a whole frame), the identity, and for non
   translational motion a robust coarse to fine direct alignment started from a peak. Each level starts its
   brightness offset at zero. Only the transform carries over to the next level. Each candidate is refined
   on its own support only, with a fixed scale.
2. Per candidate, the pixels it explains **decisively** (interval test, gated as in principle 3). Where no single
   pixel decides (dark, low contrast paint), a cell of pixels may: the robust energy of the cell under each
   candidate, with a margin grain cannot reach.
3. Motions are linked into tracks over time by where their decisive pixels sit in the track's own coordinates.
   **Linking is coarse in time first.** On a shot that moves on ones the pairs are frames 2, 4 or 8 apart (the
   largest that leaves 24 pairs): planes a few pixels a frame apart are then far apart and the chains hold; the
   chain is spread over the frames between and every frame is measured at full resolution. Where a coarse pair
   is a redraw, its frames are judged one by one, nearest a move first; a measure over a pixel off the trend of
   the moves around it counts only where the frames prefer it, and a track slower than a pixel a frame keeps its
   coarse inference there. On a shot linked on consecutive frames because it is short, and that does not step, a
   candidate off the line is taken where it is the nearest move at another speed (a quarter of it or more along
   it, within 1 px plus 5% across it), the frames on the chain's region prefer it to the trend and a tenth of
   that region shows texture (s1-day-pan's tilt eases out by 24 px a frame over one pair); a drawing redrawn
   aside is no change of speed, nor is a stop (ep-a190's backdrop slides 100 px over two pairs while the rest
   holds, then the whole frame drifts 2 px a frame), nor what a few pixels of soft ground prefer (ep-a381). The live
   player links a longer shot on consecutive frames too, when it found no moving track in it and has time (section 7). On consecutive frames, a move whose neighbouring pairs move, over 1 px plus 5% off the curve through the moves on both sides and holding under half the cells its nearest move holds, is a redraw at the candidate within that tolerance holding the most cells, where one holds any (s1-day-pan's tilt at pair 28: -80.9, not -85.9), else at the curve. A chain ends where its region inside the frame is down to a tenth of its seed's (a
   sliver leaving the frame is not trusted). Past a chain's ends a track is extended frame by frame while the
   frames show it moving; each frame is measured from its trend refined first at half resolution, where grain
   fixed to the screen averages out, unless that moves it 2 px or more (from the trend at full resolution
   ep-a92's wall came out 0.9 to 1.7 px slow a frame and the trend carried each lag on; with no limit a region of 13 cells left ep-a33's weak track for the fast plane over 22 pairs); a frame where its region holds still ends it, even where the guessed step would carry
   the region out of the frame. The region there leaves out what the identity explains decisively against the
   trend (ep-a92's wall slid under a held head and stopped five frames early). A frame judged that is not a move within a pixel of its trend is searched, for every track, on what neither the identity nor a track found before explains, in its region and what its trend brought into the frame: the least robust difference at quarter resolution within 3 px plus the trend (from standing still to twice as far), refined; kept where 8000 such pixels show, the least is off the window's edge, three parts agree within half a pixel plus 2% and, over a pixel off the trend, the frames prefer it to the trend (of the pixels that tell the two apart the trend is the closer on under a third: a smaller difference alone took a step 26 px along stripes); else the guess stays (s1-day-pan's background past frame 26: within 0.2 px of crops to the last frame). A chain's redraws past its first and last move are judged so too (shot 243's last two steps were its last move, 2.5 and 5.7 px short). A shot that steps is linked on consecutive frames. A chain that steps does not continue one that
   starts on ones (a pan was split in two by a drawing on threes). The identity's support comes from the linked pairs. A track needs coherent support over at least 3 pairs. The identity track always
   exists. A pair in which a track's own content is redrawn or hidden does not fix the track's step: it goes on
   at the speed of its neighbouring steps (continuity of velocity), never at the motion of whatever moved or hid
   it. A pair where a motion against the trend explains the track's region ends the chain (a reset is not a
   redraw).
4. Holds are decided per pair on the track's support, before any refinement; then one matrix is solved per
   hold, jointly over several baselines so the track does not drift.
5. A stepped track is kept only if its steps are rigid: a step must explain about as much of the track's
   support as a held pair does. Otherwise the steps are redraws and the content keeps source timing. A track is
   kept only if it predicts its own frames: each knot, dropped in turn, must lie within 5 px (at the median) of
   the curve through the others. Last, a track is kept only if its steps reproduce its content: over its
   measured moves, at the median, at most 24% of the textured points of its region that pass the interval test
   may lie over the threshold outside what the next frame shows within a quarter pixel of the read. A drawing
   retraced at every step fails this (a walking figure, a leaping archer, a seated figure's head); a painting
   or a cel that is slid passes (23 shots: kept 0.02 to 0.22, dropped 0.26 to 0.46; the margin is thin).
   A translation track is dropped where a similarity refined on its region from its moves is over 1% from
   scale 1 at the median: it fits a piece of a zoom whose seed a figure held in front pinned to scale 1
   (ep-a381's ground zooms out 2.6% a frame about a boy who holds; a corner of it, moved as a translation,
   tore rocks). Refined, such a corner reads 0.974 on a synthetic zoom; the 55 translation tracks of the
   shot folders read at most 0.15%.
   Two kept tracks whose steps agree within 1 px plus 5% of the first's on 80% of the frames where both move (at
   least 3), and whose travel over each run of such frames agrees as closely, are one track the linking split: their
   chains are joined, solved again after every other kept track and kept if they pass the checks above (on seven
   episodes the join fires on 47 of the 445 shots with two or more moving tracks: 5 shots newly kept, all fit; 6
   kept shots move a fraction of a pixel; 3 fit shots are lost, the joined track then leading the gate's shares, and
   one of the three joins two weak tracks 9.7 px apart vertically, within 5% of their 366 px horizontal travel).
6. `sample(track, t)` gives `M(t)`: a C1 shape preserving cubic through the knots (no overshoot at a rest).
   Past its first and last knot the track goes on at the speed it has there while the shot's frames are shown
   (half a frame before the first, half a frame after the last), so a shot cut in mid motion moves up to the
   cut. With `ends` (the policy's, `cli.Policy`; off by default, `--end-hold on`) the track holds at its first and
   last knot instead (edge3, 11 Dec 2026): no frame of the shot shows what moving on would bring in at the edge, so
   the outputs past the shot's end frames are those frames, to the bit. A layered or planes shot's backdrop holds still past the ends, since moving on would uncover paint that no frame
   near shows. Knots and the cubic, and its holds (`tracks.runs`), are made once per track and dropped
   with its matrices.
7. The tracker reads a value back from the card only where the host decides on it: uploads go through pinned
   memory without waiting, the scale matrices and their inverses are made once, and the greedy cover runs on
   the card and is read once a call (60 episode shots: 12 waits a source frame where there were 78, 0.64 of
   the tracker's time, every track equal to the bit). The first stage (`tracks.candidates`) is made apart and can be handed to
   `estimate`.

**Interval test.** Frame `a` at `x` matches frame `b` under a warp when `a(x)` lies within the min and max of
`b` over the 3 x 3 around the warped position, widened by the noise threshold. It ignores the resampling
difference between two frames and so is far quieter on held pairs than a plain difference.

**Noise threshold.** Measured per shot: the 99.5th percentile of the interval residual over the pixels the
kept candidates explain, on pairs that move (an exact copy says nothing about the noise). Never a constant, never a median absolute
deviation (held pairs of encoded footage are bit identical over half the frame).

**Support.** A track's support is the share of the frame it explains decisively, averaged over the pairs. A moving
track's support counts, per pair, only the candidate its chain moves with (`tracks._support`); steps gained past
the chain, a redraw pair's step and a search change its matrices, never its support. So no moving track carries
more than the mean over the pairs of their strongest candidate other than the identity (`tracks.reach`); whatever
lets a track's support count anything else must change that bound in the same commit. The
identity's leaves out the pairs where a moving track holds on its own region: that content follows both.

A shot whose only track is the identity is passed through. A shot with one moving track and nothing decisive on
the identity needs no plate and no layers: every output frame is the source frame moved, and pixels entering
at the border come from the nearest source frame that shows them. A border pixel that no frame shows
keeps what its own source frame has there: a strip that steps as the source does, never a smeared edge. A border strip comes from the nearest frame that
shows it even when a figure redrawn between the two frames stands at the border: its next pose then shows in
the strip a fraction of a frame early (market-pan: about 10 px in four outputs, found only by enlarging).
Keeping the source frame's own columns there instead was tried and is worse: what stood in those columns has
just moved inward with the picture, so it shows twice (a doubled face at the border, seen by the visual check).
With `own` (`render.at`; the policy's fill 'own', `cli.Policy`; 'neighbour' is the converter of before 11 Dec), a
side whose strip lies under 1.5 px past frame n (`render.STRIP`; a strip one or two pixels deep) takes nothing from
another frame: it keeps the moved frame's own edge, the warp's outermost pixels as its taps reach them, not frame n's
unmoved columns (edge3's P, 11 Dec 2026: the looks saw lines and specks where a
neighbour filled such a strip; within 1.5 px the warp's own edge continues the picture). A strip that deep is never
bare and is not read at the seam (4.5, the edge).

### 4.2 Layers under held drawings (`cadence.layers`, `cadence.plates`)

One moving backdrop under drawings that hold still on screen. Automatic mode does not use this stage
(`cli.AUTO_LAYERS` is off, section 6): it runs when layers are asked for (`--mode layers`) or with the switch
on. Per frame `n`, with its neighbours `n - 1`, `n + 1`:

1. **Evidence.** Each neighbour is read twice: under the backdrop's step and holding still. A reading passes
   where the pixel lies within the noise threshold of what the neighbour shows within a quarter pixel of the read
   position (a 3 x 3 range is so wide on texture that the wrong reading passes by chance). A neighbour counts only
   where the two readings differ by more than twice the threshold. A pixel is *front* when it held, *back* when
   it moved with the backdrop to every neighbour (*once*: to at least one), *lost* when a neighbour could tell
   but no reading passes (a redraw, or its place there is covered), undecided otherwise. When the front moves, a
   neighbour across which it is redrawn (over 2% of what the other neighbour proves front lies over 24 codes
   outside its 3 x 3, and more than the other way round) proves nothing moved with the backdrop: the new drawing
   stands where the backdrop's step puts it. It counts for no *once*, and a pixel only its backdrop reading
   explains is *lost*, so the plate decides (s1-day-pan: an 18,000 px hole in her cape). Held drawings keep the
   old rule. The lighting change between the pair is removed first.
2. **Plate.** The backdrop's median over time: first from the pixels that moved with it (a flat undecided
   pixel may be a held drawing's inside: a sleeve covering one point of a bookshelf in 10 of the 15 frames that
   show it made the plate sleeve grey there, and the bookshelf was then held as unlike the plate), then rebuilt
   twice from the labels. A frame where nothing can be told (the camera rests) gives no plate anything, the
   sure one included. A frame gives a plate pixel only where the whole
   resampling kernel reads pixels it may use. It decides what the neighbours cannot when labelling, and never
   reaches the output: its median holds every labelling mistake of the shot.
3. **Labels.** Front: front by evidence, or lost and unlike the plate, or flat and unlike the plate with a pixel
   proven to hold nearer than one proven to move. At the shot's first and last frame, also lost where the plate knows nothing within the backdrop's step: nothing can tell it, so it keeps its source timing (street-busy's bear at frame 0 was held by a 50.5% vote and its claws frayed at 0.4 s). Back: once, or lost and like the plate. The backdrop is the
   best supported moving track, the front the best supported other one. When both move, every pair of frames on which they
   move 4 px or more apart votes for the track that carries the outline between their proven pixels, and a 1.5
   majority decides which is in front (s1-day-pan: the figure, 10% of the frame in support against 2.6%, was
   taken for the backdrop and tore; the owner saw it). Pairs under 4 px apart do not vote (ep-a457: 1.2 px,
   94 to 40 to swap if they did). Held or moved is decided per piece: a
   connected piece of front, or of paint unlike the plate, in which more pixels moved with the backdrop than
   held or were lost is back whole (a soft flake is not split between a held part and a moved one).
   Every connected region of undecided pixels takes the label most of the decided pixels within 3 px of it
   carry, flat regions first so a region never spreads across an edge of the picture. Each decided pixel votes for the region nearest to it; of equally near ones, for the one in the
   leftmost column, then the upper row (the upper row first changed 132 of ep-a38's 360 outputs). Pieces of
   front or of unlike paint count pixels touching by a corner. Specks of front are
   dropped and small holes closed. A front label is carried to the next and previous frame where the pixel did
   not change. When the front moves, only where the backdrop's step does not explain it too: flat sky linked along
   the figure's track held specks (made up 0.76% of s1-day-pan, 0.07% without).
4. **Transmission.** 1 behind. Over the front and the band around it, the least squares slope of the frame on
   the backdrop from the neighbours that fit (a held edge, a soft rim, a light) and, in the band, from the
   frame itself, pulled toward the label (0 in the front), then averaged over the frames through which the
   pixel did not change. Light a drawing lets through more than 2 px inside its edge never makes a pocket held
   over the drawing's hold: carried along the links of flat paint, it held speckle on the backdrop of other
   frames. The lighting field is read from backdrop pixels only.
5. `P = I - T * B`. Where `T` is 1 away from the front, the back layer takes the source pixel itself, so its
   grain moves with it.

The stage's work on the CPU is cutting masks into pieces (`layers.components`, OpenCV) and comparing exact
distances to held and moved pixels (`layers.nearer`, SciPy, once a frame, 8 frames at a time in threads:
OpenCV's precise distance transform is not exact); the nearest region within 3 px is read on the card. A study
found an exact form of both on the card (out/agents/gpu1, out/agents/check-gpu1): worth about 2% of an episode,
kept for the version that runs in a browser.

### 4.3 Planes (`cadence.planes`)

Only when asked for (`--mode planes`, see 4.5). Several rigid paintings at different speeds (a multiplane
move). Each track's premultiplied colour and
transmission are one still image in its own coordinates. They are fitted to the frames by gradient descent
through the renderer (analysis by synthesis) with a robust loss, coarse to fine, with a small pull toward
transparent fronts so paint the frames cannot assign settles on the backmost plane that explains it. Depth
order is chosen by the fit. A plane hidden at frame `n` takes, where the motion uncovers it, the frame just
before or after `n`'s hold where that frame shows the plane alone, opaque and followed, moved along its track.

A track that never moves gets no painting: it carries, as one more layer on top, what the frames do not prove
to move. A plane that travels 2 px in a frame is told by the frames just outside the hold; a slower one over
the frames by which it travels 6 px (at most 8): a pixel moves only where it matches its place in none of
those frames, each showing its plates' paint there, the plates explain it, and a side's layers moved to it
explain it, either as it is or with light (the difference's 7 x 7 mean) taken off. A pixel moves by the proven
share of the decided pixels in its 15 x 15 window, fully only where a tenth of it is decided. The rest keeps
source timing, one decision per hold: credit text fading or not, held drawings, snow, a slower painting with
no track. Light stays where only the light-free reading proves the paint under it moving. (Before 2026-11-20
this was decided from one frame to the next, and under a pixel a frame a pair cannot tell paint that rides a
painting from paint that stands still: one soft piece covering most of the frame was judged light, and the end
credits' text rode the clouds behind it by up to 0.6 px, which the owner saw.) A plane is shown only where the frames show
its painting: past a rest at either end of the shot it has left when the rest shows under half as many of its
pixels as the nearest frame it moves through (a tracker ends a track whose region leaves the frame with a
rest, and a trunk "resting" off screen for 141 frames outvoted the 22 frames that showed its soft rim), and a
painting is read from the frames its track moves through. A pixel that provably moves with a plane is never
held and never light. Hidden paint never comes from a piece its frame holds. The fit's steps do not depend on
the frame size (at 1080 lines the gradients fell under the optimiser's epsilon and the plates hardly moved).
The fit is deterministic: two runs on the same tracks give the same plates and outputs to the last bit. A plate's
edge is repeated past it by expanding its edge pixels: a replicating pad's gradient is added on the card with
atomics in no fixed order, which made two runs differ on 200 of ep-a394's 253 planes outputs. Each frame is
decided once while the render reads near it: the decisions of the last 2 `render.FAR` + 3 frames asked for are
kept (keeping 8, ep-a6's 124 frames were decided 561 times).

### 4.4 Render (`cadence.render`)

Per output frame: `n = round(t)`, layers of frame `n`, one warp per layer, composite, clamp. Warps use a
windowed sinc (Lanczos, 4 lobes); on this kind of footage its softening at half a pixel is below the grain.
Pure translation is two separable passes. A layered shot keeps the layers of the last 16 frames asked for
(`cli.KEPT`): the render reads a frame's layers again up to `FAR` frames away for the border rows a shake
leaves, and street-busy made each frame's layers 2.3 times without it. The layer in front of the back one is
completed at the frame's edge only from frames that show its drawing: frame m does when at most 2% of the
pixels that layer covers alone in frame n (transmission under 0.05) lie over 24 codes outside frame m's 3 x 3
under the layer's track (s1-day-pan's figure, redrawn on threes: 6 to 30% between drawings, under 0.1% within
one); a drawing that comes back later completes it again. Where no frame of its drawing shows a pixel, the
layer keeps its own pixel of frame n there, unmoved, over the back layer completed as usual: the drawing steps
at the border as the source does (strokes across the seam line up and a band shows twice for one output, where
a strip of the next drawing put them 20 to 40 px aside), and the backdrop behind it still glides (keeping frame
n's whole pixel there held the trees in strips up to 37 rows tall, a seam through them at 0.82 and 1.07 s). The
back layer is completed from the nearest frames as before (4.1, market-pan). A shot moved as one image takes each
border side only from a frame that shows the same picture along frame n's 8 outer pixels there: a frame tried
(nearest t first, up to 12 away) fills a side unless over 20% of those pixels lie over 24 codes outside its 3 x 3,
or they lie on average over 4 codes above or below it (signed, so a change of light counts and grain cancels);
a frame refused leaves the side to frames farther away (Wistoria 826's lightning on and off every frame, filled
from n+-2 of the same light; Log Horizon 490's dissolve; Re:Zero 752's 7 rows of the next picture, run 1872).
Pixels only refused frames show hold the moved frame's edge, repeated outward; pixels no frame shows keep frame
n's own, so a true pan stays to the bit (2026-11-30: 38 of the reference episode's 1,087 moved outputs change,
each a line 1 to 6 px wide at the border, the same or better; 433 of 46,944 over seven episodes).
The output rate is free (120000/1001 gives every drawing on twos or
threes an even number of frames).

The layers stage, the render and the scores wait for the card a third as often as before (shot 14: 397 waits a
source frame, from 1193), and make nothing twice that the profiles showed. No inverse reads back whether its
matrix was singular: every entry point reads a shot's track matrices on the host first (`tracks.runs`), where a
singular one raises. Small matrices go to the card through pinned memory; large tensors do not, because torch
keeps pinned blocks for the life of the process. In moved mode the score reads the frame the render moved
(2026-11-24: every output equal to the bit on 45 episode shots, two stretches and the six shot folders).

### 4.5 Evaluate (`cadence.evaluate`)

No single score sees everything, so a change is judged on all of them together.

- **Synthetic shots (`cadence.synth`)** are composited by the same model from procedural art, painted to match
  the gradient statistics of the real shots. They give the 24 fps input, the exact 60 fps frames, the tracks and
  the layers (`shot.layers(n)`), so every stage is tested against the truth of the stages before it and the whole
  pipeline against the 60 fps frames. `post=True` filters the composite after compositing, as real frames were.
  The only score that sees every kind of error, on footage that is not real.
- **Made up pixels** at the output instants between source frames: an output pixel that neither bracketing
  source frame holds under any track moved to that instant. Reported per class (front, back, the 3 px band at
  the front's edge, the strip the front uncovers), next to controls that must come out 0 (whole instants, plain
  repetition) and 100% (the strip painted grey). Next to the shares, the most made up pixels in any 15 x 15
  window of one instant: one ghost of a few hundred pixels is nothing as a share of two million and is what the
  eye catches (street-busy 188 with a piece of a drawing flashing over the sky, clean layered shots 37 to 68).
  The score keeps, for the two frames around an instant only, each frame's range and its readings under an
  unchanged matrix.
  Sees holes, fills and wrong mixtures. In planes mode the comparison is made behind the held layer (frame `n`'s
  layer taken off the output and each bracketing frame's own taken off it, where at least half shows through):
  a held flake or glow over paint that moves is an honest mixture no source frame holds, and counting it made
  the right render (light that stays while the bark under it moves on) score worse than a wrong one. Blind to a halo and to a
  drawing dragged by the wrong track (a source pixel moved by the wrong track is still a source pixel), and it
  counts the honest new mixture of an antialiased edge over a new backdrop.
  Under held drawings, a made up patch at one place (within 30 px) in outputs of frames two or more apart does not
  tell damage from what the guard writes clean: Youjo Senki 6934 reads 116 (a mouth scratched in two outputs),
  Wistoria 4315 112 (written within 6 codes of its source), Tongari 31676 107 at 30 px and 113 at 60 px (fit).
  Counting only pixels over 12 or 24 codes from every reading does not separate them either (6934: 51 and 36;
  Yani Neko 4092: 52 and 33; Wistoria 4315: 52 and 15). Not built.
- **Dragged motions**, on the outputs alone: content on the wrong track is moved forward between two outputs of
  one source frame and snaps back at the next source frame. Per 256 px tile, each motion of a pixel or more
  between two such outputs (the three highest peaks of their phase correlation) must go on into the next output.
  Only tiles with detail over twice the noise threshold are judged: on flat paint the only detail is grain, which
  rides its layer inside a source frame and is new in the next. Sees what made up pixels cannot: a plane riding
  another plane, particles riding a plane. Blind to motion under a pixel an output and to content smaller than
  a tile's weakest peak. Measured: 0 to 2% of the judged motions with true tracks, 11 to 95% with one plane on
  another's track; on long-pan 14 to 31% when two of its planes are missing and 2 to 4% with all of them. It rules out `moved` and `planes` only: under held drawings the drawings themselves, and the flat
  paint an encoder leaves untouched from one frame to the next (a dark sky), read as taken back, and street-busy
  scores 34 to 40% for that reason alone.
- **Ghosts**: an output pixel that no reading of its own (nearest) frame holds and that the other bracketing
  frame holds only where its drawing is: where it stands or, under held drawings, read by a moving track
  through its front layer (under half let through). That frame's drawing showing through, a second drawing in
  one output (an arm that enters at the next frame seen early inside a cloak), a rim the back layer carries into
  the gap a redraw uncovers (ep-a518: the layers stage took the coat of two frames for backdrop, and its rim lit
  a 1 to 6 px line for one output after each of four redraws). Where a front holds backdrop too, backdrop read
  under it is taken for a drawing: ep-a70 gains a 2 to 8 px sliver of a post's edge beside a held ring in one
  output (a strict xfail). Made up pixels cannot see a ghost: the pixel is a source pixel.
- **Stuck pixels**, the third kind of error: an output pixel shown at its source place although the frames prove
  it moves. It shows frame `n`'s own pixel, the pixel follows a moving track to the frame before and to the frame
  after (interval test, gated, the identity failing both times), and gliding with that track, and with every other moving track that may carry it (its step explains the
  pixel in each neighbour whose frame it reads inside), would have moved it 2 px or more by that instant and
  changed it. Flat paint that two tracks both explain proves that it moves, not with which: counted against one
  of them, s1-day-pan's cream coat between strokes made patches of 101 to 158 while the figure glided right.
  Dropping every pixel two tracks claim instead passes paint held between two tracks that move alike (a
  textured block held beside tracks of 12 and 12.6 px a frame: 224 pixels counted, none under that rule) and
  passed s1-day-pan at 97 with a cream blotch on the cape at 1.07 s. Made up pixels cannot see this (a source pixel held still is a
  source pixel) and neither can dragged motions (it does not move inside a source frame). Sees a plane's soft
  edge left behind by the plane, paint held under a held particle, backdrop held with a drawing. Counted as a
  share and as the most in any 15 x 15 window. In planes mode, where the held layer lets at least half
  through, the comparison is made behind it (light that rightly stays over paint that moves is not paint held
  in place); where it lets less through the pixel is judged as it is, so a piece of a plane wrongly held on
  that layer is still found. Measured: market-pan moved 0 (window 2), plain repetition 45% of
  the frame, long-pan while its fast trunk passes a whole window (its defocused fringe held on the still layer:
  a detached stripe a viewer sees), layered shots 60 to 96.
- **Torn pixels**: held pixels that one neighbour proves. Flat cloth inside a travelling outline is told only by the
  neighbour the outline crosses, so the stuck patch read 38 at the tear the owner saw (ep-a38's wagon: a band along
  the canopy's outline held while the cloth glides up to 7.8 px). A pixel shown at its source place counts when one
  neighbour proves that it moves with a track, no neighbour able to tell the two readings apart says otherwise,
  nothing within 6 px (`evaluate.ALONE`) is proven to hold still against that track, and gliding with every moving
  track would move it 2 px or more inside its frame and change it by over 24 codes. Counted on what is written, as
  the most in any 15 x 15 window, at every in-between output, those of the shot's first and last frame too (one
  neighbour is enough: ep-a326, 328 and 343 are torn from their first output, ep-a304 and 340 at their last). The
  gate reads `torn twice`, the largest such patch that two outputs within a second (`evaluate.PERSIST`, 24 frames)
  both reach, and one output alone over `cli.TORN_ONCE` (64, an 8 x 8 piece): a lone speck is not seen (Youjo Senki
  26788: 21 and 19 two seconds apart, a chipped flake; Tongari 12924: 38 in its first output, a strap tip jagged at
  3x), two outputs are (the reference's shot 532: 52 and 20, four frames apart; Yani Neko 20348: 21 and 19, eight
  apart, a dotted shade edge), and so is a large tear in one (the reference's frames 23238 to 23242: 101 in the first
  output, the beast's outline torn into sky blocks, then doubled in the next output, which reads 4). Size does not
  tell a tear from a held glow: Youjo Senki 26210 reads 131 in its first output on a fading glow held 2 px, whole when
  looked at, and is refused. Pairs are not matched across the 48-frame pieces of a layered shot; no shot looked at
  depends on it. It
  stands beside the stuck patch, which needs no isolation. What it counts, looked at on 16 shots: backdrop held with
  a wrong front label, as a band, a block or a sliver beside a held drawing (ep-a38, 70, 304, 243, 331, 333, 334,
  340, street-busy), and the frame's own pixels the last guard wrote along a moving outline, as dots (ep-a457,
  s1-day-pan, until the guard wrote them moved; ep-a343's frayed tip). Against a look by eye of all
  31 converted shots of the reference episode with the owner's standard (damage on anything drawn that shows in two
  or more outputs is visible), every shot damaged at normal size reads 20 or more (ep-a70 191, ep-a38 119, down to
  ep-a457 20, its dots, 2 since the guard writes them moved) and every shot it reads under 5 on is clean, minor or
  damaged only when paused: so the bound is 16, and 13 of the 23 layered shots are repetition (all 23 in automatic mode now) until the layers stage
  stops making the tears. Blind by
  construction to: a hold under 2 px (a track under 5 px a frame is never judged: ep-a41, 42, 362 and 518 read 0);
  rows a track brings in from outside the frame (ep-a223's gradient at the frame's bottom, in blocks over four
  outputs: 25 to 27, where the first measure counted 84 with those rows); paint no neighbour proves to move
  (ep-a38's snow bank, a 20 x 12 notch at the frame's bottom: 0 of 156 held pixels proven, the track's step explains
  a third of them); a piece torn by being moved (ep-a38's flake: its soft rim rides the backdrop, its core rightly
  holds); a held drawing moved with the backdrop (ep-a326's staff, ep-a518's and 362's trim); and any pixel that a
  moving track, ridden or not, would carry under 2 px by that instant (a block held beside tracks of 12 and 20 px a
  frame reads 224, beside a front at 1 px a frame or an unused track at 0.7 it reads 0: a strict xfail). It
  over-counts a held drawing redrawn across the shot's first or last pair, which one neighbour cannot tell from
  paint that moves (street-busy's first output: 49 on the bear's claws, rightly held; a strict xfail).
- **Carried pixels**, the mirror of stuck ones: an output pixel shown moved though the frames prove it holds still on
  screen. Frame n's pixel is proven held by `layers.evidence`'s front against the moving track with the most support,
  where no moving track's step explains it in either neighbour (paint a second track carries is neither held nor
  the lead's: s1-day-pan read 132 on its soft trees, 98 without; a neighbour read outside its frame counts too: the
  reference's shot 46 read 34 for a coat that rides the pan, 22 so). It counts where frame n covers the output, the
  track brought it 3 px or more (`evaluate.CARRY`: Log Horizon 8810's defocused fin, carried 2.2 px, nobody sees;
  Log Horizon 300's credits 5, Youjo Senki 16058's burn rim 4.6; live Auto looks closer, since it converts shots
  of which more holds still) and the output lies over 24 codes from frame n's
  pixel, as the most in any 15 x 15 window, at every in-between output, in every mode (`carried blob`). Neither
  carried patch is read past the shot's ends, where that frame is on both sides of the instant (Yani Neko 6898, a
  tilt of 67 px a frame: 76 and 68 there on flat paint, 37 inside). One pair of frames cannot tell a held drawing
  from one redrawn where it stood (Log Horizon 12204: a banner of the shot's first frame, 65), so the gate reads
  `carried lasting`, the largest patch that outputs of two source frames two or more apart both reach. Log Horizon
  757's rock read 0 on every other score and 225 here. Of 214 moved attempts of six runs: 142 read 0, 53 read 1 to
  16, 10 read 17 to 47, none 48 to 60, 9 over 60. Blind to a pan under 7.5 px a frame (ep-a362 and ep-a518 read 0;
  in the seven runs of 29 Nov the 3 px floor frees only Log Horizon 8810, and the 14 moved shots that pan 5 to 7.5 px
  a frame were kept at 2 px already), to
  flat insides, to rows from outside the frame, and to a drawing torn by a 2.3 px move with little proof (ep-a326's
  staff: 6). Layered, ep-a326's embers read 46 and Log Horizon 300's credits 204; every kept layered attempt of six
  runs reads 12 or less (ep-a457). The proof against every moving track only lowers a reading: of the 214 moved
  attempts, 41 have a second moving track, eight readings fell (Yani Neko 183 27 to 5) and no verdict moved.
- **Pinned pixels** (`cadence.pinned`, read only for the check `still`, off by default): a part that holds its place on
  screen over a lasting run of source frames while the leading track moves, shown moved. Frame n's pixel is pinned where
  it lies within a pixel of a step over 24 codes (`evaluate.NEAR`: moving it a pixel changes it past NEAR; a defocused
  edge has no such step), its 7 x 7 window of luma correlates (normalised: blind to gain and offset, so credits that
  fade stay in place) at 0.9 or more with the next frame's window moved a pixel at most, frame to frame, over a run of 6
  frames or more through n (longer than a drawing's hold on fours), and the run contradicts the lead wherever the lead
  visibly moves it: on EVERY pair of the run whose step moves the pixel 2 px (`evaluate.REACH`) or more across the local
  structure, and on 2 of them at least, the next frame moved back by that step correlates 0.2 less than in place (a pair
  of at most 2 px at the corners is read from frame n over the longer step). Every displacement but that corner test counts
  only for the part the window's structure can show, sqrt(d'Jd / l1) with J the 7 x 7 structure tensor: on a straight
  edge the part across it. At an output it counts where frame n covers the output under the lead, the lead brought the
  pixel 1 px or more (visibly) and the output lies over 24 codes from frame n's pixel, 8 px or more from the frame's
  edge (strips there are the edge check's), inside a graphic region (a 63 px square holding 63 pinned pixels, in frame n
  or the 6 before it read so far: not a speck that happens to stay), as the most in one 15 px window (`pinned blob`,
  held over `cli.STILL`, 16, the gate's smallest damage as `cli.TORN`; a window cut by the frame's edge counts as the
  mean of what it holds times 225, the studies' count: since nothing is counted in the 8 px band, a window that holds a
  counted pixel is scaled up to 1.7 times along an edge, 2.8 at a corner, where every other window of the gate counts
  what it holds). The outputs past the shot's first and last frame (an episode gives a shot those from -0.5 to N - 0.5)
  are read too, from frame 0 or N - 1, which the track going on at its end speed carries up to half a step; with the end
  hold (`--end-hold on`) they are their frame unmoved and are not read. The row also keeps `pinned` (the counted
  pixels), `pinned carry` (their largest visible carry), `pinned half blob` (from half a pixel: lyrics and captions
  carried 0.8 px on slow pans) and `pinned anywhere blob` (with no region), for a later bound. Measured by the studies
  overlay1 and overlay2 (19 Dec 2026, `out/agents/overlay1/report.md`, `out/agents/overlay2/report.md`) on the seven
  reference episodes and Overgeared 12, every constant theirs: the letterbox of Wistoria 18:45 (1913-s684) on 215 of its
  256 outputs inside the shot, the credits of Re:Zero 0:07 (1911-s004) on every output from 7.4, those carried 2.3 px
  too, where `carried blob` read 48 and nothing under its 3 px floor; of the two outputs past each shot's ends, read
  since 20 Dec, one is counted (216 of 258 for the letterbox). Without the two signs (the visible part, every pair) the
  reading flagged 29 of the 241 shots converted today, 23 of them drawings whose lines run along the camera's move and
  are proven only on the pairs where they are redrawn; with them 6 (15 outputs), and every named graphic keeps its
  flags. The place test takes the best match within a pixel frame to frame, so a part that drifts a pixel a frame or
  less is still to it: on a fast pan (every pair 2 px or more) it is proven and counted at the lead's carry, on a slower
  one, read against frame n, it is lost. It cannot see a part that floats more than a pixel a frame or animates (Log
  Horizon 20:11's HUD plates float 3 to 6 px a frame and wipe out: a moving layer, not a still one), a carry under 1 px
  across (lyrics at 0.8 px, the letterbox edge of 1912-s413), the jump a viewer sees from one output to the next (the
  carry is measured from the source frame: on a 4 px pan the two outputs 0.2 of a frame on either side of a frame are
  carried 0.8 px back and 0.8 px on, each under the floor, and are 1.6 px apart, as far as an output the check holds is
  carried), edges that lie along the move (on purpose: they cannot show the carry), a held part on a slow move whose
  patch cannot tell staying from following (og12-0689.314), soft or translucent overlays with no 24 code step, the 8 px
  band at the edge, a part held under 6 frames or a shot under 6 frames, and the difference between a graphic and a
  drawing held still over a slow move (both are still, and both are carried). OFF BY DEFAULT: under 0.5% apart
  (`apart_share`) little of a shot holds still, and with `still` at `keep` nothing of it is read and every output, row
  and record is the one of before it, to the bit; it is meant for shots tried over today's bound. A part on a motion of
  its own is flagged now and then (overlay2: the plane of 1910-s157, an arc of 1909-s986), so its words say what the
  reading found, `a part read in place on screen`. As every hold, a hold by `still` takes the output out of the running
  `torn twice` and `carried lasting` of the rows after it, which read only the outputs shown: an output another check
  would hold can be held by `still` instead (1908-s458: 12 holds said by `still`, 56 held with and without it), so the
  holds `still` says are not the holds it adds.
- **Torn edges**: under held drawings, the rows a front on a moving track brings in from outside frame n that no
  reading of the other frame around the instant holds within 24 codes (`border blob`). Where no frame of its drawing
  shows them the render keeps the front's pixels there unmoved (4.4): s1-day-pan reads up to 225 (output 41: a band
  of 23 rows cut across her cape at the bottom), Log Horizon 74 120 (an 8 px column at the left edge through the
  creature in 1329 and 1344), 300 89 and Yani Neko 328 40 (a jagged tear across a curtain in 42039). Every kept shot
  reads 15 or less: one row at the frame's edge (Re:Zero 764 and Yani Neko 48 in row 0 or 1079), nothing to see. The
  torn patch cannot see it.
- **Flips**: provably held pixels whose label or transmission changes between two frames of a hold. Sees crawl.
  It counts redraws too (the true layers of a synthetic shot score over 1%), so it ranks versions only on holds
  whose content is unchanged, and it cannot see a rule that links holds with the same identity test it uses.
- **Held pair prediction**: render frame `n` at the matrices of a later frame of the same hold of the leading
  track (knot to knot for a stepped track) and compare where the source proves the content held. Pairs whose
  drawings held are reported apart from redraw pairs. Honest only when nothing behind the prediction read the
  predicted frame, so it is scored causally on a sample of pairs; the fast number is an upper bound.
- **Dropped frame holdout**: convert the even frames only and compare with the odd frames at their instants. It
  scores the track interpolation, on tracks that move on ones.
- **Identity**: the output at a knot's time equals the source frame.
- Scores are shares of pixels over 4, 12 and 24 codes, per frame so the worst frame shows.

**The last guard.** The scores judge the outputs as the stages made them. What is then written has every made
up pixel and every ghost replaced by what its nearest source frame has at that place: a speck or a hairline the
bounds let through becomes a pixel that steps as the source does (principle 4, per pixel), a ghost becomes its
own frame's drawing. Where that frame's front layer is on a moving track nothing holds still there: such a pixel
is that frame moved instead, by the moving track whose reading's range lies nearest it (`evaluate._glides`), its
own pixel only where no moving track reads inside the frame; in place, the old pixels of a moving outline showed as
a row of dots (ep-a457's snout: torn 20 to 2, stuck 25 to 9; s1-day-pan: torn 46 to 1; Log Horizon 74, 300 and 546:
41, 42 and 43 to 8, 5 and 1, all five then kept). Every output of the 23 shots with a held front is the same to the
bit. The track is chosen by a value no reading holds, so where two moving layers meet it is chance which one is
taken: a magenta band about a coat's edge on a sharp synthetic backdrop is written over 24 codes off on 170 of 672
pixels, 131 with the front's track alone, and no test tells the two apart. One exception: a made up pixel within 24 codes of the range of a reading of its own frame,
or of the other frame moved to the instant, is brought to the edge of the nearest such range where that lies
nearer than its frame's pixel to the mean of the explained pixels in its 3 x 3. There the place moved, and its
frame's pixel is something else (s1-day-pan: a faint halo on the sky along her outline was written as the
outline's old pixels, dark dashes; over the shot the guard moved 21,053 pixels by over 24 codes, 10,141 with the
exception). Past 24 codes, or with nothing explained around it (a hole), a pixel takes its frame's pixel, and
nothing is brought to the other frame's range where it stands, nor to what the other frame holds through its
front, so what is written holds no ghost. A replaced
pixel where the front holds is a held one, brought to a reading or not: stuck pixels are counted with every
replaced pixel at what replaced it, since a clamp of at most 24 codes leaves a held block held as seen (a block of backdrop held with
a drawing 12 codes over its frame: 145 held pixels in a window, 97 if the clamped ones were let go). So the
exception changes what is written, never what the gate refuses. Where the other frame shows another light or
another drawing, a near miss is brought toward it: in single outputs a few more dark pixels stay of a made up
line (ep-a304 at 3.55 and 4.49 s, street-busy at 3.82 s). Looked at closely, a stretch
that passed the gate still showed 1 px hairlines of up to 93 codes where a moving backdrop meets a held line;
none of it could be seen at normal size, and none of it is a pixel any source frame holds.

**Motion in colour.** A file measured by the browser itself can have a moving colour boundary with too little
contrast in luma for a stationary test. Defer that test until a motion otherwise qualifies. On the RGB pairs
already read for the noise measurement, require at least one on which more than 0.1% of the pixels fail the
stationary interval test. Eight codes is the highest possible noise threshold. If that does not show motion,
use the noise measured under the identity. A positive result proves the shot passes the reference's test on
all pairs. Motion confined to other pairs may still be missed.

For live direct reads, check the middle sampled pair's 32 central
rows against the identity while measuring RGB noise. Only full-detail
colours qualify. Use the same stationary interval kernel at eight
codes. Compare the raw count with the full picture threshold. A pass
there proves the full test positive regardless of the remaining pixels.
Otherwise run the complete stationary check with every sampled pair.
Keep the band's timing separate from the full-height work. This
saves no other motion, overlay or output check. Diagnostic reads
retain the complete schedule.

**Nearly tied seeds.** When the browser measures a shot, a stronger seed can claim a second seed
whose support is within the linking's own margin of 0.1% of the frame. If a run of redraws ends the chain
at that second seed, try following it outwards once from its own motion. Keep the extension only
when it meets the usual minimum of three moves including the shared endpoint and has more moves
than redraws. No other pick may be reused. This never extends a chain that ended because its
region left the frame, the movement stopped or the motion reversed.

**Similar motions.** During live analysis, keep two solved tracks separate for the colour checks when their
steps differ by at least one pixel at a corner on three or more measurable pairs. Matching average travel
can hide that separation. Three pairs is the minimum that can establish a chain. Once a lead qualifies,
also check rigid chains carrying between half and all of the usual 0.1% track threshold. Small differences
between cards can split a secondary motion into several such chains. These extra tracks must pass the same
fit and redraw tests. They can supply colour evidence for keeping the original, never a motion to render.

**Independent motion, read as the reference reads it.** A file measured by the browser itself takes the share
of the frame that holds still or moves on a track of its own from the reference's sample (`cli.shares`): for each
track but the lead, up to eight of the pairs a pixel apart, and the median of their front shares. From 13 to 19
Dec 2026 the browser also sampled each moving track twice more: the pairs apart on which the leading track holds
across both neighbours, and those on which that track itself steps. Each was used when at least three such pairs
formed a proper subset, with up to eight spread over it, and the track kept the largest of its medians. These two
samplings were taken out on 19 Dec 2026. Their frames mostly show a redraw or an effect on a few frames, which the
frame checks skip one by one, or a motion while the camera rests, which a conversion as one image leaves in place.
On seven reference episodes they alone refused nine shots that the reference reads under 0.5%; the reference
converts seven, and in the stills of the five studied nothing was carried, torn or stuck (web/NOTES.md, 19 Dec 2026).
That count was made at `b139883`, from the Mac's whole plays with the margins still in, and the conversions were
tried on the PC. A later measurement, whole plays on the Mac at `7506acd` with the samplings out and the order's
margins at 0, found that their removal released 11 shots; the reference converts 10. The eleventh, Youjo Senki S2 01
at 22:49.4, reads 0.44% on the Mac where the reference reads 0.73% and converts beyond the reference there (section
7, Auto's margins). Do not add a sampling of the share again without such a measurement against the reference.

**Mode per shot (`cadence.cli`).** `moved` when the whole frame is one moving image, `layers` when part of the
frame provably follows a second track (measured from the frames, not from track support: a pan that comes to
rest holds still without anything being in front), `repeat` when nothing is trusted or no moving track
explains 0.5% of the frame. `planes` is tried only when asked for: its scores cannot see paint moved with the
wrong painting (any track's reading of a neighbouring frame explains it), and every shot it converted with two
or more moving paintings showed defects when looked at closely (ep-a366: outlines broken into dashes at 0.03%
made up, which the owner saw at once as shimmer over the whole figure; ep-a499: a dotted hairline along a
hand), so by principle 4 the automatic choice leaves it out. So does it leave out `layers`, by the owner's
rule (section 6): with `cli.AUTO_LAYERS` off, a shot where part of the frame provably follows a second track
is `repeat`, no layers are made, and its reason keeps the share, after the words that say why: `layers are
switched off: 12.00% of the frame holds still over one moving track` (a reader of `shots.json` counts the
switched-off shots by ANY of its reasons that starts `layers are switched off`: an encoder's line can follow). The rules below on layered attempts
hold when layers are asked for or the switch is on. A shot gets one mode for
its whole length. `cli.shares` is measured only once the leading track passes the support test. The share apart
under which a shot is one moving image is the policy's `apart_share` (0.5% by default). Under 0.5% held is no proof that nothing holds (Log Horizon 757: 0.29% by the median), so a moved attempt ruled out by the carried patch is followed by layers, then repetition (with the switch
off, by repetition at once, with the reason `layers are switched off: the held drawing is not tried under
layers`). A mode is ruled out when, anywhere in the shot, a patch is stuck (over 100 pixels of one 15 x 15 window) or torn in two outputs within a second (over `cli.TORN`, 16: more than a 4 x 4 piece held wrongly; nothing in the reference episode reads between 5 and 19) or in one output over `cli.TORN_ONCE` (64), or a held drawing is carried, moved as one image or with a layer, over `cli.CARRIED` (50 pixels of one 15 x 15 window) in outputs of two frame pairs or more, or a moving front is torn at the frame's
edge over `cli.BORDER` (16: more than one row; a bound one over the highest kept reading, not a measure of what shows:
s1-day-pan's first crossing, two rows in output 4, shows nothing even at 4x, its visible tears read 40 to 225), or its made up share passes its bound (5% of the edge band or of the strip
under held drawings, 1% of the frame otherwise), or, without held drawings, one window holds over 100 made up
pixels or over 10% of the judged motions are dragged. A patch bound is a maximum over the instants, so an
attempt stops at the first instant that crosses one: the mode, the modes tried and the video finally written
are those of the whole attempt; the reason quotes the patch at that instant, a stuck patch where the whole
attempt would name a made up one crossed later. A mode ruled out lets go of its layers before the next is
tried. Under held drawings the raw made up patch is not a bound:
the last guard writes it as its frame has it (its near misses brought to a reading, and counted as held all the
same), and that shows only where the patch is then stuck. Looked at on
four layered shots with raw patches of 108 to 225 (2026-11-20): the two under the stuck bound were clean as
written (street-busy, a battle pan), the two over it were not. A patch that stays at one place does not separate
either (4.5, made up pixels). A shot in which nothing moves faster than half a pixel a frame (over 8 frames,
so that a shake does not count) is not converted at all: between two outputs the picture would move under a
quarter of a pixel, which nobody sees, and a 1 px border row taken from the next drawing can be (a walk in the
snow panning at 0.3 px a frame: converted exactly, gain invisible). A mode is also ruled out when its outputs differ
from both source frames around them on under 0.5% of the picture: nothing to gain, and whatever goes wrong is
pure loss (a shot whose only tracks followed a drawing changed 0.2% of the picture and made a face shimmer; no
score saw it, since a track that follows a drawing explains that drawing). The whole shot then falls back, in
the end to `repeat`, never from `layers` to `moved`. Nor is a shot whose layers are ruled out then moved as one image: the moved
attempt's own scores pass the end credits moved whole (ep-a527, ep-a528: no bound crossed, 5.9% of the picture
changed, the text dragged with the clouds) and drawings held over a slow pan (ep-s3: 0.0% of 3954 motions
taken back), and what reads as held in a picture that slides whole with redraws (ep-a358, ep-a516: 0.76%, all
of it in the two frames beside a redraw) is not told from them by anything the gate reads. The frames that are scored are the frames that are
written, at the output's own instants.
`repeat` shows the nearest source frame, so its cuts and drawing changes fall where a converted shot's do. The
video and `summary.json` say which mode a shot got and why; `repeat` is reported as not converted.

**What a moved shot does with an output a check finds wrong is a policy** (`cli.Policy`; the owner, 11 Dec 2026:
"skip error frames while keeping the shots with correct frames", then "turn them on/off as we want as flags, so
users can choose to have frame perfect, or skipped frames, or whole scene discarded"). Each check (the edge; made up
pixels, `blob`; `stuck`; `torn`, with a front torn at the frame's edge; a `carried` drawing; a motion `dragged`, taken
back; a `still` part carried with the picture, `pinned`) accepts the following three values. With `keep`, the output stays moved (the
check is still read and reported, but `still`, which at `keep` is not read at all); `skip`, the
output is HELD, written as its nearest source frame, unmoved, to the bit (the frame a viewer sees at the nearest
whole instant), the rest of the shot converted; `shot`, the shot plays as the original, as the bounds above say
(the attempt stops at the first crossing). The command line of `convert`, `evaluate`, `all` and `cadence.episode`: `--faults
keep|skip|shot` sets the six checks of before `still` (`cli.FAULTS`: so a command line of before it gives what it
gave and writes what it wrote, `--faults skip` DEFAULT, `--faults shot --fault edge=keep` with the fill, the end and
the share below TODAY), `--fault CHECK=VALUE` one of all seven (`still` only so), `--edge-depth N`, `--edge-fill own|neighbour`,
`--end-hold on|off`, `--held-share`, `--apart-share` (the share apart under which 'auto' moves a shot as one image:
`apart_share`, `evaluate.IDENTITY` by default, read by `_order` in that one comparison only; the lead's support test
before it stays at `evaluate.IDENTITY`, and the reason says the bound asked, `under 3%: one moving image`), `--today`.
Two policies are named: TODAY (the edge and `still` `keep`, the five others `shot`, the
neighbours' fill, the track going on past its knots) gives the converter of before 11 Dec to the bit (the landed code
run beside main's on 69 attempts (land-ge), 61 (review-ge) and 20 others of every kind (review-land): every 16 bit
output, the mode, the reasons and the rows equal; and the verdicts derived from main's own rows on all 283); DEFAULT
is the owner's decisions as they stand: the five gate checks `skip`, the edge `skip` from 8 px deep (the owner, 22:48:
a strip of a few rows at an edge is "BARELY noticeable": it stays moved), the own-edge fill, and the lead's of 12 Dec:
the track going on past its end knots (held there, `--end-hold on`, a shot converted today is lost, 1903-477, and
review-hp found it refuses four shots main converts when alone: hold1's `res/ends.md`), the fallback at half the
outputs between source frames, `still` at `keep` and the share apart at 0.5% (the lead's, 19 Dec: whether the bound
moves is the owner's decision, on real runs). Whatever the policy, nothing to gain and the share made up over the frame rule a shot
out, and layered and planes attempts are gated as above. THE RECORD SAYS WHICH POLICY MADE IT: the episode's
`run.json` and `convert`'s `summary.json` keep the policy (every check's value, the edge's depth, the fill, the end hold, the
fallback's share; `still` and `apart_share` only where they are not DEFAULT's, `cli.written`, so that a run at DEFAULT
writes the policy it wrote before them and the browser's record, which knows only those fields, reads it), and per shot with a moved attempt `shots.json` and `summary.json` keep its outputs held, their
reasons and whether it fell back (`cli.held_of`). Under TODAY every output, mode and reason is main's to the bit; the
record has more keys (the policy, `held`, `held why`, `fell back`), and no value of main's changes: in `summary.json`
`scores.made up` and `tried.moved` gain an empty `held`; the keys of `shots.json` are main's but for the new ones.

**Local holds for stationary graphics.** The reference converter also accepts
`--fault still=local`. For an in-between picture strictly inside the shot, measure the translation
from the nearest drawing to the output. For a nonzero shift under one pixel, count the pinned
pixels inside graphic regions with a change over 24 codes, using the same eight-pixel border
exclusion as the still check. More than 16 in a 15 by 15 window triggers a repair.

Read the nearest drawing and the other frame bracketing this instant. A pixel within four
pixels of a pin can extend a stroke if it agrees with the other frame in place within the noise
threshold and following the camera misses by more than twice that threshold. Allow the
four-pixel reach of the resampling kernel around pins and these extensions. The remainder
of the eight-pixel neighbourhood needs agreement in place within the noise threshold.
Every candidate must be in a graphic region and within 24 codes of the other drawing's
3 by 3 range in place. Exclude the outer eight rows and columns.

Group all changes over 24 codes using eight-connected components. Take a component only
if it touches a detected stroke and every pixel qualifies. Copy the nearest drawing at exactly
those coordinates. Every exterior neighbour then differs from that drawing by at most
24 codes. This bounds the new contrast along the repair, including diagonal edges.
Apply the other frame checks to the repaired output. Its row reports the largest patch
before and after and the number of restored pixels. A remaining patch over 16 holds the
entire output. Elsewhere use the usual `still=skip` rule. Whole source instants stay unchanged.
The default remains `still=keep`. A browser record cannot encode these per-pixel holds.

The edge of one output (`cli.edge`) is not continued where a BLOCK of bare pixels (past frame n, and no frame of the
shot shows them within half a pixel: a strip pasted), over `cli.BARE` (15) of them in one 15 px square, reaches the
edge's depth (`cli._bare`: the deepest bare pixel that lies in some 15 px square holding over 15 bare pixels. A
sliver in such a square counts with the block: a strip 2 rows deep with a 1 px column 12 px deep beside it, touching
it or 6 px past its end, reads as a block 12 px deep and is held at 8 px; 20 px away the column is in no such square
and the block reads 2 px deep. A sliver in no such square is not counted. On the 283 attempts this depth and the
deepest bare pixel give the same verdict on every output at 5, 8 and 12 px, review-land), or where a frame that
fills it at that depth or deeper sits over `cli.OFF` (1 px) off the frame it continues
at the seam (`seam.Seam`, read only where the seam's mismatch at no shift is over the shot's noise: within the noise no
line breaks). The edge is read
only where a check needs it: with the edge at `keep` (TODAY) neither the bare pixels nor the seam are read, and a
conversion costs what it did before 11 Dec (review-ge measured TODAY at up to 1.54 times main's seconds, the whip pan
1904-390, when they were read whatever the policy). A measurement asks for every reading explicitly (`choose`'s
`levels`, as `web/tools/analysis.py` does): every output's edge is then kept LEVEL-FREE in `made['edges']` (the bare
block's most, count and depth; each fill piece's depth, reading and mismatch, at every depth), whatever the policy, so
a level can be chosen without converting again; it changes no output and no verdict.

The reference converter checks the edge from 8 px (`edge_deep`, `--edge-depth`). Live Auto and Custom use 16 px, Strict 8 (section 7).
The owner, 11 Dec 2026 22:48, of three strips of 1 to 4 rows
shown to them: "these are BARELY noticeable. Let's go back on the decision earlier and just keep the interpolation if
the edge artifact isn't that bad"; the lead holds only what is far worse than those (at least 8 px deep: under
DEFAULT, the ends not held, 25 outputs in 11 of the 193 shots converted before 11 Dec; with the ends held 20 in 8,
the 5 more being past the end frames of 1899-555, 1902-160 and 1902-161). The blind look of 12 Dec
(`out/agents/sheets8/result.md`, 79 sheets,
two lookers and a settler) found the noise term's drops right (33 pieces it drops: one mark at 2x only) and the level
holding six plain faults (a pale 12 px corner block, a dark 18 row corner block, a 12 column stone column, a shield cut
flat 10 rows up, twice; plain at 1:1 as main renders them), three faint ones at 1:1, four seen at 2x only and seven
outputs that were clean (held for nothing); no number read at the edge separates the held faults from the held clean
ones.

Where checks `skip`, the gate reads each output's row first, as if it were shown, then holds it or not, then writes it
(`evaluate.made_up`'s `hold`; `cli._held`): a made up or stuck patch over 100, a tear over 64, or over 16 with one
shown within a second, a held drawing carried over 50 (each output that carries it: one pair of frames cannot tell a
hold from a redraw, and an output costs less than a shot), a front torn at the edge over 16, a still part carried
over 16 (`pinned blob`; its words say how far, how many pixels and in what window). A check set to `shot`
is asked of the same row before any hold. Motions taken back are read per change of source frame (`cli._taken`), and
with `dragged` at `skip`, in `auto` mode only, `choose` makes TWO attempts: the first reads no change alone (it
holds only what the rows hold); only if it converts and its share over every change, judged on the outputs as moved,
is over 10% of at least
50 is the shot made again, and in the second each change with at least `cli.DRAG_JUDGED` (10) motions judged and over
10% of them taken back holds the in-between outputs of both its frames, so the picture steps as the source does there
(`made['local']`; `drag_everywhere` makes every shot's one attempt so: off, since no look has judged a change taken
back at 10% in a shot that converts today). A change is judged once the first output of the frame after it is read,
so `made_up` writes a frame's outputs only then (the write delay: a frame late; the last frame's at the shot's end),
and holds them for it after their rows were read as shown (the running values are read again without them). The one
pass of hold1's derivation (`ana/policy.py`, a policy derived from the level-free rows) is NOT this definition: it
holds the changes from the start, so with `carried` at `shot` it converts 1899-692, 1901-335 and 1901-525, which the
code refuses in its first attempt (carried lasting over 50 before any change is held; review-ge's real runs). With the
ends held a change is judged only on a triple that starts at or after the first knot (before it the track holds,
and the glide after it would read as taken back). A hold changes what is written, never what the gate reads: every
change is judged on the outputs as moved, and the share made up over the frame (1%) is that of every output as moved
(`made_up`'s `as moved`); a shot is refused for its holds only by "nothing to gain", which asks what the viewer is
shown: the share of the picture the written outputs change, a held output changing nothing (a shot whose moving
outputs are all held is the original and is reported so). The running values of the rows (`torn twice`, `carried
lasting`) read the outputs shown: each output over a bound is held already, and a speck seen once is not seen.

THE FALLBACK (`cli._fallback`): a moved shot plays as the original when over `held_share` (DEFAULT 0.5; TODAY 1,
never; `--held-share`) of its outputs between source frames (those at no whole instant) are held, in the words
"N of its M outputs between source frames held, over 50%". The fallback counts the outputs between source frames
only, by the lead's decision (those are the outputs a viewer would call skipped frames); an output held at a whole
instant (only the edge holds one, on a stepped track) is held and written as its source frame like any other, and
counts in neither number (1901-479: 16 of its 32 in-between outputs held and 2 at whole instants, held for the edge:
at 0.0 bare pixels 8 px deep, 141 in one 15 px square and 8,679 in all, at 2.0 a fill 19.9 px off; not over half, it
converts). The run rule, a run of over
`held_run` outputs showing a source frame as it stands, is off. Of the 283 attempts of runs 1898 to 1904, 12 fall
back under DEFAULT (the lead's count from hold1's rows; every one checked by a real run when this landed).

THE ORDER at an attempt's end is the code's (`_attempt`): a check's bound read on the attempt (`problem`), the edge at
`shot`, the fallback, then nothing to gain; a shot that holds most of its outputs AND changes too little of the
picture is refused with the fallback's words (8 of the 283 under DEFAULT).

**Episodes (`cadence.episode`).** A video is decoded once, in a thread of its own up to 128 frames ahead of
the shot being collected, on the card's decoder where it gives ffmpeg's own frames bit for bit (else in
software, which the log says); the cuts are found on small frames made from the decoded ones as they pass (two frames that each have a tenth
of their blocks textured but share too few textured blocks to tell, side by side or across frames too flat to
tell, are a cut where three quarters of each frame's own textured blocks are explained by no motion in the
other: on the reference episode 29 cuts more, 8 of them true, none in a converted shot; a lone drawing on flat
paint redrawn on other blocks, or moving over 320 px a frame at 1080 lines, is then a cut at every such frame);
a cut the detector calls, not judged alone, is no cut where the camera's motion goes on across it: at least 12% of
its moving blocks (blocks that can tell and that the identity does not explain) have a texture two-dimensional in
both frames and are explained by a translation or by a zoom of 2.5 or 5% about the centre; the one motion that
explains most of those explains 10% of the moving blocks of the nearest of the three pairs before that has 40 of
them; and a quarter of the frames' 6 x 8 cells of mean colour stay within 12 codes (text rolled over a cut moves as
a camera does). On the reference episode 576 cuts become 547, on Log Horizon 01 1309 become 1070, on Youjo Senki S2
01 1094 become 901: none of 456 labelled true cuts and none of 26,372 made ones is lost, and every one of 262 mends
read from stills is a false cut; the guard keeps 2 true cuts and 17 false ones. One mode a shot can cost a right
mend its conversion (Log Horizon 12204 to 12393). The motions on offer are, with each of the three peaks, its top: every point within 2 of it (wrapped) that reaches 0.9 of its height, since a flat top's highest point moves with a code of noise; the camera rule's share reads them too. On seven episodes 111 cuts fewer and none added (91 under the bound, 16 mended by the camera rule, 4 by the rule for rich frames that cannot tell; 56 looked at, all false), all 465 labelled true cuts kept, one merged shot newly marginal at 1:1 (Log Horizon 22944 to 22999). A pair the camera rule did not mend is also a cut where the
picture changes under a steady overlay (credits rolled over a montage explain their own blocks by their roll and keep
the frame rich through black). The overlay is the shift, not the identity, that moves the most blocks the identity
does not explain, in at least 6 of the last 12 pairs within a pixel; its blocks are those it moved in two of them,
grown by one block, and they cover 10 to 75% of the grid; the rest is the scene. A frame whose scene has a tenth of
its blocks textured is judged against the last one that had, however far back (across black behind the text, the
picture before it). It is a cut where three quarters of the scene's blocks that can tell are unexplained (of each
frame's own where they cannot tell), the scene held (under a quarter unexplained) or was too flat to tell in each of
the 6 pairs before, and under 60% of its 6 x 8 colour cells stay within 12 codes. On Death Note 01's ending the four
misses are found, with two more true pictures out of black; on 02's seven, all true; on 25's two true, one of them 2
frames late, and one unclear, three changes still missed. On eight episodes of eight series (the three above, Re:Zero
S3 04, Yani Neko 01, Wistoria 2nd 01, Tongari 01, Megami 03) it adds six cuts and loses none: one true, one true but
3 frames late, and four false: a one-frame lightning flash, light coming up on smoke after 22 dark frames (judged 23
frames back, across a cut), a foot redrawn in a walk, and a fly-over judged 32 frames back. The two in the converted
runs (1862 to 1868) fall in repeated shots, and in their layered shots no scene that held loses more than 0.24 of its
blocks. The colour bound separates nothing: the foot keeps 54% of its cells, as a true cut on Death Note 01 does; a
still dark shot judged 157 frames back is held by it alone (67% kept). Ending the scene's memory at a cut the
detector calls drops the smoke but loses five true pictures out of black on Death Note 01 and 02, and keeps the flash
(judged against the frame before it). The scan takes 11 to 15% longer on a whole episode, up to 26% on a stretch of
rolled credits (a shared card);
beside `shots.json` the run writes `scan.npz`: per pair what the scan saw (the share of blocks that can tell,
the share unexplained, how far back it was judged, both sides of the second scoring where it ran, the highest
phase peak and the share it explains), per frame its share of textured blocks, and the half-size luma less its
local mean of the two frames on each side of every cut and, at every cut the detector called, the rule's numbers and the luma of the frame it was judged against and of
the three before it, and where the overlay's scene was judged its cover, how far back, its share lost, its calm and,
where those reach their bounds, its kept cells, with the luma of the frame it was judged against (167 MiB for the
reference episode), and the cut list follows from
it alone; a
shot's frames wait on the host until its last one is in, then go onto the card once; each shot is converted as
above on one global timeline of output instants, and the mp4 takes the source's first sound track, encoded again (AAC), with no subtitle, font or chapter: it is the file the results page plays. With `--complete` the run also writes `<name>-<rate>.mkv`, the file a viewer can use, once the mp4 and `shots.json` are on disk. It holds the mp4's picture packets unchanged and every sound track of the source copied from its first packet at or after the range's start; every subtitle track (read as ASS from the file's start and moved to the range: a line on screen at the start shows from 0, and its animation starts again there); the attachments, the chapters cut to the range, the title, and each track's language and marks. Every track is written within 0.1 s of its time, so a player that seeks finds the line under way. The fonts come from the source opened a second time: mapped from the sound's own input they make ffmpeg read it whole first, the sound then held in memory or written ahead of the picture. A file that cannot be written (a bitmap subtitle, a sound codec Matroska does not take) costs one line, never the run, and a run stopped mid-write leaves no `.mkv`; an attached cover is not carried. `python -m cadence.episode <run folder>` makes the complete file of a run already made, into a new run folder, with no conversion (8 to 13 s for an episode). On the reference episode its picture packets are the mp4's, and its sound and subtitle packets and fonts are the source's bytes at the source's times (2026-11-24). A shot whose candidates allow no moving track 0.5% of the frame is repeated without linking: the gate would repeat it whatever the linking found (276 of 486 tracked shots, the tracker at 0.70 of its time, every output equal). What the candidates allow is written for every tracked shot, to five decimals; a stopped shot has no tracks and no 'holds still'. `cli.convert` keeps the full tracker. The side-by-side video is written only with `--side`; the main video is
the same either way. Outputs go as 8 bit 4:2:0 to a thread that writes them behind the conversion. A source is decoded by ffmpeg's scaler
with `accurate_rnd` to 16 bit full range RGB. The input chroma position is explicitly centred so each horizontal
pair shares a sample, as in the browser filter. FFmpeg 9.1 otherwise moved colour across the edge of a flat patch
when the stream was tagged left. At both depths the BT.709 conversion in a uniform patch is within 0.01 codes.
Without accurate rounding an 8 bit source came out 1.4 to 2.0 codes dark. Black is 0 and Y' 235 is `io.WHITE`,
65283 (the scaler's gain, 65282.5 / 219 a code, on the card's path and in software). The working values keep that
scale: every threshold is measured on it. What a person sees divides it out: `io.yuv420`, for every video written,
gives a repeated frame its source's own Y' on 99.45 to 100% of the pixels (30 frames of three sources; the rest are
colours whose RGB was clipped; before, the video was 0.39% dark, white at 234), and `shots.jpg` shows Y' 235 at 255.
The 16 bit PNGs and the lossless FFV1 file keep the working values. An output equal to the one before
it in its video is converted and queued once, with a count (256 frames at most waiting). A shot of 3 frames or
fewer is repeated with no still test and no candidates: no track is followed over fewer than 4 frames
(`tracks.CHAIN`). A frame on the host is a mapping of its own, given back to the system when it is freed: malloc
kept for good what the longest shot had held, and an episode then peaked at 11.3 to 11.8 GiB against the 12 GiB
every run is capped at (9.6 GiB with the mappings; a change to the writer, the queue or the settle is judged on a
whole episode under that cap, not on stretches). The writer can restart an encoder once if it fails with at
most 16 frames accepted. It replays their saved bytes, including the interrupted write. If the hardware
encoder failed, the retry uses the normal x264 encoder and the shot report names the file that needed
software. Lossless encoding stays lossless. The hardware session allows 15 seconds without progress
while the frames can be replayed. Longer writes and software encoding allow 120 seconds. Waiting for
the next source frame costs none of this time.
A shot's video is checked once 16 more shots are converted, or
at the end of the range, and when the writer still reports a failure on
it the shot is decoded again and converted with the software encoder, nothing of the failed attempt staying on
the card; the next shot asks the card's encoder again. A full card while a shot is decoded, scanned or moved
onto the card is waited for as a conversion is (20 tries 30 s apart: other jobs share the card); then the run
stops, saying what was full. A shot whose conversion still raised is repetition with the error as its reason,
and the run names such shots at its end: they are lost to the machine, not refused by the gate (a battle pan
was lost that way to three tries on a full card). Layers are built in
overlapping pieces of a shot; a shot over 360 frames is converted in pieces (below).

#### Shots over 360 frames: pieces

The owner, 20 Dec 2026: "We should analyze scenes over 15s wtf? There's no reason not to". A shot of `episode.SHOT`
= 360 frames (15 s) or fewer is converted whole, as before, to the bit. A longer one is converted in overlapping
pieces as its frames come (`episode.cores`, `shots`):

- **The cut of a long shot is a function of the shot alone, made as the stream comes.** Count the shot's frames from
  0. Cores of `PIECE` = 120 frames from its first frame: core k is frames 120k to 120k + 119. Core k closes once
  frame 120k + 143 is in without a cut, and its piece is frames max(0, 120k - 24) to 120k + 143: the core with
  `MARGIN` = 24 frames on either side, none before the shot's first. The cut, or the range's end, ends the last core:
  what no closed core holds, 24 to 143 frames (at least the margin, as the core before it closed only with the margin
  past it in; under PIECE + MARGIN, or it would have closed too), read with the 24 frames before it and none past the
  cut. So a core is known 24 frames after its last frame, but none before the shot is known to be long: at frame 361
  (its index 360) cores 0 and 1 close at once (pieces 0 to 143 and 96 to 263), and core 2 (from frame 240) is open.
- **Bounds.** No piece is over 168 frames, on the card one at a time: on the 67 pieces of the twelve long shots of
  the seven reference episodes a piece took 4.38 GiB of the card at most (`torch.cuda.max_memory_allocated`; with
  cores of 240, pieces of 288 frames, 6.26; a piece of 317 frames had run out at 7.06 GiB, long1, 19 Dec 2026). On
  the host the shot's frames wait until frame 360 as for any shot (with the frame that shows it is longer, SHOT + 1),
  then only those a piece still to come reads: from the open core's first frame less 24, at most 168, the frames no
  piece will read dropped before the next is pulled. A run of such a shot with its neighbours peaked at 8.8 GiB of
  host memory under the 12 GiB cap (9.1 with cores of 240). Counted with the decoder's frames ahead, a made pan of
  5,000 frames in one shot keeps at most 490 decoded frames alive at once (5.8 GiB at 1080 lines), as the worst
  short shot of the episodes does (long2-review's `big.py`, with cores of 240 and of 120): a long shot costs the
  host no more than a shot of 360 frames.
- **A piece is converted as a shot is**: `convert_shot` on its frames under the run's policy, given every output
  whose nearest frame lies in the piece, so its margins are judged too (held, refused, counted in the fallback and in
  nothing to gain) and the checks that look back see at a core's first output what a whole shot would show:
  `MARGIN` is `evaluate.PERSIST`, the longest look back of a check that holds outputs (`torn twice` holds an output
  where one up to PERSIST frames before it was torn too): a core's first output lies from c - 1/2, so the outputs it
  reads back to are those of frame c - 24, and a margin one frame shorter loses them. The other reaches are shorter,
  either way: the edge fill draws from frames within `render.FAR` = 12, the still check reads `pinned.SPAN` = 6 frames
  on either side. Only the core's outputs are written, into the piece's own video `NNN-pPP.mp4`. A
  refused piece writes its core's source frames to the bit, as a refused shot does.
- **The joint.** An output comes from the piece whose core holds its nearest frame. The outputs of the two frames
  around a hand-over (the last of a core, c - 1, and the first of the next, c) wait for the later piece's verdict:
  they are kept aside, 16 bit, and written after it into `NNN-jPP.mp4`. Where both pieces moved, each piece's lead
  (`cli._lead`) places each of those outputs between source frames as the render does (`M(n) S(t)^-1`, in its own
  frames, with the policy's hold at the end knots), and the four corners of the frame are mapped by both: over
  `cli.OFF` = 1 px apart at any of them (the reference's own line for a seam that breaks, and about what a viewer
  resolves of a whole picture at a 1080-line distance: one minute of arc), ALL those outputs between source frames
  are written as their nearest source frame, so for a twelfth of a second the move steps as the source does. Where
  only one moved, both pieces' outputs are written as made. Measured on the twelve long shots with cores of 120 (15
  joints where both moved, 14 of them in the ending of Yani Neko 01): the two leads place the hand-over's outputs
  within 0.0016 px of each other (their steps over the 48 shared frames within 0.075 px), so none is held. With cores
  of 240 (the ending's six joints): within 0.0009 px; against one window of 360 frames centred on the joint the
  joined outputs are within 0.036 px, where the same tracks differ from the window by up to 0.064 px far from any
  joint (two fits of the same frames: the joint adds nothing). Tests force 2 px (held), 0.5 px (not), and 1.9 px at
  two corners with 0 at the other two (held).
- **The record.** A long shot's `mode` is 'pieces' when a piece moved and 'repeat' when none did (every output then
  its source frame, as a refused shot: a reader of the old modes is right about it), its `why` "N frames, over 360:
  in P pieces, M moved". A reader that knows only 'moved', 'layers' and 'repeat' stops on 'pieces' rather than
  taking a shot moved by several tracks for one moved by one (`web/tools/record.py` asserts the mode). `pieces`:
  per piece `frames` and `core` (the range's frames), what `convert_shot` says (mode, why, candidates allow,
  tracks, holds still, made up, moved, held with its reasons, fell back), its `seconds` and `gpu GiB`; held instants
  are in the shot's frames, those outside the core are its margins' (judged, not written). `joints`: per joint its
  `frame` (the later core's first), the two `modes`, `steps apart` (the largest gap between the two leads' steps over
  the frames both read, px at the corners), `hand-over apart` (the largest over the outputs around it) and `held`.
  `frame` counts in the range's frames, as a piece's `frames` and `core`; `held` in the shot's frames, as a piece's
  `held`. `run.json` is unchanged. A shot with a piece lost to an error is named at the run's end (`failed`).
- **Cost.** The 48 frames of each joint are analysed twice: on the twelve long shots, 10,316 frames for 7,676 (34%
  more; 8,828 with cores of 240). A piece that moves took 10 to 50 s on the PC's card (shared), about what a shot of
  its length takes.
- **The size of the cores, chosen by what converts** (long2-repair's `shots.tsv`, the twelve long shots): cores of 120
  convert 99.5 s of their 320.2 s, cores of 240 76.0 s. A stretch whose own picture spoils a piece's verdict (a still
  part, a second motion, a weak lead) spoils 5 s and not 10: Youjo Senki S2 01's opening from 0:05.0 (10.9 s for
  5.9), its whip pan's first 5 s at 13:07 (5.0 for 0), the last 3.5 s of Wistoria 2nd Season 01's shot of 20:33.0
  (from 20:48.0; for 0), Tongari Boushi no Atelier 01 at 6:59 (5.0 for 0), the ending of Yani Neko 01 to 23:29.2
  (75.1 for 70.1). Two of those verdicts sit near their bound of 0.5%: Youjo's core from 0:05.0 holds still on 0.47%
  of the frame, the ending's last moved core changes 0.60% of the picture.
- **The last piece, chosen by what converts** (long2's `rules.tsv`, with cores of 240): it converted 76.0 s of the
  320.2 s. A last piece read back to 288 frames gave the same pictures (it recorded 6.9 s more as moved, a core whose
  lead moved only in the read back, its outputs its source frames within the encoder's noise), so it reads its margin
  only. Cores of near equal length (`cli.pieces` with the shot's length known, at the same bound) converted 90.6 s, by
  where they fall: Youjo Senki S2 01's opening credits (8.0 s for 5.9), its whip pan at 13:07 (8.1 for 0), the ending
  of Yani Neko 01 (74.5 for 70.1); that cut needs the whole shot before its first piece, which the browser, meeting
  the shot as it plays, does not have.
- **What it cannot do.** Where one piece converts and its neighbour is refused, the move turns smooth, or stops being
  smooth, at a frame that is not a cut: no picture is wrong (each output is a moved one its own piece's checks passed
  or a source frame to the bit), but a viewer may see the glide start or stop in mid shot (Youjo Senki S2 01 at
  0:05.0; the ending of Yani Neko 01 at 23:29.2, its last 8.8 s original; with cores of 120, six such joints on the
  twelve long shots). A piece's verdict is its own: a still part, a weak lead or nothing to gain is read over its
  frames, its margins' outputs included, so where the cut falls decides what converts, and a piece whose lead moves
  only in its margins can be 'moved' while its core shows its source frames. A joint that holds steps for a twelfth
  of a second. The browser uses the same boundaries and the live deadlines in section 7. A writer error in a shot in pieces stops the
  run, as a pass-through's did: it is not converted again in software.

## 5. Layout

```
src/cadence/     io, geometry, model, tracks, plates, layers, planes, render, synth, evaluate, cli, episode
tests/           one test file per module, synthetic only, GPU when present
out/             numbered run folders (ignored)
work/            footage and old results (ignored, never deleted)
```

`./run` runs the project's Python with the GPU libraries on NixOS: `./run -m pytest`, `./run -m cadence ...`.

Results go to `out/<NNN>-<date>-<time>-<shot>-<what>/` with a `run.json` (commit, dirty files, command,
settings), so the highest number is the newest.

### 4.6 Parked for a later version: travelling drawings that glide (branch `glide-variant`)

A drawing redrawn on threes that also travels (a bear lunging across the frame) stands still through its hold
and jumps at each redraw; that is the animator's timing and the converter keeps it. The owner asked to see a
variant that smooths where such a drawing stands while leaving the drawing itself untouched, and after five
attempts parked it (2026-11-20): "it has so many tears that I think we can just park it [...] Even though I
think if it had no artifacts and it was perfectly done, it might be the superior version", then: "I would
still like to come back to this in the future though, so maybe in a future version, we'd continue this,
trying to perfect it, remove all tearing and artifacts."

The owner's diagnosis, which is the requirement for that version: "it basically segments the bear into
fractions that themselves get smoothed over its own frames, which is completely against the first rule of not
modifying the original frames." So a drawing of a character is ONE thing: it may be placed elsewhere, whole,
and nothing else. A part of it that moves on a path of its own is a modified drawing, as much as a blend is.

The code is on the branch `glide-variant` (commit 3124ab2: `cadence.slides`, `convert --glide`, a pretrained
optical flow model measuring where each drawing went at a redraw; it needs torchvision), not on main. It
reached motion in 94 to 100% of a bear's steps. It split a drawing wherever displacements differed by 6 px,
which is what a moving arm does: hence the fractions. What a next attempt needs first is one matte per
character per drawing (the layers stage's front is every held thing at once, and the flows split by motion),
then ONE displacement per character per redraw; and an answer for the backdrop a gliding character uncovers
that no frame shows (about 2% of the picture an output was filled in).

## 6. Known limits

- **The layered kind is switched off in automatic mode, since 7 Dec 2026, under the owner's rule:** with anime the
  first thing is to have no artifacts; a shot that cannot be made clean plays as the original, not interpolated. Every
  artifact the owner refused in a converted shot is of the layered kind (a backdrop gliding under held drawings), and
  nothing the gate reads tells a damaged layered shot from a clean one: a rule fitted to the known shots caught 1 of 7
  damaged shots it had not seen; a repair at the cause, tried on four shots, made none clean, and the best one, priced
  on 66 shots that had passed as clean, made 16 better and 4 worse; at least 12 of the kept layered shots of seven
  episodes are damaged at 1:1 and about 19 more are marked at 2x. So `cli.AUTO_LAYERS` is off: automatic mode gives
  such a shot `repeat`, makes no layers for it and says so in its reason (4.5, Mode per shot); whole-frame conversion
  (`moved`) is unchanged to the bit (its own limit is the next item). The cost, on seven whole episodes (runs 1898 to
  1904 at e5e9bb3, against 1884 to 1890 at ab37ef6): 69 layered shots, 186.3 s of film, play as the original (the
  looks judged about 111 s of them truly smoother); the converted share falls from 9.85% to 7.99%; the runs take 11956
  s instead of 16407 s (27% less), as no layers are made. What stays in the tree: the layers stage (4.2), the gate's
  rules on layered shots and their tests (the tests that need automatic mode to reach layers turn the switch on with
  the fixture `layers_on`), and the switch itself, for `--mode layers` and research. Before the switch is turned on
  again, a rebuild must show a check that PROVES a layered shot clean, not a score that a damaged shot can pass; the
  notes on what was tried are in out/agents/split1/step1.md, out/agents/lead/split1-report.txt and
  out/agents/lead/gate9/w2/.
- `moved` is what automatic mode converts, and it is not proved clean: a look at all 193 `moved` shots of the seven
  episodes found 14 damaged at 1:1 on single outputs at the frame's border, in the strip a move brings in (pasted
  unmoved, filled from another frame with an offset, or written by the guard). That border is a known limit under
  repair (out/agents/lead/looks5-report.txt, out/agents/lead/looks5-blind.md).
- A background with true perspective change (a 3D camera) is outside the planar motion models; such a shot is
  passed through.
- A region that never moved against its surroundings is not separated, by design.
- A cel that drifts against its track by under 1.5 px a frame (ep-a38's canopy, 0.4 to 1.4 px) is lost at its
  outline and held there in a band (a strict xfail): the tear the owner saw. The gate refuses such a shot (4.5,
  torn pixels); the layers stage still makes the tear. Taking lost paint that a neighbour finds within a pixel of
  the backdrop's step out of the front cleared the canopy, but one neighbour gives that proof for a held drawing
  redrawn by about the backdrop's step too (it notched ep-a518's coat and ep-a362's drawings), and asking both
  neighbours leaves the band where only one tells: taken back (`eef1956`). Why the other torn shots stay torn,
  measured: on ep-a243 nine tenths of the pixels held in the torn window come from carried labels, `unseen` and
  pockets and not from the frame's own label, while the paint beside them is proven to move; on ep-a328 flat lit
  sky is labelled front for being unlike the plate and nearer a held pixel. Releasing what one neighbour proves to
  move breaks the soft drawing that travels by redraws and the old edge of a drawing that jumps at a redraw: the
  labelling needs a design that tells those apart, not a rule more.
- A sliver hidden by a drawing at every source instant has no source pixel; it holds still with the drawing.
- A camera move that the studio animated together with redrawn characters (the travel is in the drawings) is
  left as it is.
- A motion that resets (a bounce cycle: travel for a few frames, then a snap back with a new drawing) is not
  one continuous track. Such a shot is left as it is until tracks can carry breaks.
- Motion slower than about a pixel a frame cannot be told from standing still on one pair of frames. Linking
  on frames further apart finds it on shots that move on ones (long-pan's planes at 2.3 and 0.8 px a frame);
  on a shot linked on consecutive frames (one that steps, or of 48 frames or fewer) it is not found. Linking
  such a shot again on frames 8 apart, where nothing moved, found it on 31 episode shots and converted none
  (under half a pixel a frame gains nothing; soft paint the layers stage holds), so it was removed.
- A camera shake that reverses every frame or two is not a track: its knots do not predict each other.
- Soft clouds and a sky behind walking figures (ep-a120, ep-a121) are not tracked; tracked on frames 8 apart, the
  layers stage held them (99.8% of the frame front): neighbours cannot tell soft paint from holding still.
  Proofs read on frames 2 to 8 apart moved them (9e99d1a), yet changed 0.11 to 0.13% of the picture, under the
  gate's 0.5% (the sky glides 1.4 px an output and changes by 0.08 to 0.18 codes), and tore drawings (a redrawn
  drawing proven by chance, then taken into the plate), so they were dropped (7d6277f). A soft light held over
  a moving backdrop reads the paint under it as held (street-busy's firs, ep-a328's branch): comparing
  each backdrop reading after the light it shows itself moves street-busy's fir A whole, but under ep-a304's
  translucent fire the shot's stuck patch goes from 88 to 100 of 100 in an episode's pieces: the comparison is not built. With layers asked for, street-busy is repetition for them (torn 68 against 16, 94 of 198 in-between outputs over the bound). Rendering the light from the plate is worse than moving the frame's own lit pixel. Counting lit paint as like the plate where its changes fit one gain of the plate's moves the trees only through a 4 px blur that takes rims and edges for light, and tears ep-a304's pine top at 4.7 s; decided at the pixel it moves nothing; hidden near what ignores the plate it keeps the snow and loses the pine: not built (out/agents/review-layers10). So trees under a held light are still part held, part moved: ep-a304 at 4.45 to 4.8 s, street-busy at 3.7 to 4.1 s and under its first fireball, ep-a328's branch, shot 326. ep-a92's track goes on to its last frame, 0.2 to 0.8 px a frame slow of 18.4 over frames 52 to 57; the wall
  steps 6.1 to 8.0 px between its last outputs (7.4 is even), and output 144, from the last frame, still shows
  a vertical mortar joint torn into specks. s1-day-pan is repetition (torn edge: the gate stops at output 4, 30; it reads
  225 beside each redraw; torn 1 and stuck 57 against 16 and 100 since the last guard writes moved), with its own tracks (both within 0.2 px of crops on every pair), and is NOT FIT TO SHOW (looked at on
  its edge strips, its seams and 1:1 runs, 2026-11-28): the strip her track brings in at the frame's edge holds still beside each
  redraw and tears the picture across its whole width, 15 to 37 rows at the top in outputs 34, 42, 49, 57, 64, 72
  and 79 (0.57 to 1.32 s) and 22 to 35 rows at the bottom in 41, 56 and 71, her hair, eye, collar, cape and hand cut
  and shifted; a light dash with a dark hairline beside her cape's outline on the sky in 44 and 46; a blocky light
  patch of about 40 x 30 px in the dark trees at the right edge in 51. None is the guard's (the same before it); the
  dash and the block are read by no score. Its layers are thin: its strip is 4.7% made up (bound 5%; 4.2% with tracks corrected by hand), of which her paint on the back layer 1.6 points (the rows frames 10 and 13
  bring in), a halo on the sky filled from a neighbour 1.5, holes 0.8, plate 0.5, soft 0.4. Its layers part by
  under a pixel a frame over the first pairs, where what is in front is chance: 0.05 px on the background's
  first five pairs adds, for one or two outputs each, faint specks along her collar (0.15 to 0.18 s), a dark dash
  at a stroke's junction (0.82 s) and a 25 px stroke broken into dashes (0.93 s). Taking no proof from a neighbour whose two tracks part by under a
  pixel makes both sets of tracks convert alike and clears the collar's specks, but adds dots at 0.82 s, moves her picture 0.25 to 0.32 px
  off its track for three outputs and carries 7% more backdrop with her: not built. Backdrop seen through a
  small hole in a figure redrawn on a moving layer, where only the other drawing shows it, goes with the figure
  (a strict xfail). Its figure's strip at the frame's edge holds still for one output
  beside each redraw (up to 16,000 pixels of the bottom 80 rows at 0.93 s). The in-between outputs nearest a shot's first and last frame are judged by the torn patch alone (one neighbour);
the stuck patch does not judge them. ep-a518 keeps a 1 px hairline 2 px off a coat's edge in one output:
  the redraw there moves the coat 5 px while the backdrop steps 4.6, the frames read it as backdrop, and every
  reading holds the hairline. Where the plate holds a drawing that travels with the backdrop by redraws, the band a jump uncovers is held,
  not completed. On ep-a70 a front holds
  bookshelf paint up to 40 px beside a held ring (a post's edge torn over four outputs at 1.7 s). Three zoom layers that step together (s1-day-busy)
  give one track, the window's. A drift that turns behind a crossing hand is lost (ep-a363). ep-a79's pan is followed within 0.1 px of crops, but its drift back (1 to 2 px a frame) is a second track; joined by
  hand into one the shot is still refused (a stuck patch of 174). ep-a350, measured, changes 0.48% of the picture and is
  repetition (its 0.50% rested on five guessed steps 1.2 to 3.7 px fast); its first three moving pairs (1 to 3 px a
  frame) are held. A search takes the step of another drawing that slides over its track's region (a strict xfail;
  asking that the step beside the pair explain the points stops right searches under lights that change on twos,
  ep-a328). The solve measures a searched pair again at full resolution and weighs that ten to one: ep-a328's first
  step, searched at -11.49 (crops -11.52), comes out -10.53. Past its moves a hidden frame takes the line through its
  four nearest moves, however far (ep-a6: up to 5.6 px a frame where the picture shakes by 1.2). A zoom whose seed a held figure pins to scale 1 is not tracked: ep-a381 is written as
  repetition.
- Paintings at different speeds (a multiplane move, the end credits) are written as repetition, and so is a
  picture that slides whole while its drawings are redrawn, when its redraws leave over 0.5% of the frame
  reading as held (ep-a358, ep-a516: they lose a real glide of about a pixel an output): planes mode runs only
  when asked for, and nothing the gate reads says such a shot may move as one image. Asked for: in planes mode
  soft paint that no 6 px of travel proves moving keeps source timing. The end-credit shots
  and ep-a394 (drifts under a pixel a frame) are then written as repetition: moved right, their paintings
  change no pixel past the noise threshold (the 2.4% they changed before was still content riding). On ep-a358
  part of a redrawn mouth is held for two outputs (a 1 px seam at 6x). A planes attempt that stops at
  its first outputs costs its fit: 77 to 104 s on the whole of long-pan. The outermost row or column
  of an in-between output can come from a neighbouring drawing (1 px wide, one output long).
- No moved shot is a whip where every frame is another picture: of 222 measured, none is unexplained by its track
  throughout. Yani Neko 181 and 182 are one tilt of 67 px a frame along a tall picture, every pair explained, rightly moved
  (182 since 8208fee, its carried patch no longer read past the shot's ends); the track of Re:Zero 775 (752 of run 1872)
  follows the figure while its flame streaks are redrawn every frame. Log Horizon 490 is a real zoom out into a
  dissolve and 512 brings in a figure redrawn as it enters (491 and 513 of run 1870): their deep border bands show
  only the other picture, so the render holds the moved frame's edge there: on 490 a smear 16 to 28 px deep, seen at
  normal size in consecutive outputs (21796 to 21806); on 512 a 19 px strip of smeared wall in one output (29111).
  The held edge counts as made up (patches of 216 and 225, over 100), and both are written as repetition.
- In border bands the gate keeps, the last guard judges the held edge against the bracketing frames only and writes
  part of it as frame n's own: Wistoria 826 (run 1874) output 84956 has a dark dash 4 rows by 17 px at its top edge,
  seen faintly at normal size, and 84951 specks seen at 4x. Re:Zero 311, Yani Neko 148 and Wistoria 702 (runs 1872
  to 1874) are unchanged to the bit: their marginal bands, seen at 3x, come from frames that agree with frame n
  along its edge.
- Youjo Senki 6934-7032 (a redrawn face scratched with its other drawing's lines in 17424 and 17426) and 8009-8054
  (tailplanes torn in 4 of 6 in-betweens) are kept under layers with the switch on and are not fit to show (they
  play as the original in automatic mode): no score separates their
  made up patches from those of fit shots.
- Log Horizon 300 (frames 3284 to 3348 of run 1868, the opening credits) is repetition: its held credit text jumps
  about 5 px back and forth with the pan between consecutive outputs (8236 to 8238; carried lasting 204), but the gate
  stops first at a torn edge (83: a seam 6 px from the right edge in 8211). Log Horizon 74 (frames 531 to 549) is
  repetition on torn edges (120; carried lasting 62, lightning moved with the pan). Yani Neko 328 is repetition (torn
  edge 40). Log Horizon 546 is repetition: its layers do not apply to frames 73-115 (so at cb77731 too).
- The lasting patch compares sizes, not places (a strict xfail): at one place Youjo Senki 177's held plane reads 39
  for 53, so places are not compared.
- `render._drawn` calls a frame of another drawing its own when the step reads none of the front inside that frame
  (0 of 0): no output of the ten layered shots of the reference episode the gate kept with the switch on meets it. Moving the whole front only as
  far as frames of its drawing show it would repair the torn edge, but would stop the drawing for an output wherever
  one row or column is missing: 128 of ep-a457's 337 outputs (10 px at most), 103 of Yani Neko 48's 135.
- Several zooms at different rates in one shot (a zoom with parallax): one zoom is found, the others are not,
  so the shot is left as it is.

## 7. Live analysis in a host player

The package exports two standalone workers with one shared host. From
alpha.36, `@banou/cadence/worker.js` selects Fast. The existing
`@banou/cadence/fast-worker.js` import resolves to the same file,
`dist/worker.js`. The previous analysis is available through
`@banou/cadence/reference-worker.js` (`dist/reference-worker.js`).
The host supplies one URL when it attaches. A failure leaves the original
video playing. Never switch between workers within a running analysis.

Fast uses the sparse corner tracker, direct pair checks and 36-frame
sections with 12-frame margins. With section analysis enabled, the first
section can start when the next drawing proves that a shot has continued
beyond the first 48 pictures. The reference worker links tracks and checks
individual output pictures. It divides shots longer than 360 frames into
120-frame sections with 24-frame margins.
Each section owns only its core. A cut or the true end resolves the tail.
The worker keeps the same engine and section geometry for its lifetime.
If section analysis is enabled partway through a shot, use all its
retained drawings from the true start and catch up on complete cores.
Once the scan has discarded an overlong shot, wait for the next cut.

In the fast tracker, use the verified corner matches to
check for a foreground object moving against a pan. Only consider a
translation of at least 10 pixels on the 1080p grid with at least 75%
support. Of the outliers moving at least two pixels and at most half
the pan speed, a strict majority and at least six must see the camera
projected against their motion by at least 7.5 pixels. At constant speed,
an unheld 2/5 step on the default 60 fps grid would move the object
backwards by at least three analysis pixels within one drawing. On each
axis discard the lowest and highest coordinate, then require the
remaining points to span at least 128 pixels on the 1080p grid.

Count a reversal only when the preceding pair also qualifies and the
two camera steps point into the same half-plane. Both pairs must lie
inside the selected core. If at least six such reversals cover more
than half its transitions, Auto retains the original drawings. An
explicit independent-motion limit can still select the checked plan.
The corner count supplies no estimate of area. Keep the measured share.

For independent motion, the fast tracker can reject a shot on evidence
across consecutive pairs even when the reported share is at or below
Auto's area limit. In that case report motion outside the camera track.
Only say that the share exceeds the limit when the reported value does.
Keep the larger of the sustained evidence triggering that refusal and
the mean unsupported share across pairs. Also apply the area limit to
an otherwise eligible attempt, even if a minority of the pairs account
for most of its independent motion. Use the 0.5% limit through 960 pixels
wide or 540 high and 3% otherwise. An explicit limit accepts equality.

A direct pair may have multiple warnings. Retain every applicable cause
on its fractional outputs. With a custom policy, any whole-shot action
refuses the attempt and any skip action retains its holds. Use carried
for a stationary patch, dragged for a corner reversal, and blob for
a weak match over an unsupported patch. An explicit frame limit replaces
only that patch test. Keep alone may release a large camera step or
a second rigid motion. Always hold an unverified cut or redraw.

In the fast worker, check both neighbours of each direct hold for
a step back. A short repeat puts its knot between drawings, so a
whole instant can move. Use the same half-pixel corner test as the
display policy. Check each newly held neighbour in turn until motion
can resume. When a setting releases a warning, judge the steps again
with the selected holds. Even when the display uses the check grid,
apply the held share limit to the fractional outputs of the displayed
core. Leave the whole instants out of both counts.

On a translation track, a rest of more than four drawings next to
a step of at least two full-size pixels can share one position. Each
step in the rest must move at most 1/64 pixel, with at least 40
matches, at least 90% support, enough corners and less than 0.02%
change on the 540p grid. Every position must lie within 1/32 pixel
of the first. Preserve the existing timing if the drawing across
either large step is repeated within 1/64 pixel on its other side.
Use the first position for the whole rest before
constructing the curve. Keep the measured pairs, quality counts and
overlap unchanged. This prevents a noisy final repeat from pulling
the next movement into the still drawing.

Only the reference worker can defer a linked shot for later checks.
The fast worker returns complete readings for any attempt another
setting can select. Changing settings uses those readings directly.
An interrupted attempt can still run again with the same tracker.

Check fast motions for local conflicts in the existing 32 by 32
windows on the 540p grid. For a step of at least ten full-size
pixels at a corner, a mismatch covering at least 3% of valid pixels
and over half a window warrants a hold when the fit has less than
15% support, or less than 60% with a second rigid motion. The
first is a patch warning and the second a secondary-motion warning.
A repeat between two moving steps can interrupt all evidence across
three frames. Keep the single-step check even after a clean repeat.

At the same speed, flag secondary motion if over half a window is
unsupported across both pairs and a second rigid motion occurs here
or on an adjacent pair with that same level of persistent mismatch.
Check two consecutive translation steps of at least 75 pixels whose
direction cosine is at least 0.9. When each has a mismatch in over
a third of a window and the second has a persistent mismatch in
over an eighth, give both steps a patch warning. These are local
holds. They count towards held duration on the displayed core and
grid. They do not contribute to the window-wide rejection for
failed pairs or sustained secondary motion. Retain their readings
for Custom and Keep, including when most of the window is flagged.

The fast tracker fits each translation from the median and then
the sampled displacements in order. On bounded data, when the median
misses over a tenth of the points and fewer than half the points are
already known exact repeats of the median, count support first. Test
four sampled offsets per pass, with the same inclusive squared cutoff.
Repeat the first offset of a partial group for its empty lanes. Score
only candidates tied for the most support, including the median in
that comparison. Keep the original order when breaking ties.

Check up to a quarter of the points
whose squared distance from the median exceeds half the squared cutoff.
Reject a translation when the probes miss more points than the
leader. When they tie, every remaining point must be an inlier to win.
Bound the sum of those distances from below before scoring a tie.
Count only points distinct from the probes. Ignore any tail left after
filling the probe list. A point at the median contributes the distance
D to the new offset p. For a nonzero residual r*u from the median
with unit direction u, its distance from p is at least

    r - dot(u, p) + cross(u, p)^2 / (2 * (r + D)).

Squaring the distance and subtracting the squared projection leaves
the squared cross product. The sum of the distance and projection is
at most 2 * (r + D). Accumulate the quadratic term at one tenth of the
cutoff and scale that term by this radius divided by D for longer
offsets. This can only decrease the lower bound. Use the bound on
finite displacements with at most 1020 samples, cutoff in [0.1, 1]
and D no larger than twice the cutoff. Leave a rounding margin of
1e-9 times the sample count times the cutoff. Score all remaining
ties in source order. If the whole displacement box fits within both the inlier
and unit-weight radii, every candidate gives the same first weighted mean.
For similarity fits the first tie wins and at least 12 inliers are needed.
The first four trials test previous misses first. Keep that order
while fewer than a third of the points miss the best fit. Otherwise
check consecutive points in source order without rearranging them.
For consecutive checks, score two valid candidates on the same
prefix of points. Its length is the number of misses still needed
to tie the leader when the batch starts. Finish the earlier candidate
first. Check the later candidate against the updated leader. Stop
each time enough misses rule out a win and finish any unpaired
candidate even if later samples fail the geometry tests.
The indexed pass may leave the order partially rearranged after a
rejection. Keep the samples, refit sums, masks and final errors in
their original order.

At the 0.75 pixel cutoff, a translation with at least 75% support
and offsets within the grid dimensions can help the indexed search.
Group points on the 540p grid with translation error at most 0.3
pixels at the end of the index. Keep them there across all swaps.
For a similarity with coefficients a and b, the difference from
translation at a point is at most the difference at the grid centre
plus the distance from the centre times sqrt((a - 1)^2 + b^2).
Use the centre to corner distance for the entire grid. If this bound
is at most 0.449 pixels, every point in that group remains an inlier
with 0.001 pixels to spare. Skip those remaining checks.

During the two similarity refits, equal entries in the normal matrix
can use the same sum. After both refits, a similarity can replace the
translation only if the change of scale or the absolute sine of the
rotation exceeds 0.00025. The tracker can skip the final inlier mask,
residuals and median if neither does. The standalone fit has no such
minimum by default. Skip a secondary translation when even all the
outliers together cannot meet its inlier requirement. Keep the outliers
themselves for the opposing-motion check.

For a median of point offsets or residuals, only the active prefix
counts. Average the two middle values in double precision for an
even count. During translation fits write values below and above the
pivot from opposite ends of a scratch array. The gap represents all
copies of the pivot. Keep both middle ranks together until one of them
falls in the gap. Then the other is another pivot, the maximum below
or the minimum above. Preserve the typed sort order for negative
zero and NaN by using the regular median for a nonfinite offset
range or a zero offset median. Limit the partition scans to eight
times the input length. If the next partition would exceed it, sort
the remaining scratch range and read the adjusted ranks.

The fast worker fits the motion of integer pixel centres on the 540p
grid. For a measured step Ap + t, use A and translation ft + (I - A)h
on a grid with coordinates fp + h, where h = (0.5, 0.5). Use f = 2
for the full-size track. Use f = 1 on the inverse step sent to the
texture samplers. Both grids must keep the same physical zoom centre.

In each direction of the fast tracker's optical flow, reduce the source
gradient products and mean once per pyramid level. The 5 by 5 patch
and its derivatives are fixed for that level. Keep the original tree
order for each sum. Use fixed strides of 16, 8, 4, 2 and 1 over 32
lanes. Synchronize after each addition stage. Combining stages can
change the rounded result and the determinant decision.
All lanes can skip refinement at this level when
the determinant would prevent every update. Continue at the next level
with the previous position. A corner can vote only if each direction
solved at least one level. Otherwise the return trip can appear exact
simply because it began at the original location.

Keep the cut detector's phase estimates for adjacent pairs within the
buffered input, indexed by the second drawing. Discard them as the
window advances and on a scanner restart. Never use a cut or a reading
against an older drawing. For a shift of at least six cells along one
axis, require at least 10% of blocks to be textured in both pictures.
The leading peak must explain at least a quarter of those blocks and
a strict majority of those matched by any shift. Convert rows and
columns on the 240 by 135 grid to y and x at four times that scale.
Keep a reliable previous estimate when each coordinate differs from
the peak by less than eight tracking pixels. Otherwise start at the peak. A contrast retry
can use the peak even when the previous estimate was close. The shift
itself never counts as a verified corner or a final transform.

Before either retry, check the current translation against
the nonzero phase estimate. Require 120 detected corners, at least
40 matches and at least the integer part of 45% of the detected
corners. At least 40 matches must support a translation within one
cut cell of the estimate on each axis. A retry from zero or a contrast
translation must then have at least as many inliers to replace it.
Recheck the support after a replacement. Skip the contrast retry
if this support covers at least 75% of the matches. When evidence
is sparse or the peak disagrees, use the original selection rules.

Retrying a poor travel estimate from zero uses the same source corners.
A contrast search finds new corners on normalized images. Consecutive
contrast searches reuse the shared drawing's normalized pyramid, even
when the first search kept the unmodified fit. Reset this reuse for each
section and rebuild both pyramids after a gap.

For local contrast, one workgroup makes 32 by 16 outputs from a
46 by 30 tile with a seven-pixel border. Neighbouring windows share
14 of their 15 columns. Keep their sums and sums of squares in
separate lanes, adding the samples in the original row order.
Finish each contrast calculation with scalar arithmetic. Finishing
both together changed a few rounded codes on the integrated Radeon.

Submit the preceding pair's quality check before overwriting its older
pyramid with the next drawing. Read its counts and the new corner flow
in one mapping. Consume each check once, even when the new flow needs a
second search. The first flow has no preceding check. Read the stillness
counts at the start of that unused space and submit the last check alone.
No mapped view may survive the read.

Each of the 1020 flow records carries the two displacement floats and
the source coordinates. Corners lie at least four pixels from an edge.
Zero x marks an empty slot. For a detected corner, zero y marks a failed
match. Keep the displacement and source separate until the host adds
them in the original order. Keep the brightness sums and their sample
counts on the device. Copy only the flat difference sum and sample count
of each of the 510 tiles, in tile order.

Keep sections shorter than five drawings original without submitting
a search. Wait for the first longer section before allocating the
tracker's buffers and textures. Shader compilation can start earlier.
For a search, sample the same evenly spaced pairs as before,
up to eight, including both ends. When even the largest count on the
958 by 538 grid is below 0.02%, the shot cannot be selected in any
mode. Compare before rounding. A count of 103 stops here, 104 continues.
Report the available evidence, leave the unmeasured independent motion
share absent and never use an early stop to reduce the price of a full
search. Drop the previous overlap even on a short or interrupted section.

Build output readings only when some playback setting can use the result.
A refused attempt retained for a custom independent-motion limit still
needs its full set of readings at the requested instants.

The 540p check keeps two one-bit masks and five counts per 16 by 16
block. Two rows share a word with the first pixel in its low bit. Test
the three neighbouring rows with bit masks, reading the adjacent word
only when the horizontal span crosses a block edge. The warp validity
test leaves at least two pixels at every edge.
For the stationary brightness offset, divide each neighbourhood's
sum by the number of pixels in its tiles. At 540p the last tile row
has 28 rows of samples. A clamped neighbour contributes its actual
pixel count each time it appears.

For a 32 by 32 window, add adjacent rows once per column. Reuse
the column sum for its two neighbouring windows. If there is a
stationary graphic, collect its covered blocks once per assessment.
Clear only those counts in a copy when recomputing the stationary
maximum. Keep raw overlap counts and all other votes unchanged.

On measured RDNA 2 and 3 adapters, share current luma samples in each
workgroup, including the right and bottom neighbours for the means and
a one-pixel border for the gradient. Four lanes make disjoint parts of a
mask word. Pack each count in six bits for the 32 pixels of one word,
then unpack before summing the eight words. Other adapters retain the
direct texture reads and parallel reduction. Both paths must return the
same masks and nine-bit block counts.

Write each block's five counts in two words. The stationary, unsupported
and jointly unsupported counts start at bits 0, 11 and 22. Adding four
blocks gives at most 1024 in each field. Preserve bit 32 of the sum
when extracting the last field. The changed and valid counts occupy
16 bits each, enough to sum one row of 60 blocks before unpacking.
A combined mapping takes 36720 bytes for the flow records, 2040 pairs
of count words and the flat readings.

The optional texture support query belongs to the opening group, even
on replay or after a short probe. Evicting that group, hiding the page,
ending playback or disposing the worker cancels the wait. A late answer
cannot allocate a cut scanner or override a newer decision.

Compile the common cut programs alongside the fast worker's texture
support query. Only a scan that needs planes at startup waits for the
I420 input program. An early plane prefix or fallback still waits for
that program before preparing its first picture. An interrupted query
must not start a new compilation.

The fast worker's external-texture reader can fall back to the ordinary
reader during startup. Preserve the verified prefix, queued group and
any open shot. Once it supplies a cut input, release any unused probe
and never replay that group after an error. A rejected timestamp,
picture, display wait, cut or decision cannot switch readers.

Submit each HEVC key once. The warm-up copy belongs only to AVC.
For calibration, read the native plane relative to the visible rectangle
returned by the copy. Compare errors in sample order against the full
sample count. Once the partial mean reaches the earlier curve's score,
the remaining nonnegative errors cannot win the tie. At zero stop
testing other curves. Check the size, format and colour metadata on
subsequent pictures. Wait for the next decoded picture or a completed
drain before the last verification in each batch. A flush-only AVC
picture cannot be used. A failed verification invalidates every cut
from that batch, including the cut immediately before a flush-only tail.
Disposal interrupts opening and releases queued and retained frames.

Only use AVC textures after the ordered native plane probe passed.
When the probe selected portable decoding, reopening the same stream
for textures can return the second and third pictures out of order.
Keep the selected portable decoder for scanning and display. On NVIDIA
continue with the verified plane reader in either case. A single AMD
adapter can still scan a verified AVC stream using textures.

Use the fast worker's HEVC texture scan only on an Apple adapter.
With other or unknown adapters keep the portable decoder and its
background reads. The desktop decoder can return stale HEVC surfaces
on both texture reads even when the timestamps match. A successful
configuration probe alone cannot establish that the drawings agree.

When a portable decoder has been selected and the adapter, format or
size rules out texture import, the fast worker can start its ordinary
background decode jobs as the cut programs compile. Use only the
decoder's own slots before the scan window opens. Retire these jobs
with the opening group if startup is interrupted. If texture import
is still possible, wait for the reader choice as before.

The private adapter test can pair a low-power scan with the default
display adapter. In this mode use verified planes instead of importing
decoded textures into the scan. Never offer that device to the painter.
Send a presented video frame only to the display device. While it is
absent, close the frame and report no GPU grid so the page can use its
2D colour sample. A test that specifies only one adapter keeps it for
both roles. The normal player leaves both preferences at the default.

The fast tracker measures a combined search and quality check on each
window, including both margins. Exclude the initial program setup from
the estimate for later windows. Charge the measured pass once and
require it to fit before playback reaches the section. On the first
core of a continuous run from the beginning, at normal speed or slower,
the pass may finish in the opening pan. Leave at least one second
and half of the core for display. Speeding up removes this allowance.
The renderer still joins at a verified drawing. Interrupted passes can
only raise an existing estimate. Ignore measurements that span a clock
change or come from a second attempt.

The fast worker can prepare the first approved drawing before playback
on a visible pause at time zero. Use only a plan that starts at the
first drawing of the film and only the default display adapter for
this early preparation. Do not send a picture before playback.
The existing large-picture lookahead remains independent.

When the fast scan imported video textures, it can reach an approved pan
without sampling the original colour planes. After display opens, start at
the current drawing and sample the display reader's existing lookahead.
Take the codes before each slot is reused. Offer them in the current epoch
as soon as the range verifies, before the first hidden draw. Continue the
scan's sparse schedule during later reads for the benefit of later pans,
including after inconclusive prefix samples. A retained reader takes the
epoch of each new read. A previous epoch's pending samples stay discarded.
The page acknowledges the latest sample it has considered, even a grey it
ignored. Count unexpired offers towards the bounded colour wait only while
in flight or queued. No additional decode or video copy is needed.

After the first batch of at least four verified inputs, the fast
worker can start compiling the motion programs alongside the remaining
reads. Share the device's compiler limit and retry failed preparation
only on demand. The fast scanner has no scout queue and skips its completion probe.
Use the library's WebGPU completion helpers when waiting for motion and
external-texture readings. Before reading a completed motion mapping,
wait for any display work that arrived since submission. A rejected
wait releases the mapping.

Adjacent sections in Fast can reuse results where their 12-frame
margins overlap. Require the same frame numbers and immutable luma
buffers across the overlap. First solve at least three pairs in the new
section. The last three transforms must match exactly, as must the
latest corner count and inlier ratio used to start the next search.
These checks cover the three-step travel test, the noise estimate from
the previous pair and both masks from its predecessor's estimate.

Retain only the previous section's overlapping numeric results and weak
buffer identities. Copy counts before applying the new section's graphics
mask. Rebuild the last pair's outgoing masks from its original threshold
and leave the final pair of the new section to the ordinary check.
Never share a shot decision, hold or rendering plan between sections.

If the fast check found no moving track, one redraw can have sent a
weak translation across an otherwise stationary drawing. Retry once
only with two well supported rests on each side of that step, and a
second redraw three pairs away on either side. A suspect translation
has fewer than eight supporting corners and less than 15% support.
Exclude cuts, similarities, secondary motion and opposing motion from
this translation test.

An isolated similarity fit can instead follow a redraw while the
background barely moves. Require a zero phase peak with at least 90%
support on at least half a picture of textured blocks. A step of 12
to 150 full-size pixels with under 25% support must have a majority
of the judged corners lagging behind it. Exclude cuts and opposing
motion. The two pairs on each side must each move less than 1.5 pixels
with at least 20 inliers and 75% support, under 2% change, no shortage
of corners and no opposing motion. Remove the rejected fit from the
count of similarities as well as the track.

Keep the original drawing at every in-between pose of the suspect
pair, even after changes of mode or output rate.

Set each affected step to identity for this section alone. Restore the
previous pair's masks and check the changed pair and the next two.
This covers the noise estimate, the lifetime of both masks and the
three-step motion test. Rebuild the track and its graphics mask,
then check the whole section again. A refusal on this pass keeps the
original. An interrupted retry counts as an incomplete measurement
even when the search already checked every pair.

The library in `web/src/stream/` starts from a MediaSource initialization segment, the remuxer's time offset
and the fragments it appends. A new run replaces the worker and starts fresh analysis.
If the same initialization and timestamp offset still apply, the host can announce a final
range it retained across a backward seek. Only original compressed packets can move from
the previous worker. No decode state, analysis results or selected shots survive the change.
Transfer at most 1440 packets (one minute at 24 fps) and 16 MiB within the
48 MiB input budget. Check both limits at each end of the transfer. Give the retiring
worker one second to respond. Discard the packet list after one minute without confirmation
or sooner if new input needs the space. The host must confirm the exact endpoints after an
append joins the ranges and the run stops at the buffered end. The first group must start
at a closed random access point. Overlapping packets must agree byte for byte in decode
order, including timing, and presentation order must be continuous before any packet
enters the active window. Compare whole four-byte words within each packet's
own view, then its remaining bytes. Neither packet needs an aligned start.
A failed check leaves the existing run untouched.

Validate an append before copying its compressed video. Locate the
media payload at the first sample of each nonempty track run. Check
every sample against its end. Only the next run can change the offset
independently of the preceding sample size. Pack contiguous
samples together only within one group and one append. Keep potentially
discarded leading pictures separate until the first group is established.
Transfer each buffer once. A page that does not announce support for
packed samples needs one buffer per packet. On a verified overlap use
the saved group's complete pending prefix so its bytes count only once.
If a display source finishes opening after its session retires, close it
without decoding or preparing a picture.

The worker has no source URL, stored measurements, episode index or per-title decisions.
It can load an optional decoder supplied by the host.
The video element owns time and sound. Falling behind cannot delay a media append.

For a private replay check, the end message may request confirmation.
After consuming every group and finishing the eligible closer searches,
the scan asks the render task for one settled list of decisions and
display plans. Wait until the renderer has handled any rejected picture
and any preparation it triggered. If the clock reopens analysis during
preparation, wait for that pass too. An initial shot report can precede
a revised selection.
The ordinary player sends no confirmation request.

Once a key packet is pending on a visible run, a preferred portable
decoder can begin downloading while the group closes. A pending group
cannot start a GPU, a decode or an error report. Use the same promise
at the normal decision point. Compile while downloading when streaming
compilation is supported and the media type is exactly application/wasm.
Keep the byte-array path for other responses.

For live H.264, first try verified WebCodecs reads through 2,073,600
source pixels. Above that size, prefer the host's portable decoder.
Large reads through WebCodecs can slow the clock of a video with sound
even while the player has a full buffer. If the optional module is
missing, fails to load or lacks the dimensions entry point, a verified
native read can still start the session. If the first group has been evicted
during the download, probe the first usable group still in the window.
Check the module before sending packets. Never switch readers to bypass a rejected picture. A host that
omits the decoder URL keeps the native path at every size.

The first native format check can start on a closed AVC key with 96
committed packets from that key and no uncertainty about 24 fps after
a seek. These packets cover both 48-packet limits of the first read.
Through 1080p, allow one earlier attempt per closed group from the
start or with a single clock after a seek. It needs 32 real packets,
including any borrowed from the next verified AVC IDR. A partial
feed cannot flush. Require both reads of the key and its actual
successor in the queue. The last submission can release a picture
on the task after dequeue. If the decoder fails between the probe
and the scan, reopen it before counting any retries of the suffix.
On rejection, interruption or error, close the short reader and
try a fresh one at normal readiness. Stop a pending
attempt when that point arrives. Only the ordinary attempt may start
fallback or report a failure.

On a visible, ordinary AVC probe through 1080p, a closed group starting
on its own key may request the adapter after decoder support and
configuration succeed. Overlap discovery only with the format check.
Wait for two agreeing reads or a successful portable fallback before
requesting a device or acting on an adapter failure. Either decoder
uses the same discovery result. A short probe, diagnostics
and later reported shots keep the original sequence.
Eviction, hiding, playback end and disposal interrupt the wait for
either adapter request. A portable decoder survives a restart even
when loaded without a native probe. Check for a closed group again
after downloading it. Each new live lookup during that first start
needs its own cancellation signal. Drop a device that arrives after
the probe expires before registering session error handlers or scanning.

On a visible pause at the start, the first closed AVC group through
1080p can supply complete six-picture batches before its ordinary
lookahead arrives. Require a real following IDR and at least 96
packets from the highest requested decode slot, including that slot.
At least 48 more must be available from the reader's current cursor.
This leaves both decode limits unchanged, even after reordering.
Use only verified pictures from the closed group. Another six arrivals
can expose another batch. If playback interrupted a batch, a later
pause can use the remaining input without a new append. Leave the
outer cursor at the group's key and keep cuts and active reading
time across these advances. Stop at 360 pictures or when playback
resumes. The scan of the remainder
starts with the first unread picture. A refusal involving a flush
must await normal readiness or a true end before applying the final
batch rule. A fragment boundary alone never ends a shot.

Interrupt an active scan at playback end, and an opening scan when
its partial group is evicted. Release retained pictures once active
work settles. A finished decode group can still contain an open shot,
even if no cut was seen. Only a scan through the final input is complete.
On replay, recover the cut history from the retained packets, starting
no earlier than the last jump made to keep up with playback. Do not
skip ahead within earlier decisions or report a shot twice. Continue
with the first unreported shot. If only shots left for lack of time
need another look, reuse the decoder choice without repeating the scan.
Keep the portable reader available to retained plans before reopening
analysis. A change to Auto during a pause can use the buffered opening.
For a retained long section, keep its overlap for the next core without
repeating motion search or output checks. Keep its parent identity,
section number and original picture rate until the shot ends, even
when its earlier display plans have left the buffer.
If the start of a long shot was evicted or section analysis is now off,
finish any unreported remainder as an original section. After a gap,
preserve its parent only if the retained start falls within the earlier
continuous cut measurements. Include the settled batch up to the
next cut, even if a section search has paused consumption of those
results. Save this bound before interrupting a final section search or
releasing its luma. Pictures queued for decoding are insufficient.
A foreground return after eviction reports the retained part as original when
the start of the shot or a required section margin is gone.
A hidden tab without an end can resume with its cut state and verified
pictures intact. Two overlapping scans can extend that continuity even
when the original key and then the overlap leave the window. Use the
measured start to identify the parent and the readable start to report
the remainder. Count each reported parent once per run by its start
time, even when its first reported section has an index above zero.
If the first search was interrupted before any report, retain the
parent's start and rate. Number a replayed remainder by its first
readable core, including a short final margin in the last core.

Through 1080p the first scan may take the verified probe picture and
continue with the same decoder. The group, configuration and timestamps
of all submitted packets must still match. A reader can be claimed once.
Release it on a different group, eviction, backgrounding, end or disposal.
A background pause can finish a scan range already in progress.
On disposal, close every scan, retry, linking, recheck and display
reader before releasing its device, including a decoder that is
reconstructing a missing prefix. Finish input and resize compilation
before allocating their buffers. Check for closure at that boundary
and close a reader that finishes opening later without using it.
A reader holds only the pending waits for its own copies and consumers.
Closing it interrupts all of them. Late completions and failures still
have a receiver. Each completed operation releases its wait immediately.
An expired scan cannot claim a verified probe. Retire a decoder
whose configuration fails before the reader can take ownership.
Stop waiting for a probe on those interruptions, including a pending
browser support check. A late answer cannot publish a picture, open
a device or trigger fallback. If playback ends during device or pipeline
setup, release the startup resources without marking the unstarted scan
complete. Retry on a fresh foreground window when playback starts again.
Keep the ordinary double read during the probe. Apply the scan's display
priority and optional SIMD comparison only after the format is accepted.

While checking arithmetic, compile the cut, native input and identity
programs for the first scan. Defer the extra gradient and zoom
programs until a cut needs a camera check, and the masked colour
program until an overlay needs it. Check display priority and closure
again after compilation, before writing temporary shifts or masks.
Keep the per-device limit of four compiles. Start compute pipelines
while checking the module diagnostics. Wait for both results and
reject every entry if the module reports a warning or error. Prefer
the module's explanation if both operations fail. Skip queued work
once the module has failed. A failed module can be compiled again. A failed pipeline leaves the other entries
of a verified module intact.
Allocate the scan window only after the arithmetic and programs are ready.
While the player reports a visible pause with data ready for playback,
the cut scan can start compiling the motion search. The current shot
must have four consecutive verified pictures and the latest pair must
support a nonzero shift. Request it at most once
per scan device. Do not allocate the search buffers or wait for the
compilation here. Share any work in progress with the first search.
A failed speculative request can be retried on demand. Defer the
separate stillness test and the later checks until requested.

When the host permits WebAssembly, the device check can compare the
32400 affine grid cells in a small embedded module. This applies to
both scan startup and a new device for a buffered recheck. Check
both positions and the inside flag for every cell. Return disagreement
indices in the already consumed part of the private comparison buffer.
Recheck each with the original near-tie rule. If the module is unavailable
or the transform has perspective, check all cells in JavaScript. Always
verify the separate arithmetic words.

If the initial scan finds no graphics adapter, make one more request
while the session is active and visible. The video can start while the
browser restores graphics service. A second absence, a rejected request,
a fallback adapter or a lost device leaves the original video in control.
Never repeat a display request or reuse results after a device loss.
Such a failure ends the worker. The page starts a new one ten seconds later, with
the next fragment that arrives, and doubles that time after each failure until the
next run. The new worker begins at the next keyframe, as after a seek. It gets no
packets from before, so what was buffered by then stays original.
An error found while reading the packets, such as another frame rate, is final until
the next run. A worker error before its first reply can use the same delay
once per run, on a fresh fragment. A second silent failure or a worker error
after a reply ends the attempt. Starting a new file, reaching the end of
input or detaching the player cancels a pending restart.

**Source, measurement and display dimensions.** Read the visible sample counts from the
video sample entry. Validate the identity track matrix, pixel aspect and track display
size separately. The decoder may pad coding blocks. Its visible frame must still have
exactly the declared sample counts. Pack luma followed by two chroma planes, each
rounded up independently in both axes. Verify all bytes, including a final partial
word. For ordinary comparison check lengths first. Divide the byte count
by four and round down to size the first view. Keep its word count
for the other view, the comparison loop and the starting position
of the remaining bytes. The optional SIMD comparison is specific to its byte count. Use the same
picture size for the portable decoder, scan window, background transfers, colour
samples and every later read. Reject a picture larger than one 128 MiB storage
binding before allocation. Charge actual bytes to the decoded windows.

Upload only a verified picture. The reader can recycle its bytes as soon as
the upload is queued. Use the exact samples and zero-fill the last partial
word. For unscaled analysis batches between 2 MiB inclusive and 4 MiB
exclusive (currently 8-bit 1080p), reserve a 4 MiB input buffer for the
queue's bulk transfer path. Time the first three ordinary writes on the
worker. If each takes at least 0.2 ms, try a bulk write. An 8-bit
1080p native scan can upload the private 4 MiB verification buffer
during the callback after both reads match. Bind only the second
picture after the scratch block. Keep the transferable first read for
the scan window. Otherwise copy into a reusable array with a zero suffix.
If a private read fails, measure the ordinary copies afresh.
After one warm-up, keep bulk writes only if the mean time to prepare
and queue three is less than half the fastest ordinary write.
Display and resized inputs always use ordinary writes. Neither path may
read past the final chroma sample. Only the transfer size changes. Never
charge padding to a decoded picture or interpret it as a sample.

Keep the analysis raster at 1920 by 1080. This preserves the Fourier sizes, tile
layout, distance thresholds and noise checks. Map the whole visible picture onto
that grid without adding bars or cropping it. For a changed axis, interpolate
between sample centres when enlarging and integrate the sample footprint when
reducing. Round cumulative filter weights to 2048ths and round the two-dimensional
sum once to a ten-bit code. Apply this to each plane before computing the reference
RGB and either luma. Bypass resizing for a matching grid. The native readers always
give the analyser the same reference matrix. Limited-range BT.601 is also valid
input. The overlay can match the host's colour conversion.

Linear enlargement can make a moving edge appear fixed when its position
alternates between source samples and the spaces between them. For the
live comparison of foreground motion only, use a cubic B-spline on an
axis enlarged at least twice. Require no reduction on the other axis and
three visible steps confirmed by alignment between adjacent drawings.
A disputed camera move still faces the ordinary stationary check.
Evaluate the four nonnegative weights at the same clamped sample centre.
Fold outlying taps into the nearest edge pixel and round the cumulative
weights to 2048ths. Measure the comparison's noise on these same pictures.
Release the expanded samples before measuring noise on the ordinary grid
for the colour and output checks. Keep the original sampling for cuts,
tracking, reversals, all other output checks and rendering.

On an enlarged live shot with no detected stepping, a fraction of a
source pixel can look like a hold for one pair. Recheck only the
leading track after the joins, with at least three direct alignments
and exactly one hold between agreeing moves. Both the expected and
measured steps must reach one analysis pixel and stay below one
decoded sample on each axis. Use consecutive pairs only.

Align the disputed pair on its own region twice, starting from rest and
from the mean of the two adjacent steps. Require agreement within a
quarter analysis pixel at every corner and the usual direction and speed
test. Of the pixels that distinguish movement from stillness, the move
must explain at least three quarters and more than the identity does.
Of those explained by either, fewer than a third may favour stillness.
Solve the track again with that move. Use it only if the disputed pair
aligns directly and the track passes all the usual checks again.
Keep the original supports, then measure independent motion as usual.

Render from the decoded samples. Square-pixel sources through UHD keep their native
size. Expand the shorter axis of non-square pixels to give square display pixels.
Fit larger outputs proportionally within the default 8192-pixel texture side and
8,388,608 working pixels (16 bytes each). If the area exceeds the binding,
scale to the UHD pixel count or smaller. This gives an 8K input exact
two-by-two sample footprints on every display plane.
If each plane halves exactly on both axes, combine the area reduction
and compact storage in one pass. Sum the four eight-bit codes directly
or round the mean of four ten-bit codes once. Use the general filter
when even one chroma dimension needs a partial cell.
For each axis the mapping from analysis
coordinate x to display coordinate is (x + 0.5) times the display-to-analysis size
ratio, minus 0.5. Evaluate curves before the change of coordinates. Conjugate each
matrix by this mapping, including the moves that choose and check border pixels.
Compute clipping, coverage, sample positions and thin edge widths on the output
grid. Resize the host canvas only when presenting a current picture.

Keep the live display's history in compact form at every size: 32 drawings up to the
reference pixel count, and above it the 25 needed for the twelve neighbours on each
side. Store each 2 by 2 luma block with its two chroma samples as six ten-bit codes in two
words. Repeat edge samples to complete odd cells. Read the same vertical chroma filter
and integer colour conversion on demand. A compact history must produce the same
prepared pixels and moved output as the full RGBA16 history.
Write the cells straight into a single layer of the texture array. Reuse its
view across turns of the ring and its binding only with the same input buffer.
Publish the frame number after the write has been submitted. A failed write
leaves the slot empty. Keep the fixed preparation bindings per display plan
slot. Each canvas needs new view settings only when its origin or display
colour changes.
Compile only the thirteen compute passes used by the canvas on the
display device. Clear the refusal word in the border passes already
scheduled there. Keep all eighteen passes for buffer outputs, including
diagnostic comparisons on the same compact history. Request the input
packing program and any required resize at the same time. Defer allocating
their buffers until the display reader opens. It can retry a failed compile.
No other stage of live playback draws from cells. Exercise the first draw of
a display during preparation, without transferring it to the page.
If the session closes during compilation, skip the canvas and history
allocations and release any sibling views that already finished.
Report a failed or cancelled display setup without waiting for
unrelated compilation. Release any late result separately.
After compiling blur, acquire the temporary picture only if the same
shot is still on display and the foreground clock still wants a draw.
Test the live clock even while a later render task is waiting its turn.
Playback can cross the cut without a new clock epoch. Once it reaches
the end of the shot, do not start another draw of that shot.
An approved join is inside a shot. Honour its continued last picture
until the connected interval ends. Even if that picture expires, let
the next section take the verified reader. Never reduce the output
rate on account of a section that has ended. Recheck the warm-up
deadline after opening and after filling the display history.
Prefer a fractional instant on that same drawing. A whole instant can skip
the motion and border passes that the first visible picture needs.
The actual output still requires a current clock, interval and display colour.

Presentation order comes from decode time and composition offsets. A complete group ends at a random
access point or the actual stream end. A fragment boundary alone proves neither a complete group nor a cut.
An open HEVC group may require its predecessor to decode leading pictures. A seek into it discards any leading
pictures that cannot be checked. The first shot after a seek remains partial until the cut detector sees a cut.
Every time of a group must sit on one frame grid in consecutive slots, or the run ends. One exception: while the
run has no verified group, an open group whose times sit on a grid in later and later slots with empty ones between
(after a seek the player can lose a reference picture with the leading pictures) is dropped whole. Its bytes, times
and frame numbers are never used, and the run starts at the next key as after any seek. A hole after the run has
started, a hole in a closed group, two pictures on one slot and times off every grid still end the run.
The player's first video timestamp anchors the output grid for subsequent seeks in this stream. A run that
starts on an odd source frame keeps the same output instants for each drawing as continuous playback.
A layer joining after the first fragments uses the media timeline until the beginning is known. It cannot
claim the first keyframe it sees as a cut or as the origin of the movie.

In the portable decoder, selected 8-bit AVC operations use 128-bit
integer vectors. Keep FFmpeg's interpolation, clipping and averaging
order, including the unrounded six-tap sums used by the diagonal
filter. For inter chroma edges, process eight positions together.
Apply each of the four clipping limits to its two positions. All
three differences must be strictly below their thresholds. Clip
only the two centre samples after adding the signed correction.
A disabled boundary stays unchanged.
For intra edges, check the same three strict thresholds on eight
positions at a time. Chroma changes only the centre pair. Luma
can use a stronger filter on either side independently when the
centre difference is strictly below one quarter of alpha rounded
down plus two. Check each side's second neighbour against beta.
Read every contributing sample before filtering either side. Write
only the six possible luma results or the two chroma results.
For the narrow filter, truncate the inner average before the
rounded outer average. This gives the single rounded division by
four. Keep the field-specific entries from FFmpeg.
Use signed saturation
before the final shift of a weighted picture. At shifts through seven,
an out-of-range sum and its saturated value clip to the same byte.
For explicit weights, combine two references in signed 32-bit dot
products before the final shift.

A progressive 16 by 16 AVC prediction may compute all three planes
directly for 8-bit 4:2:0. Require whole samples on both chroma axes,
complete reference blocks inside the coded picture, matching strides
and storage separate from the output. A frame held for delayed output
can still have both fields. Copy a single reference or take the rounded
average of two. For unequal implicit weights adding to 64, apply the
smaller weight to the signed sample difference, round once and add
the other sample before clipping. Leave explicit weights, fractional
chroma, field motion and edge extension to FFmpeg.

Keep the FFmpeg inverse transforms, including the four by four
path for the first picture. For H.264 arithmetic decoding, count leading
bits of the range and trailing bits of the refill marker. Preserve the original state transitions,
refill positions and order of the two bytes read.

For a progressive 16 by 16 AVC inter prediction with no coded
luma, only the left and top edges can require deblocking. Save
the border for the next row as usual. Skip the filter when the
neighbours are unsplit in the same slice, the luma counts at
both edges are zero and the active lists, references and motion
vectors match. Leave the final block of the row or slice to
FFmpeg. Require the next inter block to refill the filter caches
before decoding continues.

For H.264 and HEVC border extension, copy exactly the bytes
FFmpeg selects from each source row. End the final vector at the
last byte of the selected range. Overlapping stores within that
row must copy identical bytes. Keep the original clipping and
replication of missing rows and columns.

In HEVC prediction, publish every motion field before waiting for
the reference pictures, even when a reference is missing. Four
adjacent fields occupy three vectors. Use the original assignments
when a row does not divide into groups of four. Fill the intra mode,
skip, depth and quantizer grids only within each requested row.

In a four by four HEVC residual block, add two rows together.
Read and write only the four samples of each row, even when
the stride is larger. Each group of eight consecutive signed
coefficients covers exactly those two rows. Saturate the sum
before clipping to the eight-bit or ten-bit sample range.

In HEVC decoding an edge with zero beta or both clipping limits
zero needs no filtering. The coefficient reader can keep a repeated
context in a local variable. Store its final state before reading the
last flag, which can use the same context or be inferred.

On a block away from slice and tile boundaries, an intra prediction gives
strength two on each outer edge eligible for deblocking. Leave its interior alone.
For a transform block at least 16 by 16 within one unsplit inter prediction on
four-pixel motion and transform grids, use the common motion field when checking
each outside neighbour. Keep the individual luma coefficient flags and reference
comparisons. Every interior pair has equal motion. Clear just its strength entries,
including when old values remain. Keep FFmpeg's full calculation on flagged
boundaries, split inter predictions and other inter layouts.

A weighted HEVC slice can leave a block's prediction unchanged. Use the unweighted
filter only when each weight equals its divisor and the combined offset is zero.
For a single whole-sample reference, copy the visible block directly only when
the two memory ranges are disjoint. Otherwise keep the original column order.

On a 32 by 32 or 64 by 64 HEVC block, after the motion field and
reference waits, all three planes can be predicted together. Require
packed 4:2:0 pictures at the coded dimensions, separate storage from
the output, and motion in whole chroma samples. Every source and
destination block must fit. Check the weights on all three planes
before copying or averaging. If any ten-bit input sample is out of
range, repeat all three predictions with the original calls.

After extending the reference edges, a whole-sample HEVC prediction
from two pictures can use their rounded-up average directly. Both
motions must land on whole samples in this plane. If weighting is
enabled, require both weights to equal the divisor and their offsets
to sum to zero in the same plane. Use this path only for widths in
multiples of eight and when neither reference overlaps the output.
Read just the selected samples. For a ten-bit block with any sample
outside its range, overwrite the entire tentative output using the
original signed arithmetic before handing it on.

The portable decoder can drain a closed group immediately, including an open HEVC group with its
required predecessor. A single worker can read two groups continuously
when both are ready before the job starts, the first starts on its own
key and the next needs that key for leading pictures. Both groups keep
the first group's packet origin. With two workers keep separate jobs.
Keep the scan batches and loans separate in either case. The worker
stops after sending the last picture of the first group. Continue only
when its consumer has returned every slot and the next group still
follows. Closing the first reader after that handoff cannot cancel
the second one. A skip, eviction or interruption discards unfinished work.

A damaged packet at the next key can keep the first group from draining.
If the decoder fails after requesting a packet of the second group but
before finishing the first, discard that reader. Use the first group's
packets alone to read its missing suffix once, on a fresh instance.
No picture is delivered twice. A failed recovery ends the read. After
recovering the suffix, report the original error at the handoff. Never
retry a failed transfer or resume a cancelled read.

Give the decoder the first requested presentation
index in the numbering of the submitted packets. Earlier pictures still
advance the decoder, but need no output copy. Discard HEVC preroll that
FFmpeg marks as missing a reference. A flagged picture inside the request
stops the read before it reaches analysis or display. Retire a decoder
after a failed read. Create its replacement only when another valid
range needs it. A busy or failed instance cannot enter the reuse pool.
A fixed read through
this decoder ends with the last required group. A rolling read can still take the next group for its
queue. While reading directly in the analysis worker, yield after 8 ms
of decoding, alternating timer and message tasks to avoid the delay of
nested timers. Dedicated decoder workers do not need these turns.
Read the clock for packet and picture statistics only when a caller
requests them. Keep the foreground yield clock independent.

Look up a committed picture by binary search over the ordered, disjoint
group ranges. Discarded and pending pictures have no timeline entry.
Within a group, read adjacent presentation times together. At a boundary,
look up the next picture in the current window. Keep a decoder feed's
private list of packet references in decode order, including any required
predecessor. Add lookahead only to this list. Later group eviction must
leave a feed already in use intact. If the first retained HEVC group
loses its predecessor, remove its leading pictures and keep the rest
from its key with the original frame numbers. Replace the group so
a prepared job with the old origin cannot be claimed. Rebuild a
following job that used that group as its predecessor. A display
reader can slide only to a key in its original packet order. Reopen
it if trimming crossed that key. Count the group's full compressed
bytes until eviction because packets can share storage.

WebCodecs still needs 48 packets of lookahead. After a verified AVC IDR the
worker can borrow real packets from the unfinished group for this purpose. Borrowing a packet never
advances the timeline. Its provisional index is private to that read. For consecutive closed groups
the scan can keep the decoder and its queued pictures. Every submitted packet in the overlap must
keep its presentation timestamp in microseconds. Resolve the queued pictures against the new index
only after the group closes and passes the timestamp checks. An interruption drops this decoder.
After a seek the worker waits for the usual lookahead in closed groups if the new timestamps could
still describe either 24 fps or a film rate.

The live cut detector consumes frames in presentation order. When a WebCodecs read fails
verification, retry from the first missing picture through the end of the current scan batch
of at most six. Never submit a later picture before the gap closes. Random access checks can
still retry just the individual pictures that failed.

A host configured for WebAssembly decoding also permits the embedded SIMD check
on native I420 reads. Write the second read directly into private memory.
In a scan, copy and compare the first read in blocks of at most 1 MiB.
Reuse that block beside the second read. Round both slots up to 64 bytes
and zero the reused block's padding before comparing the final partial
block. Compare through the end of the second chroma plane. Only the first
read's original transferable buffer can enter the scan window.
A display reader and a native reader for a missing prefix or a later
check may read directly into two full private slots. Before the next read
they must upload the verified picture or copy it into ordinary storage.
They never exchange one of these private buffers. Keep
ordinary buffers for observers and for hosts without WebAssembly. If the decoder
refuses either private destination, reject that attempt and retry with ordinary
buffers.

At the true end of an AVC stream, WebCodecs can receive the last closed key picture again for decoder
lookahead. Its private indices are outside the movie. These packets never reach the media element, the cut
detector or the gate. All real pictures still need two agreeing reads and a picture delivered only by
flushing the decoder is refused. The first and last drawing divide their actual presentation interval
among their measured outputs, including a final hold.

The Fourier transforms used for cuts and motion search factor each line into stages of radix 2, then 3,
then 5. Each complex product rounds the four real products separately to float32. Each output of a
butterfly adds its terms in input order with a float32 rounding after every addition. The direct DFT
in doubles checks accuracy. A separate float32 calculation checks the order in both directions.

Transform two neighbouring lines in each workgroup, which share their places and factors. Leave out a product by the
factor that is exactly 1. In float32 the factors of 2/3, of 3/5 and of 4/5 of a circle are the conjugates of those of
1/3, 2/5 and 1/5, so a butterfly of 3 or 5 shares their products. Keep the spectrum of a window with its columns end to
end, and that of a cross power row after row.

Keep the first quadrant and all four axis values of the 960, 540 and
256-point twiddle tables. Reconstruct the remaining quadrants with swaps
and sign changes. Copy every second or fourth pair for the smaller transforms.
Check every float32 bit against the original formulas, including negative
zero. Keep the complete Hann windows because their rounded angles break
reflection symmetry.

One lane can compute two consecutive radix-2 stages between barriers. Preserve the
sums and the remaining products of each stage, including those by the stored sine of
a half turn, which is not zero. A scale search that asks for one peak can take the global maximum
directly above the -1 sentinel. Keep the lower index on ties and apply the distance limit
only after fitting the winning peak. The other searches still compare local neighbourhoods.

For two to four peaks, each lane sorts eight points in two lists of four.
Merge the lists in opposite orders and sort the four winners by height,
then by increasing index. Keep the same order across lanes and tiles.
The largest search window has 254 tiles, at most one per lane in the final merge.

For the 240, 480 and 960 point rows, combine the first two radix-2
stages on input and write the last radix-5 results directly. Preserve
the sign of zero in the imaginary input. The forward pass retains the
extra bin paired with the Nyquist frequency and the inverse pass writes
only the scaled real part. An unpaired final row writes once.

For each of the 41 scales, a workgroup keeps a pair of 270-point
columns through the forward transform, normalized cross power and inverse
transform. Read all the forward values before replacing any of them. Keep
the same permutation, rounded operations and ordering as the three stages
of the separate transforms. The search for other windows can reuse both
spectra, so keep those transforms separate.

In the live search, complete the inverse of every row at every scale.
Keep only the greatest scaled value and its flat index for each pair of
rows. Merge in the same order of preference, higher values first then
lower indices. Recompute the inverse of the winning row and the two
rows touching it, wrapping both axes. These give the same centre and
four neighbours for the subpixel fit without keeping 41 full surfaces.
Apply the distance limit after the fit. Diagnostics requesting entire
surfaces still receive them.

Two spectrum-sized buffers suffice for the intermediate maps. Finish
the inverse and the peak selection for one window shape before using
the same space for the next shape. During scale search the first
buffer holds the scaled pictures until the forward rows write the
second buffer. Only then may the columns write back to the first.
Diagnostics that return every surface have their own output buffers.

The seed list keeps the identity first. Fill translation slots in descending
score order, breaking ties by slot, then compare the zoom only with the
survivors. Sort only the qualifying slots, preserving the earlier slot
on a tie. Stop after the last allowed survivor. For a translation, keep
the rounded displacement at both ends of each axis. At each step of
the greedy cover visit only the combinations
that contain no chosen bit. When no points remain, all later steps must
still report candidate zero and a gain of zero.

The reversal check subtracts the local mean of the channel average. Read the
9 by 9 window in raster order, rounding after each addition. The workgroup
already supplies zeros outside the picture. Include these in the sum, then
divide by the number of samples inside the picture, even on a partial band.

When a live output needs a mask, use its 16 by 16 pixels as the
centre of the detail tile. Load the four-pixel margin around it,
including valid rows outside the band. Fill the centre even on lanes
whose output belongs to the next band. The last row of detail is
1023, so that row still needs input up to row 1027. Store three maps
after the row sums in the same buffer. The reversal passes bind just
those maps. Check the number of detail rows independently from the
mask rows. Diagnostics and a picture with no mask pass still make
detail on its own.

Within one gate, a reversal pass reuses its binding for the same uniform
slot. Index by slot and shader directly. The two inverse passes use one
slot unless the second takes a source frequency range of its own.

Before a live reversal check, count the middle picture's pixels whose absolute
detail exceeds twice the noise threshold. Check strips of 64 rows and stop
counting as soon as 656 pixels qualify. Below 656, check every pixel in the
256 by 256 tile before omitting both correlations. The later motion weight
still uses all qualifying pixels. Overwrite
every marker before reuse and require separate coverage of this count and
every subsequent pass. Diagnostic reads still compute all tile records.

For a reversal check each of 64 lanes reads four points of a 256-point
line. Lane p takes points p, p + 64, p + 128 and p + 192. Reverse the
eight bits of p to find the first position of its butterfly. Exchange
the middle inputs and combine the first two stages before writing to
workgroup memory. Keep the rounded operations and twiddle factors
of every stage. Only forward rows need their neighbours' final values.
For columns and inverse rows the last two stages can return the four
results directly to the lane that read those positions.

In either live reversal mode, read each pair of windowed samples once
when both inputs name the same detail slot and row. Keep both copies
in the packed transform. Equal values in different slots still require
both reads. The third picture pairs rows 128 apart in one slot, so
read both rows there too. Diagnostics always read both inputs.

Each workgroup owns two neighbouring columns. Store two such pairs
side by side down each tile and the pair containing Nyquist separately.
Keep the middle picture's spectrum for both correlations. Combine the
other forward column transform, the normalized cross power and the
inverse column transform without an intermediate dispatch. A lane
replaces only its four input rows after reading them. Finish every
read of a shared line before replacing it. Count the forward transforms
only for a complete width of 65 pairs of columns.

For a drag check, merge the three strongest peaks of each half of a block as sorted
triples. Order equal heights by the lower flat index. Keep the origin in this order,
since it can supply the denominator. If none of the three peaks within a drawing
lies away from the origin at or above the peak threshold, that tile contributes
zero to both counts regardless of the next drawing. Live checks can omit its second
correlation. Every pass still reports coverage, including the merge that proves
the omission. A diagnostic read of the tile records runs the full comparison.

On the sparse first inverse each lane holds four bins of each of two
complex lines. Sum the absolute real and imaginary parts for each line.
If every lane stays strictly below 1023 times the positive peak threshold
on both lines, the group can report no active lanes without transforming.
The magnitude of any inverse result is bounded by the sum of the input
magnitudes. There are 64 lanes and the scale is 1/65536. The remaining
part in 1024 covers rounding. With unit error 2^-22 each of eight stages
increases the bound by less than 1 + 32 times that error, including both
rounded complex rotations. Keep the coverage count and replace the lane
mask even for an empty group. The source-band inverse runs in full.

During the first live inverse, a lane whose 16 scores are all below
the positive peak threshold can neither supply a peak nor disqualify
one that reaches it. Store a 64-bit activity mask per four rows. Ignore
unwritten scores, including in circular neighbourhoods. Eight groups
per tile check the active lanes. Retain the height and index of every
qualifying winner, including a tie at the origin. Lower entries can
use a height of -1 and index zero. Diagnostic records still keep all
three original peaks. If a complete row of 14 tiles typically takes
at most two GPU clock steps, keep the dense peak pass for live checks
as well. Use only actual full rows from the recent measurements for
this decision. Extrapolated partial rows can still guide scheduling. Both live paths still omit untextured tiles and unneeded
second correlations.

In live checks borrow the filter temporary for both sets of spectra
and the lighting scratch for the inverse surfaces. Each piece follows
the current output's lighting, mask and detail work and completes
both correlations before any later output or seam reuses that space.
The renderer retains ownership of both pictures. Keep the detail ring,
block tables, tile records and counts separate.

Start with two tiles. Allow at most one row at a time until the last
sixteen measurements include a piece of at least fourteen tiles.
On separate submissions allow two or three complete rows within
both the submission target and the 12 ms queue budget. Reserve
one row for the peak choice, even when timings change between
pieces. If the longer measurements expire or a new mask reading
enables packing, return to at most one row per piece. When packing,
keep the measured typical and slowest cost of a single row as lower
bounds even when a larger measurement remains in the window.
Diagnostic checks retain their own one-row spectra and surfaces.

After the peak merge, the second live inverse needs only a maximum
over the tile and three circular 3 by 3 neighbourhoods. Save the
maximum of each lane's 16 values and the three rows around each
peak, even when the rows coincide or wrap. Scaling by a positive
power of two preserves their order. Keep the full first surface
and both full surfaces in diagnostic mode.

For the sparse second inverse, visit the rows on either side of zero
in alternation. At the first peak merge clear the last pair in each
tile's block table. Use its first word for an atomic maximum of positive
lane scores at least 0.01, whose float bits sort as unsigned integers.
This cutoff only limits writes. No group waits for another. Use any
observed positive score as a lower bound on the final maximum. Outside
all three neighbourhoods, the same 1023 test can replace a group with
zeros when its scores cannot reach that bound. If no score has arrived,
transform the rows as usual. Always keep each neighbourhood in full,
including repeated and wrapped rows. Compile the dense inverse without
the bounds. Keep its bindings separate from the sparse inverse when
the device changes mode between batches.

Count directional detail in groups of four neighbouring pixels.
For a horizontal step, read the same row at both positions. Otherwise
follow the displacement for eight steps, retaining each group of four
as the previous sample for the next step. Both axes wrap within the
tile. Let g be the largest power of two dividing the nonzero vertical
component. Start on the first g rows of every 8g rows. The step
divided by g is odd, so each residue modulo eight occurs once. A
workgroup still counts exactly 4096 samples. Sum its two counts over
all sixteen groups before applying a threshold or rounding a weight.

Enlarging a decoded picture for analysis introduces frequencies that its samples
cannot resolve. They can dominate the phase correlation between drawings. Keep
the full-grid peaks, the texture test and the ordinary reversal decision. Only
when a tile has a single peak at or above the threshold and the next drawing
appears to take its motion back, accept a second proof of continuation.

For this proof, restrict the normalized cross spectrum between drawings to the
source Nyquist frequencies. The last bin on each axis is the integer part of
128 times the ratio of decoded samples to analysis pixels, capped at 128.
Use the decoded dimensions before any pixel aspect correction. Omit this proof
when both axes have full support or one axis would have only the zero bin.
Count both signs of each frequency, counting zero and the Nyquist bin once.
With B bins in the resulting rectangle, the unscaled inverse must reach
0.08 times 256 times the square root of B. This keeps the threshold proportional
to the root mean square of a sum of independent random phases. The maximum
inside the original circular 3 by 3 neighbourhood must strictly exceed every
value outside it. A tie leaves the reversal in place.

Reuse the middle drawing's spectrum after its last read. Each workgroup of four
inverse rows writes only the two maxima into the space left by the first peak merge.
Keep the original heights in diagnostic records. Only the decision and count
of reversals include this proof. The check can clear an existing flag and
cannot add a new one.

The live player divides each frequency of both correlations by its strength plus that
of noise of half of tau in the window, (tau / 2 * 3/8 * 255) squared. Divided by its
strength alone, as the reference does it, every frequency counts alike. A codec's faint
4 by 4 blocks, which stick to the screen in flat areas, then outweigh a thin line, and a
clean pan reads as taken back.

A motion counts there once for each 656 pixels of its tile that tell it, the least that a tile
needs to be read at all. A pixel tells it when its detail differs by over half from the detail
8 px back along the way. Counted once a tile, specks of dust that drift through a fifth of the
tiles outweigh the figures between them, though they fill far less than 1% of the picture.
Counted by all their detail, tiles full of posts outweigh them in a tilt. A post looks the same
further up. Only the soft paint between the posts tells that motion, and a codec leaves it where
it was for a drawing or two (web/NOTES.md, 26 Dec 2026).

It also reads every change of source frame alone. Between knots it normally holds a change
when the one before or after it is taken back too. What moves with the wrong track stands on the screen
or follows another motion, so it goes back at every change. A figure drawn on twos or
threes that moves with the camera between its poses goes back only where a new pose
begins. The checks of the picture itself judge that output.

A translation can take a single wrong step at a redraw. If more than half of the measured
motion goes back and the change crosses the reversal limit, compare the step with the
translations immediately before and after it. Each neighbour must move at least one pixel.
If the disputed step projects more than a pixel backwards along each neighbour, keep the
source drawing strictly between the two instants of that step. Leave the other side of
each drawing to the ordinary checks. A hold, an ordinary turn or a missing neighbour
cannot supply this evidence.

A track can also take the steps of such a figure for the camera's. It then holds still between
them, and the room behind goes back at every step but at none of the changes between. So a
change inside a hold of up to four drawings is passed over unless it goes back itself, and the
two around it count where most of the motions at both together go back. A figure in front of a
right camera on twos or threes can take its new poses at the steps of that camera, but it rarely
has most of the picture's detail (web/NOTES.md, 26 Dec 2026).

At the first or last step of a shot there is only one neighbour. A studio can
repeat the opening drawing once, then move at every drawing. The track can assign
the following speed to the repeat. Where a majority goes back above the reversal
limit and a picture strictly inside that same step crosses the carried patch bound,
hold the in-between pictures of the step and its extension to the cut. If any
measured motion continues, require such a patch on each of the two drawings.
Both checks must be set to skip. Do not use a failed reading, a patch outside that step or a
change within a short hold as confirmation. Keep earlier reasons for holding an
output. The other side of either drawing still follows the ordinary checks.

A hold of two to four drawings at a cut puts the first or last knot in the middle of
the hold. Beyond that knot the curve extends the velocity at the knot. There is no
step on the far side to confirm it. If the step leaving the opening hold or entering
the closing hold exceeds the reversal limit and more than half its measured motion
goes back, that step alone suffices beyond the knot. Keep the original wherever
the extension would move a corner by over half a pixel, including at whole source
instants. Do this before checking for a step back and keep the reason for any
earlier hold.

What lies beside a held output is held with it where the picture would step back by over half
a pixel between the two. A camera on twos or threes gets a smooth way through the middle of
its holds, but a held output shows its drawing where that stands. The smooth output before it
can already be further along, and the one after it not yet as far (web/NOTES.md, 26 Dec 2026).
The fallback counts those of them that lie between two drawings. A section of a long pan that
stays original beside a smooth one is not looked at: in three episodes that happened at two of
13 joins, both on a camera that moves at every drawing.

For the cut detector, round each weighted channel and add in RGB order in float32 before
averaging the four lumas in row order. Regrouping the twelve terms can move a block across
the motion threshold and split a shot differently on two GPUs.

Each 16 by 16 group of the cut detector shares the four rows and columns
around its luma. Sum the nine by nine neighbourhood in raster order. Use
zero outside the image and count only samples inside it. For the layout
thumbnail, round each sum of 25 codes to the nearest multiple of 6425
in integers. One group forms the 108 thumbnail codes of a layout cell.
Sum them as integers, at most 27540. For a positive sum use the
correctly rounded quotients by 9 then 12. Keep the original calculation
at zero. A single division by 108 changes comparisons at 12 codes.
The block scores and gradient ratios use the same correctly rounded
square root as the motion search.

Find the three strongest peaks of the correlation surface in sixteen
disjoint groups. Merge triples by height, then lower pixel index, before
applying the original tie order, reach and top tests. Reuse the first
96 words of the shift list for the partial triples until the merge.
Keep each set of 480 block flags as fifteen 32-bit words when combining
shifts and counting votes. Count the leading peak on all textured
blocks, including those explained by the identity. Only nonzero shifts
can win the moving blocks. For a zoom, every offered shift contributes
to coverage but only peaks can win the motion. Keep the first tied
winner in each comparison. Expand only the missed blocks and the
winning motion for the trail.

Count every vote for steady motion and use the reference's set order
only to resolve a tie. With at most twelve votes per byte, four
adjacent counts can share one addition. To test each byte against
the threshold, add 128 minus the threshold to each and collect the
high bits. Expand each row of thirty blocks by one column and include
its neighbours above and below. Clip at all four edges before the
original rounded coverage test. Expand to bytes only on acceptance.

A camera continuation needs at least 12 of the 48 colour cells to
agree. In live decisions test this before measuring the zooms. Skip
the two masked colour reads under an overlay if the pair is already
a cut or a camera continuation has been confirmed. Always measure
lost detail for the next frame's calm count. Record every measurement
when producing diagnostic stages.

When testing a camera move across a possible cut, reuse that ordered
pair's unscaled measurement. Keep every zoom in its original order.
For a preceding pair, count the moving blocks before requesting more
shifts. Reuse the measured shift flags only at scale one with all nine
positions present. Drop the measurement when either frame leaves the
cut detector.

In motion search the candidates of a frame pair share the second picture's 3 by 3 ranges.
For a bilinear read of the identity motion, the four corners share a
4 by 4 neighbourhood. At the right and bottom edges use the same
clipped 3 by 3 range for coincident centres.
While computing the residual of the best candidate per cell for the
noise estimate, also count each candidate's matches within four codes
on points the identity missed. Count all 16 positions independently.
Four consecutive residuals share the columns of their clipped 5 by 5
maxima. For the noise quantile, select the two adjacent ranks together.
Share the histogram only while both ranks have the same prefix. After
each byte, reset every bin before the next round or the next pair.
The order of nonnegative half-precision luma values is the order of their unsigned bits.
When comparing the candidates' means, add each valid tap in raster order with a float32 rounding
after each addition. At the edge divide by the number of samples inside the picture.
Share the six columns of samples needed by four consecutive centres.
For a final pair of centres without two more, clip the second window
to the right edge and write only the two available results.

One workgroup can measure all candidates of a cell. Preserve the 16 residual terms in raster order
for its energy, including readings outside the picture. For the cover, retain the points that are
inside and within the noise threshold only when that candidate's energy is at most twice the least.
For pruning, preserve the matches before that energy test and the inside
flags in the order of the original candidates. Each point can have at
most one winner. Replace only its winner on each pruning pass. Expand
the winner back to a bit before taking a neighbourhood union.
Between refinements of the same pair, slot zero can reuse its energy
and its unfiltered matches when it holds the identity. That slot is
always in bounds. Apply the energy test against the new minimum each
time. Never reuse a winner or the matches of a moving candidate.

Only compare brightness at a valid point when exactly one candidate
matches or the cell's second least energy exceeds twice its least.
Keep ties in the two lowest readings. Only the single lowest candidate
can win the fallback and it still needs twelve matches, every point
valid and no individual decisions.

After refinement in ordinary playback, the support comparison on
the whole surviving list can precede the read of the cover table.
Take it only if the cover keeps every slot. Otherwise discard the
speculative counts and cell grid and evaluate the smaller set on
the original point evidence. Each pruning retry still uses its own
winner and drops the first weakest slot. Diagnostics wait for the
cover before every comparison.

With that slot reused and one moving candidate left, read each four by
four luma patch directly in a separate pipeline. Keep the original
pipeline for longer lists. Use the same clipped neighbourhoods and
bilinear weights as for a prepared range. Keep the prepared ranges
when several candidates need them and the separate means for pruning.
In the direct pass, use one lane per cell. Save the point proof before
applying the energy limit to the two match sets. Count the four cover
patterns with one byte per count. At most eight cells can share a
packed sum, since each contributes at most sixteen to any count.
Charge the range preparation to a batch only when it runs.

For planar 8-bit and 10-bit input the live scan writes RGBA16 and packed half-precision
luma in one pass. Compute luma from the same clipped and rounded RGB codes as a separate read.
The separate luma pass stays for RGBA frames, and for the comparison of both conversions.
On the native second read for linking, compute float32 luma directly from the same clipped
RGB codes. Round every weighted channel and both additions in RGB order. The linking read
skips the intermediate RGBA buffer write and still observes decoder verification, cancellation
and completion for each chunk.
Prepare the live colour and float32 luma pipelines together. The
linking reader never requests scout luma or the separate conversion
from RGBA. Allocate its reusable RGBA16 target only when a colour
read actually needs one. A caller supplying a target keeps ownership.

For an unscaled native scan, up to the first 168 pictures of a shot
can carry full precision luma in the space of one float32 frame each.
The first half of the buffer is the unchanged scout input. For each
half code from 256 up, keep the low 16 bits of the original float32.
Its bit pattern differs from the expanded half by -32768 through
16384, so the signed difference of the low words restores it exactly.
Below code 256 the only contributing BT.709 codes have red under 8,
green under 2 and blue under 16. Keep those codes and repeat the
original pinned sum. A zero half can only be black. Keep ordinary
half buffers for diagnostics, partial openings and later pictures.

For a complete shot still in the decoded window, restore the extended
buffers while reading its verified views for linking. Consume each
input once, in source coordinates relative to that reader. Rotate
one spare destination by reusing a submitted input for the next
output on the same queue. Never read and write the same buffer within
one dispatch. Retain no inputs for parts of a long shot or for a
second search. A refused batch, suspension or a new shot can drop
its cached uploads independently of the half luma. If display claims
force eviction of the first picture, release these uploads and stop
extending the current shot immediately. Unclaimed storage
is released even when opening the reader fails.

For a complete unscaled shot, either the cut scan or the linking read
can upload verified planes for the colour and output checks. Reuse a
buffer only for the same immutable view from the scan window. Keep the
ordinary upload for other views. Charge the full allocation, including
bulk padding, against 256 MiB. Reserve all planes transferred from the
scan before allocating any new ones. Keep the verified offset and
length for each bulk upload. If only the luma crossed a cut, wait
until colour needs the same verified view before uploading and
keeping it from the remaining allowance. Reduce this allowance so the
stored planes, the shot's full precision luma, the rotating destination
and the actual allocation of any open shot's luma together fit in 360
full precision luma frames, apart from the current scan batch.
Do not keep inputs for sections, diagnostics or deferred checks.
Release the buffers before the scan can reuse its slots, including
after cancellation or a refused read.

The live cut scan converts native planes in the same GPU submission
that judges the cut. After any resize, each 64 by 8 tile writes the
scout's half luma and the small frame of RGB means. Compute both from
the same clipped codes. Accumulate 4 by 4 sums in integers and round
ties to even. Pack adjacent means in one word of the cut slot. No full
RGB image is needed. The full conversion stays available to readers
that request colour.

For cuts and full-precision linking on this grid, read four columns of
two rows at a time. Two adjacent chroma cells share a word in each
plane. The upper and lower filters together need five chroma rows.
Clamp them at the image edges, preserving the special coefficients at
output rows zero and two. Read the four luma samples of a row from one word
at 8 bits per sample or two at 10 bits. On the linking pass store four full
precision values together. Other output sizes keep the general reader.

The live scout defers its luma stillness pipelines and allocations.
It uses the RGB check before conversion. Only a request for the separate
luma test may require those additional resources.
For the identity test, count the picks above four codes without
storing a residual image. On a linked pair, measure 64 by 4 points
together. Form one term per point and add the sixteen terms in each
cell in raster order, applying the same rounded noise threshold.
Report both the number of missed points and the support bound.
Only a diagnostic reading needs a residual image. Each list shares
one immutable uniform table with a 32-byte binding per pair.
On one device the native cut detector and motion search use the same
Fourier pipelines for matching lengths. Window means use the dimensions
of the batch. The native cut detector needs neither RGBA input program
nor its conversion table. Keep the motion and zoom programs available.

A live cut scan reads the decision without collecting GPU timestamps.
Submit each verified picture before the next upload. In a native
decode batch of up to six pictures, copy each frame's measurements
to its own range in a shared read buffer. Map it once after the last
submission. If a reader refuses a range, map the verified prefix
before waiting for the queue. On failure or disposal cancel the
pending reads, releasing the buffer without waiting for a mapping
or starting one for a discarded prefix. Keep each group cancelable
through its mapping, even when the next group has opened and the
caller supplied no shutdown signal. Each verdict receives only
its own bytes, in source order. A failed mapping rejects every
outstanding read in the batch. Keep separate mappings for timed
and diagnostic scans and for additional questions about a cut.
Release the temporary cut read buffer on a synchronous encoding,
submission or mapping failure. A failed submission cannot take a frame slot.
Observe each submitted read and verdict immediately, including reads
waiting behind an earlier frame. If a seek closes the device, the first
failed verdict still rejects every following verdict in order. Waiting
for the scanner to become idle only waits for those verdicts to settle.
A refused final decode can still have verified a prefix. Propagate a
failure of any pending cut decision after releasing that batch, even
when the decoder needed a flush at the end of input.
Observe each deferred timing result, including each pass of a combined
submission, as soon as it is queued. A seek can close the device and
interrupt the result read before the caller collects timings. Release
the staging buffer on either outcome. If the caller does collect the
timings, preserve the original error and the original order.

In live motion search, the initial frame levels, window transforms and scale search stages
start separately. After three consecutive positive wall readings of at most
3 ms per individual stage, up to three adjacent qualifying stages for
the same frame pair can share a pass. Measure from submission through completion,
including earlier work and notification time. A zero reading or a group
taking over 3 ms per stage resets every member. A group cannot qualify
an individual stage. Keep stages separate on the longer queue used for
delayed completion reports. Preserve dispatch order, queue limits and
display priority without reading a timestamp for every fixed transform.
Diagnostics still time every stage. Measure all
passes that can change the size of a later batch, including zoom refinement.
On the short queue, preparation and up to two measured fits of one
pair can share a submission if the total estimate fits in a quarter
of the budget. Require a price for each pass. Count at least one unit
per pass and preserve each timestamp pair. Use an ordered span from
first to last for the submission's duration. Resolve all of its pairs
after the last pass. At the end of the query set, start a second resolve
at zero, copying both ranges in order into the first slot's buffer.
Map once. Keep every slot busy until the read ends, including on
failure. A busy timing slot keeps the passes separate. After waiting
for a pending mapping, check display priority and prices again.
After a slow submission, the live search can retry larger batches for
refinement and for the quarter and half resolution zoom fits. Keep the
three histories separate. Halve a cost estimate only after 32 consecutive
GPU readings at or below one eighth of that cost per unit. A higher cost
immediately resets the estimate. Wall time alone cannot trigger this retry.
Cache bindings only for fixed slot or pair resources within
one scanner. The incoming picture and variable repair and zoom parameters stay dynamic.

For a full 9 by 9 high-pass window use the same correctly rounded
division with a constant divisor of 81. Clip the count at the edges.
Build the 41 scale maps four horizontal samples at a time. Read the
row sums of every Fourier window eight at a time, still adding them
one by one from top to bottom. Keep the remaining rows in order.

During motion search, keep two sets of frame levels, means and spectra per pair list.
Retain either frame that the next pair uses. Once the window and scale passes for
the current pair are in the queue, the next frame can overwrite the other set.
Write every level and every spectrum before reading it. Share the
bindings of fixed resources only within that list. Release both sets
after the last pair. When a single peak is wanted, a tie still goes to
the first maximum in row order.

Within one list of motion pairs, refinement can reuse the half-size luma of either of the
last two immutable source frames. Zoom fitting also needs quarter size. In both cases the
previous fit has to be queued before replacing a slot. A new list always starts empty.
Within a batch, alignments with the same parameters can bind the same immutable uniforms.
The ten iteration weights depend on the scale and the first block. Bind one
immutable table per schedule and select the current entry by a 256-byte
dynamic uniform offset. Release the shared buffers after submitting the batch.
Release temporary noise, bound and comparison buffers on an interruption,
including grids awaiting transfer from earlier segments. Clear cached
alignment settings, partial lists and jobs even when refinement or a
zoom stops early. Keep the scanner's fixed settings for the next shot.
Each pair still has its own writable jobs.

Back substitution visits all five slots in descending order, skipping
the two unused slots for translations. Leave the solution of the
triangular system intact. Compute the signed,
scaled corrections separately before updating the job. The brightness
correction uses coefficient three for translation and five for similarity.
An error there changes the residuals of the next iteration, even when
the current motion matrix is unchanged.

For motion refinement the selected points belong to the union of the pairs in
the call. Each pair uses only its own decisive bits in the clipped 3 by 3
neighbourhood of each selected point. After listing the union, reuse its mark
buffer for these bits in list order. Write every weight, including zeros,
when loading the pair. All ten steps use those same weights. Queue the last
step before replacing them for another pair. The zoom fits use unit weights.

Build the transform permutation by expanding each radix in order.
Share the transform and alignment pipelines on a device, including
concurrent requests. After failed compilation allow another attempt.
The scout and seed search can share sampling positions. Keep separate
immutable tables for the fixed four-code picks and the free motion
bound. A supplied threshold still needs its own table.

A cut mask holds 480 flags in its own array. Intersect four flags
at once without changing either input. Vote passes without picture
or region inputs can reuse bindings keyed by the immutable settings
buffer on that card. Keep the seven partial results separate from
the eighth word of each slot. Refresh every active word of both
alignment uploads before the queue snapshots them.

The motion votes upload the contiguous used range of their matrix
table once before each submission, including work handed to alignment.
Keep the high and low parts in their original order. On live cards
place the first ordinary matrix after a reserve for four groups of
32 carries. Grow carries downwards while there is room, then use the
ordinary end. Keep the same limit of 1024 active matrices and reset
both ends on submission. Each table adds 9216 bytes.

For live independent votes, place region totals in word seven next
to the seven sums in words zero to six. Size the reply for the larger
of the question and motion counts. Retain the original scheduling
budget. The implicit identity has no matrix read or axis bit. Omit
its upload and number the first moving matrix from one, keeping all
explicit bases and every matrix of a job queued by its caller.
Diagnostics keep the original result and matrix layouts.
For an axis-aligned scale and translation, the source column depends only on the
output column and the source row only on the output row. Project the 960 columns
and 540 rows once before sampling. Use the same double-float calculation as for
individual points. Keep both inside flags from before clipping. Share the table
only with the immediately following dispatch. Each matrix has its own slot.
Use the full calculation per point for any cross term, any last row other than
`[0, 0, 1]` and matrices beyond the first 32 in that dispatch.

Within one chain search, reuse a pair's candidate matrices, corner
displacements and keys across follows. Keep ownership separate for each
follow. Discard the geometry when the search ends. Only speculative
follows need independent ownership snapshots. At either end keep a
tail beyond the last move only when it is all redraws reaching the edge.
A pair with only the identity cannot supply a move. For overlapping
chains, scan the shorter pick list but keep the first chain's tolerance.
Once at least one move is shared, stop if every possible completion of
the overlap gives the same decision at 80%. Disjoint chains outside
the allowed gap need no projection.

Outside diagnostic recording, keep the accepted chains and their
merges. Omit the per-step distance maps and history of attempts.
Stop measuring a competing candidate at the first corner already
as far as the current nearest, since a tie keeps the earlier one.

For solved tracks, compare each step and check the total displacement
of each run where both tracks move. A failed run ends the comparison.
So does a shortfall that even agreement on every remaining step cannot
bring back to 80%. A track still needs three shared moving steps.

In a corner fit the rectangle fixes the first six pivots. For each
axis take the top right, bottom left and origin rows in order.
For the far corner subtract the right and bottom rows in order and
add the origin row. Form each product before taking its difference.
Even a translation can leave a nonzero residual after rounding. Solve
the remaining two equations with the first pivot on ties. Add each
offset to its original coordinate, including zero. This makes every
zero on the right positive before division. Omit products by zero
only for finite fits. Otherwise use the full solve. For the inverse
of a finite translation subtract each offset from positive zero.
For the camera solve apply the same two-equation fit to the absolute
corner locations. Converting to offsets and back can change them.
A negative zero among those locations, a bad pivot or nonfinite
coefficients require the original general corner fit.

At an extension, use the same predicted matrix to carry the region,
test for a hold,
align and start a search. A new move can change the next prediction.

When the device can group votes, test later pairs of a chain in the same
submission as the current one. Count how often each state has followed the
same two states in this shot, apart by whether a candidate lies close. From
where the chain stands, take the likeliest step first, on whatever path it
lies, until the 32 slots are full or the next one is under 20% likely. Never
cross the ordinary stopping limits. On equal chances take the earlier
entry first. Within one read, holds and redraws that reach the same
pair with the same trend share the motion plan. Keep their histories,
regions and answers separate. Only the initial trend can reuse the
nearest candidates already checked for reachability in this pass.
Each prediction can use two region carries.
Use a result only after every preceding vote chose the predicted state.
In ordinary playback reuse the regions on that path. When searching
backwards, a redraw uses the same carried region as its motion vote.
Return the other predicted regions when that follow asks again
or finishes that direction. Keep the original dispatches when recording diagnostics.
An invalid fit or carry on a possible continuation invalidates only the
prediction. Check the actual path normally. Device errors still stop the run.

Four of five seeds lead to no chain. On such a device follow the next three
beside the current one, each as if all seeds before it had led nowhere. Take
the results in the order of the seeds. A chain that is kept takes its
candidates. Restart a later search if it lost its seed, a chosen nearest
candidate or the nearest candidate of a strict miss. A strict miss
can expose a speed change. A non-strict miss already excludes every
candidate farther away. Retain the first on a tie. For any nonfinite
corner displacement or prediction, track every candidate since a
removal can expose a NaN as the first distance. Remove newly claimed
candidates from recorded distance maps, even for a search that kept
its answer. During diagnostics restart on every claimed candidate
examined, including the more distant ones. Their questions leave once the
worker has nothing else to do, each chain's in a submission of its own, and
share a wait within the limits below. Consult playback before each submission,
and again each time that it held one back. Send nothing for chains that ended
meanwhile: the shot can have been given up, and its buffers with it. A region
that a leaving read still needs goes back to the pool after it has left. Write
a grid of the host only into a buffer that no queued pass reads. What the
chains queue without a question leaves with the next one, or at 128 matrices.
Keep the counts of the search until the last regions made of them have been
submitted.

Number candidates consecutively across the pairs of a shot. Keep
one byte per candidate. Each speculative follow copies the current
claims and marks the earlier seeds still being tried. In that copy
track separately whether a candidate is taken or has been examined
in a way that could affect the answer. A new claim conflicts only
with an examined candidate that was free in the copy. Update the
remaining copies in the original order, including when a canceled
follow must finish first.

A chain counts only with its least number of moves, usually three. End a follow
once it has fewer and no pair still in reach, on either side, has a free candidate
that the expected motion would let it move with. A hold or a redraw does not change
the expected motion, so this needs no reading. The chain is refused either way.
When the seed still needs two moves and only accepted chains are
required, try every possible next move before a new read. A hold in
the gap leaves that move alone in the new fit. A gap of at most four
pairs may keep the seed as well. After a forward move, test the return
past the seed with the same choice of slope. Stop only when none of
these possibilities reaches a third move. Keep the usual reads for
a possible invalid matrix, an outward retry and a diagnostic call.
Reuse these nearest candidates only until the next measured move in this
follow. Check ownership even when computing a candidate for later use.
For each direction keep the nearest move and its
predecessor. Use both only if every intervening pair was a redraw.
The run of consecutive redraws equals the gap exactly in that case.
For the return past the seed, keep the seed and the first forward
move under the same rule. Keep all measured states, picks and regions.

For a line through two moves, apply the two scaled Householder
reflections directly to the eight corner coordinates in time order.
Keep both reflections, the sums from zero and the separate divisions
by the triangular diagonal and the column norm.

The prediction counts distinguish a close candidate, a possible
speed change and neither. For each case, index both previous states
in order, allowing a missing state. A predicted step advances only
its own history. Only a measured step updates the counts.

A chain under half of the least support is never solved, also not beside the leading
track. Do not measure its ownership, and count it as not rigid.

For ownership, index the chains that picked each pair once, in
the original chain order. Include weak picks as competitors and
omit only the chain currently being tested.

Project the moves for a chain only when a hold or redraw needs
the curve. Between two unchanged moves, the closest two moves
on each side give the same polynomial at every intervening pair.
Keep the original extrapolation rule outside that interval.

When measuring ownership, send the first state alone. Budget later groups
at 40 ms using the highest time per projection so far, allowing one clock
tick per measurement. If a group takes at least 1 ms per state including
that tick, or there is no GPU clock, limit the remaining groups in the call
to eight states and 24 projections. A single larger state runs alone.
The first state can skip most of its competing motions. On one integrated
GPU its timing let the next 32 states take 105 ms in one submission.

During linking, a zero or non-finite pivot after row selection invalidates
the motion. Reject a matrix entry that cannot be represented by a finite
float32 high part before submitting it. Without a valid transform the
shot has no trustworthy output positions. Release its grids and frames,
leave it original and continue at the next shot. A device error still
takes precedence, even if the same shot also had an invalid matrix.

The coordinate grids used for carries and half-size fits have
scales of one eighth, one half and two. Invert those fixed grids
directly. Keep both matrix products and all intermediate roundings,
including the half-pixel offsets and every product by zero.

For a vote against the identity, use the shared sampling projection at
zero displacement. Keep its correction to the normalized coordinate and
its separate rounding on the return to pixel coordinates. The result
must agree with the full projection of an explicit identity matrix.

The four 3 by 3 neighbourhoods of a bilinear luma read share a 4 by 4
patch in the interior. Add each neighbourhood in raster order, rounding
after each addition. For a nonzero sum of half-precision luma values, divide
its normalized significand by nine with integer rounding. A cropped patch
retains its own pixel count and the general division.

Four adjacent cells share a workgroup. When every weight is exactly zero, write
all seven zero sums before returning. The next reduction also reads slots reused
after a dense vote. Keep the original order of the 64 contributions otherwise.
Reduce the seven totals in independent groups, preserving each sum's stride
and order of additions.
Only immutable parameters can be reused within that shot. Keep at most 192 such blocks and
release any overflow with its submission. Read the timestamps directly
from the mapped buffer. During analysis, only the seven sums and the
region total of each vote slot are needed on the host. Retain separate
point counts for callers requesting the diagnostic parts. Live votes
without a diagnostic recording omit the per-point counts, their
atomic updates and the clearing pass. Ownership still clears and
accumulates both its counters before every read. Decode
answers before unmapping. Keep at most one idle staging buffer per
card for live votes, sized for four groups of 32 slots and their
timestamps. Map only the bytes in use. An overlapping read uses
another buffer. Retire a failed read and any buffer still borrowed
when its card closes.
Discarding a chain also discards its pending matrix uploads. Surviving regions beyond
the device budget use disjoint views of one readback per follow. Release unused chain
storage before allocating the track estimator's alignment buffers.

In a strict quarter-pixel check, return the held weight alone for a
hold, or the off and passed weights for a redraw share. Skip the hold
counts in a share. Clear every requested sum for an empty group and
add all other contributions in their original order on both sides.
A failed centre contributes no weight and is already bad for a hold.
Otherwise the nine values must all miss on the same side for the
point to be off. Stop when either side fails, including equality.

When extending a track, a step needs at least 85% of the lesser of two
texture medians. Fix the track-wide sample before adding moves. On a
complete live track of at least two moves with no holds or redraws,
validate all sample inputs but omit the unused texture readings. Send
queued region carries before the first alignment in the same submission.
Otherwise flush queued carries with the sample, or wait until the first
step to judge if there are none. Compare the nearest eight moves only for a step
that passes its motion vote and falls below the track-wide threshold.
Keep insertion order for equal distances. If replacing all missing shares
by either extreme gives the same decision, use it without measuring them.
A step exactly at either threshold passes the texture check.

When joining translations in a live shot linked on pairs more than one
frame apart, check the first and last steps of the stronger input. It
must have at least three direct alignments. Where a coarse pair contains
just one such step and otherwise holds, the dominant motion over the pair
can confirm the stop. It must be the joined chain's pick, cover at least
0.5% of the picture and explain more than twice as much as any alternative,
including stillness.

If the joined fit loses the direct match, disagrees with that step and
divides the motion across more steps, check the extra steps of a pixel
or more on the joined region. Keep the two tracks separate if there is
at least one such step, none aligns directly and all confirm rest by the
vote and quarter-pixel check below. A measured turn or an uncertain return
keeps the join. Both separate tracks face the ordinary colour checks.

On a live pan the chain can pick a small moving detail or mistake a turn
for a redraw. Check the leading translation track on consecutive pairs
after the joins, with at least three direct alignments. Keep the holds,
direct measurements, regions and support. Look for a different candidate
with the same dominance as above. Its translation must agree with it at
every corner within 1 px plus 5%, and disagree with the old step by at
least that tolerance. The same tolerance applies to the join check.

On the lead's own region, the new step must explain at least three quarters
of the distinguishable points and more than the old one. For a picked move,
require stepping detected before linking, a single surviving track and
a hold beside the move. The correction must be smaller than the new step.
Fewer than half of the points explained by either may favour the old step.

For a guess at a redraw, the direction can reverse. Fewer than a third
may favour the guess. Compare the replacement with standing still too.
Require a match on at least half of the distinguishable points and more
than stillness explains. Fewer than half of the points explained by either
may favour stillness. A second track can suggest a step but cannot supply
this proof.

On a pan moving at every drawing, a fade can change the brightness too
much for three quarters of the points to match. At either cut, require
at least three consecutive guesses with dominant alternatives. Each
alternative must win on the lead's region against both the guess and
stillness. Against each, it must explain at least half the distinguishable
points and more than its rival. Fewer than half of the points either
explains may favour the rival. Stop counting at the first missing vote,
measured move or hold. The smaller majority applies only to this run at
the cut. A separate direct alignment and the final fit must still agree
with every replacement.

Check the guesses immediately beside a confirmed turn once. Where no
movement dominates, align the original region from rest. Require texture
on at least a tenth of that region as well as the same disagreement with
the old step and both votes. Never extend the search from these additional
measurements.

Stillness can also dominate a guess at the first or last step of the
track, including after an opening rest or before a closing one. Require
the same margin over all candidates, a guess of at least one pixel and
direct alignment from rest within a quarter pixel on both axes. On the
lead's region, stillness must explain at least half the distinguishable
points and more than the guess does. Of those explained by either,
fewer than a third may favour the guess. Restore the hold before fitting.
Keep the other guesses inside the move out of this test.

Fit the confirmed holds and moves together. Each new move must align
directly and the fitted step must still agree with the new translation.
Use the fit only if it passes the usual track checks. The colour and
output checks follow unchanged. On an enlarged video the check for an
isolated fractional hold follows this fit. Diagnostic records store the
detected stepping for live searches at every stride. A record without
this field replays without the new checks for stops and turns.

A region that loses the painting during a zoom can carry its last speed through
a long run of presumed redraws. In live analysis only, check the leading similarity
track after joining. It must have at least three direct matches, no detected stepping
or explicit hold, and a stride above one. On every coarse pair a similarity must
explain at least 0.5% of the frame and more than twice as much as each alternative,
including stillness. Every pick of the lead must be this candidate.

At either end, require a whole coarse pair of inferred steps outside the measured
moves. If its solved motion misses that candidate by the ordinary alignment tolerance
(1 px plus 5% at the corners), measure the adjacent drawings at that end over the
whole frame. Include the part past the track and the inferred steps between measured
moves. Start each alignment at the coarse displacement divided by the stride.
Use the last coarse pair for any trailing partial interval.

Require the measured motion to explain at least three quarters of the distinguishable
points and more than stillness does. Fewer than half of those explained by either
may favour stillness. The correction at the corners must be smaller than the
starting displacement. From the measured middle, stop each disputed end at the
first unsupported step. Keep ordinary redraw inference for an unconfirmed step
inside. Solve again with the original support. If any new step fails direct alignment,
withdraw it and fit once more. Accept a replacement only with every new step
confirmed and the usual prediction and redraw checks passed. The colour and output
checks still follow. A diagnostic record marks the use of the whole frame and
records the live independent motion limit with the shares. Records without the
limit replay with the reference bound.

Both motion refinement and track alignment skip a point when its weight is
zero. Keep its place in the list. Each lane still sums eight consecutive
points in order. Store the upper triangle of the normal matrix in row order
and the right hand side starting at word 15. The five groups of four sums
are independent. Round each product before adding it and combine the
128 lanes at strides 64 through 1. Write all 20 words even for an empty
block, since the next solve can read a reused buffer.

The initial motion search collects the union of all selected jobs in
groups of 8 horizontal pixels. Convert each label to its candidate bit
before combining vertical neighbours and expanding one pixel to either
side. Count 16 segments per row, keeping a global rank in raster order
for every selected point. The same storage then holds up to 131071
packed points. Keep the candidate mask of the current pair in the low
13 bits and the position on the 960 by 540 grid in the high 19 bits.
Refresh every selected entry for each new pair. Only the load pass
needs the separate index list.

For both alignment kernels, permute the eight columns within each
eight-row group while storing point terms. Use the same permutation
when reading them. Merge the 128 partial sums eight at a time, then
four, then four, retaining the same ordered float32 additions.
When listing points for track alignment, gather the first picture's
float32 luma at each chosen point once per job. All jobs keep the same
raster order and stride. Store the stride beside the row ranks, leaving
room for four source pictures in the eight storage bindings. Every
iteration reads those samples by rank and projects the second picture
at its current fit.
For independent fits at full resolution, group the original chunks by
their first weight map. Reuse prepared weights, ranks and luma only
when the preceding chunk in this group has the same first pictures,
weight maps and grid layouts in every position. Start each readback
group with a fresh gather. Each fit still uses its own second pictures
and initial matrices. Return results in the caller's order. Keep the
original gathers and order for diagnostics or converted inputs.
For each projected coordinate, division by exactly one may return
the numerator directly above an absolute value of 1e-20. Keep the
full division close to zero and for every other denominator.

The initial motion search reads eight partial sums together and adds
them in order. Scale the lower triangle of its damped matrix, first by
row and then by column. Factor one column at a time. Every row updates
its right side with the previous column's answer before the diagonal
lane solves the new one. Finish the other entries of that column
alongside it. In back substitution, subtract later terms in increasing
index order.

For the final track update, use the actual sampled point count to
locate the empty trailing blocks. Add zero until both words of the
sum remain unchanged. Use the common scale and equal diagonal entries
of the translation or similarity correction when converting about the
centre. Preserve the low words and the order of the contributing terms.

Read four partial sums at a time in the final update, still adding
one by one. Give each cell of the augmented system a lane. For
each pivot, swap the first row of greatest magnitude into place
and eliminate below it using the previous matrix throughout.
Complete every read before writing any result. Back substitute
in order, then compute the nine entries of the updated matrix
independently, retaining both words of each entry.

The host represents each alignment operation in one integer. Reserve
six bits each for the chunk, the iteration plus one and the part plus
two. This covers 64 chunks, ten iterations and 32 quarters. Iteration
minus one means preparation and part minus two means the solve.

Track alignment measures a quarter of a job at a time until the device can group them.
Within one submission and iteration, independent quarters can share a dispatch. Each job
keeps its own row of 128 partial sums. The solve reads every block in the same order,
including when the submission ends partway through that row.

If the first job's sums span submissions, finish them before using their cost
for later jobs of the chunk. Submissions that share a wait can run on into
later chunks. There every quarter counts as the slowest full one measured at
this level. A short final quarter must never lower the cost of an earlier one
in the same chunk. Allow at least one timer tick per measured unit. Once the
device qualifies for grouping, allow a first pair at the current cost even if
the median is lower. In live analysis, limit the estimated work combined into
one alignment submission to 12 ms, as for the scout and frame checks. Keep the
ordinary limit for reference measurements. A single unmeasured or expensive
unit can still take longer.
Read each candidate price once per packing decision. Reuse the upper
middle reading until another lone quarter enters the 64-sample window.
Once the layout is fixed, keep measuring and pacing every submission
without recounting workgroups for the layout comparison.
Build each pair's two image levels inside the measured preparation of
that pair. Include the conversions in its cost even when several pairs
fit in the same submission. After waiting for display, check again for
cancellation or another display request before submitting queued work.
Cancellation while waiting for a second native read ends the request.
Only a failed picture check may cause the reader to decode it again.

A quarter over 1 ms still has its own submission. On a device with
timestamp queries, a series of such submissions can share the wait for
their timing results. A series can run through quarters, solves and the
next iterations. Always wait before a change of maps. First measure the
opening job of a new chunk as usual. The jobs of a chunk can cost very
differently, so in the first iteration end a series at each job and at
the solve. Require a local estimate of at most 3 ms per quarter and no
stop for a long submission. Queue at most 16 separate submissions and an
estimated 12 ms of work, since a picture drawn meanwhile waits behind them.
Consult playback before each one and keep every timing pair. Use the
slowest quarter for the rest of the chunk. Only quarters measured
alone can qualify the device to combine work into a single submission.

When choosing between a single dispatch and narrower pieces, keep
the estimate from a full quarter if a quarter has the same dispatch
in either layout. At half resolution both use 32 workgroups. At full
resolution one layout splits that quarter into two dispatches of 16,
so measure it again. A shorter point list cannot set this estimate.

The order's evidence and the frame checks share waits within the same 16
submissions and 12 ms on a device that takes every piece alone. Price each
piece from its own timestamps. A piece without a price goes alone. In the
evidence only the first piece of a series counts towards combining work,
since the others waited behind it.

In live frame checks, at most four measured single-pass submissions can
share one readback. Each has its own pair of timestamps. Resolve the pairs on
the same queue after the last pass. Charge each submission separately to
the limits above and give display priority before every submission and
before reading the mapped range. When a pass fits, send the plan just
priced. A rejected plan cannot cross a timing read. Recalculate the pass
with the updated prices. Report the wall wait for a readback and
the GPU duration of each submission separately. Reuse up to four 64-byte
buffers for timestamps alone. Unmap each before reuse. Cancel an interrupted
mapping and retire its slot until the card is destroyed.

The last read of each live batch can reuse one additional staging buffer.
Reserve 64 KiB with seam checks, otherwise the full result and timestamp
capacity. A packed submission that waits alone can also use that buffer
for a block of more than four timestamp pairs. Map only the written
prefix. A larger read uses temporary storage.
Return a slot only after a successful read and unmap. An interrupted mapping
retires its slot. Count all retained slots in the card's memory estimate.

Combined submissions share waits too, in the evidence, in the alignments
across the chunks of a call and in the questions of the chains. Their
estimates count a tick per piece, up to 20 times what the work takes on a fast
device. So price them by what the last submissions took of their estimates:
the worst of those, or half of the price before if that is more. Wait for the
first one. The alignments keep their price from call to call. A piece on its
own always counts at least its estimate, the most it took. Without timestamps
wait for every one.

By these prices 12 ms is no bound. A price learnt on few points is too low
for the next submissions, which can hold a hundred times as many. So their
estimates may not come to more than 48 ms together, whatever the price.
For both totals add the proposed submission first, then the queued
submissions in order. Rounding can decide a wait at an exact limit. More
waits in the queue only where pieces take longer than they were measured to,
beside other work on the device. The chains' questions have no estimate in
milliseconds, only a price for each slot. At most four of them share a wait.

Which bands of other frames an output's edge check compares follows from the
filled pixels that the device counts. Most can be told from the motion: at
each corner and at the middle of each side, take the frames in the order of
the fill while each shows more than those before it. Measure these bands
behind the outputs of the batch, in the same submission if there is room, and
read both together. Ask afterwards for the bands that were not foreseen, and
take no word of those that no output was filled from.

Outside its measured moves a track is followed pair by pair, with up to two
alignments, two votes and a search for the free points. Where the device
combines work, make one submission of it and read it once, if the last such
submission says that all of it takes at most 12 ms and the alignments are
estimated at 48 ms at most. Between the alignments stands a decision: the
motion of the half-size pictures starts the full-size one only if it moves no
corner more than 2 px off the prediction. The device repeats it, and the
doubling of that motion, in integer arithmetic on the bits of the doubles, and
gives the measured motion to the votes. The host still takes every decision
itself. It uses an answer only if that was measured for the very words it now
asks about: the pair, the region, the model, the matrices to the sign of a
zero, and for a search the other tracks. For anything else it asks as without
it. The step cannot change a result.

The combined step compares the same motion against the identity and
the prediction. For one pair and one region, sample the motion once.
Keep each comparison's sums, counts and reduction order separate.
An empty workgroup clears both sets of partial sums. Never combine
different motions, even when they are close.

The combined step needs no region totals. Reuse its read buffer only
after the prior step has finished and been unmapped. Read the two extra
matrices only when using the half-size fit. Form the quarter-size images
only after the search has enough free points in the requested region.
When predicting from nearby steps, exclude the step being judged and
keep the nearest two or four on either side in time order. A nearest
step chosen separately still breaks ties by insertion order. When
spreading a fixed set of moves onto consecutive frames, reuse the
polynomial strictly between the same two measured positions. At either
endpoint, exclude that position and fit again. An extension proceeds
past every measured step on one side. Keep the nearest eight for the
texture test and use the nearest four of those for the prediction.
Only a confirmed move changes that window.

When the point count is known, the remaining empty quarters of a job
can finish with its last occupied quarter. They still write all their zero sums. A new
chunk starts without a known point count or local timings. Only a full
first quarter can establish a starting cost for another chunk at this
level. The remaining occupied quarters of that first job can raise it.

When all jobs share a weight grid, form the union of weights over 0.05
once per cell. Count and sample the covered points in full raster order
on each row, with the same stride and rank as individual pixel tests.
Compute the sixteen segment offsets once per grid row. Sum groups of
rows in parallel and add the earlier groups' counts to each starting
rank. Within a cell, each additional pixel row advances the rank by
one selected row's width. Visit all pixel rows when gathering samples.

Bind each full-size luma picture directly. Up to four pairs share one
point list. Only consecutive jobs reading the same second picture can
share a sums dispatch. Keep each job's original range of partial sums.
Larger chunks always use a shared pair.

For levels converted from half precision, allocate one pair of pictures
at the first conversion. On the same queue, prepare each chunk after
the previous solve and before gathering its samples. The half-size pair
takes 4147200 bytes. A full-size search waits for its half-size fit to
finish before growing the pair to 16588800 bytes. Reuse the larger
allocation for any later conversions in the shot.

Before the first band of a search, convert both quarter-size pictures.
With GPU timestamps, give that fixed setup and the first band separate
timings in one submission and one read. Two more query slots add
16 bytes to timestamp storage and to that read. Charge the full interval to the
submission, including the gap between passes. Allow the maximum setup
time once on the first band of each later search. Charge the slowest
cost per shift and point on every band. Add a clock tick to both split
measurements. Without separate timings, charge the complete interval
as before. The first unpriced band aims at 4096 shifts. Subsequently
use 40 ms of estimated work per submission, with at least one row.

After excluding points explained by the identity or any earlier track, keep a search
point only when its region weight is strictly above 0.5. Read back 30 words of 32 bits
per row, lowest bit first. Count set bits before expanding the selected
coordinates into two 16-bit arrays in raster order. Sample every k-th
point directly into the signed 32-bit upload. For an integer coordinate
p, the original quarter-grid centre is p / 2 - 0.25 and rounds to the
integer part of p / 2. Round projected coordinates to nearest, ties to even.
Choose the wider axis by the sample standard deviation of every free point,
with y first on ties. Use the first key of each later third after sorting by
that axis in raster tie order. For n points the zero-based ranks are
`ceil(n / 3)` and `ceil(2 * n / 3)`. The GPU expands the original packed
mask and the two keys into the whole map, the three parts and the fraction
of selected points in each four by four cell. Write all four weight maps in
job order before the first alignment. Both levels read the same maps.

Count free points before expanding coordinates. Below 2000 there is
no search. If the best quarter shift reaches the boundary on either
axis, the estimator cannot use it. Omit the split and both alignments
in this case unless the caller needs raw search measurements.

In live track decisions, the redraw test may stop between batches
when a strict majority of the complete sample already passes or
already fails. Equality passes. Validate every omitted input. For
an unresolved test, keep both middle values for an even sample.
Only a complete sample supplies a numerical median. Diagnostics and
explicit measurement requests always take the full sample.

To check the nine quarter-pixel offsets of a track, project the three diagonal offsets.
Translation after projection changes each coordinate independently, even in perspective.
Every combination of the resulting columns and rows is inside exactly when the three
diagonals are inside. The centre supplies the interval residual. The other eight readings
use only the bilinear luma value, in the same order and precision as at the centre.

A point can be decisive only when all retained candidates are inside and exactly one matches.
The cell rule requires no decisive point, all readings inside, at least 12 matches and every
other energy strictly over twice the candidate's. At most one candidate can pass. Only its
comparisons need the raster-order sum of the 16 squared differences of means.

When extending a track, either individual vote in a cell precludes a
whole-cell vote. Count the points favouring the identity and the points
with enough contrast as the energy accumulates in raster order. If the
cell qualifies without an individual vote, count all 16 points when
their squared differences cross the threshold, or just the points
with enough contrast otherwise.

The final pass of candidate selection reserves a grid of cell counts only for candidates
still under consideration. Pruning can reduce that set. When only the identity remains,
release the grid. The tracker can borrow the surviving grids through the last follow.
Each point contributes exactly one sixteenth to its cell. The seed sum is the same
fraction of the candidate's support, since both counts come from the same point mask.
Apply the scaling on the device when starting or extending a region.

The borrowed grids and regions preserved between follows share 64 MiB. Charge the
entire allocation, even if pruning discarded a suffix. Read overflow in bounded pieces,
copying each candidate into independent weights before releasing the mapping. Move a
region to the track estimator only for a rigid chain meeting the support
threshold, once even if several steps use it. In live analysis include weak
rigid chains for the secondary checks. If no ordinary chain qualifies,
only the stationary track remains. Keep the usual diagnostic records.
In ordinary live playback with consecutive pairs, skip the track fits
when even the best pick per pair among all eligible rigid chains
cannot reach 0.5% support. A join only selects existing picks.
Keep the full solve for diagnostics. On coarser pairs the distinction
between no track and a weak track still governs a closer look.
Reuse an uploaded or expanded weight grid within one follow. On completion return
every unpinned grid to the working pool, including the seeds of rejected follows.

The scanner reads the original colour planes, checks cuts and accumulates up to one short shot of half precision
luma plus the current scan batch. It releases luma that no later window needs before linking in float32.
The linking pass gives up its buffers before judging the outputs.
The order samples each track but the lead once, on the reference's frames.
For a translation fit whose steps are all exact translations, add the
offsets from positive zero in frame order. Subtract the two rounded
endpoint positions to start each alignment, even for a single step.
Add each run's start to the screen corners for the initial guess.
Use the full matrix path on a nonfinite sum or any other transform.

When the measured and initial motions both translate, agreement needs
only the left and right shifts and the top and bottom shifts. At each
far edge add its screen coordinate before subtracting it, in both
motions. Rounding can change either the error or its strict threshold.

In the banded camera solve all four corners have the same coefficients.
Apply each Givens rotation to four right sides in the original order.
Reject a measurement unless both endpoints identify existing runs.
Group rows by their first active column, preserving insertion order.
When two terms have the same column, take the destination first.
In forward elimination a row ends after the last band a rotation
could have changed. In each eight-column run only the first corner's
two axes enter the shared elimination. With no cross terms, follow
only the axis of the equation. The other coefficients stay positive
zero while both rotation factors are finite and the cosine is positive.
At the first exception, use every column for that rotation and the
rest of the solve. Store equations contiguously, with each pivot's
four right sides beside its band. Reuse the QR factorization of the
fixed screen corners for similarity projection. Apply each reflector
to the new coordinates in order. In polynomial fits, update all
coordinates of a row together and unscale only after the triangular
solve finishes.
Keep the full band and all intervening zeros during general back
substitution. For forward translations with positive finite weights,
one coefficient per run serves all eight coordinates. If all initial
corners form finite axis-aligned rectangles, rotate the four distinct
right sides once each. Back substitution still visits all eight
coordinates and preserves any intervening zero products. Preserve the
original order of the contributions to every right side. Use the
general solve on a nonpositive cosine, a nonfinite rotation factor or
a nonfinite solution. With finite later coordinates, the intervening
zero terms can affect only a negative zero. Include them for a right
side starting at negative zero. Report row and rotation counts for all
eight coordinates.

Consume each coefficient of an incoming translation row in order,
clearing its slot to positive zero. A new pivot takes the remaining
band and clears those slots too. Write corrections directly into the
returned array, leaving unmeasured runs at positive zero. Each frame
gets its own matrix, even in a run of identical held pictures.

In a 3 by 3 mean the nine interior samples use the constant divisor
nine. Count the samples on edges and corners.

A chain with no hold is rigid as soon as it meets the support threshold.
Check all its projected matrices, including those from the other tracks.
For a chain with holds, send moves and redraws before holds in ordinary
playback. After each batch, count the measured steps whose ownership
share is at least 0.8. Every numerator point also counts in its denominator,
so even full ownership of the holds cannot raise the required share above
0.8. When strictly more than half of all steps meet it, the chain is
rigid. Validate the skipped matrices, including competing motions.
Keep all ownership counts in the original order for diagnostics. Finish outstanding region work
before releasing the buffers, even when every count was omitted.

Weak rigid chains can provide evidence against moving the picture as one. They cannot qualify a lead.
A plan needs complete gate readings for exactly the requested source interval and output count. The
renderer receives the motion and individual holds. It never draws layered shots.

The card can complete only a prefix of a batch. Count accepted readings to locate
both the next request and each returned output on the timeline. A missing or
unexpected reversal measurement belongs to that same output when the worker
packs the readings for later changes of mode.

The frame checks reuse one host table for the uniform entries. Write every field
the pass will read before submitting the used prefix. Read timestamps, border
reach and seam values directly from the mapped buffer. For live edge checks
place just the used output, proof and reversal records together. Align the
start of reach data to four words. An output without fill candidates needs
no reach table and must still report zero filled pieces. Keep the same
renderer binding by pointing it at the unused last table. Keep only the
counter words and decoded fills across subsequent seam submissions.
Read only the additional bands on those submissions. No view of mapped
data can survive unmapping or destruction of the buffer.

In the frame checks, test that the shot is still wanted before and after
waiting for display. A completed wait allows the same request to proceed
only while that shot remains current.

Before reading mapped tracking, alignment or output results, give any pending
display work another turn. A new picture can come due while the worker
awaits the mapping. Fetching the mapped range itself can then block the worker,
even for a pair of timestamps. Measure completion before the extra wait so
the display's work cannot inflate the estimated GPU cost. Release the mapping
on cancellation.

The frame checks reserve four bits per moving track in a 32-bit word. The border
guard also reads the stationary track. Reserve room for all nine tracks on both
bracketing source frames, including at whole instants. Check both limits before
offering a shot for immediate or deferred judgment. A shot outside either limit
keeps its source timing and analysis continues with the next shot.

For a missing knot the two nearest knots on each side determine both slopes of
the cubic across the gap. Evaluate only that interval in ascending
powers. At a track end keep the one-sided rule. For ordinary sampling,
find the interval once for all coordinates and slopes. At an interior
knot choose the interval on its right. Upper triangular
transforms with nonzero diagonal need only back substitution, in the same order
as the general solver. For a normalized affine transform with no row
swap, eliminate the first column once for all corners. Keep the zero
factor rule, even on underflow. Find holds by comparing each projection
to the first of the hold. Skip exact repeats of the previous matrix.
When checking missing knots on the same grid, reuse the first projection
of each hold, including at both ends of a rest. Only hold boundaries
are cached while size, frame count and matrix entries stay unchanged.
At each output invert each sampled transform once
for all source readings. Share the stationary sampling grid only for an exact
identity, even when a nearby transform passes the stationary test.

The native colour checks may borrow a verified plane from the scan only while that
exact view stays immutable through judgment. Copy other views before the next decode.
When a copy would exceed a ten-bit picture on the analysis grid, run the same
resize pass into a private GPU buffer and retain only those filtered planes.
The diagnostic hash still describes the original samples. Release every retained
buffer after the colour checks, including when a shot is refused or interrupted.
With diagnostics enabled, yield to the worker's message queue after recording
each sampled picture and recheck cancellation and display priority. Cached
pictures can otherwise use up the full playback buffer in one task.
Batch the sample triples by centre across tracks, at most eight per batch.
Keep only expanded pictures needed by the next batch and, in any spare
slots, pictures already available for the final colour pairs. Keep at most
24 pictures. Once the batch finishes, reuse its released buffers for
missing pictures of the next batch on the same queue. Write each picture
in full before its first read. Release unused buffers and empty the
ordinary shot's pool on completion, refusal or interruption.

Expand each batch's missing colours before encoding any timed checks.
Wait after at most eight conversions, including when keeping resized
planes. While playing, give the worker a turn after a picture when
2 ms have elapsed and serve any pending draw. Check the shot again
after waits. The last conversions can share the first timestamp read
of the batch. Count each one against the 16 submissions until then.
Without timestamps wait for every conversion batch before timing
the checks by the wall clock.

Build the three quarter-pixel sample positions and the inside flag
in a single pass over each separable axis. Form each offset in the
matrix before adding the scaled coordinate. Preserve normalization
and float32 rounding. Write directly into the final position block.
The stationary proof can reuse one host array after each queue write.
Clear its used prefix, including absent sides and unused taps, and
keep all block offsets relative to the destination on the device.

Consecutive sections of a long shot in one scan can reuse the storage of
released targets. Keep at most one window of float32 luma (168 frames)
and one batch of expanded colour (24 frames). The next use writes every
pixel on the same queue before any read. No picture, measurement or frame
number carries over with a buffer. Destroy spare targets at a cut, when
discarding the rest of a shot, on suspension and on leaving the scan,
including on failure or before waiting for another group.

Within one live batch of front comparisons, only dense transforms of
exactly nine finite entries can share a position block. All nine doubles
must agree, including the signs of zeros. Keep every header in its original slot. In a graphic comparison,
fill only the centres and inside flags at the usual offsets. Leave the
quarter-pixel slots at zero. Keep full plans for host comparisons and
diagnostic grids.

In a timestamped live colour check, keep one 64-byte uniform per
parameter slot in a submission. Write every field before use. Only the
fixed zero fields can stay untouched. Reuse the slots after submitting
their last readers. Without timestamps a wait can intervene between
encoding and submission, so keep separate buffers as for diagnostics.
Record ownership before the first write, even if it fails. A storage
or uniform buffer whose initial upload throws is destroyed immediately.
Release the temporary buffers of a noise or front check even if the next
allocation, frame lookup or rank parameter write fails before submission.
Remove a failed parameter slot from the cache before a retry.

For each colour noise pair, sample every seventh overlapping pixel in raster order.
A finite separable move with nonzero axes and denominator can use the exact
overlap rectangle. Search each monotone axis for the two ends using the same
double expression and inclusive half-pixel limits as the position table. Send
only the motion header. For a band starting at row `y` of the overlap, the
first sample index is `ceil(y * width / 7)`. The first index of the next band
is its exclusive end. Evaluate the warp at those samples, keeping the order
of both filters and clamping each source read as in the full warp. The first
sample records the overlap area. With no proven rectangle, or for the host
comparison, keep the full warp, count each segment and row and verify completion.

Select the element at zero-based rank `floor(3 * count / 10)` by its nonnegative
float32 bits on the device. Reserve a separate value for a missing sample, since a
genuine zero is common. Check that the histogram at each of the four bytes
accounts for the preceding prefix's population.
Read back the selected values, ranks, populations, overlap counts and completion
markers. A missing result or empty overlap leaves that shot original. Take the
median of the eight readings and clamp the noise threshold on the host as before.

Finish the lighting grids on the device with the same rule as the display's hold
proof. Replace cells with at most 320 contributing pixels by the lower median of
the other cells in the same channel, or zero if there are none. A fully valid
channel needs no replacement. In a partial channel, count eligible,
negative and positive cells in eight groups of 162. For a nonzero
replacement, select within its sign with the same bytewise rank
calculation used for pixels. If a zero can have either sign, take
the zero at the required rank in cell order. Take the median over
each three by three neighbourhood with repeated edges. Check the source
neighbour of each sample, every cell and all three channel counts. The live
reader needs only those totals and the final evidence counts. The comparison
harness can also request the grids.

For lighting, read a translation with two whole axes directly from the neighbour
at its clamped integer coordinates. Use the same whole-axis decisions and offsets
as the separable warp. A fractional translation or a general transform still
needs its own warped pixels.

When comparing two motions in colour, keep the counts of points inside
both images and of large front residuals at every pixel. Only an inside
point whose two centre colours differ by strictly more than twice the
noise threshold can favour either motion. At those points apply the
lighting field. A centre already strictly within the threshold proves
that its range contains a match. At equality or beyond, extend it
with all eight quarter-pixel offsets. Judge each motion independently.
The stationary pixel test uses the same rule.

In live playback, also protect detail that repeats at the camera step.
The two centres can agree even when moving halfway would reverse the
contrast. For the stationary track only, mark an otherwise undecided
pixel if both centres match the source within the noise threshold and
the colour halfway between them differs from the stationary centre by
more than both twice that threshold and 24 codes. With the cubic filter
use eight codes because the filter retains one third of the contrast
between alternating samples at their centres. Count the pixel as
stationary only when both neighbours report this ambiguity. It contributes
once to the foreground share, never to the votes that confirm a camera
move. Keep the usual share limit and the viewer's independent motion policy.

In colour checks, a whole pass estimated above 1 ms runs alone. Halve
that estimate after 32 consecutive isolated readings of the complete
pass at or below 0.25 ms, including the timer's rounding allowance. A
partial pass, a shared submission, a missing GPU time or a slower
reading breaks the sequence. Keep the row limits and the device's
separate limits on grouping work.

When planning colour evidence, generate bands only until the first
one that cannot share the submission. Leave the cursor at that band.
The first band always runs, even when the allowance is zero. Preserve
the order of all additions and include a band exactly at the limit.
Price a picture pass once for its pieces in a single submission plan.
Recalculate before the next plan, since a completed reading can change
both the band height and the decision to group work. Keep the upper
median of the recent readings without modifying earlier snapshots.

Each of the 16 front counts adds one bit per pixel. A group of 256 pixels
can sum the two halves independently in packed bytes. Unpack the counts
before adding the halves so that 256 cannot carry into another count.

Measure each centre of a track once in this order check. Compare
tracks at the same centre against the same warped lead neighbour in a
batch. Each competing track keeps its own transform, lighting grid,
counts and decision about redraws. Restore each track's centres in
their order and take its median. A new check starts with no readings.

Each channel has its own workgroup. Within a row of 48 lighting cells,
transpose each three by three block of cells and channels so that
three consecutive workgroups can share cached reads of the same pixels.
Keep the output in channel order. Each lane keeps up to seven samples
of the cell and groups repeated contributions to its first bin. A bin's
low 11 bits count at most 1600 hits. Above them add the last two bytes
of the key. For a single hit this gives the exact suffix after selecting
two bytes. For a bin of at most 32 samples, the low 16 bits summed
fit in the 21 spare bits. After selecting the third byte, subtract
its contribution modulo 2^21. The sum of the last bytes always fits.
For rank k starting at zero in a bin of n samples, a suffix sum below
n minus k proves a zero. A total deficit from the maximum at most k
proves the maximum. Otherwise continue selecting.
For each sign, count magnitudes below 1/128 and those at or above
it. Each lane keeps seven membership bits per range. Split the
counts across eight groups by lane index modulo eight. Each group
covers 200 samples, so its four byte counts cannot carry into one
another. Unpack before adding the groups. Large negatives precede
small negatives, then zeros, small positives and large positives.
Select only in the median's range and subtract the number of earlier
values from the rank. When every nonzero magnitude has the same leading
hexadecimal digit 3 in float32, omit four known bits at the front of
each key and restore them after selection. Keep the full width for
every other cell.

Every cell still reports its sample count. A cell that will be replaced needs
no sort. For the others, counts below and above zero can prove a zero median.
Otherwise select the lower middle value a byte at a time in float32 order.
When a sample is negative zero, preserve the bitonic sort's tie order. An empty
cell reports the sentinel so it is distinguishable from an unwritten cell.

Before allocating the output history and again before allocating the
quality checks, recheck that the shot is still wanted after compilation.
For the live output checks, convert verified native planes into the
reusable RGBA16 buffer and copy it to the 32-picture history in
one submission per picture. Publish a layer only after submission.
The last range of up to eight pictures before a timed batch can
share the first readback of up to four measured submissions.
During playback, once 2 ms have elapsed since the last turn or the
start of the range, give the worker a task turn after the picture
and wait for any display request. Check again at the end of the
range. Closing the reader interrupts either wait. A deferred check
after a mode change reads the current playback state on every upload.
While paused it skips these extra turns, including on a temporary device.
Earlier ranges and devices without timestamps also give playback
a turn during uploads. They still await completion at the end.
Only after the first result returns may the checks use the full
16 slots again. Keep the 12 ms limit on estimated measured work.
Await each earlier or refused range. Without timestamps wait for all the uploads
before measuring the checks so the queue time cannot inflate their cost.
Use the display's compact storage texture only for display.

Read each drawing and its neighbour directly from the stored texture during
the stationary proof. Use the same working values as the packed colour buffers
of the motion comparison. Each band carries the two layer indices for that
side. A missing drawing or neighbour still fails the attempt.

In a live stationary proof of a translation, read the shifted neighbour
within the lighting pass. A 16 by 16 group needs 23 vertical sums on each
row. Share the 23 by 23 block of clamped samples, keeping the vertical then
horizontal tap order and rounding each product and sum. Bypass filtering
on each whole axis. Finish the horizontal sum only for a pixel assigned to
the shifted neighbour or needed for the comparison below. Price this pass
separately. For diagnostics, keep the separate row pass. A general warp
still finishes both axes before lighting.

A live translation proof can prepare the same reference drawing when it
runs immediately before preparation. On the first translated side only,
write every source colour and zero alpha to the prepared picture, even
outside the motion or lighting support. Each band still verifies its
rows. Always reset the border and process graphics after the proof.
A reused proof or an already prepared drawing cannot make this copy.
Without a graphic, clear the whole border tally in the encoder before
this output instead of allocating a plan and a separate preparation
pass just for that clear. Keep the drawing change in the history checks.
Keep the timing of work left after this copy separate from the cost of
preparing a full drawing. A long pan must not lower the estimate used
when a later zoom needs to copy all its pixels.

When both translated neighbours are being checked immediately before a
tiled motion comparison for the same drawing, save four flags per
neighbour in the space of the upcoming follow words. These say whether
the shifted colour differs from the unshifted one by over twice the noise
level, whether the motion residual exceeds the noise level, whether the
sample lies outside and whether the stationary residual exceeds that
level. Measure the stationary residual even at a zero motion residual.
Determine eligibility across all tracks before the first write. In this
comparison bind the prepared drawing as the source of its own working
colours. Other checks still read the moved output. Each pixel consumes
its own flags before replacing them. A selected comparison, a proof from
an earlier output or a missing neighbour does not supply these flags.

When just the lead moves, both sides of a live stationary proof for
a reference picture may also finish the full motion comparison. Require
a translation with a separable position table on each side. Combine
the two sets of flags into strict, may, lone and held before making the
mask. Keep the word across later outputs of the same drawing in this shot
with the same base and noise level. A single strict match implies may.
Check each output's displacement, colour change and visible area in the
mask pass. Read the entire held neighbourhood for each potential tear.
Report both row counts. If the proof did not compute the comparison,
use the ordinary passes. Keep the separate checks for lighting diagnostics.

The lead's interval comparison can use the same clamped samples.
Locate its four by four neighbourhood after rounding the sampling
position. Use it only when the entire neighbourhood fits the tile.
Otherwise read the original texture. Keep coincident corners at
the far edge and compare the stationary alternative as before.

Use the same local sums when checking a pan with two fractional axes.
The output stays an unclamped float32 picture. The full group prepares
the samples before any lane outside a band returns. Load each row of
23 samples with the first 23 of 32 consecutive lanes. Round each
channel's product with an addend of positive zero before adding the
next tap. A single active axis,
a zoom, a recorded output and the display keep their usual passes.

While testing for stationary pixels, the lighting pass already measures whether
the lead motion explains a pixel in each neighbour. Keep the strict comparison
against the noise limit in the magnitude of the lighting tag, with the proof
number and side. Its sign still tells the median which samples count. A zero
residual for the lead wins every tie. A pixel explained by the lead on either
side cannot pass the stationary test. Skip its extra colour samples on that
side. Check the other tracks and read the pair evidence together for the
remaining pixels. When the first neighbour alone rules out a hold, verify
the second lighting tag without repeating those comparisons. A missing
or stale tag fails the batch. Reuse a finished mask only for the same frame,
shot, lead, source offset and noise limit.

Between outputs the stationary proof borrows two bytes above the low
byte of each output mask word. Each neighbour writes its own completion bit.
The second preserves the first byte, after every band of the first has run.
When packing the final mask, consecutive invocations check consecutive pixels
of a row. Emit a bit only for evidence in front on at least one side, following
the background on neither and unexplained by every present neighbour.
Verify completion on both present sides and reset both slots to zero, even on
the partial last band. Clear them on the device before first use and after
an interrupted proof.

During the output checks, measure carried details in the mask pass. First compare
the output colour with the nearer bracketing drawing. Read the other drawing
only when the first difference is strictly above tau. A pixel within tau
of either drawing cannot be apart from both.
Count only pixels that the stationary proof marked, at the usual displacement and
colour thresholds. A bad pixel or ghost is judged at its source colour, so cannot count.
Each mask band verifies the proof's tag.

In live playback the stuck and torn checks need no neighbour comparisons when
every moving track displaces every pixel by strictly less than two pixels.
Include the pixels beyond the visible rectangle. Use the exact separable test below,
or a conservative bound on the shader's displacement for nearly affine transforms.
Keep the window checks wherever a carried detail, exposed border or graphic could
contribute. Independent motion contributes only to its count.

When an unchanged native drawing fills the frame and no other check
needs a mask, its only possible flag is a colour difference from both
bracketing drawings. If one is this drawing and the native conversion
uses the verified 16-bit multiplier, its channels are already in range
and the difference is zero. Clear the mask without sampling either
drawing. Keep the history check, detail map and reversal checks.
Diagnostic requests and other conversion tables still measure the mask.

In the live three-slot detail ring with an ordinary consecutive schedule,
adjacent outputs can share the cleared mask and the detail of the same
unchanged prepared native drawing. Both must independently qualify for
the empty mask above. The logical output and drawing numbers still advance.
Move to the next physical slot only on a new write. Each reversal uses
the recorded slots of all three logical outputs, even when two slots
coincide. Check full detail coverage on the writer and zero on the reuse.
Only completed batches can supply history. On a restart discard all
saved entries at and after that index. Keep both correlations and
their coverage rules, including when two inputs are identical.

If at least one moving track falls below two pixels everywhere, the output
cannot tear. A stuck pixel needs both neighbours and must beat staying put
against both. Compute only those strict matches and the tracks that may
carry them. A later output of the same drawing needing the tear check also
needs the complete comparison. A complete comparison can serve either kind
of output. In live playback examine the 13 by 13 neighbourhood only after
every moving track passes the displacement, visibility and colour checks
for a tear. Remove each track with a held pixel in that square. A tear needs
at least one surviving track. Diagnostic requests still expand the held
pixels over the entire frame before reporting the individual track flags.

For one moving track, a strict match implies that track can carry the pixel.
Before comparing neighbours in live playback, keep only pixels near their source
colour whose unclamped value changed enough to be stuck or torn. A bad pixel or
ghost is judged at its source colour. Include every neighbour within six pixels
of a possible tear so its isolation check sees every held pixel. This selection
applies only to the current output. Also use it for a strict-only check when
every track except the lead stays below two pixels. Any stuck pixel must then
follow the lead, so it too requires the same change in colour. Always reuse a
complete comparison already available. For diagnostic masks, compare every pixel.

In live readings a 16 by 16 group loads the mask plus a seven-pixel margin,
including neighbours outside the current band. The reference row starts on
a four-word boundary. Load eight aligned groups of four words per tile row,
ignoring the extra column on each side. Leave pixels outside the frame and
those with no measured flag at zero. Empty groups have zero maxima.
Sum the six measured flags in each 15 by 15 window. The deepest bare pixel in
any window with over 15 such pixels is the maximum of the individual depths
of those windows. Diagnostics still produce the qualifying window centres.

In live frame checks the two steps to the neighbours depend on the
source drawing. Reuse the last such record for later adjustments of
that drawing, including the first drawing in a new batch of the
same shot with unchanged lead, source offset and noise setting.
A retained record makes the first output's slot available. Use that
slot for any later write that would overwrite the retained record.
Keep the output and carry records separate. A failed batch, reset
or buffer growth invalidates saved records.

Preparing a drawing does not mean its neighbour comparisons are ready. Make those
comparisons on the first output that needs them. Reuse them only at the same noise
threshold and source position within the same shot after the batch has passed its
coverage checks. Diagnostic requests for the comparison masks still run all passes.

For a separable transform, the visible columns and rows form a rectangle. Its greatest
squared displacement equals the greatest squared column displacement plus the greatest
squared row displacement. A yes/no carried-motion check can stop at the first visible
centre if it already reaches the bound. Otherwise compare each row with the greatest
column. For a translation, count each run of identical squared column displacements
with its full length. Keep the sum of the column and row squares in double precision.
For a unit scale and divisor, visit a translated coordinate once
until the next change of double spacing. Between adjacent powers of
two with magnitude from 1 to below 2^30, an integer increment moves
an even number of representable steps. This preserves the rounding
of the sum even at ties. The displacement after subtracting the pixel
index is then identical. Recheck each boundary, including on the
negative side of zero. Outside that range visit every coordinate.
For a zoom or more than 32 runs, merge both sides of the smallest square
in increasing order. Give equal values the same rank. If rounding breaks
that order, sort the full list and replace all partial ranks.

For a live unit translation, find the least squared displacement on
each axis over those same spans, including pixels outside the visible
rectangle. The two minima occur together. If their double precision
sum reaches the carried threshold squared, use the fixed table of
equal zero ranks for every pixel. A column then always reaches its
row's rank. A single moving lead checked in the mask pass can also
use this table for the two-pixel threshold, tested independently.
Only that combined pass reads just the rank addresses and separable
flag of the output record. A separate motion pass still needs the
full transform. Keep the fixed table outside all writable records
and initialize it again with the identity positions on buffer growth.

Validate the complete offer's output indices and reversal history before
selecting a batch. Keep the geometry checks on the same plans as before.
Build the pass list in order until the first output that cannot fit.
Always take the first output, even if it needs several submissions.
A deferred plan from the same immutable shot can reuse displacement tests,
its drawing kind, bracketing frames and the translations of its neighbours.
Keep one job per planned output while it awaits acceptance. Compute its
frame bounds over every candidate or border history item, reading,
kept neighbour and valid adjacent drawing. Release the job when accepted.
Reconsider the proof and follow passes against the last completed batch.
Read the current cost histories for every new budget.
For a zero carried peak the weighted result is zero at either distance.
Skip just the second projection for that weight. Still require all
proofs, completion flags and the original threshold test.

Keep a slot's bindings across outputs only while their buffers match. Distinguish
an unchanged drawing from a moved one and the two scratch orders of the proof.
Replace the border binding on a new reach table and discard dependent bindings
when the track or proof records grow. Never cache a caller's final output target.

A live edge check can prove that a projected translation shows
every pixel. Bound the absolute numerator of each displacement
using the uploaded float32 coefficients and the raster dimensions,
including both projective terms. Require both bounds below 1e-8.
This also bounds the denominator's deviation from one and leaves
ample room inside the 1e-6 visibility tolerance. Keep the actual
motion and every candidate layer in the history. Apply the usual
checks for secondary motion, graphics and detail independently.

For an inward zoom, keep the inverse check and the conservative
inner rectangle. With the actual float32 coefficients, bound the
absolute terms of q by 0.01 and each displacement numerator by 64.
On rasters up to 4096 per axis, require more than 0.01 pixels of
clearance at all four corners. A positive denominator makes each
side's clearance a ratio of affine forms with its minimum at a
corner. A completely visible picture needs no border work. Keep
the actual zoom, frame history, pixel comparisons and all required
stationary proofs.

The gate validates every source layer even for an output with no border. Such an output
needs only the lead transform and its header. Preparing a drawing without a graphic
needs only the first four words. For an exposed edge upload all separable positions
and the side data in one contiguous table. Share an offset only for the identical
position object within that plan. The metadata ends after the last reading unless
the plan also carries a graphic.
Keep one header workspace per renderer. Zero only its used prefix
before filling each plan and copy that prefix to the destination
slot immediately. No two engines can share the workspace.

On a translated axis mark the two excluded ends in double precision
before rounding. Keep the half-pixel endpoints. Use the destination
array itself for the first normalized float32 values, then finish
the clipped positions from that row. Keep the direct calculation
for nonunit scales or divisors and single-pixel axes.

In live checks and display, keep the exact double transform of each
single-use grid until the renderer writes the positions or side
values to its upload array. A repeated identity still shares one
table. Keep a candidate's positions when a following output uses
the same drawing. A plan offered again after a batch split may
write its grid again. Never keep a view of the renderer's scratch
space in a plan. The motion and carry ranks can likewise go directly
into their final records.
A card can reuse the host storage for both neighbours of one
frame, an output or its carry ranks. Size it for the largest
number of moving tracks seen on that card. Zero the used records,
including absent neighbours. The rank writer replaces its entire
prefix. Upload each used prefix immediately, before another record
can replace it.
Invalidate the old drawing, proof and bindings before growing the
record buffer. Publish new buffers only after successful setup.
Release partial allocations on failure. A failed proof plan replacement
leaves the previous plan available.

For a translated axis clamp at most one included sample at each
end. On the interior, halving the rounded sum of the normalized
coordinate and one is exact. Keep both float32 stores. Across the
eight filter taps reuse the sinc series only when the remainder
after rounding to the nearest integer agrees exactly.

An exact translation exposes at most one side per axis. In live
checks and display, if every nonzero offset points to a side that keeps its own
edge, no pixel can take a neighbour's colour or request a half-pixel
gap test. Keep the frame numbers for availability, capacity and reach
validation. Omit their unused coordinates and comparison work. Still
run the edge guard on the moved samples. On display, keep both guard passes
and every reading, including for the unseen first draw and after a join.
Ordinary plans requested for inspection retain the complete candidates. For a forward separable transform
whose centre is visible, each side reaches its full depth along the
perpendicular centre line. For other forward projections on an
integer raster, bound each outward distance with the most
outward numerator and the smallest denominator at the corners,
keeping the original order of operations. An upper bound at or
below 1e-6 excludes the side. A pixel assigned to that side at depth 1.5 or more rules
it out. A winning pixel deeper than 1e-6 proves a thin strip only
when the upper bound is strictly below 1.5. Try the midpoint and
both ends of each edge. Keep the full edge search whenever these
checks leave any side undecided.

For each border comparison, keep the two blurred strips in rows of
their actual width. Address each at y times the width plus x in the
original image coordinates. All rows begin at the same x, so they
are consecutive even on the right edge. Keep full rows for the
intermediate blur and the original two filter passes.

The live border check may omit a displacement search when the piece's mismatch
is already below the noise limit by more than 0.001 code. Keep this margin for
rounding the mismatch to three decimal places. Recheck both the raw threshold
and the rounded comparison on the host. Invalidate the previous scores before
each search and require all 169 shifts to confirm the measurement or omission
before accepting the piece. Diagnostic runs still measure every displacement.

For separable border and motion checks mark a sample outside the half-pixel
margin with -1 in its coordinate table. Test the original double before rounding
and clamping valid positions to the image. Outside samples supply no colour
evidence. They still count as outside for the test of which track may carry a pixel.

For a gate border, schedule the ring comparison only for sides that
can request a candidate. A side keeping its own edge cannot request
one. With the separable side table made from its matrix at upload,
an exposed pixel's winning coordinate is past an end of the source.
Bound each separable coordinate by its two endpoints. On a live
projection meeting the zoom bounds, omit just the sides with the
same 0.01 pixel margin at all corners. Keep uncertain sides and
all ties. If all possible sides keep their own edges, retain the
full frame history and the edge guard without requesting a supplier.
Every retained side checks the entire ring
in the original groups of 256, in the same candidate order.

At the start of a gate border, clear the refused frame word in the
request pass. When no candidate can be requested, make the unfilled
pixel directly in the first guard and clear the word there. A side
keeping its edge uses the moved colour. An open edge keeps its usual
bare test, source colour and readings. The previous judged frames,
all candidate layers and any earlier edge history are still required.

The compact display uses the same ring selection and clears the
refusal word in the request pass or the first guard. Keep both guard
passes and every required frame, including on a copy of the edge.
With no candidate and no reach measurement, a separable side table
serves only to choose the owner. Omit it when every exposed side
keeps the moved edge or none of the sides does. Preserve the table
for mixed ownership, supplied tables and uncertain geometry.

The gate checks the moved picture and the filled edge with its flags. It leaves the final edge
correction and byte packing to the renderer. The live display draws directly from the moved
picture and the guarded border in the same GPU submission. Its fragment shader uses the same
pixel selection and byte packing as the buffer renderer before applying the host's display colour.
A pure translation can omit an identity axis.
For the compact display only, a translation without a kept graphic finishes
its last axis at each read, including the border guard. Use the filter's
original eight taps and order. With one whole axis read the prepared drawing
at its clamped address. Otherwise filter vertically first. A shift finished
only in the fragment still counts as a moved drawing. Display may reuse
the filter scratch buffer for border colours because the two are never
read together. The checks keep them separate. A prepared drawing with
no motion and no border needs only the render pass. Await completion before transferring the image.

**Motion blur during presentation.** The default is off. Changing it
does not change the checks, restart the worker or replace queued pictures.
Off requires no blur resources. On the first eligible picture, prepare
the two render pipelines together and reuse them on that device for the
same canvas format. Each painter owns one extra texture and one uniform
buffer. A failed setup must release any allocations it has made.

Use only the finished picture at the checked instant. For a shutter
centred on that instant, Light averages uniformly over 0.25 source
frames. Sphinx 30 ms weights 0.7275 source frames by
`3 (sin(x) - x cos(x)) / x^3`, where `x = pi * 1.4302966531242027 * (2u - 1)`
at fraction u of the shutter. Evaluate its series at the midpoints once
per sample count, taking 1 at the centre. Average the samples in linear
light and encode for display. Keep stationary graphics sharp and remove
their contribution to the background using the same neighbour's mark
as the rendered picture. Omit samples outside the image or behind a
projection and normalize over those remaining. Keep the original pixel
if none remain.

Each sample reads through the camera at the central instant times the
inverse camera at its own time, projected onto the display raster.
For a translation curve with more than one knot the two offset differences
give that transform directly. Use the end slopes for the shutter within
one frame of each end. An output past the last half frame stays sharp.
Estimate the fastest travel from eight equal parts of the exposure.
Below a quarter of a pixel leave the picture sharp. Otherwise take two
samples per pixel of travel, at least four and at most 128. For longer
paths with at least 32 samples, subdivide each interval eight ways within
12 pixels of both edges of a corner, interpolating the neighbouring
sample matrices and weights. Between the outermost midpoint and each end
of the shutter, the Sphinx weight approaches zero linearly and the Light
weight stays constant. A diagonal move can leave only a fraction
of the exposure inside the frame there. For translations without a
graphic, use four direct reads at a time wherever the greatest absolute
offset on either axis fits between the fragment centre and every edge.

Require at least one approved intermediate pose on each drawing step
covered by the shutter. Count a verified pose in a neighbouring section
at a clean join. Keep a disputed join and held whole instants sharp.
An intermediate copy may use the checked motion of its step. A verified
intermediate picture before a clean join can support such a copy in the
following section. A drawing awaiting confirmation cannot authorize blur.
Never delay a sharp picture to compile a speculative blur pass. On a
slowdown discard prepared blurred pictures and check the new grid.
Restart canvas numbering after a change from 40 to 30, where the first
output on the new grid can have an earlier index than the first one drawn.
Keep enough history to redraw a sharp entry. A blurred whole instant
can match a trustworthy presentation timestamp. If the surface is
older than the previous drawing, request sharp pictures for entry or
recovery and compare only those with the actual video pixels.

For a 120 fps request allow five poses in flight, each on a separate
canvas, including within a section of a long shot. A late pose can be
skipped. Keep later poses only for matching output numbers, colour and
the same selection. On a slowdown from 120 to 60 only even output numbers
can be reused, with their original canvas and completion. For other
requests keep one canvas at reference size and below.

For other rates in a complete shot above the reference pixel count, submit consecutive
poses in order to two separate canvases on the same GPU queue. Allow
one pending pose. Use the existing texture history or advance it by one
picture if the next required input is already at the head of the portable
decoder queue or in the display's retained window. A gated, released or
closed reader cannot promise a picture. Never wait for decoding a future picture. Submit the last
use of the oldest texture before its replacement and the new upload before
the next draw. Do not cross a section boundary or replace a hold. Transfer
the pose only on a request for that exact output index and display colour
after its own GPU completion. Drop it on a new selection, an interruption
or a jump past that output.

In live motion checks, several translations can use the same 23 by 23
working area in turn. Require both neighbours and a separable position
table for every step. Each translation must use fractional taps on both
axes. In a set of tracks allow a step of zero, which cannot distinguish
movement from stillness. Other steps use the general calculation.

For each neighbour, compare the unshifted picture once. Then for each
track load the shifted area, share the 23 vertical Lanczos sums per row
and keep the same tap order as the independent calculation. Reuse those
pixels for the interval comparison only when all four rows and columns
fit after rounding. Preserve coincident corners at a clamped edge.
All lanes must finish reading a tile before any replace it, even on a
partial band. Keep four bits per track. A diagnostic check with several
tracks uses independent reads.

In the reference worker, the motion search must reach the full picture checks before the shot starts. Checks
already under way can finish up to two seconds into the shot, provided at least half the source
span and at least one second of video remain. Measure this span from the first to the last source
timestamp. After a true end the final shot can start its checks during playback with at least a
second remaining. There is no subsequent shot to delay.

Begin no shot that could not be ready in time if it were a pan. Its price is what the last three shots took on this
computer, waits included: a search costs by the pair of frames, linking and the picture checks by the frame. A price ends
after a minute, because nothing is measured while everything looks too expensive. A stage that was cut short only counts
if it shows a higher price. A shot left for lack of time gets another chance after a pause or a jump.

On a slow computer, reading the frames can take longer than playing them. A scan that reads every frame in order then
falls behind for good, and every camera move is found too late. So time the reads of each group as well. Once the shot
being read can no longer be ready, compare the lead over playback with what a camera move of 168 frames takes from its
first read until it is linked. Until a search was timed here, count its reading alone: a guess that is too high skips
on a computer that would have caught up. With less than four fifths of that lead, leave frames out and go on at the
first group that begins at least that far ahead, or at the last complete one. The fifth makes another skip right after
the first less likely. Skip nothing during a pause or a seek, nor where reading on wins the time back within six
seconds of film. The first shot after a skip is partial, as after a seek. So skip nothing either where less of the
video is left behind the landing than such a move needs. What was left out stays original and gets no second chance.

In the reference worker, pairs of frames 2 to 8 apart can miss a change in speed or direction.
This happens during a rapid pan, a pan that slows to a stop or a camera sway. When the scan has nothing left to
measure, take a whole shot that was linked this way and has no moving track, and link each of its frames to
the next one. Leave out the steps within a pair at rest, where standing still explains at least nine tenths
of the points. Price the look by the steps that are left and by the pairs that set the noise threshold, which
are searched at rest too. Begin it only if a pan as long could follow it and still be ready before the shot
starts, so that the next pan does not lose its time. The result has to pass every later check as usual. A shot
gets one closer look, and another after a pause or a jump if time ran out. The sections of a long shot get none.

A player requests 30, 36, 40, 48, 60 or 120 pictures for every 24 drawings.
The default is 60. With the step 24 divided by the requested rate reduced
to p/q, output k samples source time kp/q. At every multiple of q it lands
on a whole drawing. Halfway ties belong to the later drawing. Preserve
the movie's origin across seeks. A section begins at the first output
whose nearest drawing is its first, and ends before the next section's
drawing. The true final drawing also owns the remaining instants before
the end of the movie.

Check all poses on the coarsest grid that covers the requested instants
and has at least two pictures per drawing. The check rates for 30, 36,
40, 48, 60 and 120 are 60, 72, 120, 48, 60 and 120 respectively.
Keep that grid on the measured shot, including for a deferred decision.
Filter positions and holds together by their global output numbers.
At 120 the reversal check compares every second pose, keeping five in the
detail ring. Also compare the exact triples of the 60 grid. Check a
shared triple only once. Before issuing a live 120 check, determine
the full set of triple endpoints on both grids. Generate a picture's
detail only when a physical comparison will read it at that index or
two or four positions later. Keep the drawing numbers at all positions.
When an additional 60 triple immediately follows a primary triple,
it can reuse that result if each of the three pairs reads the same
drawing with the exact identity transform on a translation track.
A missing result still fails both checks. At the opening this can require the change
at output 4, while the first change on the 120 grid is too early to
check. Use the even absolute movie indices after a cut or seek, even
when the first local index is odd. Keep the results separate. At other
check rates compare consecutive poses with a three-slot ring. At 48 the last pose of a drawing lands on its centre.
Check the step before it as well as the one after it when judging a
single reversal. At a cut, require evidence on every drawing represented
inside the step when motion continues.

Apply a new request to independent shots as they start checking. Capture
it once for all sections of a long pan. An untouched buffered shot may
use another rate if its measured grid contains all the new instants.
Leave active readers, partial shots and transferred pictures on their
own grid. The page uses each picture's actual rate. Report the requested
rate in statistics, and the effective rate while the overlay is visible.

A 120 check requires an estimate that leaves time for a following 168-frame
pan while playing. Reserve a third more time for the picture checks.
Otherwise use 60 checks for this shot. If only the finer checks refuse
a shot, judge the 60 subset with the measured changes of drawing.
A missing or unexpected reversal pair on either grid cannot authorize
that fallback. A held whole drawing where a graphic could not stay in place
does not invalidate completed reversals. Keep its reason only on grids
that include its absolute movie instant, at that grid's local index.
Tag a faulty pair at a whole drawing in the compact readings. Even
where a graphic was doubtful at the same instant, Keep refuses a
faulty pair. Preserve this distinction across every rate change.
A 60 check can supply 60 for a request of 120 or 30 for a request of 40.
After choosing a coarser grid, check the specific retained readings
again. Keep every existing hold at a retained instant, including the
holds of a join. These required holds are distinct from missing readings.
Keep mode honors them, checks the steps beside them and still refuses
an unverified pair. First decide
whether each section can play at its displayed rate. Only two eligible
sections can disagree. Then apply the holds to both sections on their
own grids and recheck the outgoing selection before releasing its last
drawing. Check the mean unsupported area, held share, gain
and steps next to a hold on that grid. A fit for 120 falling back to
60 or 30 must also pass the 60-grid decision.
The fast worker checks reversals on source pairs. Reuse those checks at
even movie positions and keep the flags on the retained pairs for Auto
and Strict. Keep can release ordinary flags. An unverified redraw stays
held. The reference worker still needs separate reversal measurements
on each grid.

When the lead at whole drawings shrinks twice in succession below half
the queue, switch 120 to 60 or 40 to 30 for one minute. Time those
slowdowns independently. Continue after the last pose already drawn.
If a held copy would leave a gap and 80 ms of playback remain in hand,
allow one more checked picture before switching. Never move across a
source copy. Skip a slower slot already covered by that copy and wait
for the copy's own ending. Preview the slower grid's holds. Where the
change from the last fast pose to the first slower pose would step
back by over half a pixel, or a slower copy would leave a gap, keep
the checked fast grid until a safe transition. After the minute, restore an untouched
shot's higher rate only on a grid that supports it.

Only an output of the opening drawing that reaches the page by the cut can start a pan directly.
The compositor may have presented that drawing even before the video clock reaches the cut. If
it has, require a match. Preparing a device or sending a picture can also run past the cut.
Every picture therefore carries the shot identity and every whole instant its source timestamp.
The page records an entry only once it transfers the picture.

At any entry inside a checked pan, including after pause, seek or a mode change, join only on an
unheld whole source instant. Match the timestamp of the video surface to the checked drawing.
If the surface time predates even the preceding drawing by half a frame, require both the newest
compositor timestamp identifying this drawing and agreement between the live video element and the
checked picture. A callback can announce a future refresh up to half a source frame in advance.
Once it identifies another drawing the previous report cannot confirm entry. Check freshness before
and after the pixel read. Allow at most half a source frame on both the presentation clock and
the estimated media clock, including the read time and two milliseconds for rounding and transfer.
A different adjacent surface timestamp, an unreadable surface or an uncertain match keeps the
original visible. Limit the pixel comparison to eight attempts per shot between interruptions.
No lookahead may override a cut or a hold.

At the first entry after a run of on-canvas source copies, the compositor
may have left the last held drawing while the media clock still trails its
ending. A whole instant whose source timestamp is that exact ending
can enter then. Require a continuous queue, an advancing clock within half a
source frame, a due and fresh presentation of that timestamp, and the same
timestamp from the actual video. For an early report recheck at its expected
display time. The queued picture, report and playback epoch must still be
current. A refresh or playback reset cancels the pending check.
Reject delayed or disputed reports. The
clock must already have passed the start of this run.

A copy can also end partway through the drawing that the video already
shows. With the same confirmations, the immediately following whole instant
can finish that hold if it shows the identical drawing. Its interval must
start at the end of the copy, at most half a source frame after the drawing
begins. Require the renderer to have skipped both motion and border passes.
If the beginning of the queue was lost, require the same buffered coverage
as for a late entry in a known shot before accepting that identical picture.
Even a whole instant can move on a stepped track. The first moved pose still
waits for the clock to reach the end of the hold.

For that comparison take the same 160 by 90 samples on both surfaces. Read each surface once,
the video last. One row per chroma pair lets the check select the same centres in both halves
without reading two halves of a video that may advance between them.

Tell the worker the shot identity on the first successful transfer. Until then, if the last whole
picture has expired and the next output is less than a clock tick ahead, aim for the next unheld
whole picture. Give the first attempt a tick of lead and a retry the same 80 ms as a resume.
If the previous whole picture expired while the worker was drawing it, allow at least the
observed playback time of that draw for the retry, capped at the display queue's horizon.
Leave an outstanding picture its full interval. Once joined, keep the normal output schedule.

If the worker first approves a pan during its playback and preparing the display
takes longer than the usual 80 ms lead, it can aim one cycle later. The selected
buffer must exceed the unconfirmed entry window by at least that cycle. The next
whole drawing must be within the window and start a cycle of five unheld outputs.
The video keeps playing until the page confirms the drawing. A seek or mode
change cancels this allowance. An approval by a buffered recheck during the
pan's playback counts as a first approval in the new epoch.

A late first match can expose a brief flash if only one or two pictures are ready.
When the queue for a known shot has already missed the start of its run, require
continuous coverage for the same cycle as on recovery, clipped at the shot end.
Count from the matched picture's start or the current time less half an output,
whichever is later. Scale the tolerance and cycle down together at slow rates.
A picture ready at the cut and an uninterrupted queue keep their original entry
rules. Never use the extra coverage to advance the display clock.

The last pass can match the video element's colour matrix, transfer curve and handling of the
low bits of ten-bit video. Compare flat samples from the decoder with a 64 by 36 grid from the
same presentation time. A range of greys can establish the transfer curve alone. The surface
may apply a transfer that a 2D canvas omits. If the first reading is inconclusive or indicates
ordinary BT.709, the worker can check the grid again on a GPU copy of the same video frame.
Two agreeing pictures are required to change the conversion. This also applies independently
to the low bits. No browser or device name selects a correction.
Keep the sample indices for the last source dimensions. Both bit depths
address the same samples. Each message owns only its valid YUV entries.
The surface grid copies all four bytes of a pixel together and releases
the mapping before handing the samples to the page.

Keep at most 256 source swatches, one pending surface comparison and eight comparisons per run.
During a visible pause, the first comparison can use a drawing at least half
a source frame ahead of the clock. Otherwise leave 100 ms for delivery.
For the first 48 samples, try one per two source frames on average, covering the
initial three seconds of display preparation and the colour wait. Then average
one per ten so the whole 90-second window still fits during a pause. Vary the
intervals so every eight samples cover all eight frame indices modulo eight.
This allows a match even if the browser reports only every second or fourth
frame. Both workers start at positions 0 and 2. When both samples
contain usable colour, the fast worker continues at 3, 5, 6, 9, 12 and 15.
This gives two chances to match by drawing 3 if the first callback is
missed. Otherwise keep positions 5, 6, 9, 11, 12 and 15 so a dark opening
can still yield two colour readings within the display lookahead.
Keep the chosen cycle. An unusable sample still counts towards this schedule.
At the start of a pan, allow an outstanding measurement up to 0.8 seconds of active playback or
0.8 seconds of video, whichever is shorter. The video element keeps showing the original.
A pan already being drawn keeps the same conversion. The scanner, the checks and the renderer's
source pixels always use the unmodified reference conversion.

For zooms the browser computes the eight normalized Lanczos weights as cubics in 1,024 intervals.
Each 16 by 16 group shares a 25 by 25 tile of the prepared drawing.
Place it around the first output's projected source position. All
lanes load samples, even on the last partial group. Use the tile
only if the pixel's entire eight by eight footprint fits. Otherwise
read that footprint directly from the prepared drawing. Clamp at
the image edges on both paths. Pair horizontal taps four apart,
then the even and odd pairs, and add the rows in order.
Their coefficients are generated once from the filter alone. Reduce the sinc arguments about the
nearest integer and evaluate through degree 20 in a fixed order so different implementations of
sine cannot change the uploaded bytes. Translations still use the direct weights.

The renderer, the motion checks and the stationary pixel checks may turn a native
16-bit channel into a working value by a single multiply only when it reproduces
every float32 entry of the supplied table. The four
3 by 3 ranges around a bilinear position share their horizontal and vertical extrema. At a
clamped corner both reads on the same pixel use its full range, including its inside neighbour.

Between checked neighbours a picture is due one nominal output period after the one before it,
also where the drawing changes. At 60 a drawing has two or three outputs, so a time clipped
to the drawing can be as short as 12.5 ms. A 60 Hz display then passed over up to every fifth picture, depending on where its refreshes fell, and
a faster one showed neighbours for one refresh and for four. Allow half an output period and
one tenth of a drawing after the next picture is due, 12.5 ms at 60. At a continuous section
boundary, use the incoming grid for this limit. At rates below 60, account for clock
rounding by shifting the next due time by up to 5 ms inside a continuous run.
Clip the picture to its actual presentation interval beside a hold, a gap or a cut,
and for every source copy. Never predict past the next picture's own interval.

At the default 60 pictures per second, a 120 Hz display shows a pose for two
refreshes. The drawings change after six and four refreshes in turn. Clipping
every pose to its drawing would change drawings every five refreshes and give
individual camera poses between one and three refreshes.

When the media clock repeats inside an unbroken run of checked pictures, a fresh presentation report and the
video's own surface can together place the player at the picture that opens the reported drawing.
This never applies at a cut or a held output. After either one,
even a coarse clock must actually advance past the boundary before any prediction can be used. The page
shows the original in gaps. A pause, seek, stall, mode change or new run immediately hides the canvas and invalidates pictures
in flight. Original mode keeps analysing for comparison. Strict mode leaves an entire shot original when a
single output is held.

Once the underlying video has appeared in a checked shot, isolated arrivals must not flash
the overlay on and off. Resume only with continuous coverage in the page queue for
two source frames (five outputs at 60 fps), scaled down with the queue
at slow playback rates. Count no coverage across a missing interval, a hold on the
video element or a cut. A verified source copy in the queue covers its own interval.
After an unplanned gap within the same run of checked pictures, match a whole drawing
to the video surface again. After a planned hold the raw clock still has to reach
the next checked interval. If its first picture never arrived or the intervals since
then were discontinuous, require a new match there too. The next shot uses its own
ordinary entry check.

For each held output between the first and last approved pictures of a pan,
draw the verified nearest source picture on the same canvas. Use the identity
transform even on a stepped camera track. Keep each intervening checked pose at
its measured time. A source copy cannot start a pan or confirm a handoff. It gets
exactly its drawing's assigned slot. Protect a queued or visible copy from
clock prediction only within the active pan, with a contiguous next picture
and no confirmation of a later drawing. Do not rewind past the start of a
queued copy or use elapsed refresh time alone to cross its ending. At a
drawing boundary in a contiguous queue, the compositor and the video's own
surface timestamp can together confirm that the drawing has advanced before
the next media clock tick. Wait for the reported display time. For this
double confirmation only, allow one measured tick plus half a source frame
of lead, capped at one source frame. Prediction keeps its original limit.
Neither check can override a cut or a gap. If the compositor has
advanced beyond a visible copy without confirmation from the video surface,
expose the video until the clock catches up. While the two timestamps
disagree, wait for a queue without further source copies in this shot.
Near more copies, require agreement on eight successive advancing
presentations before resuming. Compare the video at the expected display
time. A match on alternate drawings alone would cause repeated handoffs.
Retire a visible or queued copy and its continuation once a newer
presentation has passed their respective drawings. Do so even before
the media clock catches up, including when the next picture is missing.
Treat the queued continuation like a planned hold only while every interval
from the copy onward is accounted for. A missing interval, a stall or a cut
ends it.

After the page misses a refresh, the callback timestamp can lag its delivery.
If the report is still within 42 ms of playback at delivery and the remaining
time to display is positive and at most half a frame, a continuous run through
a source copy can wait for that refresh. During this wait only the video
clock can advance the picture. Recheck the queue then. The copy may
already have passed. Allow confirmation only within half a frame of that display
time and only with the matching video surface and the usual media clock bound.
An expired report can retire the previous picture but cannot select a new one.
Replacing a delayed report before confirming its drawing resets the consecutive
match count used for recovery.
This wait never extends the time to enter a shot or cross a cut.

The compositor and media clock can report the same time while the
worker's boundary is a rounding step later. Within a continuous
run containing a copy, apply the same two confirmations up to the
existing 1.1 ms tolerance. A report behind the clock cannot advance
it. A boundary already reached needs no surface read. Equality alone
never turns an ordinary pose at the end of the queue into a gap.

An absent copy leaves a gap. Opening and trailing holds use the underlying
video. A shot with every output held stays original. Recompute the
set of copies on each mode change from that mode's measured flags. This leaves
the readings, the whole-shot refusal rules and the Auto events unchanged.

Select the applicable hold bounds once per attempt, in the reference
order. A reversal at a change of drawing can undo only the preceding
drawing's suffix of shown rows. Restore the running state that preceded
that suffix. When testing for a step back against a held picture,
rebuild the state in the order of the remaining rows. At a completed
attempt each intermediate row is either shown or held. Use those two
lengths for the fallback share. A whole drawing has no row.

The worker retains the compact readings for complete whole-image attempts within the rolling window.
In a forward replay of the readings the score of a qualifying pair
is the smaller count. Retain only peaks above the largest such score
so far. At most two adjacent drawings can remain for carried patches
and one unexpired output for tears. Keep earlier states immutable
when a hold requires replay from a previous output.
The display can change the action of any check, the edge depth and the fallback. This applies
the same policy function at the original instants. A mode change replaces the
list of eligible shots and invalidates every queued picture, including replies to earlier selections.
The Auto decisions and counts remain available for comparison. The current decisions include each
refusal and the independent motion share where measured. Nothing outside this window is saved.

The reference worker checks for edge damage, stuck detail and tears on individual outputs.
Its Auto mode counts a missing block or a mismatched fill at the edge from 16 analysis pixels deep.
The same threshold applies in Custom unless the viewer sets `edgeDepth` (1 to 32 pixels).
Strict keeps the reference's 8, so it can leave a shot original in which Auto holds nothing.
Keep the measurements at every depth so a viewer can change the threshold without a new scan.
The fill itself and the other checks are unchanged. A thinner strip can show a slight break in
an outline at the edge, but need not interrupt an otherwise smooth pan.

Custom accepts inclusive percentage limits for held outputs, the mean unsupported share
across the shot and the unsupported share of one output. Only an explicit output limit
replaces the local made up patch test. The shot average still includes every in-between
output as moved. Fast assigns each pair's measurements to its fractional outputs.
Only the reference worker measures a reversed motion percentage. It checks individual
changes even where the shot passes its reversal limit, unless the mode turns that off.

In the reference worker a separate independent motion limit can request the whole-picture checks on a shot that Auto
would leave original for its measured share on another track. Auto requires below
3%, or 0.5% for a small picture. The custom limit replaces just this test. The speed and support bar of an
extra attempt (the fastest track at least 0.6 px a frame, the lead at least 0.6% of the frame), colour evidence and
complete output checks still apply. A new selection must qualify again against the measured share.
Live Keep accepts up to 100% independent motion and
100% average unsupported pixels, in addition to keeping flagged outputs. It still requires
verified source pictures and complete readings without faults, but holds a source frame's own instant
where a still graphic could not be kept in place there. The separate percentage limits
in Custom still apply when each check is set to keep. No mode enables the layered renderer.

Auto's limit on that share is 3% by the owner's answer of 22 Dec 2026. Until then it was 0.5%, which stays
the reference's. A part that keeps its place or moves on its own is then carried with the camera between two
source frames, by up to 0.4 of a step. The frame checks hold the outputs where they see that on a drawing.
The reference counts a drawing's pixels from 3 px on, and over 50 of them in a window hold the picture. Here they count
from half a pixel on (`AUTO_CARRY` in holds.ts). Where the camera carries by less than 3 px a drawing shows as thin lines
only, so each pixel counts three times (`weightAt`), and over 16 hold the picture. Otherwise a figure in free fall that the
camera follows at 6 px a frame shook by up to 2.3 px in nearly every picture, and a small credit whose letters turn while
they stand by 0.7 px (web/NOTES.md, 24 Dec 2026).
A graphic that keeps its place over the picture (letterbox bars, captions, credits, lyrics) would hold most of a shot
that way. Live Auto looks for one itself, to keep it in place (`looksOf` and `lastingOf` in order.ts, graphic.wgsl). A
look compares two frames, four apart or more, between which the camera carried the corner that moves most by 2.5 px. The
looks follow each other through the whole move, 30 at most, and the last one ends a few frames into the rest after it,
to see a text that comes just before the end and stays. In a zoom or a turn, which moves the picture less near its
centre, a look goes back over four steps of the camera, 12 frames on threes. A pixel is marked where one of the three
colours has the same shape in both frames, and where the camera's step explains it worse: it differs from all that the
other frame shows a step on, in the 3 x 3 pixels there, by over 24 codes more than from what it shows in place. The
shape is four numbers: the change from the left neighbour to the right one and from the upper to the lower, and how far
the pixel lies from the mean of either two, which alone shows a line of one pixel. Together they are over 24 codes in
both frames, and at most 18 degrees apart. So a text is marked also while it fades. Each look goes both ways.
Measure both shapes and their agreement once. Either direction can set the same bit, so try the reverse step
only when the first did not set it. Accumulate the bits across batches and count them once after the last look. What is
marked at looks in a row that cover half a second (12 frames) keeps its place, and so does what is marked at two beside
a cut or a rest of the camera, which can hide the rest of a text. Text is marked for as long as it shows, while a
drawing that moves or is redrawn is marked somewhere else at the next look. Over 2,000 such pixels, in blocks of 16 x 16
that hold 14 or more, are a graphic, and it is kept in place. So are over 256 for which two to four looks in a row cover 16
frames, or 12 beside a cut or a rest (`longOf`, `isGraphic`): a sleeve, a cape or a lock of hair can rest for a moment, but it
is small and soon moves on. Kept in place, single pixels of its edge would stick out, or the output would be held
(web/NOTES.md, 26 Dec 2026). A drawing that stands for longer is kept: the frames show it standing. In the middle of a move
of up to 5 seconds a text that shows for up to 0.6 seconds can be missed, a small one for up to 0.8, and one beside a cut for
half as long, a small one for up to 0.6. The looks of longer shots are longer: at 8 seconds it is 0.8 and 1.1 in the middle,
at 15 seconds 1.5 for both. The letters that a zoom moves by less than a pixel a look can be missed too. The outputs that
would carry such a text by half a pixel or more are then held, but for a few while it is still faint.
A video of up to 960 pixels wide or 540 high keeps the reference's bounds, 0.5% of the picture and 3 px of carry. It is
enlarged to twice its size or more for the analysis, where an edge needs far more than 24 codes to count as sharp, and a
faint caption would go unseen (web/NOTES.md, 22 Dec 2026). One of its pixels can cover more than what the closer look counts.

To keep a graphic in place, an output is first carried as a whole and then mended in the blocks near the graphic
(render.wgsl `compare`, `label`, `keep`). Two explanations compete there for each pixel of the source frame: it stands
still, or it moves with the camera. The nearest of six frames on each side whose picture lies a pixel or more further
along tells them apart, since what stands repeats there in place and what moves repeats a step on. A pixel stands
unless the difference a step on, a mean over 3 x 3 pixels, is smaller than the one in place. Where neither lies within
24 codes it is unsure. What stands keeps the source frame's pixel. A place that the camera's move would fill
from under the graphic, or from something unsure within six pixels of it, takes the pixel of a neighbour that shows it
without a mark. A neighbour unlike the source frame over an eighth of these blocks lends nothing: that is a fade, a
flash, a new drawing, or dense text over a fast camera. Where no frame shows the place it keeps the source frame's pixel.
That pixel is doubted where the picture there would change by over 16 codes in the part of the instant's move beyond half a
pixel, up to which an edge beside itself does not show (web/NOTES.md, 26 Dec 2026). More than 16 doubted pixels in one of
the gate's windows hold the output, also at a whole instant, where a camera on twos lies between two drawings.
Where the neighbour on the instant's side lies over 24 px further along, each pixel that the camera alone would change by as
much is doubted: ground beside a text then looks alike in place by chance and stood still in patches, and the text was shown
a second time past these blocks.
So the graphic itself never moves, and what cannot be mended stays original. Large text and wide bars over a fast camera
end like that (web/NOTES.md, 23 Dec 2026), and so does a graphic that is half transparent as a whole. The edge of a half
transparent plate can lie outside the blocks near its text. The camera still carries it there.

Auto's margins of 12 Dec on the order's three bounds were estimates. Measured on 19 Dec over seven
episodes, with the limit at 0.5%, they refused 41 of the 241 shots the reference converts. With them and the
two extra samplings of the share gone, whole plays of the same commit on two machines converted three shots
the reference leaves original, each on one machine only. On the Mac (Chromium 151, Apple GPU): Tongari Boushi 01 at 16:26.5
(the Mac reads 0.35%, the PC 0.69%, the reference 0.67%) and Youjo Senki S2 01 at 22:49.4 (0.44%,
0.74%, 0.73%). The reference leaves both original for their share; forced to try them, it converts
both with nothing held. On the PC (Chrome 158, RTX 5090): Re:Zero S3 04 at 14:21.4 (the PC reads 0.38%
and holds 18 of 132 outputs, the Mac 0.57%), a slow pan of about a pixel a frame with a figure that
stays in place on the screen. The reference refuses it at its frame checks: its attempt holds 50
outputs for motions taken back, and what is left changes 0.33% of the picture, nothing to gain. The
old share margin, which refused from 0.3%, would refuse all three, and 35 shots the reference converts.

A shot close to a bound can be decided differently by different graphics hardware. With the limit at 0.5% the
same commit and worker file decided 4 of 5,444 shots differently on the two machines, apart from shots the PC gave up for
time: the three above and Tongari Boushi 01 at 13:43.8, which the Mac converts at 0.4957% as the
reference does and the PC leaves original (web/NOTES.md, 19 Dec 2026).

In the reference worker, before accepting or saving a live camera move, compare the solved steps with the direct
alignments between adjacent source pictures. A guess, a redraw and an alignment over two
or four steps cannot confirm the intervening motion. Consider the steps a pixel or more
from the identity at a corner, as in the independent motion check. When at least three
such steps were sampled, check the forward neighbour at every sampled centre. If each
shows at least 0.5% of the picture decisively stationary and more pixels stationary
than following the lead, require three directly aligned steps, the minimum to establish
a track. Count all distinguishable steps, including ones outside the colour sample.
A slow stretch elsewhere in the same shot cannot verify a jump. With too few
confirmations leave the shot original in every mode, including after a change
of settings.

For a live shot declined only for independent motion, finish the colour test on the
samples already in hand. If it passes, keep its tracks, lead, noise threshold, source
format, measured share and output interval in the rolling buffer. Keep no pixels for
this purpose. When a new setting admits the shot, a fresh reader can finish the output
checks from the original compressed groups between scans. A temporary device after
end of input must pass the same arithmetic check and is released after the batch.
An active shot needs at least a second left during playback. A visible pause lets it
finish. Do not retry a refusal on each clock update. Ignore a stale result after a
mode change, interruption or eviction. When the first buffered group is open, its
leading pictures are no longer available after the preceding group is evicted.
Update the current plans and decisions only.
Auto's original decision, events and counts stay unchanged.

The worker bounds its compressed window by both duration and bytes. When a verified
scan picture occupies an exclusive decoder buffer, the scan can keep it by returning a
writable slot of the same size. WebCodecs still verifies both reads before the exchange.
A portable worker receives the replacement by transfer after upload.
If the decoder returns three planes with tightly packed rows but gaps between
the planes, copy each straight to its place in the worker's transfer slot.
Use only visible bytes, preserving luma followed by both chroma planes.
The worker can wait for a slot while borrowing these views. Keep the frame
alive and unchanged until the copy finishes. Row padding and older decoders
still use a packed picture. Reuse that worker
only when every picture was taken, including the final one of its group. A borrowed view of
decoder memory must be copied. No slot held for display can enter the writable pool.
WebCodecs keeps at most 180 working pictures within the existing 640 MiB.
This covers a 168-frame section and two six-frame scan batches in 8-bit
1080p. Retain at most 120 spare slots and limit paused offers to the
earlier 120-picture window, including the scan reserve and existing
claims. A portable scan still has two 120-picture shares, each limited
to 640 MiB. All limits use actual decoded bytes.
The scan reuses recent verified planes while checking a shot. When only the end of the shot
fits, both decoders can reread the missing prefix and use the verified pictures for the rest.
When each prefix picture arrives, check whether display uploads have freed enough
slots for the entire prefix. Once they have, keep that picture and the following ones
for later passes after a successful read. Never evict the suffix or the next scan batch to make
room. A refused or interrupted read contributes no pictures. A finished shot returns its
storage for reuse.
A second search between scans can borrow free slots alongside the scan,
display and decoder loans. A shot left for time or a closer search can
still be intact in the spare buffers. Remember just the positions of
a complete run of verified pictures released in order. The cut batch can
already contain the next shot's first pictures. If unrelated spares
would crowd that complete shot out of the idle allowance, discard
only the older spares needed to make it fit. Keep no extra slots.
Forget the run before overwriting or lending any of its slots, clearing or trimming the
window, or advancing to another shot. A new search of the same range
can claim those slots once, within the usual limit. Check that the
packets are still available and regenerate luma and diagnostics as
for a fresh read. When a portable shot already passed the initial
search and needs a closer look, retain the suffix that fits.
For an ordinary missed shot, borrow only when the entire interval fits.
Give later stages the retained planes only after verifying the full
read. Decode a missing prefix from the original packets. Do not deliver
any cached pictures after a refused prefix. A second search cannot set
the price of an ordinary shot.
This includes timing of the pair search when no spare room is available.
Its diagnostics hash the freshly verified planes separately from the
ongoing scan. The plane hashes follow presentation order on both paths.

When a second search is about to start after the last available
group, release idle portable decoders first if playback is paused or
the input is complete. Leave any active decoders alone. Inside the
display lead, the display can claim the second search's complete
verified pictures synchronously before their release. For WebCodecs
require active playback or a final shot. Only at the true stream end
may the display also take a suffix of a nearby portable shot,
from the scan or a closer look. Require the
normal display reserve of twelve pictures, reduced to a quarter
of the slot count rounded down for smaller windows, at least one.
Open a decoder only on a request for the missing prefix. Close it
when the forward reader reaches the cached pictures.
An unclaimed, incomplete or outdated set releases all its slots.
When a change of settings deselects an unopened shot, return its
pictures immediately. An active display reader retains its pictures
until it finishes or closes.

Each background decode receives one transferable copy of the compressed
bytes in its job. Start that buffer with two 32-bit words per packet
and one final byte offset. Even words give offsets from the start of
the buffer. Odd words give twice the presentation index relative to
the first transferred group plus the key flag. Keep the absolute
origin as a separate number. The decoder constructs a view only when
it requests a packet. Preserve packet order and the exact visible
range of each packet, including any leading pictures. The original packets
remain available in the input window for seeks, display and later checks.

The background decoders prepare two key frame groups while the scan checks a shot. Each holds only a few finished
pictures, 16 at 1080p in 10 bits, and groups are often longer. So the second decoder waits most of the time. For as long
as the current shot leaves the window room, lend each decoder up to 32 more of its buffers, or 192 MiB of larger ones.
Lend only enough beyond its own slots to hold the entire requested group.
A preceding group needed for decoding contributes no output pictures. Count
existing loans first, including any retained by a worker between jobs.
As the room runs out, a decoder pays one back with each picture that the window keeps without a buffer in exchange.
Another decoder's loan takes no picture from the shot being read: until that decoder is read in turn, the total can
stand at most one loan over the window's limit. Nothing else may go beyond it, neither finished buffers kept for reuse
nor the start of a shot that is read again. A decoder that is closed takes its loan with it. Close the idle ones once
a pause or the end of the video leaves nothing to read, so that no large pictures stay behind.
When long-shot analysis is off, an overlong shot releases each picture as soon as the cut
detector has judged it. A cut inside a scan batch starts a complete shot at that same picture.
The portable decoder can give the renderer complete checked shots, removing those buffers from
its own writable window. A WebCodecs scan can also do this for the final shot or while playing
when the renderer can already prepare the approved shot. An early approval leaves the scan
window free for subsequent analysis. The scan keeps the display reserve above.
Both readers and the loans share this one budget. The renderer returns each buffer as soon as its picture
is uploaded. During a visible pause, a selected WebCodecs pan can stay in the ordinary
scan slots until the next cut. On an overwrite or a competing read taking ownership,
revoke the entire offer. When space runs out, recycle its remaining slots before
any later picture, even if the decoder filled the pan's opening frames last.
On resuming, claim the pan once only if all its pictures remain and the scan still
has room for its reserve. Otherwise read the original packets. Discard
an unclaimed offer on hiding the page or resetting the scan.

The renderer reads only forwards. Supply the current source frame and its twelve
neighbours on either side, clipped to the shot. Read only the missing suffix of this
range, so ordinary playback advances the upload one frame at a time. After a jump
keep the entire required lookback. When a draw needs just one verified native
picture, queue its upload and draw on the same device and wait once for both.
Wait before returning a separate preparation read, a multi-picture upload or a
refusal. Never transfer an image after cancellation or a failed completion.
If the portable decoder has sent the end of
its input, forward reads continue receiving the remaining reordered pictures.
A seek back starts decoding at a key frame. Before a seek or reuse of a
portable decoder, discard both its reference frames and any pictures
already queued for output. A picture from the previous read can have a
valid frame number in the new read.

A visible pause or comparison with the original can retain
the current portable reader within the same budget.
On resuming within that shot, the earliest usable frame must have its entire lookback in the texture
array. The decoder can supply any later pictures in order. If the required history is missing from
the display window, start again from the compressed video. A new shot clears the texture index.
Shots that do not fit have an independent presentation reader.

With section analysis on, Fast starts using 36-frame cores and 12-frame margins
at frame 48, counting from zero. The reference worker keeps a shot whole
through frame 359. At frame 360 without a cut, it starts using 120-frame cores
and 24-frame margins and decides the first two sections at once. Each worker
decides subsequent sections when the right margin arrives. With this setting
off from the start, both workers keep shots of up to 360 frames whole and
leave longer ones original. At a cut or the true stream end, finish any remaining section.
Only the last section at the stream end gets the extra output. A partial shot
after a seek cannot establish these boundaries. Turning long-shot analysis off
releases the outstanding window and keeps the remainder original until a cut.

Judge the entire window and crop only its output indices. Keep the tracks and
sample times relative to the full window. Test deadlines against the core's
presentation times. While playing, a section with less time than the previous
measurement on the same uninterrupted clock can stay original. Ignore the cost of
a check that spanned a clock change. A pause permits analysis of buffered sections.
Keep the checked readings for changes of mode. A declined long section has no
deferred pass for a later increase of the independent motion limit.

Reserve the last drawing of each nonfinal section until the next decision.
Walk back from its first output while holding that output could reverse
the preceding pose by over half a pixel. Reserve this suffix too, before
queuing any bitmap. Release it if the two sections agree. A confirmed
disagreement still starts with the two boundary drawings alone.
If both sections move, compare the two placements at all four corners for
every in-between output of the two drawings at the join. If one section
was checked at 120 and the other at 60, compare on the 120 grid in both
directions and number each hold on its own grid. Above one pixel
of disagreement, keep those in-between pictures original on both sides.
Keep the ordinary decision at a whole instant. Between disputed holds,
that instant must wait for the raw media clock to reach its own slot and
expire at the slot's end. If a decision arrives late, never replace
pictures whose presentation intervals have already passed.

Successive approved sections of the same pan share one display identity.
When the outputs touch and neither side has a hold, use the same even
places and earliest presentation times as a single continuous pan.
Carry forward the end time of the last source copy. A gap, a hold at either
end or a disagreement at the join keeps the two presentation intervals separate.
Advance the compressed window only if every overlapping submitted packet
keeps its presentation timestamp. Carry the decoder's queued picture numbers
and keep the original numbering of the GPU texture ring. Shift the new
section's local frame indices by its start relative to the ring's origin.
A new cut, interruption or missing history requires a fresh entry.

Once the page has queued the last output of a shot, the worker can prepare the next shot before the cut.
If a recheck approves an earlier shot in the meantime, insert its pictures before
the later shot in the page queue. Resume the later shot at its first unsent
output, with the same display colour. A new clock epoch discards this progress.
Two groups can be decoded concurrently with a fixed number of transferable buffers.
When a complete shot above the reference pixel count needs a second portable
read for display, one decoding worker can run ahead of the renderer. Start
at the first requested picture, reuse the scan's buffer limit per worker and
return skipped pictures without uploading them. Transfer only the complete
groups needed by the request. Include the prior group when the first requested
picture precedes the key of its group in presentation order. Shift the worker's
packet origin by the number of packets omitted at the start. Keep all public
picture numbers and the reader's original window. Use an existing verified
shot first. Long-shot sections keep the sliding reader. Closing the display
reader interrupts outstanding waits and terminates its worker.
On the last scan, let active scout calls and their timestamp mappings
finish. Release the scout's private sampling, transform and alignment
buffers before releasing the open shot, decoder and cut detector.
The caller still owns the source frames and any returned cell grids.
Keep the remaining checked shots available for display and replay.
Release the scan device too, with these limits on a brief delay.
During a visible pause through 1080p, an approved pan within display
range can use that device if no display is open or opening and no
GPU errors were recorded. Reserve it only for the same pan and clock
epoch, for less than three seconds. Check its age and errors again
when claiming it, even if the expiry callback was delayed.
Take it only at display startup and cancel the expiry before use.
If a separate display is drawing a whole pan with at most five seconds
left at the current rate, retire the scan device from the session and
wait for the media clock to leave that pan before destroying it.
The page can still have pictures waiting after the last draw.
Never carry the wait over a section, pause or rate change.
End the wait on interruption, shutdown or another device request.
Closing the worker also cancels a scan blocked on a hidden tab
or a pending draw. A cancelled wait cannot submit to a closed device.

When the page is hidden or the video is in native picture-in-picture, the scanner accepts incoming
compressed data but waits before further work. On return, give any draw started by that same
clock update priority before continuing the scan, even if a previous draw is still in flight.
After waiting for a background decoder, recheck display priority before taking its picture.
If the page has hidden again, keep waiting until another return or the end of the session.
A visible pause lets it check buffered shots. Live motion
search consults the player before each submission. It can queue four before waiting for the first,
or 32 when the startup probe detects delayed completion notifications. While an answer of the card is
awaited, another question to its queue every few milliseconds makes the browser look for it, since Chrome
on Linux and Firefox else report finished work late. Firefox alone gets an empty submission in its place.
In Chrome these stand in line behind the running work, and too many stop the graphics of all pages.
The worker bundles the queue and mapping waits from `@banou/ponyfill/webgpu`.
Use the same queue for both so their notifications stay in order. Only
the scanner uses the startup probe to size its queue. Take three native
reads unless both of the first two finish in under 30 ms, in which case
the median is already below the threshold. Never delay initial display
or a stand-alone recheck to measure this queue.

Both decoders can prepare the display textures up to three seconds ahead, scaled up at faster playback rates.
Above the reference pixel count allow five seconds and prepare the nearest
approved upcoming shot during a visible pause when the player has data. A
seek, a stall or a hidden tab cannot start this preparation. No picture
leaves the worker until playback resumes. Count time spent preparing the
first picture during playback towards the colour wait.
The worker transfers ownership of each finished image bitmap to the page. The display
consumes it with the bitmap renderer or closes it when it expires. The target lead of
the picture queue is an integer from 100 to 1000 ms of video, initially 300 ms.
Scale the lead down with slower playback. At higher rates reserve 80 ms of
playback time, with this minimum capped at 300 ms of video. Otherwise the
next tick can jump past the whole queue. Apply the target before the cut.
While matching a drawing in a pan already playing, keep 180 to 300 ms ahead
for the drawing, a cycle of pictures and clock rounding. After an underrun
in a joined pan, use at least 180 ms until the overlay is visible again,
preserving a larger selection. Apply these bounds before slow playback scaling.
The source video never waits for the queue to fill. A target change leaves the
selected shots, mode and clock epoch alone. Preserve pictures already in flight
on a decrease. Size the queue to the larger of the default and the target,
plus 100 ms for clock rounding. Round up to whole pictures at the applicable
rate. Preserve the largest required capacity in this epoch, including
for an already checked shot at a higher rate. Once the page has joined
a long pan, the worker can use up to two more source frames of that reserve.
For an ordinary whole shot allow the same reserve after confirmed
entry only when the display claimed every verified drawing. A retained
suffix alone can still need a decoder for the missing prefix. Keep
the regular transfer horizon and let clock messages release due
images while a later draw waits. The page never waits for this reserve.
For whole shots above the reference pixel count, allow this during the approach to a cut
and after a confirmed entry. If an earlier shot interrupts preparation,
restart at the first unsent output, including any discarded worker
pictures. Scale the extra time down with slower playback. On each
clock update transfer finished
pictures that have reached the selected lead, even while another draw
is waiting for the GPU. Never advance presentation. Stop preparing
ahead during recovery. Wait for the last transfer before advancing to
the next section. Close expired pictures and discard untransferred
pictures on interruption, a refused read, a changed plan or shutdown.
On shutdown close the active reader before returning the verified
display pictures of every plan, including plans that have yet to start.
The renderer releases its GPU device in the
background, when playback ends or when it has no active shot and the clock has moved a full
preparation interval since its last use. A replay can use a new device and the checks still in the window.
