# Cadence

A TypeScript rewrite of Cadence's whole-scene layer extraction, running the
published OpenCV WASM package in Node. The first implementation is experimental:
it extracts a source-backed background atlas, candidate foreground layers,
discrete drawing states, and a source-clock reconstruction for inspection.

## Development

Use Node 24 or newer. On NixOS, `nix-shell` provides Node 24 and FFmpeg;
`direnv allow` loads the same environment automatically.

```sh
npm ci
npm run typecheck
npm test
npm start
npm run dev
```

`start` prints CLI usage; `dev` reruns the entry point on edits. Tests run against
the actual WASM engine and PNG codecs, including a synthetic whole-shot
foreground-ownership control, source-pixel provenance and video timing checks.

The published `@banou/opencv-wasm` package is installed from npm. No sibling
checkout, Python environment or native OpenCV build is required. Use named imports
and initialize the WASM engine before calling its APIs:

```ts
import { initOpenCV, Mat } from '@banou/opencv-wasm'

await initOpenCV()
using image = new Mat()
```

## Extract a shot

```sh
npm run extract
# Or select a scene explicitly:
npm run extract -- work/shots/market-pan
# Optional: skip video encoding; still extract and check every frame.
npm run extract -- work/shots/market-pan --no-video
```

`npm run extract` defaults to `work/shots/market-pan`; the scene path is optional.
Input is one pre-trimmed shot of contiguous `f00000.png`, `f00001.png`, ... files.
Analysis defaults to 640 pixels wide (`--width` changes it); all exported artwork
stays at the original resolution and precision. The six recovered shots run at
24000/1001 fps. The programmatic `extractScene` API accepts another rational clock.
FFmpeg is used only to encode the optional review video, not for extraction.

Results reuse `test/out/layers-market-pan/diagnostics/`. `--out` can select an
existing `aligned/` or `diagnostics/` directory. Nothing resets a directory or
deletes unrelated results. These `ts-` files are deliberately kept separate
from the historical candidates in `aligned/`:

- `ts-layers.json`: current manifest, camera placements, drawing holds, source
  hashes, reconstruction checks and limitations. Only its listed files are current.
- `ts-run.json`: must say `complete` and match the manifest's `runId`. An interrupted
  run leaves `incomplete`, so partially replaced files cannot be mistaken for a
  complete result. Unsupported camera motion refuses before replacing outputs.
- `ts-background.png`: 16-bit RGBA background atlas; unknown regions are transparent.
- `ts-layer-NNN-state-NNN.png`: individual source-anchored drawing crops.
- `ts-layer-NNN-plate.png`: artwork consistently observed in that group's camera
  coordinates. Changing, absent, occluded or insufficiently observed sites remain
  transparent. It is not a completed hidden character or a physical matte.
- `*-donors.png`: grayscale 16-bit source-frame maps for the plates. Zero means
  unknown; otherwise subtract one for the source frame. With the manifest's
  origins and translations, every accepted plate pixel can be traced to its source.
- `ts-comparison.mp4` and three comparison PNGs: original left, reconstruction
  right; checkerboard means unavailable data. The video uses the original clock,
  not 60 fps. `--no-video` does not refresh an older video.

### Current pipeline

1. Decode source PNGs without discarding 16-bit values. Keep analysis images and
   exported source pixels separate; verify hashes on later reads.
2. Estimate dominant camera translation with distributed features,
   forward/backward pyramidal LK tracking and robust consensus.
3. Register the entire shot into an analysis atlas; estimate grain tolerance,
   recurring appearances and spatially coherent change evidence.
4. Remove animation envelopes from background support. Recover only conditionally
   clear background observations, keeping unsupported sites transparent.
5. Use bounded GrabCut with accepted-background seeds to propose source-resolution
   silhouettes. Store separate artwork states; never blend drawings or average
   source colors. Newly visible pixels prevent reuse of a clipped previous state.
6. Recompose every source frame and report both observed-pixel error and unknown
   coverage. A good reconstruction score does **not** certify layer ownership.

`motion.ts`, `consensus.ts`, `segmentation.ts` and `drawings.ts` use typed arrays
and OpenCV WASM, without a native OpenCV or GPU dependency. Node filesystem access
and optional FFmpeg encoding are isolated in the I/O/orchestration path.

### What is not solved

This is not pixel-perfect general anime decomposition. The initial model handles
integer camera translations, not independent object transforms, affine motion,
depth ordering or automatic shot splitting. Unreliable registration and detected
rotation/scale refuse; that is not a complete scene-cut detector. Spatial change
groups can merge characters or split a character. Co-moving static objects cannot
be separated from the background using motion evidence alone. Grain is preserved
in source pixels, but reusing a held drawing also holds its selected grain.
Binary alpha does not undo antialiasing or background colors baked into edges.
Discovery ignores isolated components smaller than 12 analysis pixels after
median filtering, and changes explainable as local edge-phase mixtures. Drawing
state reuse is deliberately strict: grain and changing silhouettes can over-split
one animator drawing into multiple stored observations.
The next correctness work is real-scene ownership, foreground identity and
independent transforms, not browser optimization or synthesized interpolation.

### First real-scene review (2026-09-23)

All 117 market-pan frames run through extraction. Two change groups are found,
not two verified semantic layers: the central party is merged and the hooded
figure's crop still includes backdrop/neighboring artwork. Reconstruction has
unknown holes around these groups. These are unresolved extraction defects, not
a pixel-perfect result. The synthetic 12-frame control has exact foreground
coverage and source RGB, but it is substantially simpler than the actual scene.

The unchanged registration model refuses `street-busy` at frame 1 and
`cart-parallax` at frame 31. Their smoke-check results are in
`diagnostics/ts-scene-checks.json`; successful registration must not be equated
with correct ownership. The next model needs multiple simultaneous motions,
rather than relaxed acceptance of one camera translation.

## Pixel layers from redraw ink (2026-09-25)

Full-resolution layer and layer-frame extraction, in `src/pixel-*.ts` (browser safe,
exported by `cadence/regional`). The editor prefab **Pixel layers (redraw ink)** runs
the same stages and shows every one of them per frame.

```sh
node --import tsx tests/pixel-layers-scene.ts market-pan      # review video, sheets, plate, report
node --import tsx tests/pixel-layers-variants.ts market-pan <camera.json> '{}' '{}' <report.json> [dump] ['{}']
node --import tsx --test tests/pixel-layers.test.ts
```

Each run of the scene driver writes to the next numbered folder,
`test/out/runs/<NNN>-<date>-<time>-<shot>-scene[-<RUN_LABEL>]/`, with a `run.json` naming the
commit, any uncommitted source files, the command and its knobs, so the newest results are
the highest number (`tests/run-folder.ts`). Runs 001 to 025 are the older
`diagnostics/` outputs sorted by shot and write time. In each folder:

- `pixel-layers-<shot>.mp4`: source, held ink with silhouette outline, the matted layer
  over a checkerboard, and the plate at each camera position (purple unknown, orange and
  red where the frame disagrees with the plate by over 12 and 20 codes outside the
  silhouettes). Source clock, not 60 fps.
- `pixel-layers-<shot>.json`: camera steps, per-pair change counts, per-frame residuals,
  carved and unmixed pixel counts, layers and their held drawings.
- `pixel-drawings-<shot>-layer-<n>.png`: every held drawing of a layer, cut from its first
  frame with its edge matte. The bar above each is its hold length.
- `pixel-plate-<shot>.png`: 16-bit RGBA world plate, alpha 0 where never observed.
- `pixel-market-browser-*`: the same stages in Chrome through the editor
  (`scripts/pixel-layers-smoke.mjs` in the editor).

### Run time (2026-09-26)

market-pan's scene run (117 frames at 1080p, every export included) took about 39 minutes on
one of 16 cores. It now takes **4 minutes 11 seconds**, with the same exports and the same
scores (cel edges 83.0% within 3 codes, the scene 99.0% within 6; runs 030, 031, 032).
`THREADS=<n>` sets the worker threads (all cores but two, at most 12), `THREADS=0` runs on one;
`FRAME_CACHE=<n>` caps the decoded frames kept (all by default, 2.9 GB for market-pan).

A CPU profile of a 30-frame cut (`work/shots/market-pan-30`, hard links: frame discovery skips
symlinks) found the time in four places, each fixed with a test that fails on the old code or
pins the new result to it:

| change | the cut | why |
| --- | --- | --- |
| start | 490 s | |
| a plate renders from the frame's window; decoded frames and the final scene stay cached | 345 s | `renderPlate` copied the whole atlas into WASM on every call (44% of the run), and the driver kept 3 decoded frames, so every pass decoded the PNGs again (12%) |
| the drift's weights hoisted out of a per-pixel closure | 199 s, profiled | `addDrift` took 1.3 s a frame, 16 ms hoisted, bit for bit the same (`tests/pixel-render.test.ts`) |
| silhouettes closed by a disc from two exact distance transforms | 168 s | a 97 x 97 ellipse visits 7,400 cells a pixel; OpenCV's ellipse rounds each row on its own and is no disc, so the closing moves by a pixel along some edges (`tests/pixel-morphology.test.ts` matches a brute force disc) |
| worker threads for evidence, silhouettes, carve and growth | 120 s | per pair or frame, the frames in shared memory (`src/pixel-pool.ts`) |
| and for the camera plate's sampling | 98 s | partial sums per range of frames, merged in order: the plate matches to float rounding |
| and for the cels and both videos | 58 s | `tests/scene-tasks.ts`, run by the driver itself with `THREADS=0` |

Every threaded stage gives the sequential result: bit for bit for the evidence, silhouettes, carve,
growth, plane covers and exports, to float rounding for the plates (`tests/pixel-pool.test.ts`,
`tests/pixel-backdrop-plate.test.ts`), and the cut's exports scored the same either way. The
planes' plates and covers moved to the threads too, so **street-busy's scene run went from 14.9
minutes to 8 min 23 s** (runs 033, 035, 036, the last two byte for byte the same). Its largest part
is now the cel solves: 512 s of work over a 30-frame cut, 45% of it OpenCV's cubic warp. They
cannot stop earlier (market-pan's cut: cel edges 64.5% within 3 codes at 15 iterations, 74.0% at
60, 74.4% at 120, and the interior worse past 60, so the iteration count regularizes). Still on
one thread: the camera path (23 s on market-pan, 34 s on street-busy) and layer linking.

### What was measured first

- The market-pan camera is a pure translation, eased from 25 px/frame to rest, and
  never integer: frames 94 to 116 still drift by up to 0.4 px, so every frame is a
  resampled copy. Per-block phase correlation agrees across the frame to 0.1 px.
- Per-frame grain is about 1.06 luma codes in flat areas (held-out fit of a joint
  plate). Eight resampling kernels, from bilinear to windowed sinc, predict held-out
  frames within 1% of each other, so the kernel is not the error that matters.
- There is no motion blur: the ratio of horizontal to vertical gradient energy is flat
  across pan speeds from 0 to 25 px/frame.
- **Every redraw re-traces every line of the cel.** After camera compensation a redraw
  pair outlines the whole silhouette of each animated character, while props, crates,
  the wagon and a never-animated bystander do not change at all. Held pairs change by
  under 1,400 pixels, redraw pairs by 11k to 63k, on a clean on-3s cadence. This is the
  cue that separates characters from co-moving scenery, which neither the motion cells
  nor the earlier plate pipeline had.
- street-busy is a follow shot: the camera holds on the characters while the whole
  background painting (sky, mountains and forest) slides 11.5 px per frame behind them; a
  fireball effect moves about 50.

### Stages

1. `candidateMotions` per pair: phase correlation per overlapping block of a 640 px copy,
   clustered within 0.75 px, each cluster refined at full resolution on its own blocks
   with robust coarse-to-fine Lucas-Kanade.
2. `measureCameraPath`: candidates linked into tracks (`motionTracks`, bridging gaps of up
   to 6 pairs, because a static layer drops out on redraw pairs). The camera is the
   `referenceTrack`: the one in whose coordinates the union of unexplained pixels over the
   shot is smallest, measured at quarter resolution. Redraws hold still in the right
   coordinates and smear by the slide speed in any other. Block support alone picked
   street-busy's trees (1754 against 1205 blocks). A pair where the reference went
   unmeasured is refined from the reference's own neighbors, and interpolated from them
   when the refinement lands on another layer.
3. `measurePairChange` (both directions per pair): a pixel is explained when its value
   lies between the minimum and maximum of the other frame sampled within half a pixel of
   the position displaced by any candidate motion, per channel, beyond
   `max(2.5, 4 sigma) + 0.1 gradient`. The interval absorbs the source's own resampling
   (hold-pair residue fell 7 to 70 times against a plain difference) while a line
   re-traced by a pixel or more still fails. A pixel only another motion explains belongs
   to another rigid layer. A changed pixel the other frame shows covered by another
   layer's content (B at x equals A at x minus that layer's step), or within 2 px of that
   layer, is occlusion, not a redraw. Changed pixels carry an ink sign: the darker side,
   if it is also 2 codes below its 7x7 mean, owns a line.
4. `pairEvidence`: both directions merged into sparse world-atlas indices, the change bit
   grown by one pixel to absorb the half-pixel quantization of each frame's placement, with
   the luma just before and after each change.
5. `annotateScenery`: the median luma over the whole shot of every world pixel that ever
   changed, and per change event whether its value before or after equals that scenery
   (within 10 codes, from 8 or more samples). The change test also marks an inked change
   as boiled when its structured 5x5 luma patch reappears within 2 px in the other frame
   (flat patches never count).
6. `drawingSilhouette`: a pixel is ink of the drawing held at frame t when ink arrived at
   its last change before t, or leaves at its next change after it. Vacated or
   about-to-be-covered background carries the opposite sign and stays out. Arriving ink
   whose value is the scenery and did not boil is scenery revealed from under a drawing
   and is dropped. Surviving ink then spreads one pixel (the placement quantization). It
   is closed (radius 6), enclosed holes filled, components under 800 pixels dropped, and
   pixels another rigid layer owns cleared.
7. `buildLayerPlate`: two-pass trimmed mean of every observation outside the silhouettes
   and other rigid layers, grown by 3 pixels, sampled once at each frame's sub-pixel
   position.
8. `refineSilhouettes`: carve, from the outside in, silhouette pixels within 8 px of the
   edge that match the plate (seen 3 times) or, where it has nothing, the median of all
   observations of edge-band pixels (`bandMedianPlate`, seen 10 times). Line art in the
   frame stops a median carve, so a drawing that stood still is not eaten. The plate is
   then rebuilt.
9. `matteLayer`: near the edge, `frame = alpha * color + (1 - alpha) * plate` is solved
   along the color line to the nearest interior pixel, and the color unmixed. Where the
   plate is unknown the pixel stays opaque source.
10. `layerFrames`: silhouette components linked through time by world overlap into
   layers, split into held drawings at every pair whose changes inside the layer reach
   60 pixels, 6% of its area, and 5 times the change density outside every layer.

### Sliding layers (`src/pixel-rigid.ts`, 2026-09-25)

A held painting that slides with its own motion over the camera's plate (street-busy's
forest, parallax planes) is a layer of its own: a path, a cover on its own atlas, a plate,
and a matte on its rim.

1. `rigidPaths`: non-camera candidate motions linked into tracks; a track measured on at
   least half the pairs is a rigid layer, its missing pairs interpolated.
2. `measureRigidCover`: frames a baseline apart, at 12, 48 and 192 px of relative motion
   (2, 5 and 17 frames on street-busy), tested with `explainingMotions` for which motion
   explains each pixel. Frames a pair apart cannot tell smooth scenery from paint, which
   repeats a few pixels on. The noise threshold comes from neighboring frames, because
   over a baseline a slowly changing sky reads as noise (7.3 codes on street-busy against
   1.5 between neighbors, which made both motions explain nearly everything). A pixel only
   the layer's motion explains is paint when the camera also fails where that paint went:
   smooth scenery that paint covers by the second frame matches the layer's motion in its
   gap but holds still at the destination. Paint needs 3 such tests, 30% of all tests but
   the camera-only ones, and tolerates 3 camera-only tests each, which a drawing held in
   front of it causes. Paint is closed by 2 px, enclosed holes the camera does not explain
   are filled (under 6,000 px) and pieces under 256 px dropped. Pixels fewer than 3 tests
   saw stay undecided: they enter no plate and render unknown.
3. Second pass (`refineRigidScene`), once the drawings are known: covers measured again
   skipping pixels a drawing covers in either frame, then `refineRigidCover` drops cover
   the camera plate explains in at least half the frames it is known. A gap narrower than
   the baseline shift between two pieces of paint otherwise reads as flat paint at every
   baseline. Both plates are rebuilt, each rim matted and the silhouettes carved again.
4. `matteRigidLayer`: a rim pixel slides over changing scenery, so its observations follow
   `frame = G + (1 - alpha) * behind` with one premultiplied color and alpha: least
   squares over the frames gives `alpha = 1 - cov(frame, behind) / var(behind)`. Frames and
   the camera plate are both resampled onto the layer's atlas grid first. Where the
   scenery behind barely changes alpha borrows its measured neighbors' and only the color
   is solved, which recomposes the same frames.
5. `renderScene`: the camera plate, then each layer as premultiplied RGBA resampled at its
   sub-pixel position.

The evidence stage takes the covers too: a change on a layer's rim (2 px around its
cover's edge in either frame) is occlusion, not ink. The rim used to be guessed as 2 px
around every pixel only another motion explains, which also erased the outline of any
drawing standing in front of that layer: on the synthetic forest 4% of a redrawn cel
fell inside its silhouette, against 100% with the rim from the cover.

`buildLayerPlate` now also measures a drift per frame: the median of frame minus plate
over 64 px cells outside the drawings, filled from neighbors where a cell has fewer than
32 samples, and added when rendering. street-busy's sky darkens by 10 to 12 codes over
the shot, which a held plate cannot follow.

Controls in `tests/pixel-rigid.test.ts` and `tests/pixel-plate.test.ts`, on a static
camera over a darkening sky with a textured forest sliding 4.3 px per frame, irregular
trees with flat patches, a small isolated bush, a shrub leaving narrow sky gaps, and a
cel held in front. Each rule was removed and a test went red:

| rule removed | first pass | second pass and scene |
| --- | --- | --- |
| none | paint 91.6%, gaps 1.0%, sky 1.1%, bush 94% | paint 99.7%, flat patches 100%, gaps 0.3%, scene 0.08% wrong |
| noise from the neighbors | paint 82.8% | paint 94.7%, redrawn cel 43% found |
| destination check | gaps 6.3%, sky 6.2% | gaps 0.65% |
| own fraction | gaps 6.2%, sky 7.2% | redrawn cel 71% found |
| plate refinement | | gaps 1.1% |
| short baseline | | paint 98.2%, flat patches 93% |
| minimum area 256 (1,500) | bush 0% | scene 3.5% wrong |
| drawings skipped in the second pass | | paint 86.7%, flat patches 52% |
| undecided pixels kept out of plates | | scene 1.6% wrong |
| rim from the cover | | redrawn cel 4% found |
| flat noise under each pixel's best motion | paint 90.0% | gaps 0.5% |

The rim matte measures alpha within 0.026 of the true coverage where the scenery behind
varies. On the rim the scene goes from 99 known pixels to 10,164 of 11,496, 91% of them
within 12 codes: a hard edge resampled onto the atlas and back costs several codes by
itself. Plate drift takes a lighting ramp from 91% of pixels off by over 2 codes to
under 2%.

### Planes behind the camera (`orderPlanes`, `measureScenePlanes`, 2026-09-25)

A pan over trunks with forest planes behind them (long-pan) has no plate in the camera's
coordinates at all: the trunks are the camera's own plane, and everything between them
slides slower. The scene is now a list of planes back to front.

1. `orderPlanes`: in a pan the farther the slower, so a plane is behind the camera's when
   it is slower and its median step points the same way. With none behind (market-pan,
   street-busy) nothing changes. Otherwise the camera's own plane joins the list with a
   cover of its own, and the slowest plane becomes the backdrop: never measured, cover
   all ones, it paints wherever no nearer plane does. Speed is only a parallax prior: a
   plane moving on its own, or scenery sliding behind a still foreground, gets it wrong.
2. `measureScenePlanes`: front to back, each plane tested against every other one
   (`measurePlaneCover`) with two changes. `arrival` traces each other plane's content at
   the paint's destination back to where that plane held it in the first frame; the old
   check read the first frame at the destination, which is the same test only when the
   other planes hold still, and read the trunks' leading edges as scenery. `occluders`
   skips a test only where a nearer plane hides this plane's pixel in the first frame or
   hides where its paint goes in the second; skipping every test whose destinations any
   trunk covers left the planes behind too few tests.
3. `buildScenePlates`: each plane's plate from the frames where no drawing and no nearer
   plane (grown by 1 px, its antialiased rim) hides it, and its rim matted against the
   planes behind it composited. With a backdrop the camera plate is empty.
4. The carve cuts to any depth where the camera's own plane does not show (`planeShown`),
   and near the edge only over it, where a drawing held still in the camera's coordinates
   matches its plate. `rigidRim` leaves the camera plane and the backdrop out: the camera
   plane's first-pass cover holds every held drawing, so its edge would read outlines as
   occlusion.
5. `refineRigidScene` runs the second pass over the ordered planes: every plane but the
   backdrop measured again without the drawings, cover what lies behind it explains
   dropped, plates and mattes rebuilt back to front.
6. `claimRigidCover`, in that second pass when planes lie behind the camera's own: the
   inside of a smooth trunk wider than the longest test shift matches every motion, so no
   test calls it paint, and it spans the frame's height, so no hole filling reaches it.
   Every atlas pixel gets a candidate color (the trimmed mean of the frames where nothing
   in front hides it); a pixel is claimed when 6 or more frames saw it, 70% of them match
   the candidate within 6 codes, what lies behind misses them by 6 codes more on average,
   and it connects to the cover. Found on long-pan, whose foreground trunk is 360 px wide
   against a 320 px shift and matches itself within 1 to 3 codes (`tests/pixel-rows-probe.ts`),
   while the camera plane's first cover held 4 to 5% of most rows
   (`tests/pixel-rows-cover.ts`).

Controls in `tests/pixel-planes.test.ts`: a 36-frame pan with textured trunks at 7 px per
frame (the camera), bushes at 4 and a backdrop at 1.8, 4-sample supersampling; a variant
with a trunk 4 px from both neighbors for the second pass. Each rule was removed and a
test went red:

| rule removed | measured with the rule | without it |
| --- | --- | --- |
| arrival | trunk recall 96.7%, gaps 0.25% | recall 79.5%, gaps 7.7% |
| occluders | bush recall 83.3%, gaps 3.0% | bush recall 45.2% |
| nearer rim in `hiddenBy` | backdrop plate within 8 codes on 92.4% | 89.7% |
| `behind` for mattes and plates | camera rim alpha error 0.017 over 6,614 pixels | scene unknown |
| carve depth from `planeShown` | gaps carved 85 to 99%, trunks kept 99 to 100% | trunks carved |
| second pass over the camera plane | narrow gaps covered 5.9% (100% after the first pass) | 100% |
| claim (a flat trunk 160 px wide) | trunk covered 92.0%, gaps 0.87%, scene 0.1 to 1.0% wrong | 26.4%, scene 24 to 26% wrong |
| claims grown from the cover | gaps 0.87% | 1.3% |

The second pass cuts wrong scene pixels (over 8 codes) from 3.2 to 3.8% of the known
ones to 0.9 to 1.7%. What is left unknown sits at the frame edges early and late in the
shot, content the pan showed for too few frames to decide.

With no plane behind the camera the new code is the old one: on market-pan and
street-busy the variants harness wrote byte-identical silhouettes, plate, plate counts,
evidence and covers, and an identical report, before and after (checked with `cmp`; a
plate drift cell of 32 instead of 64, as a control, changes every one of them).

### Follow shots: the sliding painting is the backdrop (`promoteBackdrop`, 2026-09-25)

street-busy is not a still camera over a sliding forest. It is a follow shot: the camera
holds on the characters and the whole background painting (sky, mountains and forest) slides
behind them at about 11.5 px per frame. Three investigations on its dumps found why its
silhouettes filled most of the frame: scenery read as leaving ink held across frames where
nothing changed (the fireball arriving at the end marks every earlier frame of its path),
grown by the spread, the closing and the hole fill, and then never carved back, because the
scene took the sliding sky for a still camera plate and the carve only cuts 8 px deep there.

`promoteBackdrop` runs once the first silhouettes exist. Over frames 10 apart, every 5, it
scores each plane on the pixels at least 8 px from its cover and outside the drawings: a
pixel its step explains better than no motion by a code of luma, each hypothesis measured
from its own median change over the pair (the lighting), is a win, the reverse a loss. A
plane winning two thirds of the decided pixels and a fifth of everything it scored becomes
the backdrop, cover all ones, so the camera plate is empty and the drawings carve at any
depth. A lone backdrop's plate carries the per-frame lighting drift the camera plate had
(`buildRigidPlate` `drift`, rendered by `renderPlane` in proportion to the plane's alpha).

Controls in `tests/pixel-follow.test.ts` and `tests/pixel-rigid.test.ts`:

| rule removed | measured with it | without it |
| --- | --- | --- |
| the promotion | a sky blob held in the silhouettes carved 90%+ at depth, the character kept | not promoted |
| the median change per pair | painting promoted, 88.7% of scored pixels won | share 0.54, not promoted |
| the backdrop's drift | blob carved | blob kept (the painting darkens 18 codes) |
| the fifth scored | the still-sky forest stays a plane (12.1% won) | promoted from 63 decided pixels |

The last row is how the rule was found: with the ratio alone, the forest synthetic's still
sky tied nearly everywhere and the few pixels that decided were paint its cover missed.

On street-busy the painting wins 80.3% of the decided pixels and 62.3% of all it scored.
Variants harness, same evidence (reused from the dump), same options, totals over the shot:

| | painting over the camera plate | painting as the backdrop |
| --- | --- | --- |
| silhouette area | 97.2M | 81.3M |
| scenery inside the silhouettes (scene within 6 codes) | 10.06M | 8.03M |
| missed outside (scene over 20 codes off) | 8.11M | 6.86M |
| unknown outside | 2.99M | 0.06M |
| layers | 44 | 33 |

The first carve cuts more at every sampled frame (107k to 164k pixels at frame 8, 136k to
351k at frame 40). The sky is clean now; the forest canopy and the fog between the characters are still
held (the tree top at the left of frame 88).

**The backdrop is trimmed around its unlit median** (`buildRigidPlate` `median`, the default for
a lone backdrop). The plate took a plain mean, then kept samples within three spreads of it. In a
follow shot every drawing sweeps over the backdrop, and one the silhouettes miss (the archer at
frame 56, before the lone-move fix) drags the mean toward itself while its spread widens until the
trim keeps it. The median luma of each pixel's samples, with three median absolute deviations as
the tolerance, holds while under half of them show something else. The shot's lighting comes out
first: the drift of a plate trimmed around the mean is subtracted from every frame before the
median, since a pixel a drawing hid in the middle of the shot keeps an early and a late group of
samples, and a median picks one of them, differently from its neighbor.

| `tests/pixel-backdrop-plate.test.ts`, a narrow character over 6 of 30 frames | painting within 6 codes |
| --- | --- |
| held by the silhouettes, around the mean | 100% |
| missed by them, around the mean | 65.8% |
| missed by them, around the median | 100% |

Without the lighting taken out, `tests/pixel-follow.test.ts` carves 74% of its sky blob (it needs
over 90%). On street-busy's dumped silhouettes (`tests/pixel-backdrop-view.ts`), pixels outside
them over 20 codes off at frames 8, 40, 56 and 88 go from 94,963, 7,186, 141,379 and 66,786 to
74,256, 4,077, 129,946 and 46,424, and the silhouette pixels the scene explains, which a carve can
take, from 50k, 102k, 63k and 67k to 85k, 156k, 96k and 124k.

street-busy over the day, variants harness, totals over the shot:

| | painting over the camera plate | backdrop | + lone moves ignored | + median backdrop |
| --- | --- | --- | --- | --- |
| silhouette area | 97.2M | 81.3M | 85.8M | 73.8M |
| scenery inside | 10.06M | 8.03M | 9.53M | 7.23M |
| missed outside | 8.11M | 6.86M | 4.49M | 3.94M |
| unknown | 2.99M | 0.06M | 0.08M | 0.07M |
| layers | 44 | 33 | 30 | 24 |

Frame 88's tree top shrinks to a small patch and frame 56 holds the archer, bow and quiver
included. The fog low on the left and the forest between the characters are still held.

### A lone candidate motion is not a layer (`measureDrawingEvidence`, 2026-09-25)

The change test explained a pixel by any candidate motion the camera measurement found on the
pair. A redraw that roughly moves the drawing shows up as one: street-busy's archer raises the
bow 51 px between the drawings at pair 54, a three-block candidate, so the redraw recorded no
event at all (a bow pixel whose luma rose 20 codes carried none) and the archer was missing
from frame 56's silhouettes before any carve. With the scene's rigid layers given, only their
own steps now explain a change (`tests/pixel-evidence.test.ts`: a drawing redrawn 60 px away,
with that move as a candidate, is 0% inside its silhouette with every candidate and over 97%
with the rigid layers only).

Variants harness, totals over the shot, before and after:

| | street-busy before | after | cart-parallax before | after |
| --- | --- | --- | --- | --- |
| silhouette area | 81.3M | 85.8M | 129.0M | 146.1M |
| scenery inside (scene within 6 codes) | 8.03M | 9.53M | 3.19M | 3.15M |
| missed outside (over 20 codes off) | 6.86M | 4.49M | 18.4M | 10.9M |
| layers | 33 | 30 | 5 | 1 |

street-busy's frame 56 misses 35k pixels instead of 141k. market-pan has no candidate but the
camera's, and run 029 wrote the same 54 exports as run 028, byte for byte. cart-parallax's one
layer shows its real problem: no motion there persists over half the pairs, so no plane is
found and its silhouettes cover 55% to 80% of every frame either way.

### Held ink checked against the frame, and leaving scenery (2026-09-25)

On street-busy the forest and mountains stayed inside the silhouettes after the sliding
layer was extracted. Pixel histories (`tests/pixel-history.ts`) showed why: speed lines
fade in below the change threshold and vanish in one frame near the end, so their pixels
have a single change, and held ink took the line's value just before it as the value of
every frame back to the start (frame 40 shows sky at 60 codes, the event before-value is
37). `sceneSilhouettes` now takes the shot (`source`) and keeps arriving or leaving ink
only while the frame's own 3x3 range holds the value its bracket measured, within 12
codes (`holdTolerance`). The 3x3 range matters under a pan, where a held line shifts its
sampling phase; the synthetic cannot show it because closing repairs the few pixels, so
this is the check instead:

| market-pan, same evidence | missed | layers |
| --- | ---: | --- |
| no hold check | 260,897 | 34, 14 |
| hold check on the pixel alone | 322,467 | 34, 14 and 8 splinters |
| hold check on the 3x3 range (default) | 262,477 | 34, 14 |

Scenery a later effect or drawing covers is the other half, and it stays open. Pixel
history cannot tell it from a drawing that stands still from the first frame: both show
their own median until the change, neither boils. Measured with the same evidence:

| leaving ink rule | market-pan missed, layers | street-busy frame 40 silhouette |
| --- | --- | ---: |
| keep (default) | 262k, 34 and 14 | 1.47M px |
| drop when the change is 12 or more frames ahead | 343k, a third layer | 1.46M px |
| drop when the pixel never changed or its last change revealed scenery (`known`) | 381k, 35, 14 and 1 | |
| drop whenever the value is the scenery (`always`), with the hold check | 409k, 35, 14 and 1 | 611k px |

On street-busy `always` with the hold check clears the sky, mountains and upper forest
from the silhouettes, and the second sliding pass then sees the forest (861k covered and
250k undecided atlas pixels, against 486k and 1.06M). But the characters, redrawn on ones,
split into 134 layers, so no rule is the default yet. `tests/pixel-layers.test.ts` pins
both mechanisms: a mark that fades in and vanishes, and a flare sweeping over scenery
late in the shot (`known` clears it but for a 2 px band at its front, where the covered
lines continue just outside it and read as a boil).

### Layers recomposed, and grown where the scene cannot explain them (2026-09-25)

`src/pixel-cels.ts` turns each held drawing into one image: `assembleCel` mattes the layer
in every frame of its hold against the scene behind it, resamples it onto the world atlas
at the frame's sub-pixel camera position, and per pixel averages the frames that agree
with the median alpha. A drawing entering the frame edge is whole wherever most of its
hold showed it (the first frame alone showed under 90% of the synthetic character, the
hold 97%). `composeCels` puts the drawings back over the scene with the plate's cubic
kernel. The scene driver rebuilds every frame from the layers alone into
`pixel-rebuild-<shot>.mp4` (source, rebuilt, residual) and exports every held drawing as
16-bit straight-alpha `pixel-cel-<shot>-L<layer>-D<drawing>.png`, placed by
`pixel-cels-<shot>.json` on the same atlas as the plate, with the camera path: plate, cels
and camera recompose the shot.

Rebuilt from its layers, market-pan's drawing pixels and the scene around them:

| drawing image | drawings within 6 codes | within 12 | scene within 6 |
| --- | ---: | ---: | ---: |
| cut from each hold's first frame (flattered: that frame is exact) | 96.2% | 99.3% | 98.8% |
| mean over the hold, drawn back bilinearly | 93.8% | 98.3% | 98.9% |
| median-agreeing frames, cubic, with growth (default) | 96.0% | 98.6% | 99.0% |

The residual showed where the rest went: the red-coat man's coat below the belt was a
hole in his silhouette at frames 98 to 100. That part never changes between redraws: its
events are a few codes of shading (21 to 26), no ink, and after 94 the coat is its pixels'
median. `growSilhouettes` adds the pixels beside a silhouette that differ from the scene by
over 16 codes, flooding from its edge, within 24 px of it and only inside its closing by
48 px, then fills enclosed holes. At frame 104 it added 6.6k pixels, all of them character
(the coat's hem, a woman's legs, gaps between legs), and nothing on the scenery:

| growth bound (market-pan, same evidence) | missed | matched | drawings |
| --- | ---: | ---: | --- |
| none | 262,477 | 630,754 | 34, 14 |
| 24 px from the silhouette | 16,345 | 673,967 | 34, 14 |
| closing by 24 px | 73,344 | 721,597 | 34, 14 |
| 24 px and closing by 48 px (default) | 26,787 | 672,149 | 34, 14 |

The distance alone floods: in `tests/pixel-grow.test.ts` scenery beside where the character
stands later disagrees with a plate that remembers it too, and 1,835 pixels leak (the
closing keeps it under 150). A line stop was tried and changed nothing (71k against 73k).
Counting quiet changes (the few-code shading events) as ink instead grew the silhouettes by
49% into scenery and split the layers into 13, so it was dropped. The coat's upper part
stays out: the man stood there long enough that the plate is the coat. A plate taking the
dominant side of a split at its first-pass mean, instead of the trimmed mean, was tried for
that: where the walker hid the scenery afterwards the coat became the plate outright, growth
lost the synthetic coat (28% against 97%) and market-pan got worse (31,061 missed against
26,787), so the plate stays a trimmed mean.

### Rebuilt from the exported files alone (`tests/pixel-recompose.ts`, 2026-09-25)

What anyone reading the exports gets: `tests/pixel-recompose.ts <shot>` decodes only the
plate PNG and its drift, the plane PNGs and the cel PNGs with their two JSON files, rebuilds
every frame back to front and compares it with the source per class of pixel. On
market-pan (largest channel difference, codes):

| pixels | count | within 3 | within 6 | within 12 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| scene | 224.8M | 88.7% | 99.0% | 100.0% | 1.63 |
| inside a cel | 11.0M | 83.9% | 97.8% | 99.7% | 1.80 |
| a cel's antialiased edge | 715k | 66.2% | 88.4% | 97.1% | 3.22 |

548k pixels over 117 frames stay unknown, where a character stood for the whole shot. The
exports reproduce the pipeline's own rebuild (96.0% of drawing pixels within 6 codes), and
the weak class is the cels' edges. With every cel's color solved against its hold
(`solveCel`, below), the same exports score:

| pixels | within 3 | within 6 | within 12 | mean |
| --- | ---: | ---: | ---: | ---: |
| inside a cel | 85.8% | 98.2% | 99.8% | 1.67 |
| a cel's antialiased edge | 81.4% | 95.4% | 99.0% | 2.10 |

and the pipeline's own rebuild puts 96.7% of drawing pixels within 6 codes.

### Every frame of a hold, solved (`solveCel`, `releaseHeldScenery`, 2026-09-25)

**Cels solved over their hold.** `assembleCel` mattes each frame of a hold and averages the
frames on the atlas. `solveCel` then refines the cel by least squares (conjugate gradients)
so that `frame = warp(C) + (1 - warp(A)) * behind` holds in every frame of the hold at the
camera's sub-pixel phase, with the cubic warp `composeCels` renders with (the warp's adjoint,
the opposite shift, checked by a dot product test to 4 digits). On a compositor-model pan
(plate and cel resampled into each frame, `tests/pixel-cels.test.ts`), the cel's
antialiased edge recomposes within 2 codes on 77.0% of its pixels, against 41.6% from the
matte. Alpha stays the matte's: a drawing held in the world over a still plate only shows
`C - A * behind`, so the frames cannot tell alpha from color (letting alpha move improved it
from 0.119 to 0.107 but recomposed worse), and the remaining gap is the matte's alpha itself
(84% within 2 codes without the `[0, 255 * alpha]` bound on color). Three designs measured
the same floor from the other side: on a point-sampled synthetic the exact cel resampled to
each frame recomposes only 17 to 23% of edge pixels within 3 codes.

**Scenery held between the drawings.** market-pan's walking group encloses the wagon between
the walkers, and the plate had never seen those pixels: the group stood there, and the gaps
are inside the silhouette. A layer is what updates on its own redraws, so inside a hold's
silhouette a region that changed at neither redraw bounding the hold, carries scenery's
texture (a quarter of its pixels over 8 codes of gradient; a cel fill is flat) and is ringed
by the layer's own lines moving at the redraw (half its border or more) is released from
every frame of the hold, and the plate learns it. Pieces the release cuts off under the
silhouettes' minimum area go too. On a ring-shaped character walking over planks
(`tests/pixel-release.test.ts`) the enclosed middle goes from 100% inside the silhouettes to
6.8% and the flat fill stays 100%; without the texture test 79% of the fill goes, without the
change test all of it. The border rule and the splinter drop came from market-pan: released
without them, the shot fell apart into 71 layers (2 before) and the hooded figure's layer,
held from 48 to 79 with small redraws, was gone, its detailed body being both textured and
held. A striped figure that holds still beside the ring keeps 100% of its body with the rule
and 33% without.

A released region gives up a 2 px margin first: a cut through a hold's silhouette is none of
the drawing's own edges, and released up to the cut, market-pan's exported cel edges went
from a mean error of 1.95 codes to 2.76 (83.4% to 81.3% within 3 codes; runs 027 and 026).
With the margin: 2.55 and 82.2% (run 028), the scene unchanged at 99.0% within 6. The
rebuild cannot reward a release, since a cel that keeps the wagon rebuilds the frame as well
as one that does not; what it measures is what the cut costs.

**Scenery holds still through the redraws around it** (`window`, 2026-09-26, the owner's rule:
pixels that never move from the plate do not belong to the character layers). Released on one hold
at a time, the rule also took the standing girl's legs and specks of a coat at frames 98 to 100: a
patch of a drawing can sit still between two redraws. A held region now also has to hold through
the layer's redraws one hold either side of its own, and lines that moved at those redraws count
toward its ring. The wagon is still in the world (`tests/world-series-probe.ts`: its canopy holds
176 to 181 from frame 24 to 116, the wheel seen between the walkers 138 to 146 from 64 on), so it
passes. Replayed on the scene driver's dump (`DUMP=`, `tests/pixel-release-view.ts`):

| released pixels | frame 40 | frame 78 | frame 100 | shot |
| --- | --- | --- | --- | --- |
| one hold at a time | 3,747 | 10,151 | 4,938 | 180,142 |
| veto by the uncovered frames | 5 | 10,151 | 148 | 80,047 |
| a window of one hold | 2,108 | 7,907 | 1,218 | 143,377 |
| two holds | 1,138 | 6,148 | 993 | 163,952 |

At 40 and 78 the release is the wagon between the walkers, at 100 the snow between the girl's legs
and the coat; her legs and the coat stay. The veto kept regions whose pixels the frames show
otherwise where no silhouette covers them (`revealed`, now off). It stopped the girl and the specks,
but also the wagon at frame 40: a character that later stands still over it is outside every
silhouette, so the frames uncovering the wagon show the character. The window's cost is scenery
near an edge that walks fast: a ring walking 3 px a drawing keeps 29% of the middle it encloses
(`tests/pixel-release.test.ts`, 6.8% with no window). Exported cel edges: 82.5% within 3 codes,
mean 2.31 (run 034), between the veto's 83.0% and 2.01 and no veto's 82.2% and 2.55. Run 032's
cel L0-D13 holds the wagon's wheel and bed between the man in white and the man in red; run 034's
does not.

**The plate solved against every frame** (`tests/pixel-plate-solve.ts`): iterative
back-projection of every frame's residual onto the atlas moves market-pan's background from
89.17% to 90.02% of pixels within 3 codes (mean 1.605 to 1.568) in three rounds and stops
there: the averaged plate is already at the source's noise.

### What holds still against the whole plate (`carveStill`, 2026-09-26)

The owner's rule, taken literally: place every layer on the whole plate and compare frames, and a
pixel that shows what the shot shows at its world point, changing only while another layer passes
over it, is background. `src/pixel-still.ts` builds a plate of what each world point holds and carves
the silhouettes against it. The scene driver runs it after growth, then builds the plate, regrows the
silhouettes where that plate misses a frame beside them (the plate holds one value a point), and
builds the plate again. `STILL=0` skips it; follow shots skip it, since their camera holds drawings.

- **The held plate** (`heldPlate`). Per world point, the mean of its first stretch of 12 frames
  within 8 codes of luma and 10 of color, read bilinearly at the exact camera position: a nearest
  pixel read of a point that never changes is more than 12 codes off in 2.3% of samples 40 frames
  apart, bilinear in 0.1%. Scenery is seen before what walks over it. A stretch that starts after the
  point came into view and lasts until it leaves is an arrival, not a plate: the three men who walk
  in and stop at the end keep their layer. Stretches on luma alone let a drawing and the planks it
  left, the same luma in other colors, run together.
- **Consistency.** A frame that shows something else at a point counts against its plate only where
  no silhouette covers the point, since only another layer passing in front may change it. A pixel
  is trusted when its 3x3 patch matches the plate at its own point (center within 12 codes of luma
  and 10 of color, patch mean within 8) and that consistency is .95 or more.
- **Two floods** from the silhouettes' border, each on its own: through trusted pixels, and through
  pixels that do not show the plate but hold still 18 frames between two changes the shot sees
  (scenery the plate never saw, uncovered and covered again), unless the point shows the plate
  before and after the run (a drawing that stood there over the scenery: the man in white stands
  still from 41 to 67 over the wagon, longer than the canopy between the heads is ever seen, so no
  run length tells the two apart).
- **Islands.** Trusted pieces neither flood reaches go when their median share of frames showing
  the plate is .9 (the woman's back inside her moving arm). This share counts every frame, since
  silhouettes also bridge scenery between drawings.
- **What is left.** A piece under the silhouettes' minimum area goes when most of it shows the plate,
  and a layer of such pieces goes unless it lasts 12 frames: a moving part the carve cut free stays,
  a flicker does not.

Each rule is pinned in `tests/pixel-still.test.ts` (two synthetic pans, rendered soft as footage is:
point-sampled half-pixel frames make a 1 px seam read as a change at every pair), and each test fails
with its rule removed. `tests/pixel-still-view.ts` draws one frame's carve by the rule that took each
pixel.

Measured on the scene driver's market-pan dump with `tests/pixel-still-plate.ts`: pixels outside the
silhouettes the plate misses by more than 12 codes, over every frame, after the carve and after the
regrowth (133,535 and 2 layers before the carve).

| carve | after it | regrown | layers |
| --- | ---: | ---: | ---: |
| first port: 1 px shift, luma stretches, the span flood takes any run | 1,074,068 | 633,734 | |
| the same, plate trimmed around its medians | 821,367 | 518,825 | |
| matched at the pixel's own point (median plate) | 606,120 | 407,201 | |
| plus consistency .8 | 568,731 | 403,282 | |
| plus the span flood leaves what matches the plate | 404,965 | 303,009 | |
| plus every piece under 800 px kept | 265,046 | 168,065 | 1,022 |
| final: consistency .95, the rules above, mean plate | 343,445 | 204,102 | 7 |
| final, then `releaseHeldScenery` | | 248,151 | 53 |

The shift let a line re-traced one pixel over match, which the plate then shows where the frame has
it moved: the woman's lines, re-traced at every redraw from 80 to 109. The span flood taking runs whose
value is the plate carved the hooded figure's pose, held from the frame it came into view, around
the consistency test. Keeping every small piece made 1,022 layers, 871 of them under 3 frames long.
The median plate stopped mattering once the regrowth ran (199k mean, 195k median), so it went. The
release cut the carved layers into 53 and misses more, so after the still carve it runs only with
`RELEASE=1`.

End to end, run 034 (the release) against run 043 (the still carve):

| | 034 | 043 |
| --- | ---: | ---: |
| cels (layers) | 48 (2) | 54 (7) |
| scenery in the cels (`tests/pixel-cel-scenery.ts`, every layer) | 1,053,531 (30.7%) | 300,343 (11.4%) |
| strict scenery | 771,590 | 151,959 |
| character pixels | 2,381,423 | 2,333,710 |
| cel interior within 3 codes (`tests/pixel-recompose.ts`) | 86.1% | 88.9% |
| cel edge within 3 codes, mean | 82.5%, 2.31 | 80.4%, 2.17 |
| scene within 6 codes, pixels over 6 | 99.0%, 2,248,326 | 98.9%, 2,468,931 |
| unknown | 583,804 | 663,717 |

The group's cel for frames 50 to 52 held the woman, the girl, the wagon's canopy between the heads
and its bed behind the staff; it now holds the three walking men (`tests/cel-sheet.ts` puts two
runs' cels side by side). What stays wrong: the woman and the girl hold still for most of the shot,
so they are on the plate, and the man in white's cel has holes where the girl stands in front of
him. Scenery uncovered for good (a drawing that stood from the first frame, then left) is an
arrival to its pixels and stays with the layer. Five of the seven layers are specks of 5 by 5 to 32
by 59 pixels that last 12 frames or more. The run took 6 minutes.

**What a stopped layer's silhouettes lost** (`continueLayers`, run by `carveStill`). The ink evidence carries
nothing inside a flat drawing that stops, so from frame 98 the silhouettes lose the stopped red coat's lower
coat, 3,905 px open at the bottom; the plate then learned the coat there (3,337 plate points, 99.9% of their
samples from frames 98 to 116), which the owner saw as a brown blob behind the men at frame 70. A pixel
outside the input silhouettes stays in its layer when the frame before it was inside the carved silhouettes,
it continues the same held stretch (8 codes of luma, 10 of color), the carved silhouettes covered that stretch
12 frames, and it does not show the held plate; pieces under the minimum area go, and a closing by 4 px adds
the rim the last redraw left. Measured by a subagent on the dump, then end to end (run 044 against 043): the
blob falls to 78 plate points, 3,639 of the hole's 3,905 px are back in the coat's layer at frame 100, and the
final cel holds the whole coat; misses and layers unchanged (7 layers, review residual over 12 codes 201,802
against 201,998), unknown 470k against 498k. What did not work: the plate refusing samples from arrival
stretches (unknown doubled, 40,878 plate points lost, the coat not regrown since growth never enters an unknown
plate), and every arrival pixel put back in the silhouettes (2,666 layers: a walker uncovering the wagon for
good and a drawing that arrived and stopped look alike at one point). Covered by the carved silhouettes, not
the input ones, and run after the held plate's consistency: before it, the coat's own plate turns consistent
and the carve could take the walking coat. `tests/pixel-still.test.ts` pins it (a flat layer that stops),
failing with it off, with a covering run of 1 frame (111,642 px added elsewhere) and of 18 (763 of 1,440 kept).

**The plate samples what the carve gave up** (`buildLayerPlate`'s `clear`). The plate never samples within
3 px of a silhouette, to keep characters' antialiased edges out; the wagon wheel between the man in white,
the staff and the red coat is narrow, and 717 of its 761 points the carve took in some frame were only ever
within that margin, so the plate did not know them. The pixels `carveStill` took are verified background,
so the plates after it sample them beside the silhouettes too (never inside them). The wheel at frame 70,
as the owner's screenshot shows it (`tests/pixel-plate-region.ts` over a 3,696 px mask of it; plate known,
plate within 12 codes of the frame, still in a cel):

| run | known | right | in a cel |
| --- | ---: | ---: | ---: |
| 034, the release | 75.5% | 59.9% | 95.8% |
| 044, still carve and continuation | 56.5% | 33.8% | 50.7% |
| 045, plus `clear` | 79.6% | 52.9% | 52.4% |
| 046, plus the longest stretch | 81.5% | 60.3% | 34.0% |

In 045, 651 of the 987 wrong plate values at the wheel are the man in white's white robe: he stands on the
wheel from frame 20 to 43, so his robe is the first stretch held there, the plate, and the carve takes it while
he stands; the wheel shows from 44 on, inside the silhouettes every frame, so the consistency test cannot
object. Review residual over 12 codes 198,411 (201,802 in 044), unknown 243,929 (470,082).

**The plate is the longest stretch that is not an arrival**, not the first (`pick: 'first'` keeps the old
rule). The wheel holds 27 to 39 frames after the robe's 21, so it wins at 3,442 of its 3,696 points; the wrong
robe values fall to 176 (run 046). End to end against 043: scenery in the cels 300,343 (11.4%) to 292,615
(11.1%), character pixels 2,333,710 to 2,350,665, cel interior within 3 codes 88.9% to 89.4%, cel edge 80.4% to
80.3% (mean 2.17 to 2.14), scene 98.9% within 6 either way, recomposed pixels unknown 663,717 to 381,342.
`tests/pixel-still.test.ts` pins it: planks a drawing stood on first, for fewer frames, and another covers
again after 16, under the span flood's 18.

What it cannot do, and no rule of one point's history can: "a drawing stood here, then left scenery visible to
the end" and "scenery, then a drawing arrived and stayed" are the same history. The first rule sided with
what came first, the longest with what lasted; the wagon left of the red coat, seen only in frames 15 to 37
before he walks onto it for good, is known at 43.7% of a 5,500 px box under the first rule and 19.8% under the
longest. And 577 wheel points show the wheel from the robe's leaving to the end, which is arrival-shaped, so
the plate there is still the robe: 34% of the wheel stays in a cel at frame 70. Only motion separates the two
cases (which side of the change moved). A subagent's motion-voted rule reached 76.8% of the wheel carved at 70
and kept the hood and the robe in their layers, but its critic found 94% of its transition verdicts
undecided, the stopped men's region voted 70% scenery, and the result flipping at thresholds of .12 and .25;
that rule did not go into src. A later one did (the motion vote, below).

**A second shot, cart-parallax** (runs 047 and 048, with and without the still carve). The pipeline struggles
with it either way: the silhouettes cover 67% of every frame (the group in close-up while the camera pans),
and cel interiors rebuild within 3 codes at 47 to 49%. The still carve helps every class: cel interior 47.4% to
49.2%, cel edge 17.7% to 22.4%, scene 57.5% to 64.5% within 3 codes, review residual over 12 codes 13.7M to 11.1M;
it splits the one layer into 9 (14 cels to 23). Not a regression, and not a fix for what fails there first.

**The plate is the motion vote's** (`src/pixel-vote.ts`, on by default; `vote: false` keeps the longest stretch).
It is the regions subagent's final rule, ported whole. Points within 4 px of the union of the shot's silhouettes
vote, each with every held stretch. At a stretch's start and end, the shift (up to 10 px across, 2 up and down)
that explains 40% of the pixels changing by 12 codes within 10 px is the moving layer's motion, and textured
pixels behind and ahead of the point say which side moved. Read side by side (a pixel counts only when it held
still or moved, not both), it judges the edges of the stretch's value followed across up to 6 frames of other
values, so an arm swinging over a stopped body does not split it; read over both sides together, the stretch's
own edges. Stretches of 4-adjacent points that start and end within 3 frames, their means alike, form regions,
and on timing alone coarser ones decide what those leave undecided. A region with 5 votes or more is a layer
when 17% of them say so and 12.5% of its both-sides votes do; a stretch no region decides follows its own votes.
The plate is the first stretch that is no layer's in a region of revealed scenery, else the longest no layer's.
An arrival-shaped stretch is allowed only when its value showed earlier at the point, its own start was
revealed, or its region is scenery with at most 2% of its votes (either reading) saying layer. The consistency
counts a frame whose stretch is a layer's as covered, and the span flood leaves runs the vote calls a layer's.

Checked on the market-pan dump with `tests/pixel-vote-check.ts` (8-bit BGR cache): the carve is identical to the
subagent's in all 117 frames, on one thread (78 s) and on the pool (39 s, 12 threads), and `vote: false` is
identical to the carve before the port. The vote sees 364,675 stretches, 191,228 of them in layer regions; the
wheel at 70 is carved 86.4%, and 1.2% of the stopped men (25,309 px, strict) at 100. What each part does there, as
pixels kept against pixels carved relative to the full rule (`vote:` options on the port where it has one, the
subagent's saved ablations or lab copies of src otherwise):

| part removed | kept, carved by the rule | carved, kept by the rule |
| --- | ---: | ---: |
| the value chain (`chain: 0`) | 168,786 | 165,689 |
| its forward half (lab) | 102,953 | 123,168 |
| its backward half (lab) | 64,334 | 58,242 |
| 5 votes to decide a region (`minVotes: 1`) | 143,224 | 169,036 |
| the both-sides gate (`layerSides: 0`) | 193,945 | 10,273 |
| shelter in the consistency | 43,058 | 986 |
| the revealed pick (longest instead) | 34,369 | 68,772 |
| undecided stretches by their own votes (scenery instead) | 13,108 | 55,949 |
| the span flood's veto (lab) | 0 | 1,785,780 |

`tests/pixel-still.test.ts` pins each part: the critic's scene (R stands from the first frame, walks off, Q
covers its planks again), the robe over the wheel, an arm sweeping over a stopped drawing, a flat drawing
stopping over scenery the silhouettes bridged, the two halves of the value chain at one point, the points that
vote, and the region rules on given votes.

End to end (run 049 against 046, the longest stretch; `tests/pixel-plate-region.ts` at frame 70):

| | 046 | 049 |
| --- | ---: | ---: |
| wheel: plate within 12 codes of the frame / still in a cel | 60.3% / 34.0% | 78.7% / 12.0% |
| wagon left of the red coat, plate known | 19.8% | 75.7% |
| red-coat-colored plate points in the blob's box | | 33 (3,337 in 043) |
| review residual over 12 / over 20 codes | 198,469 / 53,405 | 141,695 / 25,681 |
| cel interior / cel edge within 3 codes | 89.4% / 80.3% | 86.2% / 80.6% |
| scene within 6 codes | 98.9% | 99.0% |
| recomposed pixels unknown | 381,342 | 889,027 |
| cels (layers) | 53 (6) | 56 (10) |

The hooded figure's cel for its hold, 48 to 79, is whole again (almost empty under 043 to 046). The vote keeps
the woman's upper body in her layer and her still legs on the plate, and the girl mostly on the plate in
pieces, whose outlines between the pieces are what the plate never samples: the unknown pixels. The scenery
score in the cels rises from 11.1% to 24.4%, mostly those held characters and the hood, which it counts as
scenery for holding still. Two ways to close the girl's gaps were measured and dropped: growth into pixels the
plate does not know (unknown 889k to 634k, but the wheel back to 66.0% right and 27.1% in a cel, since growth
also takes wheel points the first plate has not learned yet), and filling the plate's unknown points from the
held plate (unknown to 802k, the wheel unchanged, but 312 red-coat points back in the blob's box).

What is left of the wheel is after the camera stops: the men stand around it, the trusted pieces of it they
enclose show the plate in about half their frames, under the islands' .9, so its frame-70 run is carved 72.7% at
frame 90 and 0.0% at 100. Letting an enclosed piece go when half its points' plates are ones the vote found
uncovered carved it 0.4% at 100 and 23.1% at 110, and the stopped men 3.4% instead of 1.2%: dropped.
`tests/plate-crop.ts` puts runs' exported plates side by side over one frame's box.

### Controls (`tests/pixel-layers.test.ts`, each proven by removing its fix)

- Synthetic pan at 3.3 px/frame, a character redrawn on threes and walking 5 px per
  drawing, a static outlined prop: camera within 0.05 px, held pairs under 20 changed
  pixels, over 99.5% of the cel inside its silhouette with at most 1% beyond 2.5 px, no
  prop pixel in any drawing, drawings exactly `[0-2] [3-5] [6-8] [9-11] [12]`, uncovered
  plate within 12 codes. The line test and the measured-ink priority are each needed.
- The camera track: a sliding layer that wins the first pair is not the camera; a static
  layer missing on every third pair is one track.
- The carve: overshoot removed, an interior patch painted like the scenery kept (fails
  without the exterior connectivity), and with only the median a still drawing keeps its
  interior (fails without the line-art stop).
- The matte: mean alpha error under 0.06 on a supersampled edge; recomposition over the
  plate within 0.5 codes.
- Layer frames: 3% hold residue on a layer does not split it; 40% does (fails at 0.4%).

### Variants measured on market-pan

Proxy totals over all 117 frames: pixels outside the silhouettes that disagree with the
plate by over 20 codes (missed foreground or a contaminated plate), and silhouette pixels
matching a known plate within 6 codes (over-inclusion).

| variant | missed | matched |
| --- | ---: | ---: |
| ink grown 1 px, shared, no line test | 178,518 | 600,629 |
| ink grown 1 px, measured ink wins, line test 2 codes | 204,749 | 615,789 |
| no ink growth | 496,921 | 700,882 |
| ink required on both sides of the hold | 1,006,919 | 773,217 |
| silhouettes eroded 1 px | 289,858 | 684,406 |
| current, plus carve against the plate | 204,103 | 436,163 |

Ink growth is essential on real footage; the line test and measured-ink priority cost
under 15% recall and are what the synthetic controls need. Eroding cuts the character's
own antialiased edge, which is how the earlier pipeline got its halo, so it is off.
Redraw strengths (changed fraction of a layer's area) are 29% to 93% on redraws and at
most 2% on holds, except 5.0% while the group enters the frame edge; the weakest real
redraw is 7.7%, hence 6%.

### Revealed scenery, measured on market-pan (2026-09-25)

The small wagon's wheel entered the group's layer from frame 20 on. Per-pixel histories
(`tests/pixel-history.ts` on a dump) showed why: as the red-coat man walked away, the dark
spokes he uncovered read as arriving ink, and ink lent to grown neighbors (which carried
no values) could never be checked. What was tried:

| rule | missed | wheel at 70 | notes |
| --- | ---: | --- | --- |
| none (lent ink) | 217k | in | |
| value recurs outside the hold, 10 codes | 2,366k | gone | eats the walking man too |
| value recurs, 2 or 4 codes | 255k, 385k | in | thin lines vary with phase |
| bracket must match the local majority | 336k | in | the wheel's bracket is locally dominant |
| ink components under 12 px dropped | 346k | mostly gone | perforates the red coat |
| scenery median, both directions | 411k | gone | the static woman loses her outline |
| scenery median, arriving ink only (default) | 263k | gone | the wagon cover's top line stays at 40 |
| plus recurring scenery on leaving ink | 316k | gone | cover line gone, the woman splits into 3 layers |

A drawing passing over a pixel is a minority of its history, so the median is the
scenery there, while a drawing that stands still boils in place. The failure left is
scenery about to be covered by a drawing that stood still from the first frame: both are
their pixel's median and neither boils, so leaving ink stays unresolved by default.

### Current market-pan result

Before the still carve (run 034; see above for run 043): two layers, every drawing on the
animator's threes (unchanged by the scenery test, the hold check, plate drift and growth). The walking group: 34 drawings, 5 to 13 while it
enters from the frame edge, then every three frames through 107 to 109, then a final hold
to 116. The hooded figure on the wagon: 14 drawings, a hold over 48 to 79, then threes. No
splinter layers remain. The plate is observed over 97.0% of the atlas; it stays unknown
only where a character stood for the whole shot. Per frame the median is 4.9k edge pixels
unmixed by the matte, 2.5k carved and 1.0k grown. Rebuilt from the plate and one image per
held drawing, 96.0% of the drawing pixels land within 6 codes. The last full run took 15
minutes with four other runs sharing the CPU; alone it was 4.3 minutes before drift (a
fourth pass per plate) and growth (a third plate) were added.

### Known defects

- **Scenery about to be covered by a drawing still reads as ink** (the wagon cover's top
  line at frame 40, part of the doorway beside the hood). Revealed scenery is handled;
  see the table above for why the covered case is not.
- Parts of the woman at the left never change during the shot, so no redraw evidence
  exists for them; they behave as scenery, and her silhouette depends on closure from
  her animated parts.
- The same failure on street-busy, where the fast fireball sweeps over the mountain
  ridges. Since the painting became the backdrop (see follow shots above) the sky is
  clean, but the forest canopy and the fog between the characters are still held, and
  large held characters go missing: at frame 56 the archer is absent from the silhouettes
  before any carve.
- The closing still bridges the gap between the hood's staff and body.

## A reference made by hand (`tests/reference/`, 2026-09-26)

What the pipeline should produce on market-pan, decided pixel by pixel by hand rather than by
any rule it uses, for the owner to validate and the pipeline to be measured against. The owner
chose the granularity: **one layer per character**, each whole, with a new frame whenever any
part of it changes, over a plate that holds everything else. Timing cannot decide it: every
moving thing in the shot redraws on the same beat of threes.

**What moves, from the change map** (`tests/reference/motion.ts`: each frame read at its world
points at the camera's exact position, a point changed between two frames when any channel
moves over 10 codes). The whole left half of the world never changes: the townspeople at the
stalls, the crouching and kneeling ones, the stall-keepers are plate. Two places change:

| layer | where (world) | new drawings |
|---|---|---|
| woman (curly hair, armour, from behind) | 2005 to 2180 | her raised weapon on every three from 14; her body swaps between two idle drawings every 12 (20, 32, 44, 56, 68); lowers the weapon over 77 to 92 |
| girl (blond, white blouse) | 2120 to 2205 | the same idle swap; turns from about 80; alone at 107 and 110 |
| green haired man (white robe) | walks in behind the girl, ends behind the woman | threes, 14 to 101 |
| red robed man (curled staff) | walks in from the right, ends beside the girl | threes, 14 to 101 |
| armored man (grey plate, sword) | behind the red robed man | threes, 14 to 101 |
| hooded figure (in the big wagon's opening) | 3040 to 3270 | one drawing over 48 to 79, then threes to 116 |

Small changes along still edges, one pixel wide, are the camera's sub-pixel phase and not
drawings (the wagon opening shows them over 55 to 72).

**The plate** (`tests/reference/plate.ts`) is each world point's median over the frames where
nothing can stand over it: outside the walkers' sweep (the span between changed points in a
row over the drawings around the frame) and outside boxes held by hand around the figures that
never leave (`tests/reference/market-pan/zones.json`); a later pass swaps those boxes for the
silhouettes labelled on the key frames, each grown by how far its character can move between
two of them.

**The labels** are per key frame (12, then every 12 to 108, and 116), one byte a pixel: 1
scenery, then woman, girl, green, red, armored, hood. Each comes from
`tests/reference/segment.ts`: a grabCut then a watershed over a world box from seed boxes set
by eye on a grid (`tests/reference/grid.ts`), with the scenery seeded wherever the frame shows
the reference plate, and the pipeline's union silhouette only as a prior where the plate is
unknown (probable drawing, definite three pixels inside). Ink next to a drawing is the
drawing's. Every result is checked in sections of 100 world pixels at four times
(`tests/reference/review.ts`), which also flags scenery off the plate and drawing pixels on it.
Specs are `tests/reference/market-pan/frames/f<frame>.json`; the data (label maps, cuts, sheets,
the plate) is under `work/reference/market-pan/`, media and so not committed.
`tests/reference/sheet.ts` turns a frame's labels into the sheet the owner reviews (source,
labels, each layer cut out, scenery with what the plate does not know) and into a frame label
map a pipeline run can be scored against; `tests/reference/timing.ts` reads each label's new
drawings off the change map.

**The owner's own labels replace these, a character at a time** (`labeler/`, 2026-09-26). The
woman is done on frames 5 to 100; scoring reads a read-only snapshot of them,
`work/reference/market-pan/owner-2026-09-27/frames/`, never the labeller's live folder.
`tests/reference/score-masks.ts <truth frames> <layer> <candidate dir>` scores one layer's
masks per frame, each wrong pixel an edge disagreement where the truth changes within its 3x3
and gross otherwise: the truth moved a pixel is 95.2% IoU and 0 gross, so gross is the figure
to read. `tests/reference/score.ts` against the snapshot scores a pipeline run: run 053 has
72.5% of the woman in its layer L0, which is only 24.7% woman (it holds the whole group), and
27.5% on its plate (her legs and torso never change). Every layer in the shot pans at the
camera's speed: at 0.5 to 1.5 times it, pixels agree across frames only at 1.00 (94.6% of
comparisons, 43% at 0.95 and 1.05), so what holds still at the pan speed is the plate and every
held drawing together.

## Animated masks from object priors (2026-09-27)

A layer is a composited layer (its own transform, or its own redraws), not a character, and it
must hold no background: background carried in a moving layer slides with it when the layers
are interpolated. The animated mask of a frame is every pixel of any drawing that is ever
redrawn, its never changing parts included; the plate is everything else. Market-pan's masks
come from two pretrained object priors and the change map:

| stage | code | driver |
|---|---|---|
| anime segmenter (skytnt ISNet, onnxruntime on the GPU), gated by the change map | `src/pixel-segmenter.ts` | `tests/reference/novel-seg-infer.ts`, `novel-seg.ts` |
| SAM 2.1 video tracker prompted from the shot's redraws, cut to the colour edge | `src/pixel-track.ts` | `tests/reference/novel-wild.ts`, `tests/reference/sam/` |
| ensemble: both priors voted per world point and colour class, objects kept by the segmenter's character share | `src/pixel-ensemble.ts` | `tests/reference/ensemble-layer.ts` |
| framed step: mask pieces of the scenery's colour freed where the segmenter votes background (`FRAMED=1`) | `src/pixel-framed.ts` | the same |

`node --import tsx tests/reference/market-pan-masks.ts run` (under `work/bin/heavy`) makes
every candidate from the frames, the camera and the change map in a fresh folder, then compares
it with the committed ones; it reproduces them byte for byte, the GPU stages included, in about
15 minutes. `tests/reference/score-animated.ts <masks>` scores a candidate against the owner's
woman and the agent key frame labels:

| candidate | woman on the plate | over 5 px inside her | background she frames | scenery near, far | other figures | background all frame |
|---|---|---|---|---|---|---|
| run 053 (redraw ink) | 27.57% | 329,939 | 63.6% | 20,395, 5,731 | 91.44% | 57% |
| segmenter `novel/seg/w/h0s50` | 1.02% | 3 | 43.5% | 29,894, 10,159 | 98.95% | 63.4% |
| SAM `novel/wildcard/final-carve` | 0.93% | 327 | 33.6% | 6,682, 2,691 | 97.82% | 37.1% |
| ensemble with the framed step `framed/v/v20` | 1.05% | 3 | 38.3% | 14,061, 3,819 | 99.51% | 45.4% |

Not solved: background a figure frames (the gap between the woman's leg and her sword, wall
between a staff and an arm) stays in the mask 38 to 45% of the time, since both priors bridge
such gaps and colour alone confuses a pale wall with a grey armour fill.

**Rendered at 60 fps** (`tests/reference/render-60.ts`, `src/pixel-render60.ts`): each layer
moves along its own path, read between source frames with a cubic, and each drawing is held
(output frame k shows source frame floor(2k / 5)), so two drawings never mix. At every source
instant the render equals the rebuild of that frame. On street-busy, backdrop points no frame
shows as backdrop take the source frame moved with the backdrop.

## Review regional motion

```sh
npm run regions
npm run regions -- work/shots/cart-parallax --width 480
npm run regions -- work/shots/street-busy --no-video
npm run regions -- --workers 4
```

This separate experiment defaults to `work/shots/street-busy`. It measures local
motion, follows coarse spatial groups across frame pairs, and checks whether
their observed artwork is held, changed or unknown. These groups are not verified
layers or silhouettes, and the review is not an interpolated result.

Results reuse the existing `diagnostics/` directory: `regional-<scene>.json`
contains source hashes, analysis scales, group tracks and drawing-change evidence;
`regional-<scene>.mp4` shows an 8-bit source display on the left and coarse motion
families on the right. Family colors follow the smallest constituent region ID;
the original regions and their drawing events remain in the report. Unsupported cells remain
uncolored, with sparse gray crosses. The video keeps the source frame count and
clock, but H.264 preview compression is lossy: its left side is not a bit-exact
copy of the source PNG. `--no-video` refreshes the report only and leaves any older video untouched.
`regional-<scene>-run.json` must say `complete` and match the report's `runId`.
No command creates, clears or reorganizes result directories.

Recovered shots use the reference manifest's clock only when their frame hashes
match. Other PNG directories default to an explicitly labeled 24000/1001 fps
assumption; the programmatic `runRegionalScene` API accepts an explicit `fps`.

### Regional stages

1. Decode the complete trimmed shot into analysis-only BGR copies. The source
   files remain untouched; this experiment assumes one scene rather than finding
   cuts inside arbitrary videos.
2. Estimate forward and reverse Farneback motion with optional coarse pan
   initialization. Texture, round-trip and real-image patch support determine
   validity. A multiscale spatial noise floor prevents relative texture
   normalization from promoting grain alone to correspondence. This gate is
   conservative: weak fine artwork can also remain unknown. Rejected measurements
   stay unknown, not zero motion.
3. Pool that one field at 96, 48, 24, 12 and 8 analysis pixels. Mixed cells retain
   their spread and cannot claim one coherent displacement. At 640 analysis
   width, an 8-pixel cell covers 24 source pixels in a 1920-wide image.
4. Advect fine-cell support sites and group neighboring tracks by their overlapping
   whole-shot velocity histories. Coarse cells propose additional links across
   texture holes; they never override independent fine-cell motion. Collisions
   break continuity. A proposal needs at least four cells on four observed pairs;
   smaller fragments remain explicitly unassigned.
5. Group spatially disconnected regions by matching simultaneous velocity histories.
   Preserve their identities and cells; family membership does not fill missing
   support or merge drawing states. See the global grouping rules below.
6. Compare appearance after each original region's fitted translation. Previous support is
   transported independently of the current flow rejection, so a redraw cannot
   disappear from its own test. Grain, clipping and ambiguous registration are
   accounted for, but an appearance change may still be an occlusion or reveal.
7. Report exact change boundaries and complete held-run lengths. Unknowns censor
   runs. There is no forced on-twos/on-threes label, nor any timing-only regrouping
   of otherwise co-moving objects yet.
8. Separately propose bounded support completion for featureless holes and frame
   edges. Inferred cells remain separate from measured motion and never enter
   tracking, family grouping or drawing-event tests.

The browser-safe API is `src/regional.ts`; Node I/O stays in `src/regional-run.ts`.
`npm run build:regional` emits the shared JS/declaration bundle. The OpenCV editor
at `../opencv-js/editor` exposes **Whole-scene regional analysis** as a prefab with
separate scene, motion, pooling, tracking and timing nodes, image inspectors and a
timing timeline. The new **Motion-History Grouping** node sits between tracking
and timing; separate family-overlay and velocity-history inspectors expose the
new stage without replacing the original-region inspector. Timing still uses the
original regions. Existing saved graphs without the new node keep their old behavior.
Its committed generated snapshot keeps standalone editor builds
portable. After changing this core, run `npm run sync:cadence` in the editor and
commit the refreshed snapshot there; do not hand-edit the generated algorithm.

### Bounded support completion

`completeMotionSupport(sequence, families, options)` in
`src/motion-completion.ts` is a browser-safe support-association experiment. It does
not weaken the dense-flow validity gate. With the default 25-pixel flow window,
that gate requires a 17-analysis-pixel observed margin, plus the displacement's
support, so completely empty border cells are expected. Interior rejection can
also mean failed correspondence, not just missing texture.

- Preserve every original family cell. A sparse cell with no motion estimate is
  unknown, not automatically evidence of another layer. Mixed or contradictory
  motion still blocks completion.
- Initially associate coherent unassigned motion with a uniquely nearest original
  family within two cells, using the existing velocity tolerance. Both other
  families and incompatible unassigned motion must clear the spatial guard.
- Check up to two adjacent pairs in each direction at positions transported by
  that family's measured motion. A competing owner or contradictory motion
  vetoes inference. Motion association requires an independent matching pair;
  a held pose cannot hide a neighboring redraw contradiction. This is a local
  consistency check, not verified character tracking.
- Find bounded eight-neighbor paths from original measured seeds. Paths cannot
  cross competitors or cut diagonally through blocked corners. Newly associated
  or geometrically filled cells never restart the growth radius.
- Interior holes must lie in the convex hull of original same-family seeds
  within `maxHoleDistance` (default 6 cells), not just near a single seed. Border
  extension instead requires both original-seed path distance and distance to
  the actual edge within `maxBorderDistance` (default 6). Straight collinear rays
  are no longer required, so irregular gaps and corners can fill.
- Competing evidence must be farther than the candidate's original-seed path
  by more than `competitorClearance` (default 2 cells). All controls accept whole
  cell counts from 0 to 32. Zero hole/border distance disables that geometry
  path, not independent coherent-motion associations.
- After that bounded fill, `fillIsolated` (default true) plugs an empty interior
  cell if all four edge-sharing neighbors belong to the same completed family.
  A conflicting diagonal owner, informative unassigned motion, or transported
  raw contradiction still refuses it. This reads one frozen completed raster,
  not a growing flood fill, and never changes measured cells. The explicit
  enclosure can override the earlier distance/clearance limit; it does not
  override contradictory evidence. Setting `fillIsolated: false` disables it
  independently of the hole/border distance controls.
- `bridgeTemporal` (default true) first resolves compatible rejected motion
  against frozen initial spatial maps, then reruns the bounded spatial fill
  once. This repairs false barriers rejected by the local two-cell association
  radius or by missing local witnesses. All associations are collected before
  that rerun; the resulting geometry cannot endorse its own motion associations.
  Original seed-relative separation from other families and nearby raw
  contradictions still applies; scene donors do not waive that spatial guard.
  Newly associated cells still never restart the original-seed reach or hull.
  Finally, empty runs use the frozen updated spatial maps, not temporal repairs.
  Both searches follow agreeing support before and after, not just adjacent
  frames. The whole cell rectangle
  follows the original per-pair translations without snapping to the cell grid:
  subtract each previous pair's velocity, add each current pair's velocity.
  Partial edge cells use their actual size. Partially clipped footprints are
  traversable, but only whole, in-bounds footprints can count as donors.
  Unknown or offscreen samples never provide positive evidence. Every visible
  portion still participates in the contradiction checks.
  Motion associations require fitting coherent raw motion; empty-run repairs
  require no informative current motion. Both require clearance greater than
  `max(1, competitorClearance)` from other families or incompatible raw motion.
  Transported-center raw evidence within two pairs can still veto inference.
  Competing candidate families refuse rather than arbitrarily winning.
  Donors include isolated repairs but never temporal repairs. A long missing
  run needs actual spatial donors at both ends, not recursively repaired cells.
  Every intermediate footprint is checked; compatible unassigned flow is
  traversable but never a positive donor. Foreign support, incompatible or
  mixed motion, missing family motion and missing pair keys stop a search.
  A leading gap may instead use two distinct future full donors; a trailing
  gap requires two distinct past full donors. The unsupported side must reach
  the actual scene boundary through continuous motion history without a
  contradiction. It can leave the viewport, but then must stay outside until
  that boundary: re-entry is not an uninterrupted visibility endpoint.
  Missing keys do not count as endpoints; a clipped observation cannot replace
  either required full donor. This toggle is independent of spatial distances.
- New temporal proposals and geometry unlocked by their motion associations
  additionally audit the whole contiguous visible raw trajectory in both
  directions. Finding a donor does not stop this contradiction check. Raw
  vectors are checked even when they already carry the candidate family label;
  a held character labelled as background cannot hide a later observed redraw.
  Clipping no longer stops this veto scan: all still-visible portions and any
  later visible portions are checked. Missing/offscreen data establishes
  nothing. This is conservative:
  a later occlusion can veto an otherwise plausible earlier fill. It cannot
  distinguish objects whose measured motion remains identical throughout.
  Neither repair changes source pixels, motion, IDs or drawing timing.
- With both cleanup toggles enabled, one final nonrecursive pass closes an
  interior single-cell gap only when all eight neighbors in the completed
  raster agree. This can use temporal neighbors, but never another final
  enclosure. An empty cell becomes `isolatedCells`; a coherent matching raw
  vector becomes `motionCells` only if original seed-relative separation also
  passes. Both retain local and full-trajectory contradiction vetoes. Mixed or
  incompatible motion, a missing/foreign neighbor and frame-edge cells refuse.
  These final cells never enter donor maps, restart reach or trigger another
  spatial pass. Optional `enclosedCells` records this subset of motion/isolated
  cells explicitly, so audits can exclude them when reconstructing donors.
- With temporal repair enabled, one terminal border pass can extend its frozen
  temporal anchors through completed same-family support. Both path length from
  those anchors and viewport-edge distance are limited by `maxBorderDistance`.
  Only empty, no-vector cells can be added. Competing completed families and
  incompatible raw flow block paths and retain the clearance guard. Traversed
  unknown or coherent unassigned cells must pass local and whole-trajectory
  contradiction checks; coherent unassigned cells are never added by this pass.
  No diagonal corner cutting, repeated growth or donor feedback is allowed.
  The optional `terminalBorderCells` subset identifies these `borderCells` so
  audits can exclude them from earlier evidence. These are bounded geometric
  inferences near temporal support, not fully observed historical cell donors.
  Spatial-only reach from original measured seeds remains unchanged.
- With both cleanup toggles enabled, a last frozen-raster pass closes narrow
  pockets of at most four cells, wholly surrounded (including diagonals) by one
  completed family. It refuses components touching the viewport or containing
  competing boundary labels. Empty pockets must have opposite same-family
  cardinal support at every cell; broad 2x2 pockets and longer strips refuse.
  A coherent raw vector is only eligible as a singleton with matching motion.
  Every cell in its enclosing ring must be farther than
  `max(1, competitorClearance)` from a competing completed family or incompatible
  unassigned flow. This ring clearance is not measured-seed growth distance.
  All pocket cells retain local and whole-trajectory contradiction vetoes.
  Optional `pocketCells` marks a subset of `motionCells`/`isolatedCells`; these
  final additions cannot become donors, seeds, borders or support for another
  pocket. Empty pockets use the same topology-based clearance exception as
  isolated empty cells. This remains inferred support, not a pixel silhouette.

The Node report now includes `completion.frames`, with `measuredCells`,
`motionCells`, `holeCells`, `borderCells`, `isolatedCells` and `temporalCells` per
currently observed family, plus disjoint counts for measured, motion, holes,
border, isolated, temporal, blocked and unknown. The final
source frame has no outgoing pair and gains no invented completion. The existing
Node review video still shows measured support only. The editor prefab has
**one final output**. **Inspect Support Completion** exposes source, measured
families, completed families and provenance as separate full-size frame sockets.
Three editable two-input frame-layout nodes recombine them into the comparison
grid without resampling. Each socket can also be inspected alone. Legacy saved
combined inspectors remain readable. Raw support and the old review remain
inspectable nodes, not extra final outputs. Reopen the prefab to acquire
this topology; saved user-edited graphs are not silently rewired or deleted.
`completeMotionSupportSteps` yields null checkpoints while preparing frozen
spatial maps, collecting associations and rebuilding spatial maps, then final
completed frames during the temporal pass. The editor
checks cancellation at every yield. `completeMotionSupportFrames` filters out
checkpoints for callers that only want final frames. Slicing the input into
single pairs would discard the temporal checks and must not be used.

This is inferred coarse coverage, not recovered pixels or a certified silhouette.
An object with no measured evidence at all may be included incorrectly; an
already incorrect family assignment can propagate. Never use higher coverage as
proof of better ownership. The raw measurements, source artwork, family IDs and
drawing timing remain unchanged so the proposal can be inspected or discarded.

Replay the cached controls with `node --import tsx tests/regional-completion.ts`.
This writes only `diagnostics/regional-completion-check.json`: six distinct
scenes, plus a second market resolution, with baseline/default, distance and
clearance controls. The first implementation was rejected because it filled
only 0.01--0.85% of frame area and left most borders unsupported. Treating all
unassigned samples as foreign layers was the main mistake: 12,764 of 12,772
coherent unassigned market-320 cells match a nearest family's velocity. That
agreement is useful evidence, but does not by itself establish pixel ownership.

Pre-cleanup 2026-09-24 cached replay (six scenes; market also checked at 320 pixels):

| Scene | Added area, including motion association | Outermost-cell area covered |
| --- | --- | --- |
| market-pan, 320 | 40.76% | 74.30% |
| market-pan, 640 | 43.10% | 77.30% |
| cart-parallax | 8.65% | 16.76% |
| long-pan | 3.04% | 8.25% |
| s1-day-pan | 4.58% | 9.58% |
| s1-day-busy | 1.50% | 3.41% |
| street-busy | 1.24% | 3.51% |

These are coverage measurements, not silhouette scores. Original measured
cells, family membership and input data remain exact. The market-320 broad
central-character envelope gets only five motion associations, no geometry;
the right-carriage envelope gets 222 additions, 221 belonging to the existing
background family. The envelopes include scenery, so these are inspection
flags, not proven errors. The right character's existing assignment to the
background family remains unresolved; completion is not an identity fix. Exported source frames
30, 60 and 90 were visually compared against measured and completed support.
The moving group remains fragmented and the hooded carriage character already
belongs mostly to family 1 in the measured input. Background holes and border
strips improve, but those existing ownership errors are not repaired.
Camera-compensated source checks distinguish the static early stall figures
from the later hooded figure: the latter shifts relative to the wagon opening.
Completion can extend that incorrect upstream assignment. A motion family is
therefore still not an extracted compositing layer, even where coverage is full.
Pure completion took about 0.18s for market-320 and 1.30s for market-640.
The many-family day-busy case took about 7.57s for 55 pairs, excluding parsing,
flow, decode and rendering; this performance limitation is not hidden by the
fast market case. The current audit adds isolated-only, temporal-only and
both-disabled controls to the six parameter configurations, plus disabled
geometry, using independent hull/path/temporal guards and exact input hashes.

The earlier immediate-neighbor cleanup repaired 259 isolated cells and 345
temporal cells over the frozen market-320 shot, increasing inferred area from
40.76% to 41.33%. Every prior measured/motion/hole/border assignment retained its
exact baseline hash. The central-character envelope got no new repairs; the
right-carriage envelope got one isolated and one temporal cell at pair 87. Native-resolution
source inspection places both on the wooden wagon, not the hooded figure.
Exported pairs 3, 59 and 105 were reviewed; some broader unsupported patches
remain because footprints clip, adjacent support is missing, or evidence conflicts.
These are inferred support repairs, not a solution to character identity errors.

The earlier whole-scene repair fixed a second cause of the reported turret/sky
holes: coherent background-like cells were rejected by the two-cell local
association radius, then treated as barriers for surrounding empty cells.
The first-frame stall had a compatible cell but no raw witness within two pairs.
Frozen spatial donors now resolve both cases before one bounded spatial rerun.
Market-320 checks cover 15 reported stall/turret cells. Three transported turret
footprints stay fully supported through source frames 9--27; the formerly
unsupported frame-cell counts were 69, 69 and 65 respectively (overlapping
checks, not unique cell totals). This spans the reported output-frame dropout.
These frozen checks use FFmpeg BGR8 decoding and OpenCV resizing, not identical
browser color conversion. The browser export is separately inspected and tested
against its own decoded-video baseline; cached cell IDs are not a browser hash.

An initial broader prototype was rejected: it filled the desired holes but
extended background ownership onto the right character's robe. The final rule
retains original seed-relative separation and checks raw trajectories beyond
the nearest donor, even on same-labelled cells. Known bad proposals at
source 63/cell 514, 78/590 and 66/491 remain unknown. The central envelope stays
at five inferred cells. The right envelope adds 37 temporal cells versus the
spatial-only pass; source/provenance inspection at frames 81 and 89 places these
on wagon wood, canvas and masonry, not new robe associations. Side-by-side
browser crops against the disabled-repair control confirm this distinction.
Existing wrong measured character labels remain an upstream limitation, not
solved ownership.
Before clipped-history support, review of all browser source frames 0--27 found
a smaller top-left edge gap around source 22 (output 55), not the repaired turret dropout;
the gap was unresolved at that stage. Frozen-320 cells 0--6 and 40--41
have no raw vectors and lie 7--8 cells from original seeds, beyond border reach
6. Their forward footprints clip before reaching spatial donors: cells 0/40 at
23, 1/41 at 24, and the others at 25 after accumulated vertical motion of
-0.0765 analysis pixels. There is no measured motion conflict there, but full
footprint support is still missing. Do not infer full coverage from
the named regression samples or the clean first frame.

The terminal-enclosure update closes the two reproduced small turret gaps at
native source 20 (output 51), cells 123 and 242. Their raw motion already fits
the background, but neither has a later frozen donor before leaving the crop;
their final eight-neighbor rings are unanimous. At native 320 resolution the
new pass adds only four cells over the shot: motion cells 123/242 at source 20
and 122 at source 22, plus empty cell 405 at source 82. The broad central/right
envelopes remain at 5/260 additions and the three protected robe cells stay
unknown. Native 640 adds one motion cell at source 57/cell 237 instead. These
are decode/resolution-specific evidence, not identical browser cell maps.
The separately reported output-119 top-left gap has not been reproduced with
the cached 117-frame clip; it is not claimed fixed. The top-edge limitation
above was unaffected by that update: the final pass handles interior enclosures only.

The clipped-history/trailing-gap update addresses the reported source 20--33
top edge and the right-wall dropout after source 88. Tiny vertical drift used to
stop history searches at a partial footprint, hiding later full donors. A partly
visible footprint may now be traversed and checked for conflicts, but it cannot
count as a positive donor. Trailing gaps require two distinct full past donors
and an uninterrupted motion path to the scene boundary, symmetric to leading
gaps. Leaving and re-entering the viewport does not establish such a boundary.
The raw-trajectory contradiction veto checks every visible overlap, including
after clipping; seed-relative competitor separation is unchanged.

The browser range probe checks all source frames 20--33, frame 84, and 88--115
(43 frames, not 60fps output indices). Its top-left 36-cell region is fully
covered except for source 24 cells 0--5. The 50-cell right-wall region is fully
covered throughout 88--115 and at 84; previously 37 cells were unpainted at 84
and from 92 onward in the captured baseline samples. On the 13 frames with
before/after captures, measured labels remain exact, with no removed support or
owner flips; the checked central/right character regions have identical labels
and provenance. This is a bounded browser regression check, not whole-image
ownership ground truth. `editor/scripts/regional-completion-probe.mjs` in the
OpenCV repository reproduces it and writes its reports under `build-smoke/`.

The remaining source-24 top-edge cells have only one fully in-bounds native
donor; 19 otherwise supported observations clip a tiny top sliver. They remain
unknown rather than treating missing pixels as evidence. Native 320 cell 317 at
source 96 is also unresolved: it has only one full donor and fails the existing
competitor-clearance margin. Native 640 and browser measurements differ there.
The broader native central/right inspection envelopes increase from 5/260 to
38/328 inferred cells; inspected examples lie on stall/turret scenery, wagon
wood and canvas, not the character drawings. These aggregate envelopes are
inspection flags, not semantic scores. The protected robe cells stay unknown.

A separate cached cart-parallax spot check compares all 104 outgoing pairs:
1,095 added cells on 47 frames, with no removed support or owner flips. Source
103 has the largest increase (217 cells); the editor raster was visually checked
against source and previous support. Most additions are wagon, wall and floor
gaps, but cell 3177 also adds family 227 on the character's lower-right robe.
Its measured left/right/below neighbors are the same family, not a competing
floor family. Full frozen spatial donors at sources 100 and 99 support the
transported footprint; incomplete sources 102 and 101 are traversed, not donors.
No wrong ownership was demonstrated by this spot check. However,
the measured region already spans robe and ground, so this is not a recovered
object boundary. Character support is not globally unchanged; the exact
unchanged-character statement above is limited to the checked market regions.

The shared character family at source 84 is unchanged: it already exists in
the measured grouping. Completion does not invent this merge and cannot safely
undo it; the diagnostic camera-compensated drift experiment below is not enabled.

The previous whole-scene audit passed all seven frozen datasets (six distinct scenes,
market at two resolutions), nine configurations each, plus seven
geometry-disabled controls. Original inputs, measured labels and disabled-
temporal spatial baseline hashes remain exact. The schema-6 report records
the implementation and audit hashes, continuous turret checks, clipped-history
vetoes and leading/trailing donor guards.
Terminal metadata is checked against independently recomputed initial support,
excluded from all earlier evidence/donor maps, and checked against a frozen
eight-neighbor final ring. Envelope checks compare aggregate counts, not exact
membership or semantic correctness. Terminal motion uses spatial agreement and
temporal contradiction vetoes, not necessarily positive temporal donors.

Review also found a public-input edge case: a trailing endpoint could bypass an
invalid current family velocity. `infer()` now refuses nonfinite current `dx`
or `dy`, preserving measured cells. A targeted regression covers both axes with
`NaN`, positive infinity and negative infinity. Normal upstream grouping already
rejects these values; this was not a demonstrated footage failure.

The full schema-6 report and timings below are frozen at pre-guard commit
`ea5e96a`. Run `node --import tsx tests/regional-completion.ts --verify-finite-guard ea5e96a`
for the separate `diagnostics/regional-completion-finite-guard-check.json`
attestation. It requires exactly the one-line guard delta, checks finite original
and generated family velocities across all seven inputs (so the added rejection
cannot apply to any of the 63 configurations or seven geometry controls), and
compares seven default outputs byte-for-byte. It records both implementation
hashes and references the original full proof rather than relabelling that report
as a new exhaustive run. The current attestation passes all seven direct replays
and establishes that the guard cannot change the 70 previously audited runs.
A fresh ordinary audit on the guarded core supersedes this historical
attestation; the verifier deliberately requires the frozen pre-guard report.

| Scene | Inferred area | Completion time | Extra scene-supported motion cells | Temporal cells | Final enclosed motion/empty cells |
| --- | --- | --- | --- | --- | --- |
| market-pan, 320 | 48.95% | 0.46s | 201 | 5,308 | 0/25 |
| market-pan, 640 | 50.93% | 3.31s | 528 | 18,218 | 0/5 |
| cart-parallax | 9.58% | 13.93s | 37 | 2,242 | 0/1 |
| long-pan | 3.99% | 10.01s | 50 | 4,897 | 0/0 |
| s1-day-pan | 7.09% | 2.10s | 119 | 1,703 | 2/2 |
| s1-day-busy | 1.55% | 25.31s | 0 | 105 | 0/0 |
| street-busy | 1.95% | 11.92s | 0 | 2,468 | 0/0 |

These are inference coverage and synchronous kernel timings, not ownership
accuracy or full-pipeline throughput. Many-family shots remain expensive:
day-busy takes 25.31s for 55 pairs versus 8.22s with both cleanup passes
disabled, despite adding only 105 temporal cells and no new motion associations
or bounded geometry. The independent audit is slower again; its runtime is not
included in the table. No speedup is claimed for this change.

Previous clipped-history/trailing-gap browser comparison (now superseded):
`test/out/layers-market-pan/diagnostics/regional-completion-review.mp4`.
Top row: source / measured family support. Bottom row: completed support /
provenance (gray measured, purple associated motion, amber holes, teal borders,
pink isolated holes, blue temporal holes).
This is a 1920x1080, 293-frame, 60fps diagnostic of the 117-frame/24fps shot,
not interpolated footage. The companion JSON records the explicit render target,
source, timings and decoded pixel hash. The former two-output topology and its
`cce1e4bd...` video hash are historical, not the current algorithm's result.
`diagnostics/regional-completion-frames.png` shows the completed-support panel
from source frames 24, 84 and 92, top to bottom, extracted from this video. It
keeps the remaining top-edge gap and character-label problems visible.
The clipped-history/trailing-gap export took 11.69s initial analysis, 0.03s to
select the completion inspector and 7.78s to render with one worker before the
invalid-input guard. Decoded SHA-256:
`0b1f6322d72d63a0847783295dc1f364ca65d19a436b141416997f632c93beee`.
The final guarded editor build produced exactly the same 293 decoded frames
with the default four workers: 16.49s render after 11.58s initial analysis.
That four-worker export was the review video and JSON for that change. Four is the
editor default, including render API
calls that omit a worker count;
explicit Auto still chooses one worker for this whole-scene graph to reuse its
analysis cache. Four workers currently rebuild that cache separately, so this
default change is not a speedup for this graph. The benchmark records both the
960x540 individual-panel dimensions and the 1920x1080 merged output dimensions.
The older `17d387ef...` export predates clipped-history/trailing-gap support;
`cc4ef77b...` predates the terminal-enclosure pass.
Both repairs disabled exactly reproduce all 293 decoded frames of the previous
completion video (`c863558e135631e1ee47bc7b5aed64e3f88b47edd93cb9c52fa0f610e95e642d`;
11.76s analysis, 7.83s render). The earlier raw Review control reproduced
`56ba952a...` below. Validation: 214 Cadence tests, 175 editor tests, both
typechecks, editor lint and production build pass. Full browser smoke and regional
desktop/mobile smoke passed before the guard; the final full-shot hash check
passed after it. Generic smoke needed one fresh retry after a pointer-drag
seek timeout; no production change was required. These wall times include browser/encoding overhead;
they are not an isolated completion-kernel benchmark.

#### Terminal border gap and exact editor source (2026-09-24)

The reported late right-door gap reproduces on the saved editor asset
`test/media/5dcf6038-bf63-488a-9ded-3b50893bcd10-market-pan.mp4`, not the previously
tested `original/original.mp4`. Both contain 117 frames at 1920x1080, but the
saved asset is 24000/1001 fps and has different compression. Rejected motion
blocks differ even when the shot looks the same. Earlier right-wall coverage
claims apply only to the previous encode.

`diagnostics/regional-market-editor.json` captures the editor's exact software
decode and OpenCV resize path, with 117 analysis-frame hashes and runtime/source
fingerprints. Two fresh browser profiles reproduced identical analysis pixels,
grids, tracks and families; all 6,440 inspected cell labels at sources 110--116
matched the snapshot. Recreate it using the OpenCV repository's
`editor/scripts/regional-browser-snapshot.mjs`. This is test instrumentation, not
a new production debug API.

The new terminal border pass fills the last-column rows 0--11 at sources
112--115 in that snapshot, adding 24 no-vector cells per frame. Coherent
unassigned cell 317 stays unknown. The screenshot matches source 113/114 best;
those map to 60fps output frames 283--287. This is not the wholly unpainted last
source frame 116 (outputs 291--292), which still has no outgoing motion pair.
There is no source-frame fallback or invented last-pair evidence.

Removing only the new `terminalBorderCells` and their counts reproduces the
previous guarded output exactly across all 116 pairs in both market encodes.
The editor encode gains 1,273 cell-frames overall, including 364 in the bottom
border band. A source-overlay spot check of the bottom additions at 63, 66, 78
and 84 places them on crate planks, not characters
(`diagnostics/regional-border-bottom-review.png`). This is a visual spot check,
not a certified whole-image ownership result. This change completes coarse
support only; it does not extract silhouettes or fix upstream identity merges.

Run `node --import tsx tests/regional-completion.ts --defaults-only` for the
current independent audit. `diagnostics/regional-border-completion-check.json`
passes eight defaults, eight both-cleanups-disabled controls and eight
geometry-disabled controls across six distinct scenes (market also has a
second resolution and the exact editor encode). It checks terminal path bounds,
clearance, raw-vector exclusion and donor isolation, and compares every default
against `1fc282a` after removing only terminal border additions. Earlier support
and provenance match exactly; geometry-disabled outputs also match exactly.
The historical schema-6 parameter matrix is preserved, not relabelled as a run
of this implementation. Terminal paths may traverse final same-family enclosure
cells, but those cells cannot become temporal seeds or donors.

Exact central-envelope membership is unchanged in both market encodes. Broad
right-carriage envelopes gain 50 native and 72 editor cell-frames, with none
removed; the report includes every added membership for inspection. These boxes
include the right wall/door and are not character masks. Native protected robe
samples remain unknown. This audit establishes structural invariants, not
semantic ownership of every newly inferred cell.

Previous border-stage browser review (superseded below):
`diagnostics/regional-completion-review.mp4`, with the
same source/measured/completed/provenance layout. It now uses the actual saved
editor asset: 293 frames, 1920x1080 at 60fps. The companion JSON records the
source and settings. `diagnostics/regional-completion-frames.png` contains
completed-support panels at source 24, 84 and 114;
`diagnostics/regional-border-comparison.png` shows the exact source-114 edge
before/after. One-worker and default-four-worker exports have identical decoded
SHA-256 `e07bc1f08f05056b83eefcebce10ca784c91b6c4a1aed0013b0c50890aeb4d0c`.
Render times were 7.91s and 16.59s after 11.74s and 11.89s of initial analysis;
these include browser/encoding overhead, not only completion. The nine-frame
browser probe matches all 8,280 cell labels. Validation: 219 Cadence tests,
176 editor tests, both typechecks, editor lint/build and actual-asset regional
desktop/mobile smoke pass. Core `7a56865`, audit `e9bc18d`, editor `8e508c4`.

The exact source MP4, cached evidence snapshots and generated review files are
local untracked/ignored assets, not included in a code push. Keep these existing
files for tomorrow's replay. A fresh checkout needs those local assets restored
before the cached audit or exact-source browser checks can run.

**Remaining background holes (owner report, frame 293).**
The owner reports small residual gaps in Completed support after the border fix:

- `/home/banou/screenshots/2026-09/2026-09-24-05-24-04-imf0mn.png`:
  an isolated cell near the door arch apex and a gap at the crop's left edge.
- `/home/banou/screenshots/2026-09/2026-09-24-05-28-25-8byldl.png`:
  a narrow vertical group of missing cells on the turret/wall behind the roofs.

At the initial handoff these were recorded without a repair. Both screenshots
contain otherwise completed support, so they must not be confused with source
116's missing outgoing pair. The follow-up below resolves their cell locations
and records the tested change.

#### Narrow pocket follow-up

`tests/regional-remaining-holes.ts` reproduces the original refusal trace in
`diagnostics/regional-remaining-holes.json`. Screenshot matching places the door
apex at fine cell 317, the crop-left door gap at 515, and the turret strip at
444/484/524. Late source frames 110--115 are visually near-identical; the crops
cannot establish one exact source index. These are not the final no-pair frame.
All five footprints pass the original local and full-history contradiction
checks. The apex has matching coherent motion but fails original-seed-relative
clearance (seed distance 4, competitor distance 6, required extra clearance 2).
The turret is an enclosed three-cell no-vector strip, not a singleton.

The final narrow-pocket pass repairs 317 and 444/484/524 without changing any
earlier support categories, donors or measured motion. An initial candidate
checked competitor clearance only at the coherent center; the native control
491@66 caught it incorrectly promoting a robe cell to background. That candidate
was not published. The corrected rule checks every surrounding ring cell too,
preserving 491@66 and the other protected robe samples 514@63 and 590@78. A
synthetic ring-clearance regression now covers this failure, alongside narrow
versus broad components, size/edge/foreign-boundary limits, redraw vetoes,
disabled cleanup and no donor feedback. Core: `f8d45d0`.

Cell 515 deliberately remains unresolved: its connected unknown region reaches
the carriage character and borders two families. It has no eligible whole-cell
temporal donor, and both spatial and terminal-border clearances fail at equality.
Do not flood that component or let terminal-border cells certify new donors to
hide this residual gap. A future repair needs additional ownership evidence.

`node --import tsx tests/regional-completion.ts --pockets-only` writes the current
schema-8 audit to `diagnostics/regional-pocket-completion-check.json`. All 24
runs pass: defaults, both cleanups disabled, and geometry disabled on each of
eight cached datasets. Removing only `pocketCells` restores baseline `ea88759`
exactly, including all earlier ownership, provenance and counts. Prior schema-6
and schema-7 reports are preserved. Pocket inference remains independent of
hole/border distance controls, so geometry-disabled runs can still add pockets.
Audit commit: `1df67bb`.

Default additions are 41 cells in native market-320, 83 in market-640, 63 in
cart-parallax, 16 in long-pan, 17 in day-pan, zero in day-busy, four in street-busy,
and 156 in the exact editor encode (51 matching-motion and 105 empty cells).
Native character inspection envelopes have identical memberships. The editor's
broad envelopes add cell 645 at source 79 (stall planks) and cells 628/629 at
sources 103--111 (carriage step planks); source inspection is recorded in
`diagnostics/regional-pocket-ownership-review.png`. These boxes include scenery,
not just characters. This is limited visual review, not semantic ground truth
for all additions or validation of upstream family identity.

Current review: `diagnostics/regional-completion-review.mp4`, 293 frames at
1920x1080/60fps, same four-panel layout and exact saved editor source.
`diagnostics/regional-pocket-comparison.png` shows the reported areas before and
after; `diagnostics/regional-completion-frames.png` is refreshed at source
24/84/114. One-worker and default-four-worker exports match decoded SHA-256
`a81a250f224b7a121436e94d0c26638b39d089bfdf4bedc32b61c041f2f99dcc`.
Render times were 7.56s and 15.34s, after 11.50s and 11.59s initial analysis.
The browser probe matches all 8,280 inspected cell labels and preserves 23
critical baseline samples. Cadence's 225 tests, the editor's 177 tests, both
typechecks, editor lint/build and regional desktop/mobile smoke pass. Editor
commit: `b47d229`, completion cache version 8. The final source116 still has no
outgoing pair and is intentionally unpainted; this update does not change that.

### Global motion-history grouping

`groupMotionHistories(tracks, options)` in `src/motion-groups.ts` adds a separate
browser-safe stage after regional tracking. Local regions remain intact; a
motion family references their original IDs rather than replacing their identity.
This is an experimental translation grouping, not layer extraction or a matte.

**Current status (2026-09-24): proximity grouping rolled back.** The owner rejected
the visual result: individual characters still split across families and the
right-hand character is mostly assigned to the background. Default grouping is
again motion-only (`proximityWeight: 0`). The editor removes the retired control
and strips it from saved graphs, so old 0.25 values cannot silently reactivate it.
The code's explicit nonzero option remains only to reproduce the rejected research
experiments below. Diagnostic inspectors, source-backed HD review and cache fixes
are retained. This rollback is **not** a fix for character/background ownership:
the pre-proximity browser render already had the same background family
`[1,8,11,12,15]`, including most of the right-hand character. Stable membership and
lower switching counts were insufficient quality checks; future candidates must
also pass visual character ownership controls before replacing the baseline.

- Compare every pair of regional median-velocity histories at the same frame-pair
  indices, even when their support lies far apart in the image. Velocities can
  change freely over time; matching average speed is not enough.
- Defaults require at least four simultaneous observations and no vector
  disagreement greater than 0.75 analysis pixels per pair. The programmatic
  motion gates are `minimumOverlap` and `tolerance`. The tolerance is not a percentage
  or a source-pixel distance and is not enlarged using a region's spread.
- By default, rank compatible proposals by mean disagreement, overlap and IDs.
  The retained research-only `proximityWeight` option (default `0`, range `0..4`)
  adds a local preference when explicitly nonzero. Per shared frame, measure median nearest-cell
  distance in both directions and take the larger median; then take the median
  across frames. Distances use actual cell centers in fine-grid cell widths,
  not centroids or the nearest touching edge of a large background.
  The score is `meanError - tolerance * proximityWeight * max(0, 1 - distanceCells / 4)`.
  Only support within four cell widths gets a bonus; distant proposals retain
  their motion-only scores and remain eligible to merge. This radius limits the
  preference, **not** the matching distance. Break ties by mean disagreement,
  overlap and original IDs.
  Merge two families only if **every** cross-family region pair is compatible.
  A chain of pairwise matches cannot hide a contradiction or bridge insufficient
  shared evidence. This deterministic greedy procedure is not a globally optimal
  clustering solver.
- Keep unmatched regions as singletons. Family IDs use the smallest constituent
  region ID. Each observed family's cells are exactly the union of its currently
  observed constituents, with cell-count-weighted median displacement and a
  conservative spread. Missing observations remain missing, not zero motion.
- Retain all pair comparisons, including their overlap, mean/maximum disagreement,
  rejection reason, `distanceCells` and ranking `score`. Spatial distance is null
  for rejected pairs or when the preference is disabled; rejected scores are null.
  Compatible pairs can remain in separate families because
  another constituent blocks the merge. Original tracks and drawing timing are
  unchanged; neither appearance states nor unknown background areas are merged.

Tests cover shared acceleration/stops/reversal, different timing with equal mean
motion, opposed motion, a brief contradiction within a long hold, insufficient
overlap, transitive bridges, input-order determinism, exact support conservation,
nearby competing matches, unchanged remote ordering, broad-background footprints
and zero-weight equivalence.
The complete-link requirement deliberately leaves some temporal fragments separate.
One bad measured pair can also prevent a merge. Conversely, distinct objects that
share motion throughout their observed overlap can join a family. Flat sky is
still unsupported; zoom/rotation/parallax do not share one translation everywhere.
Matching medians does not bound every constituent cell's motion; family spread
can exceed the matching tolerance. The family median must not replace original
regional transforms or independently measured drawing timing.
Fewer families must not be treated as proof of correct scene ownership.
The local preference can change family membership, including background fragments;
it is not a guarantee of stable identities or semantic separation. It cannot join
fragments rejected by the motion gates, and it does not fill any support holes.

The Node report exposes this stage under `motionHistory`: `families` lists original
region membership, `frames` contains the supported observations, and `comparisons`
records every attempted regional pair. `tracks` and `timing` remain the original
regional data. The video footer describes families, not family-level drawing events.

#### Motion conflicts and redraws

`motionComparisonEvidence(tracks, motionHistory, timing?, page = 0)` exposes
eight raw motion-veto pairs per page, starting with the lowest mean disagreement.
Each row contains the original region/family IDs, tolerance, and every shared
pair's two measured vectors, disagreement, veto flag and appearance-event states.
Missing motion samples stay absent; unavailable appearance reports are `null`,
distinct from a measured `unknown`. The final source frame has no outgoing pair.
The editor's **Inspect Motion Conflicts** branch consumes this same browser-safe
helper after drawing timing. No pixels, motion estimates, grouping, or timing
decisions are changed by this diagnostic.

A periodic velocity disagreement may come from a redraw, rather than independent
layer placement. Conversely, two nearby independent characters can redraw at the
same times, and held character frames can share the background's pan. Therefore
coincident redraws or matching held-frame motion do not authorize a merge. The
appearance tests also use a supplied motion fit and coarse support: a changed
report alone does not prove the flow vector was wrong. Tests keep real one-frame
motion differences, same-cadence independent regions, gaps and unknowns explicit.

`node --import tsx tests/regional-switch-causes.ts` explicitly replays the rejected
0.25 experiment's bounded source-image probe for the frozen market snapshot. It writes only
`diagnostics/regional-switch-causes.json`, leaving production grouping and videos
untouched. It decodes 35 selected source frames with FFmpeg plus OpenCV INTER_AREA,
tests 30 pairs, and records source hashes, per-cell distributions, appearance
reports and exact merge blockers. The historical snapshot has no immutable source
hash; the probe therefore also recomputes and exactly matches all ten judged
fine-motion grids before associating the decoded source with frozen measurements.
It needs the same optional local snapshot as
the proximity replay. Region IDs and the upper-background control are manually
selected diagnostics, never production rules.

The 2026-09-24 probe found ten velocity-veto frames on the same three-frame phase.
The normal timing kernel reports a change on at least one implicated region on
eight frames. Direct current-support photometry reports changes on nine, but
bypasses the prior-ownership refusal and is weaker evidence. Frame 67 remains
inconclusive. The upper-background control is held on all 30 pairs. The coherent
flow shifts are therefore consistent with redraw deformation, not isolated grain
outliers; periodicity alone does not prove the explanation. Source frames 36--39
also visibly show the walking drawings changing between frames 37 and 38.

An exhaustive diagnostic partition of the nine manually selected regions, keeping
all compatibility gates and outside groups fixed, can only reduce the 88 remaining
transported-label switches to 79. Regions 4/6 additionally have just three shared
frames, below the four-frame minimum. More proximity tuning cannot solve this
case. The next algorithmic experiment must separate redraw evidence from placement
and test identity across short overlaps, with independent same-cadence characters
and real brief motion changes as negative controls. **No additional merges or
motion corrections were enabled by this probe.**

Historical pre-rollback visual evidence is `diagnostics/regional-conflict-review.mp4`: source
footage at left, the editor's raw-motion conflict timeline at right. This is a
diagnostic, not an improved interpolation or extraction. Browser region IDs differ
from the frozen FFmpeg IDs. The editor README contains the reproducible export
and composition commands. The ordinary review retained its exact prior decoded
hash after adding the inspector, so the existing background grouping is unchanged.

#### Camera-compensated drift diagnostic

`npx tsx tests/regional-drift.ts` writes
`diagnostics/regional-affine-drift-audit.json` using the seven frozen datasets.
It is diagnostic-only: production family IDs, completion and extraction remain
unchanged. It records input/core/probe hashes, camera models, original source-84
membership and split-only candidate partitions. OpenCV fitting uses the published
WASM package; no native-only motion engine is required.

Native market source 84 already joins central region 7 and right-carriage
regions 11/14 in family 1; family 9 similarly joins regions 9/12. Accumulating
small velocity differences exposes some of these matches, but raw drift also
splits a single zooming window in day-busy: regions 36/37 disagree by 2.954
analysis pixels over 29 pairs. Subtracting the fitted similarity camera motion
reduces that disagreement to 0.367 while retaining 2.163 pixels between market
regions 7/11. Predictions must use the actual measured cell centers, not the
advected historical track positions, and be removed before regional medians.

The conservative candidate requires at least 75% coherent-cell camera inliers,
32 inliers spanning half the image in both axes, and repeated directional drift
over at least eight contiguous reliable observations. It preserves the family
partitions of all five nonmarket scenes, but fragments market from 7 to 13
families at 320px and from 46 to 73 at 640px. Those extra splits are not validated
character identities. Full-affine fitting is a negative ablation, not an upgrade:
it also fragments day-busy. No candidate was promoted to the editor.

Any future refinement must split each existing family independently; changing
merge gates and rerunning greedy global grouping can introduce new cross-family
merges. Motion compensation alone does not settle redraw-induced motion versus
placement, or distinguish separate objects that really move together.

#### Proximity regression replay

`node --import tsx tests/regional-proximity.ts` replays grouping on seven existing
frozen track reports (six scenes, market at both 320px and 640px). It overwrites
only `test/out/layers-market-pan/diagnostics/regional-proximity-check.json` and
does not decode footage or replace previews. It requires the local baseline
reports; zero weight must reproduce their families and frame observations exactly.
The current default must also reproduce zero weight. The comparison deliberately
opts into the rejected 0.25 experiment to keep the historical failure reproducible.
The report records input/core/audit hashes, complete-link and support invariants,
grouping time, background-family membership changes and transported-label proxies.

The 2026-09-23 compact-prior check at weight 0.25 reduced the manually identified
320px market character proxy from 114 to 88 switches over 2,276 comparisons,
and dominant-family changes from nine to six. Six 640px snapshots introduced no
internal background-proxy switches. The 320px market did introduce 14 switches
over 34,438 background-proxy comparisons near a mixed character/background
fragment. Long-pan and cart background-family membership also changed, without
added temporal switches in this proxy. Those numbers did not establish correct
character ownership, and the owner rejected the visible result. This experiment
is not the current default or an accepted segmentation improvement.

These are coarse supported-cell transport measurements, not pixel correspondence
or semantic ground truth. The background proxy is the family containing the
largest original region. Character IDs apply only to that frozen FFmpeg decode,
which differs slightly from browser decoding. No production rule uses those IDs.
The earlier long-tail spatial penalty was rejected because it reordered distant
background proposals unnecessarily; the compact prior leaves their own scores
unchanged, but local matches can still indirectly change a family partition.

Rerun the same six local scenes and invariants with:

```sh
node --import tsx tests/regional-scenes.ts
# Faster report-only check, leaving existing videos untouched:
node --import tsx tests/regional-scenes.ts --no-video
```

This optional real-footage runner uses 640-pixel analysis and four workers. It
refreshes the market and battle videos by default and writes `regional-scenes.json`
beside the per-scene reports in the existing diagnostics directory. It verifies
source hashes/clock, original-region membership, exact support conservation,
complete-link compatibility and encoded video geometry/clock. Its counts are not
ownership accuracy. The summary's per-scene run IDs must match the current reports.

### Node workers

`regions` defaults to up to four Node worker threads, bounded by available CPU
parallelism and the source frame count. `--workers 0` runs inline; `--workers 1`
uses one real worker. Explicit counts accept 0 through 32, capped to the frame
count. More workers are not necessarily faster and each owns its own WASM memory.
The older `extract` command remains serial and does not accept this flag.

Osra exposes four ordinary jobs: decode, pair motion, pair drawing evidence, and
review rendering. Whole-scene tracking and timing aggregation remain ordered on
the main thread. The pool bounds read-ahead to the worker count, yields results in
source order, and transfers worker-produced image buffers. No mutable OpenCV Mats
cross threads. Dense fields are reduced to the existing grids/support statistics
inside each job instead of being retained for the whole shot. Browser inference
is unchanged.

Prefetched frames are checked against their captured source hashes before use,
and all sources are checked again before publishing a video or report. Worker
failures abort pending jobs and terminate the pool. The report's `execution`
section records the actual worker count and stage wall times; decode includes
worker startup, and render includes source verification and optional encoding.

### Worker verification (2026-09-23, before global grouping)

The full 100-frame street-busy analysis and review encode took **75.0 seconds**
with the previous serial runner and **28.1 seconds** with four workers, about
**2.7x faster**, on this Ryzen 7 9800X3D with Node 24. These are measured local
wall times, not a guarantee for other machines. Both used 640-pixel analysis and
the same 1920x1080 sources and 3840x1176 review output.

At 640-pixel analysis width, inline and four-worker execution match exactly on
all six recovered scenes: source hashes, analysis pixels, motion grids, tracks
and drawing evidence. The full street-busy review also has the same decoded
video SHA-256 as the pre-worker baseline. Tests compare inline, one-worker and
two-worker reports and video pixels, and exercise worker crashes, source changes,
ordered backpressure and cleanup. This is a performance change, not an improvement
to layer ownership or silhouettes. Those video-hash comparisons refer to the
original regional visualization; the new family visualization intentionally
changes the overlay, not source pixels.

### Regional review status

The latest 2026-09-23 review adds global grouping core `55f6911` to the unchanged
regional measurements from `8f1e26c`, including the independent and spatially
correlated grain controls. Both full `regional-street-busy.mp4` and
`regional-market-pan.mp4` were regenerated with family overlays and representative
frames inspected. These show source imagery plus diagnostics, not retimed footage.

The market shot finds substantial shared camera motion, but a single group can
still span architecture, carts and co-moving artwork. The battle shot fragments
trees and character outlines into many small groups, leaving flat interiors
unsupported. The hooded market character also fragments over time. None of these
regions should be promoted to exported alpha masks yet. Next work is improving
spatial/temporal ownership and using local drawing-change evidence to separate
co-moving content, not merely increasing the colored coverage.

All six recovered scenes were rerun with the same 640-pixel analysis width and
default parameters. All completed with source hashes matching the reference
24000/1001 clock. Only the two main scenes have new review videos; the other four
have report-only results in the same stable diagnostics directory.

| Scene | Frames | Motion groups | Assigned cell footprint | Valid flow pixels |
| --- | ---: | ---: | ---: | ---: |
| street-busy | 100 | 341 | 10.83% | 24.07% |
| market-pan | 117 | 88 | 39.56% | 31.70% |
| cart-parallax | 105 | 230 | 12.54% | 15.69% |
| long-pan | 169 | 472 | 8.80% | 11.14% |
| s1-day-pan | 43 | 110 | 4.25% | 9.82% |
| s1-day-busy | 56 | 359 | 23.29% | 34.98% |

Global grouping results on those same 640-pixel observations:

| Scene | Original regions | Motion families | Families with multiple regions |
| --- | ---: | ---: | ---: |
| street-busy | 341 | 276 | 56 |
| market-pan | 88 | 46 | 29 |
| cart-parallax | 230 | 190 | 30 |
| long-pan | 472 | 207 | 129 |
| s1-day-pan | 110 | 83 | 18 |
| s1-day-busy | 359 | 306 | 53 |

Every scene passes the source-hash/clock, membership partition, exact support and
complete-link checks. Both videos contain every original source frame at
24000/1001 fps. The market and battle reports' original `source`, `analysis`,
`motion`, `tracks`, `timing` and `grouping` sections retain their pre-change SHA-256
hashes. All 140 Cadence tests pass, including exact inline/threaded report and
decoded-video equality. No source pixels were changed by the grouping stage.

The editor snapshot and prefab were committed separately (`8639f69`, `b12df67`).
Its 108 tests, typechecking, production build and real-footage desktop/mobile
browser smoke pass. The smoke uses the default 320-pixel browser analysis, not
this table's 640 pixels, so its market count is 16 regions to 7 families. Set the
same analysis width when comparing results across runtimes.

The remaining fragmentation is substantial, especially in battle. Of 57,970
battle region pairs, 38,066 lack the required simultaneous observations and
19,395 disagree beyond tolerance. Complete-link consistency also blocks some
otherwise compatible proposals. The dominant market region already explained
150,614 cell observations; its family now explains 151,015, so a smaller total
group count does not imply a large gain in background coverage. Coverage is
unchanged. Across the six shots, family spread reaches 1.365 analysis pixels,
despite the 0.75-pixel bound on regional medians. These are not rigid-layer fits.

Percentages are averages over source pairs, not accuracy scores. An assigned
cell footprint includes the whole rough cell, not just its valid flow samples,
so its percentage can exceed valid-flow coverage. Group counts are not counts
of objects or animation layers.

The report separates unassigned tracklets and their cell observations from
persistent motion groups. Per-pair coverage is a coarse cell footprint, not
pixel-accurate ownership or a correctness score. Empty observations for absent
groups are reported as unobserved, not counted as visible groups.

This does not yet split objects by appearance-change timing when they share the
same motion. Tracking follows motion sites rather than verified character
identities, and can merge co-moving objects or fragment one object. A `changed`
event means observed appearance disagrees after translation; occlusion, reveal,
lighting or registration error can cause that disagreement. It is not yet a
certified animator redraw, and `unknown` must not be interpreted as a held drawing.

## Direct motion first pass

The editor's separate **Direct motion layers** prefab now preserves every
available candidate in its **Frame Velocity Groups** step. The existing
**Regional motion vectors** and **Whole-scene regional analysis** prefabs are
unchanged. The active browser-safe path exported by `cadence/regional` is:

```text
estimateVectorCandidates -> poolVectorCandidates -> refineVectorBorders -> groupFrameVectors
  -> trackFrameVectorIdentities -> completeFrameVectorSupport -> mergeFrameVectorFragments
```

`groupFrameVectors` groups each pair's supplied `(dx, dy)` candidates by velocity,
including mixed measurements, disconnected cells and singletons. Every member
must lie within the configurable radius of its motion group's componentwise median
(default 0.75 analysis pixels per pair). Merges recheck every original member,
so a chain of neighboring velocities cannot produce an unbounded group.
Grouping never changes source pixels, input vectors or measurement confidence.
Every candidate receives exactly one label; only a missing vector gets `-1`.

### Observed border checks

`refineVectorBorders(a, b, grid)` checks a narrow class of reflected-edge motion
errors before grouping. It returns a derived grid and explicit `corrections`;
the original grid, dense flow and source pixels are unchanged. Candidate coverage,
spread, accepted-pixel count and coherence remain the original measurement
diagnostics, not newly certified confidence in the replacement motion.

The reported output-frame 42/43/48 flashes correspond to source pairs 16/17/19
at 60 fps. Browser captures and an independent decode both found these small
edge groups **before** support completion; completion added no cells to them.
The false left-edge displacements align real source pixels substantially worse
than the dominant motion. Genuine right-edge character motion does not have the
same evidence, so a blanket border-group merge or minimum lifetime is unsafe.

- Build the ordinary coarse velocity groups with radius 0.75. The largest group
  needs at least twelve coherent interior witnesses to supply a reference motion.
- Check each eight-connected component of the other coarse velocity groups
  independently. A coherent interior witness protects its connected component,
  not a distant fragment that merely has similar velocity. Mixed cells can
  connect this protection but cannot establish an interior witness themselves.
  Witness footprints must stay two cells inside both images. Every geometrically
  interior cell is protected, even if its measurement is mixed. Disconnected
  support is only eligibility for a pixel check, not proof of separate objects.
- Compare a candidate and the reference on identical, genuinely observed BGR
  pixels, using bilinear sampling without reflected or extrapolated data. Test
  both the cell footprint and a centered context of radius 1.5 cell widths.
- The reference must preserve **all** candidate-visible footprint pixels. It
  cannot improve its score by moving the distinguishing part of an entering
  character out of frame. At least eight footprint pixels and 32 context pixels
  must be available.
- Both mean absolute and mean squared error must fall by at least 50% at both
  scales; absolute error must fall by at least 0.5 eight-bit codes. The winning
  footprint/context MAE must be at most 4/8 codes. These are conservative motion
  checks, not a general grain estimator or semantic ownership guarantee.
- If only the raw footprint's absolute cap fails, a fixed 5x5 binomial descriptor
  may resolve sharp-edge resampling error. Raw footprint relative gains and
  visibility retention, plus every raw context gate, must already pass. Filtered
  footprint/context must independently pass the same 4/8 caps and relative gains,
  with at least 8/32 observed descriptor centers. All active filter/bilinear taps
  stay inside both images; the reference cannot discard candidate-visible
  descriptor centers either. Filtering is separable Float32 with no padded taps
  or eight-bit rounding. It affects only analysis, never source/output artwork.
- Retain the original grid as explicit `refinement.originalCells` provenance,
  with the corrected indices. Group the original measurements, then transfer
  **only** verified cells into that grouping's dominant group. Keep all unrelated
  IDs, motion models and confidence unchanged. Empty groups may disappear but
  surviving IDs are not renumbered. A small vector replacement must not change
  global clustering seeds and split an unrelated actor or background cell.
- Recheck exact unchanged-cell IDs for both coarse and default subtle/proximity
  grouping. Each accepted correction must join group zero. A batch that cannot
  satisfy this rejects all its corrections. Custom tighter grouping radii retain
  an out-of-radius corrected candidate as a new singleton instead of violating
  their radius or moving unrelated candidates. Malformed provenance and repeated
  refinement are rejected; original grids use the unchanged grouping algorithm.

Ties, conflicting evidence, large residuals and insufficient support retain the
original vector. Corrections record the cell, original coarse motion ID, original
and replacement displacement, both score pairs and observed sample counts.
Descriptor-based corrections additionally expose `filterRadius: 2`,
`rawFootprint` and `rawContext`, retaining the original errors and visibility
counts rather than hiding the reduced descriptor support.
Interior-connected actors remain untouched, including single-pair drawing
changes. No temporal persistence requirement or constant scene speed is added.

The editor's **Verify border vectors** candidate option enables this stage;
disable it to inspect the unrefined control. Arrows and grouping consume the same
derived grid, while retained dense flow and correction records preserve the raw
evidence. The strict regional estimator and original vector prefab are unchanged.

This is explicitly an **upstream motion check**, not part of support filling.
Disabling either fill option cannot change candidate/group values or their cache.
The pre-fill grouping implementation was byte-identical through the original
filling change. That change added only a downstream completion
branch and switched the final display from raw groups/confidence to completed
support/provenance. Native browser captures at source 40/46/52 (output
101/117/131) reproduce the unwanted edge cells with filling disabled. Completion
adds no cells to those fragments. They share a velocity ID with real actor cells
elsewhere, which exposed the overly broad scope of the previous whole-mode
interior safeguard.

The exact browser source-52 input exposed another failure in the attempted
repair: correcting cell 760 and then globally reclustering also reassigned
untouched cells 480 (background) and 582 (actor). The partition guard correctly
refused that batch. Explicit original-grid provenance now avoids reclustering:
760 joins the original background, 480 stays group 0, and 582 stays group 2.
This decoder-specific case was not reproduced by the independent FFmpeg decode;
the editor's exact 320x180 BGR buffers are retained as
`diagnostics/vector-edge-browser-{052,053}.bgr` with hashes in the adjacent JSON.

Source 46's two clipped pot-outline cells expose a separate resampling issue:
even a local subpixel search cannot reduce raw reference MAE below 4 codes.
The reference still wins raw relative/context checks. The observed descriptor
checks the lower-frequency edge evidence without relaxing those checks; the
footprint has 24 raw sample centers but only 8 fully observed filtered centers.
Analytically box-sampled edge tests cover this fallback, together with genuine
one/two-pixel moving outlines, aliased periodic ties, and insufficient support.

Run `node --import tsx tests/vector-edge-flashes.ts` for the original diagnosis,
and `node --import tsx tests/vector-border-evidence.ts` for the observed-pixel
comparison. Both reuse files inside `diagnostics/`; neither publishes a movie.

`node --import tsx tests/vector-border-scenes.ts` independently verifies the
guarded refinement across all six source shots. The final 2026-09-24 audit covered
584 pairs: all **390,427 candidates** retained, **281 corrections**, and **zero
unintended ID, motion-model or confidence changes** in both coarse and default
refined grouping. Corrections by shot: street-busy 103, market-pan 12,
cart-parallax 20, long-pan 117, s1-day-pan 29, s1-day-busy 0. Counts describe motion
proposals, not pixel-accurate silhouettes. Current reports are `diagnostics/vector-border-scenes.json`
and `diagnostics/vector-border-evidence.json`, including source/code hashes.
This accepts 177 more corrections than the preceding component/descriptor run's
104, with none removed: those batches no longer have unrelated reclustering
side effects. Only the two market source-46 cells use the filtered descriptor;
the other 279 pass raw checks. Broader acceptance is explicit, not evidence of
perfect semantic ownership. Independent checks verify every unchanged ID and
model, correction-only transfers, frozen provenance and the final velocity radius.
Source-pair spotchecks of street-busy 33, long-pan 44, cart-parallax 66 and
s1-day-pan 18 found no substantive new foreground-motion loss. Street cell 598
still touches a tiny antialiased character fringe, so exact boundary ownership
is unproven. Group zero means dominant motion, not necessarily semantic
background: the day-pan close-up includes held hair/collar artwork moving with
the camera. These checks are not full-scene ground-truth segmentation.

The partition guard was necessary, not just a defensive assertion. The first
candidate produced 99 photometrically supported corrections, but could regroup
untouched weak remnants and, on street-busy pair 33, split twenty untouched cells
out of the dominant group. The previous guard rejected 45 of those corrections as
whole-pair batches. Preserving raw vector values alone did not prevent this harm;
the current implementation preserves the original assignments themselves.

On the exact uploaded market MP4, all six diagnosed left-edge cells on source
16/17/19 now join the pan. The entering right-side character cells are unchanged;
held/moving hooded-character controls and the approved proximity separation also
remain intact. Native market data additionally corrects source 47. Output frame
181 maps to source 72 and has a single completed group with no unknown cells in
the checked browser render; its reported extra layer was not reproduced.

### Motion And Proximity

**Separate subtle motion** is enabled by default (`splitSubtleMotion: true`).
The broad radius alone previously swallowed the hooded character's motion on
market-pan: at 320-pixel analysis width, pair 106's character cells differed
from the wall by 0.047-0.202 pixels while the wall's P90 variation was only
0.0053 pixels. All still fit inside the old 0.75-pixel group.

Refinement protects a tightly measured dominant motion inside each coarse group:

- At least 12 coherent measurements estimate a median velocity and radial scatter.
- The core radius is `max(0.03 * maxSide / 320, 4 * medianRadialResidual)`;
  at least 75% of coherent measurements must lie inside it, and it must be
  smaller than half the broad radius.
- Residual components need three coherent interior witnesses. Their complete
  cell footprints stay at least two cells inside both source and translated
  target bounds, and their median residual must reach twice the core radius.
- Qualified residuals regroup separately with the original broad radius.
  Border cells in a supported component remain included; mixed neighbors can
  attach without becoming evidence. Rejected splits retain the original group.

This is a same-frame support check, not a proximity-weighted identity tracker.
Disconnected supported regions can still share a velocity proposal. The interior
guard prevents observed reflected-border strips from creating false small-motion
groups, but is a heuristic, not a guarantee about the estimator's full footprint.
Tiny or edge-only subtle motions without enough witnesses may remain in their
coarse group. No vector is removed. Disable the checkbox or pass
`splitSubtleMotion: false` to reproduce the broad-radius control.

**Separate distant regions** is enabled by default (`splitDistantRegions: true`).
This postpass separates distant foreground islands sharing a velocity proposal,
without changing the largest existing group (ID 0), including its disconnected
pieces, holes, motion and color. ID 0 is the measured dominant group, not a
semantic background classifier; this protection can retain a large foreground
object on other shots.

- Coherent eight-connected components of at least three cells are spatial anchors.
- Anchors merge when their actual cell footprints are within **Foreground gap
  (cells)**, default four empty cell widths (`proximityGap: 4`, range 0-16).
  Bounding-box overlap alone is insufficient. Nearby supported anchors can chain
  into a larger region; mixed or tiny fragments cannot bridge them.
- Mixed measurements and tiny fragments attach to the nearest frozen island
  support, cell by cell. They never expand the support used for attachment.
  Without two supported islands, the original group stays intact.
- The largest island keeps its parent's ID. New child IDs append after all
  existing IDs, so other groups do not change colors. Each child carries its
  original `motionId` and inherits that motion's velocity, preserving the radius
  guarantee rather than refitting a possibly biased subset median.

No candidates are dropped and no unknown cells are filled. Disable the checkbox
or pass `splitDistantRegions: false` to inspect the approved velocity-only result.
The older subtle-motion audit drivers explicitly disable this separate postpass
to preserve their original control comparisons.

Velocity is recomputed independently at every pair. Easing, acceleration, stops
and direction reversals therefore do not require one constant scene velocity.
**Raw IDs/colors are frame-local, not tracked artwork identities.** The separate
identity pass below maps their colors across time without erasing support. Co-moving
nearby objects can share a group, mixed cells can have misleading medians, and rotation
or scaling is not described by one translation. This is not pixel segmentation
or recovered layer artwork, and does not fill cells without a measured vector.

Confidence codes are 0 missing, 1 mixed assignment and 2 coherent assignment.
There is no minimum size for candidate assignment, minimum history or temporal
ambiguity rejection. The subtle refinement has the separate evidence checks above.
The inspector reports candidate and grouped counts, which must match exactly.
Source, candidate arrows, groups and confidence remain four separate fullscreen
ports on the raw inspectors. The default final output now combines source/arrows
with completed support/provenance in one two-by-two layout. The last source
frame has no outgoing pair. The node cache version and saved graph migration
remove the previous experimental history controls and cached historical groups.

### Temporal display identities

`trackFrameVectorIdentities(groups, options)` associates the existing frame-local
groups across one scene. Its output is a separate `groupId -> trackId` map for
each pair, plus track summaries and dormant track IDs. It never changes raw
labels, vectors, confidence, completed support, or source pixels. Tracking uses
measured footprints, not completed areas, so hole-filling options cannot change
identity association.

- Group 0 keeps track 0. This preserves the approved dominant-motion background
  color; it is an explicit anchor assumption, not semantic background detection.
- Other groups match nearby previous footprints with a deterministic one-to-one
  maximum-weight assignment. Newly seen groups receive scene-local IDs in
  left-to-right order, not per-frame motion/size order.
- Each footprint is transported by the intervening dominant group's measured
  pan at every pair. Acceleration and reversals are allowed. Redraw flow is not
  extrapolated through a hold, and constant velocity is not an identity gate.
- `maxGap` defaults to 24 absent pairs (integer 0-120). An observation at pair 0
  can match again at pair 25. `matchRadius` defaults to 3 cells (range 0-16),
  setting the soft spatial matching neighborhood, not expanding any mask.
- On a held pair with only group 0, remembered foreground tracks stay dormant.
  Their colors return when separate measured regions reappear. This does not
  recover a separate foreground mask on held frames, split a merged observation,
  merge fragmented observations, or guarantee identity through an ambiguous
  crossing or complete occlusion. Such changes require separate evidence.

The editor's direct-motion prefab retains its raw inspectors and adds identity
tracking plus a tracked-support inspector for the final completed-color output.
The tracked inspector's stable-color switch permits the original frame-local
view of exactly the same support. Provenance and source panels do not change.

Identity-only verification (2026-09-25 local, before fragment refinement):

- `node --import tsx tests/vector-identity-scenes.ts` refreshes
  `diagnostics/vector-identity-scenes.json`. All 584 pairs across the six-shot
  suite retain the approved raw/refined grouping and completed-support hashes,
  including all 390,427 measured cells. Association is deterministic and
  one-to-one; dormant lists and track summaries are independently checked.
- Native market pairs 88-110 retain the left group's track 2 and the lone
  character's track 6 through on-3s holds, five absent pairs, a 49-to-8-cell
  detection shrink, and reversed local IDs at pair 109. IDs are scene/run-local:
  the separately encoded browser clip uses track 5 for the lone character.
- The browser checks source pairs 94, 100, 101, 103, 106, 107 and 109. Each checks
  1,036,800 rendered measured/completed support pixels, exact original-color
  output with tracking display disabled, source/provenance/background equality,
  and stable foreground reappearance with held-frame dormancy. Evidence reuses
  `diagnostics/vector-market-identity-browser.json` and its `*-identity-*.png`
  images; subject probes are test-only, never production inputs.
- All 381 Cadence tests and typecheck pass. One earlier full run under concurrent
  load hit the existing worker-pool test's fixed 30 ms startup wait; that test
  passed separately and the complete rerun passed without a code change.
- Editor validation passes 215 tests, typecheck, lint, build and the dedicated
  direct-motion desktop/mobile browser smoke. The refreshed
  `diagnostics/vector-market-review.mp4` has 293 frames at 1920x1080/60fps,
  source/vectors above and tracked completed support/provenance below. It is a
  repeated source-clock diagnostic, not an interpolated anime result. Decoded
  SHA-256: `084e7a0e8ad3869136981f8d8d44aa5d6cf9f2b59e2b99fe5e99f23d81844eb5`.
  This historical hash predates fragment refinement; the reusable movie path
  is overwritten by the latest verified pipeline. The encoded lower-left
  panels at output frames 236/251/258/266/273/288 are in
  `diagnostics/vector-identity-video-sheet.png`. The small separate fragment at
  source 115 remains a distinct measured group in this identity-only baseline,
  not a newly filled region. Fragment refinement below changes its derived
  completed membership, not that measurement.

These checks establish association of the observed regions, not semantic object
counts. Different motion fragments belonging to one character can still have
different tracks. Six-scene support conservation also does not prove identity
correctness in every other scene or across every occlusion.

### Transient fragment merging

`mergeFrameVectorFragments(groups, support, identities, options)` adds a derived
completed-support `trackLabels` map after identity tracking and completion. It
never modifies the original groups, vectors, confidence, support, provenance,
identity history or pixels. Every reassigned cell has an explicit merge record
with original/target group and track IDs, measured anchors, reason and run length.
This is inferred layer membership, not a claim that the measured vectors agree.

- Test original eight-connected foreground components, never an entire track
  alias. A remote component sharing the same group ID remains independent.
- A candidate's track must have a short consecutive observed run, default one
  pair (`maxRun`, range 1-4). It may recur on successive on-2s/on-3s drawing
  changes; its total observation count is not a lifetime rejection. Whole-scene
  lookahead protects every observation of a longer sustained run.
- Only one neighboring nonzero foreground owner may compete. The owner needs
  observations on at least two pairs. The original small/enclosed/temporal
  rules require at least four times the candidate's measured area; the larger
  corroborated-enclosure exception below requires twice its area instead.
  Dominant group 0 and unknown cells never supply or receive
  merged cells. Components touching the frame edge are protected.
- Partly enclosed candidates are limited to `maxCells`, default 5 (range 1-16).
  At least half the original unique boundary cells must have a measurement.
  Unknown neighbors abstain; they are not votes for another owner. The host
  needs at least twice as many measured boundary witnesses as dominant-background
  neighbors and contact on at least two cardinal sides. A mostly unmeasured
  boundary, diagonal-only/one-sided contact or a bare foreground majority at a
  parallax boundary is insufficient.
- When the host itself covers less than half the boundary, the additional
  unknown-neighbor allowance also needs motion consistency. Refuse if the host
  differs from dominant motion by more than the grouping tolerance while the
  fragment is more than twice as close to dominant motion as to its proposed
  host. This protects a stationary occluding actor beside a moving actor.
  Strong original partial/enclosed decisions retain their prior rules; motion
  disagreement alone is not a universal veto on an internal drawing change.
- Strongly enclosed candidates may reach four times that size limit, default
  20. They need no other measured boundary owner, host contact on all four
  cardinal sides, at least 75% of unique boundary cells and 90% of cardinal
  boundary edges. Small unmeasured gaps are uncertainty, not background votes.
- Larger partially enclosed components (over `maxCells`, at most four times
  that limit) need independent temporal corroboration. The original partial
  boundary, four-times-larger host, short-run and frame-edge checks still apply,
  and the motion-contradiction veto applies to every such temporal proposal.
  In each direction consider only the nearest three active observations of
  the same host track, within twelve source pairs. Project current cell centers
  using summed dominant motion; missing camera measurements, offscreen points
  or any unrelated foreground owner invalidate the entire witness. Only raw
  coherent host labels count, never completed support or prior merges.
- A bracketed temporal decision needs a past and future observation agreeing
  on at least 75% of the **same** current component cells. If both host and
  child are first observed on the current pair, an explicit `birth` exception
  permits two of the next three host observations instead. Two separate 75%
  overlaps with insufficient common support do not qualify. Merge records
  expose `reason: 'temporal'` and each original component's mode, exact witness
  frames, witness cells and common cells in current-frame coordinates.
- A separate corroborated-enclosure case permits components above four and up
  to eight times `maxCells` (default 21-40). Every child cell must have coherent
  original motion. The current measured host must be at least twice as large,
  cover at least 80% of the unique boundary and 90% of cardinal contacts, and
  touch all four sides. No cardinal contact may belong to dominant background;
  diagonal background contact may remain. Child-to-host motion distance must
  be within the grouping tolerance, and the original motion-contradiction veto
  still applies. Two raw witnesses must agree on at least 75% of the same cells
  under the unchanged window/projection rules. Prefer a bracketed pair; only
  this strongly enclosed larger case may use two earlier or two later witnesses
  with mode `enclosure`, without requiring track birth. No such exception is
  added to the original partial-fragment path.
- All decisions use frozen measured neighbors, not holes filled afterward.
  There are no merge chains. Same-ID inferred attachments follow only unanimous
  measured anchors in their completed component, and total displayed area may
  not exceed four times its measured area. Ambiguous bridges stay untouched.
  Temporal additions run after the established spatial decisions, cannot
  replace them, and cannot create merging chains with them or with each other.
  Larger corroborated enclosures run last and cannot veto or retarget either
  earlier pass.

The editor adds **Merge Transient Fragments** after completion; **Enabled** is
on by default. **Inspect Tracked Support** applies the inferred mapping only to
its completed panel. Its measured panel retains original tracked evidence, and
pink in the provenance panel marks reassignment separately from hole/edge fills.
Disable merging to recover the preceding tracked output exactly; disabling
stable colors still shows the original frame-local output. Existing saved
graphs are not silently rewired, so reopen the prefab for the new stage.

A real tiny animated part embedded in another foreground region can satisfy
these same tests. This bounded geometric rule cannot establish semantic or
pixel-perfect ownership. Persistent separate movement, ambiguous crossings and
larger partial fragments without qualifying temporal evidence remain unresolved.

The first guarded version still missed the four-cell head patch at market pair
82 (`389,390,428,429`). It required the host alone to cover half the entire
boundary: six host cells, three dominant cells and five unknown cells failed
that check (6/14), despite satisfying the 2:1 measured-owner margin. The updated
partial rule requires measured coverage (9/14), then applies the unchanged 2:1
owner margin and the motion-consistency guard. It does not use filled-in
neighbors as evidence. The eight-cell head patch at pair 79 remained above the
partial size cap in that version. It now qualifies through the explicit birth
case: raw host observations 85/88 agree on six of its eight cells. The eleven-cell
lower patch at pair 67 has bracketed evidence at pairs 61/70, with nine shared
cells. Nearest pairs 64/70 each cover nine cells, but share only seven; that
combination correctly fails instead of combining different cells into evidence.

Market pair 49's larger green body patch needs the corroborated-enclosure case:
22 measured cells versus a 61-cell host, with 25 of 30 unique boundary cells
and 24 of 26 cardinal contacts belonging to that host. The lone measured
background neighbor is diagonal. Its measured velocity is 0.605 analysis pixels
from the host (tolerance 0.75). Raw observations 52/55 share host support on 18
of those 22 current cells. Earlier witnesses cannot provide a valid bracket;
this is explicitly same-side enclosure evidence, not a claimed before/after
match. Source indices and coordinates are regression controls, never production
inputs.

The unguarded unknown-neighbor trial (309 cells) is rejected, not the current
acceptance baseline. It merged four cells at cart-parallax pair 27 from the
stationary right actor's forearm into the moving woman's layer. All four source
patches favored stationary motion (0.27-0.57 mean absolute 8-bit codes) over the
proposed host (10.49-14.88). The weak-coverage motion check explicitly protects
this case; a larger surrounding region alone cannot override that contradiction.

Verification (2026-09-25 local):

- `node --import tsx tests/vector-fragment-scenes.ts` recomputes all 584 pairs
  of the six-scene suite. It reuses `diagnostics/vector-fragment-scenes.json`
  and `diagnostics/vector-fragment-review.png`. Source, original/refined group,
  completed-support and identity hashes remain unchanged. The guarded pass
  makes 116 merges covering 362 originally measured cells: street-busy 55,
  market-pan 220, cart-parallax 15, long-pan 52, s1-day-pan 12, s1-day-busy 8.
  No inferred attachments change on this footage; unit tests cover that branch.
  Comparing every assignment with the preceding 340-cell result finds only
  market pair 49's 22 added cells, zero removed and zero retargeted. The other
  five scenes are unchanged. Canonical source/target group and track assignment
  hashes protect all 340 previous transfers, plus the older 305/297-cell baselines.
  The independent judge reconstructs temporal projections from raw maps, checks
  coherent host coverage and exact common cells, and rejects offscreen, foreign,
  missing-camera and ineligible witness observations. It independently verifies
  the enlarged enclosure's raw confidence, size ratio, boundary, cardinal
  contact and motion gates; pair 49's neighboring dominant cell 903 is unchanged.
  Cart 27
  cells 743/744/783/784 remain separate after the rejected unknown-neighbor trial.
  This is checked for this run, not a general additivity guarantee.
- Market pairs 76/79/82/85 merge 12/10/12/16 embedded cells into the left group;
  pair 82 also merges the four head cells above, and pair 115 merges the lone
  character's cell 589 into its enclosing host. Pairs 67/79 additionally have
  explicit temporal evidence for the larger eleven/eight-cell reported patches;
  the five-cell limit for unsupported partial merges remains unchanged.
  The independent eight-cell left actor at pair 109 and spatially separated
  groups at 94/103 remain unchanged. These coordinates are test controls, not
  production inputs.
- The initial partial-enclosure trial is **rejected**: long-pan pair 128
  attached nine background-region cells to the nearer tree. Five upper-strip
  cells had 9 host versus 7 dominant boundary neighbors; another four had 9
  versus 5. The upper strip's original pixels fit dominant motion at mean
  absolute error 1.419 versus 5.452 8-bit codes for the proposed trunk motion.
  The 2:1 boundary guard now refuses both components, with all nine original
  memberships protected. The report preserves the rejected trial hash, counts
  and per-cell photometric evidence instead of treating raw group-zero
  preservation as proof of semantic background ownership.
- All 437 Cadence tests and typecheck pass, including 56 focused fragment tests
  for enclosure, duration, competing owners, attachments, edge entry, contested
  parallax, witness-window limits, camera reversals, birth restrictions, common
  donor support and preservation of established spatial/temporal merges.
  Enlarged-enclosure negatives include independently moving actors despite full
  donor coverage, weak enclosure, mixed child confidence, area limits and missing
  corroboration. The original partial branch gains no same-side exception.
  Six-scene invariants and selected visual controls do not establish universal
  semantic ownership or pixel-perfect silhouettes.
- Editor validation passes 227 tests, typecheck, lint, build and the full
  dedicated desktop/mobile browser smoke. Source pairs 49/67/79/82/85/115 merge
  21/15/18/15/16/1 cells;
  pair 82 includes the four exact head cells plus eleven left-group cells in
  the separately encoded browser clip. Pair 67's lower patch adopts its pink
  host and pair 79's head adopts its purple host. Pair 49's body patch adopts
  its pink host, with 17 of 21 cells shared by raw witnesses 52/55. The separately
  encoded browser clip has no child cell 781, unlike the native source. Its
  exact before/after crop is `diagnostics/vector-fragment-body-comparison.png`.
  The earlier crops remain
  `diagnostics/vector-fragment-lower-comparison.png` and
  `diagnostics/vector-fragment-head-comparison.png`;
  independent/held controls 109/101 merge zero. Each compares 518,400 completed
  display pixels with original measurements, source bytes, coverage, opacity
  and all unlisted memberships preserved. The report is
  `diagnostics/vector-market-fragment-browser.json`, with paired original/merged
  PNGs using the same prefix and source-pair numbers.
- The refreshed `diagnostics/vector-market-review.mp4` has 293 frames at
  1920x1080/60fps, source/vectors above and derived completed support/provenance
  below. Decoded SHA-256:
  `ee8c7278ef573ee22944f9e8dd0103ee8105f38098ffce93edaebeebc6379cd2`.
  `diagnostics/vector-fragment-video-sheet.png` contains decoded lower-left
  panels at output frames 123/168/198/206/273/288. Visual checks confirm the
  requested parent colors and the independent left group at source 109.
  The six-scene review also
  checks the rejected long-pan 128 case remains unchanged and the largest
  remaining long-pan 112 merge lies inside its trunk. The extra temporal merge
  at long-pan 37 lies on the same left mid-depth tree/branch region, not the
  protected near/far boundary. Market 31 includes clothing, boots and nearby
  snow: its coarse support still does not establish a clean silhouette.
  This is a source-clock diagnostic, not interpolated anime or recovered pixels.

### Spatial support completion

`completeFrameVectorSupport(groups, options)` runs after the approved proximity
split. It adds a separate completed support map without changing any measured
labels, confidence, motion representatives, IDs or source pixels. It is geometric
inference, not proof of foreground/background ownership or recovered artwork.

- **Extend to edges** (`fillEdges: true`) runs first. Keep an established owner
  with at least **75% of the original measured cells** on that actual frame edge.
  If competing groups prevent that threshold from being met, choose the largest
  touching group by original measured cell count across the **entire frame**.
  All missing cells on that edge inherit the winner; measured minority cells
  keep their IDs. Tied or roughly half-covered edges can therefore close without
  allowing a globally larger, weak edge minority to displace a strong local
  majority. Unknown edge cells do not vote. Fallback size ignores confidence and
  inferred area; equal sizes use the lowest existing group ID. One measured
  anchor alone still qualifies, but an unrelated larger group cannot claim an
  edge it does not touch. There is no along-edge distance limit. A completely
  unmeasured edge uses only the bounded fallback below.
- The four edges read the same original map. Newly filled corners cannot qualify
  another edge. The original 75%-edge/bounded-fallback assignments are frozen
  first, including the old rule's unknown conflicting corners. New proposals
  fill only what remains unknown. If different proposed edge owners compete for
  such a corner, choose the larger using original measured sizes and lowest-ID
  ties. A formerly assigned corner or bounded edge cell keeps its owner. Neither
  measured cells nor previously inferred ownership is replaced.
- The existing bounded fallback is retained: cast perpendicular rays to the
  first measured cell, at most **Edge reach (cells)** inward (`edgeReach: 8`,
  integer 0-32; zero disables all edge filling). At least half the edge's rays
  must find an anchor, at least 90% must agree on one layer, and at least three
  winning anchors must be coherent. Positive reach bounds this fallback, not
  the extent of whole-edge closure.
- Only unknown prefixes of winning fallback rays may fill. The nearest competing raw
  label must be more than one cell farther away than the owner's raw support,
  using eight-neighbor distance. Measured cells cannot be crossed or relabeled.
  All fallback proposals use the same frozen raw map. Conflicting fallback
  proposals alone remain unknown; a qualifying new actual-edge proposal may
  resolve a still-unknown boundary cell.
- Winding border-connected pockets can lack a straight ray. They may fill as a
  whole when the entire **original** boundary has one owner, they touch an edge
  qualified for that owner, and every cell passes the original-support reach and
  competitor-clearance checks. This does not close over earlier inferred cells.
- **Fill enclosed holes** (`fillHoles: true`) runs after edge completion. Find
  eight-connected unknown components on that completed map. If a component
  touches no frame edge, fill it with the largest **touching** group, ranked by
  that group's original measured cell count across the entire frame. Boundary
  contact count, confidence and already inferred area do not affect this size.
  An unrelated larger group cannot claim a hole; equal sizes use the lowest
  existing group ID. Measured minority cells remain unchanged. A diagonal escape
  to the frame edge still prevents filling. The newly closed edges can therefore
  enclose previously open holes. Fully enclosed holes have no arbitrary area
  limit. Repeat the hole pass until no cells change, without rerunning edge votes
  or reassigning known labels.

The repeat-until-stable implementation uses an iterative loop rather than the
call stack. Every productive pass assigns previously unknown cells, so it must
terminate. Whole eight-connected components normally already reach that fixed
point in one productive pass: two unknown areas touching each other are part of
the same component. Repetition does not turn a frame-connected void into a valid
enclosed hole and is not a neighbor-by-neighbor growth rule.

Whole-edge closure is intentionally stronger than the old ray-majority rule.
Sparse same-owner anchors on all four sides can enclose and fill a large interior;
this is explicitly inferred support, never new motion evidence. The largest-group
rule resolves contested edges, corners and mixed-boundary enclosed holes, but
size is not proof of artwork
ownership: some unknown parts of smaller objects may inherit a larger neighbor.
No temporal filling or iterative edge propagation is used, and inferred holes
never become edge anchors.

The result exposes `labels`, per-cell `provenance` (0 unknown, 1 measured,
2 enclosed inference, 3 edge inference), per-layer `holeCells`/`borderCells` and
separate measured/hole/border/unknown counts. The raw `FrameVectorGroups` remains
available unchanged. A missing outgoing pair at the final source frame remains
missing; completion does not invent another motion observation.

The editor's **Complete Direct Support** node and **Inspect Direct Completion**
node expose source, measured support, completed support and provenance as four
independent fullscreen outputs. Raw inspectors remain available for comparison.
Open the **Direct motion layers** prefab again to obtain this new stage; existing
saved graphs are preserved rather than silently rewired.

`node --import tsx tests/vector-support-scenes.ts` reuses
`diagnostics/vector-support-scenes.json` for frozen-input checks across six
scenes and twenty saved market grids at 320/640 analysis widths. It independently
checks frozen edge ownership, post-edge component topology, original group sizes
and measured-cell distances, rather than trusting the completion output's
counters. All raw labels, confidence, velocities and observed pixels must remain
exact; every addition must have an existing ID and an independently justified
provenance. Disabled completion must be an exact no-op. Holes may use completed
edge boundaries, but changing hole settings cannot alter edge proposals,
measurements or grouping.

The final 2026-09-24 extension-only run checked 584 pairs in 96.40 seconds:
**390,427 measured cells unchanged**, 44,093 enclosed-hole additions, 76,296 edge
additions and 26,464 still unknown. Main totals use the same border-refined groups
as the editor; raw-group controls and approved fingerprints remain separate.
Report schema 8 compares against the immediately preceding **75%-edge plus
largest-touching-hole** rule on identical groups. It adds **33,760 cells** with
**zero removals, ownership changes or provenance changes** to prior assignments.
These checks cover both raw and border-refined branches. Every addition records
its exact cell, ID and provenance;
edge decisions record both local contact counts and whole-frame measured sizes.
Older `unanimous` and `legacy` controls remain separate.

| Scene | Measured | Enclosed | Edge | Unknown | Newly Filled |
| --- | ---: | ---: | ---: | ---: | ---: |
| street-busy | 57,417 | 11,651 | 6,826 | 15,186 | 10,662 |
| market-pan | 85,460 | 4,253 | 17,007 | 0 | 14 |
| cart-parallax | 52,730 | 6,839 | 32,335 | 3,776 | 4,699 |
| long-pan | 145,354 | 6,087 | 3,119 | 0 | 6,924 |
| s1-day-pan | 17,807 | 11,915 | 5,802 | 3,116 | 8,581 |
| s1-day-busy | 31,659 | 3,348 | 11,207 | 4,386 | 2,880 |

All pairs converge after at most one productive hole pass (579 have one, five
have none). Closing an ambiguous edge can enclose a much larger interior region;
the additions are geometric inference, not newly verified artwork ownership.
The earlier mixed-hole-only step added 8,825 cells and left market-pan with 14
unknown cells. This edge fallback closes those 14 with no market retargets.

The reported output-frame-65 bottom-right gap reproduces at native source 25:
`floor(65 / 60 * (24000 / 1001)) = 25`. Rounding source fps to 24 instead selects
26, which was already complete; native source 65 was also complete. Source 25's
right edge has 11/18 measured contacts in ID 0 (660 measured cells across the
frame), 5/18 in ID 1 (69), and 2/18 in ID 2 (12). No group reaches 75%, so the new
fallback selects ID 0. Four edge additions enclose two more hole cells, with no
previous labels retargeted. `diagnostics/vector-support-edge-review.png` shows
raw, previous, current and newly inferred support. Added cells cover right-edge
building, snow and crate regions, not the visible characters in that check.

**Rejected unrestricted edge override:** choosing global size even over an
existing 75%-majority edge owner produced 219 retargets and a visible error on
street-busy source 64. The scenery group had only 2/25 bottom-edge contacts but
286 measured cells overall; it displaced the actor group with 19/25 contacts
and 266 overall, including 12 interior cloak/quiver cells. Preserving strong
edge majorities repaired that case but still changed 71 perimeter inferences.
One was long-pan source 126 cell 918, on a snowy foreground tree base: over the
same 1,104 observed pixels, the prior foreground motion fit with MAE 0.457 versus
1.135 for the proposed scenery motion. The final extension-only rule preserves
all prior majority and bounded assignments, fixing both failures without losing
any added coverage. Street 64, long-pan 126 cell 918 and long-pan 130's 15 lower-edge
cells now retain their original IDs and provenance explicitly.
`diagnostics/vector-support-mixed-review.png` shows previous, rejected and final
results plus restored ownership. All three trials had identical coverage totals:
filled-cell counts alone missed the semantic regressions. Preservation avoids
those regressions; it does not prove pixel-accurate ownership of new fills.

Saved native 640px market pairs 0/20 still have 0/85 unknown cells; the remaining
85 connect to the frame edge. Saved pairs 94/103 have no unknown cells at either
320px or 640px. This is not a promise of zero unknowns or correct silhouettes at
every resolution.

Run `node --import tsx tests/vector-frame-scenes.ts` for the six-shot audit at
320-pixel analysis resolution and 8-pixel cells. It overwrites only
`test/out/layers-market-pan/diagnostics/vector-frame-scenes.json`, preserving the
other results. The 2026-09-24 run retained **390,427 / 390,427** candidates across
all six scenes, with unchanged missing cells and raw evidence, deterministic
outputs and all members inside the radius. Easing/reversal controls pass too.
Native market-pan retains **85,460 / 85,460**, versus 35,826 under the rejected
history filter. These velocity-only controls disable spatial separation. With
subtle refinement disabled, across its 116 pairs, 89 have
one group, 23 have two, and four have three. With the final guarded refinement,
80 have one, 11 have two, 19 have three, and six have four. The full six-scene
rerun preserves all 390,427 candidates and finishes in 82.74 seconds locally.
This is 100% candidate retention, not 100% frame coverage or ownership accuracy.
Other shots retain many small outlier groups; these must not be reported
as a scene's number of artwork layers. The driver runs inline, not as a worker
scaling benchmark.

Run `node --import tsx tests/vector-proximity-scenes.ts` for the separate spatial
on/off regression. It reuses `diagnostics/vector-proximity-scenes.json` and checks
the same six scenes, plus saved actor grids at 320 and 640 analysis widths. The
2026-09-24 run retains **390,427 / 390,427** candidates across **584 pairs**, with
exactly unchanged dominant-group cells, IDs, velocities and confidence on every
pair. No group crosses its original motion family. Native market-pan relabels
288 foreground candidates, with group-count histogram 80/5/23/6/2 pairs having
1/2/3/4/5 groups respectively. These are conservation checks, not segmentation
ground truth for all six scenes.

At source pairs 94/103, supported left/right actor regions separate at both
widths, and nearby actor fragments remain joined. At width 640, pair 94 also has
a tiny three-singleton motion family spanning both actors; without two supported
anchors it intentionally remains shared and is reported as unresolved. This
postpass cannot recover object identity from arbitrary isolated noisy vectors.

Run `node --import tsx tests/vector-character-motion.ts` for the focused market
controls at 320 and 640 analysis pixels. It reuses
`diagnostics/vector-character-motion.json` and compares explicit disabled
baseline results against refinement, preserving source/code hashes and raw
grids. Diagnostic rectangles are test controls only, never algorithm inputs.
At 320, all 20 available character-box cells separate on moving pairs
94/100/103/106; neighboring held pairs 95/101/104/107 remain one group. Wall and
door controls remain unchanged. Head and torso have differing vectors during
drawing changes, so demanding a compact secondary rigid-motion peak failed this
case and was not used. The change does not recover a silhouette or persistent
character identity. Two higher-resolution cells near the raised hand and canvas
crease still join the moving group; possible flow leakage there remains unresolved
and must not be presented as correct artwork ownership.
Early pairs 0/20 preserve the exact disabled-baseline partition at both widths.
The initial unguarded refinement produced false strips at the left edge and a
weak interior patch; the interior-witness and strength checks were added before
publishing the final video. Unit controls cover border-only errors, valid motion
reaching the edge, translated footprints and weak interior witnesses surrounded
by large border errors.

The editor's exact market upload is a different encode from the native shot, so
counts differ. Its current full diagnostic movie is
`test/out/layers-market-pan/diagnostics/vector-market-review.mp4`: source/candidate
arrows above completed support/provenance, 1920x1080 at 60fps. This repeats source-clock
diagnostics; it is not interpolated anime. The editor's
`scripts/vector-layers-smoke.mjs` checks visible candidate conservation, easing
semantics, fullscreen ports, desktop/mobile layout, final-frame behavior and
the default four workers before replacing that movie. Its focused PNG checks
decode the actual overlay colors, rather than trusting a group count: browser
frames 100/106 separate 20/20 available character-box cells from the wall group;
held frames 101/107 separate 0/20, and the wall controls remain unanimous.
Early frames 0/20 retain one group instead of promoting border/noise patches.

The proximity on/off browser checks additionally cover source frames 94 and 103:
the left actor group and lone character previously shared ID 1; with proximity
enabled they receive IDs 1 and 2. All 339,552 and 354,816 dominant-background
display pixels respectively are byte-identical. Source, candidate-vector and
confidence panels are also byte-identical across the toggle. Stable before/after
sheets are `diagnostics/vector-market-proximity-{094,103}-{off,on}.png`; the
measured report is `diagnostics/vector-market-proximity-browser.json`.

The completion on/off browser checks cover source 0/20/94/103. Their measured
pixel counts are 393,408 / 416,736 / 402,912 / 407,232, all byte-identical across
the toggle; source and measured-support panels are also byte-identical. The
completed map has no unknown cells on 0/20/94/103. On 94/103 it adds 130/122 enclosed
cells and 83/84 edge cells respectively; the preceding rule left 111/94 unknown.
Every completed cell decodes to an existing ID and an explicit
measured/enclosed/edge provenance.
The browser also reconstructs all four edge-owner sets from raw PNG pixels and
checks 75%-majority ownership plus size-ranked proposals for contested edges and
corners. A pinned approved baseline (editor commit `043d5c2`, test-only fixture)
receives PNG-decoded raw labels and confidence, not the new completion labels;
every previously assigned baseline cell must remain exact. New proposals apply
only to its unknown cells. It then reconstructs post-edge unknown components and
checks largest-touching ownership against original measured sizes, including
lowest-ID ties; frame-connected components must remain unknown.
Both fill controls off reproduce raw support exactly. The full-size independent
completion ports and desktop/mobile layouts pass the browser check.
Additional controls cover source 25/26/65. Source 25 must expose at least three
measured right-edge groups and close the bottom-right gap. Its actual browser
edge has contacts 12/4/2 for IDs 0/1/2, with whole-frame sizes 662/67/12. It has
743 measured, 17 enclosed and 160 edge cells, zero unknown; all 422,208 measured
display pixels stay identical. The approved baseline left five unknown cells
(15 enclosed and 157 edge); all 915 previously assigned cells keep their IDs.
The other six tested frames are identical to their complete baseline maps.
Sources 26/65 also have zero unknown and preserve
428,256/423,936 measured pixels. They are single-group controls, not reproductions
of the contested-edge case. The browser upload and native PNG shot are different
encodes, so exact counts differ.
Current sheets use `diagnostics/vector-market-support-{000,020,025,026,065,094,103}.png`,
and `diagnostics/vector-market-support-browser.json` holds the decoded evidence.

The border verification on/off browser checks cover source
16/17/19/40/46/52/72/100/106. They decode the actual PNG cell colors, check every
unchanged-cell ID exactly, and preserve source/confidence pixels plus candidate coverage.
Source 16/19 retain all 37/61 entering-character control cells respectively while
the original six false left-edge cells join the pan. The newer reported flashes
at output 101/117/131 correspond to source 40/46/52: cells 280, 760+800, and 760
respectively now join the pan with every unrelated ID unchanged. Stable sheets
are `diagnostics/vector-market-border-{016,017,019,040,046,052,072,100,106}-{off,on}.png`
and the report is `diagnostics/vector-market-border-browser.json`.
`diagnostics/vector-edge-flashes-after.png` contains the current encoded completed
panels at outputs 101, 117 and 131, top to bottom. Earlier output-181 evidence
remains in `diagnostics/vector-market-output-181.png`.

The corrected browser run produced 293 frames. At source frames 0, 20, 84 and
114 it retained respectively 692/692, 733/733, 709/709 and 739/739 candidates.
Each of those pairs has one group, with horizontal velocity -3.476, -4.209,
-1.264 and 0.000 analysis pixels/pair: grouping does not lock the pan to its
initial speed. Scene analysis took 5.41 seconds and four-worker video rendering
11.03 seconds in the final extension-only completion run. Decoded-video SHA-256:
`cb757cd3838b8609c3e2e444e8589d2fae5eced5cdec45965ebbea5d5bfef4c8`.
Timing is a single local run, not a scaling comparison. The current browser
report and fullscreen screenshots use the same `diagnostics/vector-market-*`
filenames; `vector-market-video-sheet.png` contains the encoded completed panels
at output frames 0, 51, 236 and 258 (source pairs 0, 20, 94 and 103).

Verification: 365 Cadence tests and 210 editor tests pass, both TypeScript checks
pass, and editor lint/build plus the dedicated direct-motion browser test pass.
The broader editor `scripts/smoke.mjs` run is not green: two attempts time out
at `output-player-smoke.mjs:75` while dragging the rendered output timeline
backward during the preceding run. It was not rerun for this completion change;
the player path is unchanged and that failure remains unresolved, rather than
being treated as a passing full-editor check.

## Archived vector-history experiment

The earlier **Direct motion layers** history filter below was rejected: it
preserved candidates in reports but removed many from the displayed groups.
These APIs and the older audit remain available as a research control. The
editor now uses `groupFrameVectors` instead of `groupVectorCandidates`.

1. `estimateVectorCandidates` reproduces the vector prefab's phase-correlation
   initialization, float Rec601 grayscale, sequential reflected pan compensation,
   forward/reverse Farneback, relative texture threshold and round-trip check.
2. `poolVectorCandidates` takes cell medians with the same minimum support.
   Mixed cells retain their vectors; their spread/coherence is separate metadata.
3. `poolVectorModes` finds supported per-frame velocity modes using a radius of
   0.75 analysis pixels and at least four coherent cells. This is a distance to
   the median mode, not a pairwise-diameter bound. Sparse or mixed candidates
   remain explicit but cannot seed a mode. It does not grow spatial masks.
4. `groupVectorCandidates` follows mode-stabilized candidate cells and groups
   their synchronized velocity histories directly, without spatial-region
   fragmentation, `groupMotionHistories`, drawing-event analysis or hole filling.

Consensus trajectories with at least four samples build time-varying velocity
profiles. Frame/velocity-bin indexing avoids comparing every pair of tracks.
Profile bounds prevent tolerance-chain drift; one coherent contradiction cannot
be hidden by averaging over held frames. Velocity can accelerate, stop or reverse.
Unknown measurements, many-to-one collisions and transitions between mode-supported
and unsupported samples break track continuity. Consensus profiles may extend across
time through overlapping histories; short or mixed tracks cannot extend them.
Final assignments use frozen profiles and prefer the compatible profile covering
the most observed times. Equal temporal support remains ambiguous rather than
using position or proximity as a tie-breaker.

The previous inspector exposed source, candidate arrows, motion groups and confidence
as separate image outputs, with a default four-panel Frame Layout. Historical confidence
codes are 0 missing, 1 tentative assignment, 2 coherent multi-pair assignment,
3 ambiguous and 4 unassigned candidate. No candidate is dropped from the track
report, even when it has no group. The last source frame has no outgoing evidence.

These remain proposals: reflected-border estimates and grain-only false motion
can pass, and identical motion cannot separate co-moving artwork. Coherence is
not an ownership probability. The grouping is translation-only, seed-order
dependent, and uses conservative rectangular velocity bounds. This experiment
does not extract pixel silhouettes, recover hidden artwork or render in-betweens.
Estimator parity applies to identical analysis pixels: the original vector
prefab's float resize/even-size geometry and Scene Range's BGR8 resize can differ
before estimation. Compare at the same analysis resolution.

The raw `dx`, `dy` and coherence remain unchanged in each output track sample;
`modelDx`, `modelDy` and `consensus` identify the mode used by grouping/transport.
`modeRadius: 0` disables consensus for a raw-history control. Minimum mode cells
is configurable: tiny independent motions can remain unassigned at the default.
The initial raw-history implementation was rejected as the default after the
six-shot audit found severe fragmentation and ambiguity (market assigned-cell
coverage fell from the strict baseline's 39.8% to 27.2%, despite more vectors).
Its audit is retained in `diagnostics/vector-scenes-initial.json` for comparison.

Run `node --import tsx tests/vector-scenes.ts` for the full six-shot comparison
using identical 320-pixel analysis buffers. It overwrites only
`test/out/layers-market-pan/diagnostics/vector-scenes.json` and records source
hashes, code hashes, candidate conservation, deterministic IDs and confidence.
This diagnostic driver runs inline; it is not a worker-scaling benchmark.

The mode-consensus experiment is **not a replacement recommendation**. On the
native market source, raw candidate-cell coverage rises from 51.5% to 80.1%,
but final assigned-cell coverage is 33.6%, below the strict pipeline's 39.8%
(before support completion). It creates 27 scene profiles instead of 5 strict
families. Across all six shots, consensus improves assigned coverage over raw
direct histories on two shots and reduces it on four. Battle still has over
1,000 profiles. These counts are coarse grid observations, not silhouette or
ownership accuracy. The current completed-support baseline remains unchanged.

The architectural problem was using individual cell histories as
scene-model seeds. Those histories can cross artwork boundaries, and short held
tracks can match many models. A next experiment should test tracking the smaller
set of velocity modes themselves, using cell trajectories as supporting evidence
rather than allowing each eligible trajectory to create another scene model.

The reusable `diagnostics/vector-market-review.mp4` now shows the corrected
frame-local first pass above, not this rejected history-filtered result.

## Layout

| Path | Purpose |
| --- | --- |
| `src/` | New implementation |
| `tests/` | Runnable TypeScript tests for the rewrite |
| [test/reference/layer-extraction/](test/reference/layer-extraction/README.md) | Selected original Python and TypeScript code to read while rewriting |
| [test/reference/SCENES.md](test/reference/SCENES.md) | Original scene ranges and recovery instructions |
| `work/shots/` | Recovered original source frames |
| `work/peek/` | Playable previews of the six original scenes |
| `test/out/` | Preserved extraction results and visual diagnostics |
| `probes/out/` | Preserved older probe results |

`src/` and `tests/` are typechecked. The reference files are historical source snapshots,
not an active test suite or supported pipeline.

The data and output directories are ignored by Git and are not included in a
fresh clone. After `work/` was subsequently deleted, the six original test scenes
were recovered from their episode files. The [scene manifest](test/reference/scenes.json)
records their source ranges and frame hashes. Other deleted research data was
not restored; the existing `test/out/` and `probes/out/` results remain in place.

## Previous implementation

The complete pre-rewrite source, tests and research notes remain at commit
`42f7e37bcd35bfa1651e6f3401ae0ef1fe1c9986`, also named by the local branch
`archive/pre-rewrite-2026-09-22`.

Read any old file without restoring the old tree:

```sh
git show 42f7e37:test/score.py
git show 42f7e37:test/TYPESCRIPT.md
```

To open the whole old tree separately:

```sh
git worktree add --detach ../cadence-before-rewrite 42f7e37
```

That worktree needs its original dependencies and local footage to run. It does
not contain the ignored data directories from this checkout.

A verified, complete Git bundle is also stored locally at
`~/.local/state/cadence/backups/pre-rewrite-2026-09-22/repository.bundle`.
The untracked `scratch/` experiments were moved into `scratch/` alongside that
bundle. The bundle preserves Git history, not the large ignored footage and
result directories. These backup files and the archive branch are local only.
