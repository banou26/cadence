# Native layered experiment

## Target Contract

Interpolate geometric placement for **every layer**, including characters and
effects, while keeping drawing/art changes discrete. A character can translate,
rotate, or scale continuously during one drawing exposure. Drawing hold does
not imply screen-position hold. Do not morph or crossfade successive drawings.

`cadence/cels.py` implements this contract for explicitly supplied, decomposed
layers. Each cel has independent timestamped placement keys and drawing exposure
times, plus a stable raster-to-object registration. WORLD layers compose as
`camera(t) @ placement(t) @ registration`; SCREEN layers omit the camera. RGB and
alpha are premultiplied and resampled together once, in fixed back-to-front
order. Visible unobserved layer content is refused by default, not invented.

Repeated source exposures are not automatically position keys. Positions
`[0, 0, 10, 10, 20]` keyed at every source frame retain stop-go motion. Explicit
sparse keys `(0,0), (2,10), (4,20)` instead place the same artwork at `5` and `15`
at times `1` and `3`. This intentionally changes placement at those source times;
it preserves the selected drawing, not every complete source RGB frame. Genuine
stops must remain explicit equal-valued placement keys. Duplicate values alone
cannot distinguish an intentional stop from a sampled motion hold.

The new renderer does not yet infer clean cels, stable placement anchors, drawing
registration, depth order, or occluded artwork from arbitrary native footage.
Those remain separate requirements. Do not substitute mask-center movement for
character movement: redraws, crops, and occlusion can move a mask center without
moving the character.

Run the known-layer demonstrations with new output directories:

```sh
./py probes/probe_cel_motion.py --out work/cel-motion/new-translation
./py probes/probe_cel_motion.py --similarity --out work/cel-motion/new-similarity
```

They supply clean independent cels, exposure schedules, camera, placement keys,
and depth to the renderer. A separate direct compositor provides ground truth;
deliberately held-placement and blended-drawing controls must fail. Each run
saves RGB16 frames, verified RGB8 videos, a separately labeled lossy compatibility
preview, and metrics. These prove the rendering/timing contract only, not the
ability to recover those layers and tracks from anime footage.

## Native Video Controls

Diagnostic evidence maps are internal analysis, not material the viewer must
interpret to judge interpolation. `probes/render_exposure_control.py` exports
actual source-versus-output video with explicit limitations:

```sh
./py probes/render_exposure_control.py work/shots/street-busy \
  work/video-review/new-street --source-fps 24000/1001 --fps 60
```

This is a **camera-only control, not automatic cel recovery**. The existing
camera estimator reads native RGB observations. Each output floor-selects one
complete source exposure, then applies `camera(t) @ inv(camera(donor))` in one
similarity warp. It neither splits outlines into masks nor blends drawings.
Independent character motion is still wrong: characters inherit camera motion
between exposures and can snap back when the donor changes. A controlled test
deliberately demonstrates this failure despite exact source endpoints.

Rates and exposure selection use rational timestamps. The final exposure holds
the last measured camera position; there is no extrapolation. Incomplete source
footprints stay black and are counted, not cropped or filled. RGB16 is resampled
before explicit RGB8 playback quantization. The source and candidate RGB videos
are decoded in full and checked byte-exact; the side-by-side H.264 yuv420p
comparison is a separately lossy compatibility preview. These export checks are
not an artifact-free or correct-motion verdict. The production renderer and the
grain/evidence experiments remain unchanged.

Two separate edge experiments build on those verified videos:

```sh
./py probes/render_exposure_border.py --help
./py probes/export_valid_viewport.py work/video-review/exposure-control-v1/market-pan \
  work/video-review/new-fixed-viewport
```

`cadence/exposure_border.py` fills only missing footprints using one recorded
original donor per output pixel. Spaced observations supply support; every
available neighbor and the current edge can veto agreement. Retained pixels are
untouched. This is conditional static continuation, not proof of the drawing
that existed offscreen. The native market experiment remains incomplete and is
not a user-ready border repair.

`export_valid_viewport.py` instead selects one maximal even-sized rectangle
contained in every output's original camera-warp footprint. It deliberately
trims field of view; it does not reconstruct it. Selection is geometry-only,
constant through the clip, and RGB8 output is an exact crop without resizing.
The source/comparison tiles use the same trim, labelled with removed margins.

`probes/audit_video_motion.py` tracks a declared evaluation patch in actual
decoded output pixels and checks for reversals inside an observed held-art
interval. Subpixel proposals are validated after forward rasterization to avoid
rejecting unchanged artwork merely because it falls halfway between pixels.
Missing matches abstain. A no-reversal result never certifies good placement:
freezing the entire scene also removes reversals but fails smooth camera motion.

### Experimental Registered Native Placement

`cadence/placement.py` integrates explicitly supported local translation witnesses
into sparse position keys independently of drawing exposures. Unsupported links
break strict tracks. Continuity or screen-reference fills require explicit
experimental options and remain labeled assumptions. A local matched head or
body part is not proof of the original drawing's cel origin.

`probes/probe_battle_placement.py` currently supplies shot-specific groupings and
optional declared reference windows. `probes/render_placement_crops.py` makes
native fixed-window video comparisons using those tracks and the actual old
encoded control. It moves whole source rasters before cropping, not segmented
characters; background pixels in those windows inherit that movement too.

`cadence/transfer_cels.py` is a supplied-layer compositor for affine BGR color
transfer `P + Q * below`. It supports ordinary coverage, colored transmission,
and additive effects without drawing crossfades. Motion and drawing registration
compose before the single layer rasterization. Cropped native canvases have
unknown exteriors by default. Opaque pixels can hide unknown background; even
small positive transmission cannot. Saturated-source and infeasible inversions
remain unknown. Code-value arithmetic is not claimed to be linear-light physics.

`probes/recover_observed_backgrounds.py` produces separately recorded observed
donor plates under the current control camera. Its conservative and relaxed
neutral-support arms are separate artifacts, neither using inpainting.
`cadence/cohort_matte.py` fits shared transmission within a supplied held cohort,
with leave-one-source-out checks and explicit unknowns. Coarse opaque cores are
priors, not measured physical opacity. `cadence/cohort_matte_assumed.py` supplies
a separately labeled spatial color-line assumption where temporal coverage is
unidentified; it must not be treated as measured alpha.

`probes/render_battle_layers.py` composes these experimental inputs for inspection.
Grouping, depth, coarse unknown-coverage fallback and background complement
ownership are declared assumptions. Missing plate pixels are not inpainted.
Its full-frame native outputs currently fail visually and must not be promoted
merely because a drawing's interior motion check or video encoding check passes.
The default diagnostic uses prewarped plates, so recovered background receives
a second resampling. The optional `--direct-background` mode requires a bound
`--donor-support` archive from `probes/export_native_donor_support.py` and instead
samples each selected original donor directly into the output. Transported
selection support alone is insufficient under scaling: the new raw bilinear
footprint must also be supported in the original donor coordinates. No colors
from different donors are averaged to hide a selection boundary. The compositor
accepts this already-registered background as an explicit canvas with validity.
With `--reference-atlas <background-dir>/reference-support.npz`, direct mode
retains alternate donors until output sampling. It verifies the atlas against
the source manifest and full camera sequence, tries the transported preferred
donor first, and uses an alternate only when both its complete reference and
native sampling footprints are supported. Donor selection precedes RGB sampling;
each output pixel still receives one original donor, not a temporal average.
This reduces avoidable selection gaps but does not repair unknown contours.
None of these probes changes the default pipeline.

For a full-shot review, `render_battle_layers.py --global-output-clock` samples
the supported placement interval on the original full-shot output grid.
`probes/export_battle_review.py` then matches exact rational source timestamps
to insert this interval into the prior camera-only result, with persistent
external labels identifying which mode each frame uses. It exports full-frame
original/result comparisons and verifies all input/output timestamps, input RGB
hashes, and original source exposures. This packaging does not extend the motion
solution beyond its supported interval or claim a corrected full shot.

### Ghosting And Missing-Character Controls

The full-frame prototype exposed invalid color-transfer placeholders: when
background B is unknown/zero, P=I-Q*B leaves the complete source pixel I, then
adds another background below it. `--inferred-colors <source-00001.npz>` supplies
an explicitly inferred foreground-color control from
`probes/probe_foreground_color_control.py`. Its optional dependencies are the
`matting` group in `pyproject.toml`, which `uv sync` installs. The adapter replaces
only unknown soft-coverage offsets; opaque and previously supported colors,
coverage, and known masks stay unchanged. Estimated background is never a plate.
This removes sampled double brightness, not unresolved contours or missing RGB.

The color artifact is bound to the exact native source and alpha hashes.
`--inferred-color-method ml` uses the conventional multilevel foreground
estimate; `alpha-source` is a separate color-bleed control, not decontamination.
Neither may be relabeled as observed or pixel-exact reconstruction.

`probes/probe_occluded_placement.py` audits separately named visible references,
local raster changes, and supported translation intervals. An invisible or
redrawn patch is not a measured static object. Unsupported crossings remain NaN;
the probe does not invent a completed track. Existing instance masks still merge
the front caster with the rear figure and the left-edge human with other artwork.
`render_battle_layers.py` now rejects `assumed_screen_reference` placement unless
`--allow-static-motion-fallback` explicitly requests a rejected diagnostic replay.
An optional placement `depth_order` must name every distinct group exactly once;
this permits separately recovered instances but does not recover them itself.

## Source-Only Recovery

`cadence/motion_discovery.py` measures multiple independent similarity,
translation, and identity candidates from flattened RGB alone. It does not take
semantic masks, a known camera, clean assets, exposure schedules, or truth tracks.
Mutual SIFT matches propose geometry on one spatial fold; another fold checks it.
Supported feature groups can describe a rigid part or several co-moving objects.
They are not complete object instances, drawing identities, or alpha mattes.

`cadence/motion_evidence.py` compares those candidates on complete target-space
warp/filter footprints. It retains ambiguous, unexplained, and unobserved pixels.
An unfitted identity competitor may veto an assignment but cannot become a
measured motion. Absolute fit, texture, and competing-model separation are
conditional evidence only: an undiscovered motion can still explain pixels
better. These maps must **not** be rendered as segmented drawing fragments.

The explicit experimental `--noise-model correlated` path uses grain-aware
evidence. `cadence/grain.py` selects low-coarse-gradient source tiles before
testing any motion, and measures variation
in the same finite filter bands used by the comparison. Spatial correlation and
the actual source warp affect these scales; a white-noise high-pass estimate is
retained as the default `--noise-model iid` baseline. The correlated experiment
has known geometric assignment regressions and is not promoted to the default.
Fine directional and opponent-color residuals separately veto some low-contrast
ink changes that a
coarse tolerance would accept. No source RGB is denoised or changed.

These are empirical nuisance envelopes, not proof that every selected texture
is grain. Broad variation beyond the detrending scale, spatially varying noise,
and weak artwork indistinguishable from grain remain limitations. Missing
calibration is explicitly unknown. Fine compatibility never certifies unchanged
artwork, and untextured support cannot identify a unique placement.

```sh
./py probes/probe_motion_recovery.py --synthetic --holdout \
  --grain-suite --noise-model correlated --compare-iid \
  --shot work/shots/street-busy --shot work/shots/market-pan \
  --shot work/shots/s1-day-busy --limit 12 \
  --out work/motion-recovery/new-run
```

Omit `--width` for native-resolution evidence. Each pair saves correspondence
groups, compatibility labels, diagnostic PNGs, and hashes. Exact producer files
are retained in `producer/`. The report and `MEASUREMENTS.md` keep every visible
character in coverage denominators, including completely missed characters.
Transform errors and per-pixel assignment errors are separate; the latter retain
both source- and target-pixel units. No interpolated frames are exported here.
`--compare-iid` uses identical discovered transforms for the two noise models,
saving before/after panels and both label maps. Correlated runs also retain
float32 fine residuals and calibration support in `evidence.npz`.
`--grain-suite` adds twenty controlled pairs with spatial, temporal, and color
grain perturbations, faint ink and redraws, and flat/gradient ambiguity controls.
Truth is consulted only after inference; all unique labels on an explicitly
unidentifiable control count as unsupported, even if they match an arbitrary
reference transform numerically.

### Center And Reciprocal Checks

`cadence/center_evidence.py` adds two optional, veto-only restrictions:

- `--noise-model correlated-center`: a competing motion may still explain a
  pixel's raw center sample even if its neighborhood fails across an outline.
  Such a competing center match withholds the patch's unique label.
- `--noise-model correlated-reciprocal`: additionally fixes that source sample
  and checks its target placement under every competing transform. This can
  expose aliases in newly revealed background. Unknown footprints or calibration
  cannot establish a unique match.

Neither restriction erodes an image mask, changes RGB, adds a label, changes
an assigned transform, or certifies ownership. Full known-layer coverage is not
their contract. Both discard correct evidence as well as wrong evidence, and
remain opt-in. A single unopposed candidate can still produce unsupported labels.

```sh
./py probes/probe_motion_recovery.py --synthetic --holdout --grain-suite \
  --boundary-suite --noise-model correlated-reciprocal --compare-iid \
  --shot work/shots/street-busy --limit 12 \
  --out work/motion-recovery/new-center-run
```

`--boundary-suite` supplies eight separately frozen boundary cases, including
thin props, grain, changing drawings, occlusion, rotation/scale, weak contrast,
and invisible same-color boundaries. The probe saves patch/center/final labels,
raw center errors, reciprocal counts, and an explicit stage comparison. Counts
of `-1` in reciprocal arrays mean uncomputed or unknown, not zero matches.
Evaluation opacity comes only from the independent compositor after inference.
Visible, opaque, mixed, and source-hidden support retain separate complete
denominators. Exact bilinear source-opacity transport defines mutually opaque
support; it is not an eroded interior. None of these truth masks enter inference.

`probes/probe_connected_support.py` is a separate, non-adopted comparison of
target-selected connected support on raw costs. It must not be substituted for
object silhouettes. `probes/visualize_boundary_errors.py` annotates fixed
synthetic source images with saved geometry errors; its panels are not rendered
interpolations, and uncolored pixels are not certified as correct.

The development suite provides six cases and thirty adjacent pairs, with an
independent direct compositor. Two cases deliberately have identical observed
frames but different fractional trajectories, so neither is scored as uniquely
recoverable fractional motion. `--holdout` adds separate procedural artwork and
scene configurations; once its results inform a fix, it becomes development
evidence and must not be relabeled an unseen test. Native shots have no known
fractional/layer truth and cannot receive an artifact-free verdict from this
probe. Multiple shots from the current local material are not a cross-anime
generalization benchmark.

The next recovery requirement is coherent, registered cel candidates with
explicit unknown contours and hidden extent. Cropping a partial proposal to its
support box would falsely declare missing hair, props, or offscreen artwork
transparent under `CelDrawing`'s finite-canvas contract. Photometric agreement
alone also cannot identify opacity or a never-observed background. Dense motion
winners, semantic contours, and opaque source samples remain different evidence
types; none is silently promoted to a complete compositing layer.

## Legacy Native Pipeline

`tools/layered.py` is an independent experimental path. It reads source frames,
estimates camera motion and screen-held support, and writes a 60 fps video,
side-by-side comparison, packed masks, and a JSON report. It does not consume
the old mosaic, foreground masks, or hole-filling rules.
Its SCREEN/WORLD-only motion restriction is **not the complete target above**.
The older all-object and light experiments still use this constrained renderer.

## Run

The existing `./py` wrapper uses the local Python environment. Dependencies are
listed in `pyproject.toml` and locked in `uv.lock`; `PyMaxflow` accelerates graph
cuts, with a slower SciPy fallback. The interpreter is uv's own CPython 3.13.12,
pinned by `.python-version`, so a Nix Python upgrade or garbage collection cannot
break the environment. Create or update it with `nix-shell --run 'uv sync'`.

```sh
./py tools/layered.py work/shots/market-pan work/layered/market --width 960
./py tools/layered.py work/shots/street-busy work/layered/street --width 960
```

Omit `--width` to retain 1920x1080. `--source-fps` defaults to `24000/1001`;
`--fps` defaults to `60`. Both accept rational values. `--save-frames` also
writes 16-bit PNGs. The MP4 files are 8-bit viewing copies, while estimation,
matting, and rendering use floating-point values from the 16-bit sources.
`--lossless` additionally writes `lossless.mkv` using FFV1 with 16-bit RGB,
without chroma subsampling. Use that or the PNGs for pixel inspection; lossy MP4
previews are not pixel-accurate evidence. FFmpeg is required for video export.
Native odd dimensions are preserved too; only the H.264 viewing copy is padded
on its right/bottom edges when the codec requires even dimensions.
Each run requires an empty output directory. `run-status.json` distinguishes
incomplete exports from completed ones. Reports include source-pixel manifests,
early code/model provenance, and a digest of the actual lossless render stream.

```sh
./py probes/verify_native_export.py work/layered/market
```

The verifier checks all aligned source timestamps, the held endpoint, source
manifests, and every decoded RGB value against that stream digest. Older exports
without manifests/digests are explicitly marked as partially unverified. These
are integrity checks, not tests of whether fractional frames are correct.

Segmentation uses the full output resolution by default. `--analysis-width 720`
reproduces the earlier reduced-analysis preview setting, but can lose thin
outlines. This is an explicit quality/speed experiment, not an equivalent result.

`--motion work/motion/street-busy/motion.json` supplies an existing single-plane
camera estimate for a controlled experiment. `--no-screen` is the camera-only
control. These are explicit diagnostic options, not inputs to the automatic run.

## Playback Copies

`lossless.mkv` is the **16-bit RGB archive**, not the recommended playback file.
The tested 1080p60 archives require roughly 3 Gbit/s and decoded below real time
on this machine, despite valid 60 fps timestamps. Slow archive playback does not
by itself mean the rendered animation contains repeated or missing frames.

```sh
./py tools/playback.py work/layered/street/lossless.mkv \
  work/layered/street/playback-rgb8.mp4 --benchmark-frames 60
```

This creates an **8-bit RGB playback copy, not a 16-bit lossless copy**. It rounds
each 16-bit channel to 8 bits, then encodes those RGB8 pixels losslessly using
H.264 High 4:4:4 with fast-decoding settings. There is no chroma subsampling. The
precision reduction is measured: at most 128 in 16-bit channel units, or just
under half one 8-bit level. Fine 16-bit tonal differences are not retained.
The original archive is never modified, and output/report filenames must be new.

The JSON sidecar verifies every decoded RGB8 pixel against the quantized archive,
frame count, timestamps, and repeated-frame indices. Optional benchmarks compare
single-thread and automatic-thread decoding. The tested street/market copies
decoded at 338/363 fps with automatic threading, but only 48/43 fps with one
thread. Headless mpv also decoded above 340 fps. These measurements do not certify
display presentation on another player or machine. Browser and hardware-decoder
support for this High 4:4:4 profile have not been verified.

For faster **exact 16-bit playback**, uncompressed RGB in a NUT container is
also verified. It trades compression for decoding speed and requires fast local
storage (about 747 MB/s for 1920x1080 at 60 fps):

```sh
./py probes/probe_playback16.py work/layered/street-classical-v2/lossless.mkv \
  --frames 0 --variants raw --out work/playback16/street-new
mpv --no-config --audio=no work/playback16/street-new/playback-rgb16-raw.nut
```

The existing verified result is `work/playback16/street-full/playback-rgb16-raw.nut`:
3.12 GB for 251 frames, matching the archive and renderer's full RGB16 pixel
digest exactly. Full-file headless mpv decoding measured 269 fps. A separate
direct-I/O read of the complete file took 0.648 seconds on this machine, about
4.82 GB/s. Neither measurement guarantees display timing on other hardware.
FFV1 context-0 variants with 16 and 32 slices still decoded below real time here.

For compact archival storage or still inspection, keep the FFV1 archive or PNGs.
`converted.mp4` remains a separate lossy, chroma-subsampled viewing preview.
Neither playback conversion nor successful export verification improves or
certifies the interpolation itself.

## Optional Object Proposals

`cadence/semantic.py` is a separate, opt-in SAM 2 experiment. The model proposes
contours from source images; observed motion decides whether each object is
screen-held. It does not generate replacement RGB or know the drawing schedule.
Prompts are selected automatically from signed motion evidence. Camera-carried
characters are not meant to become screen-held just because they are characters.

The tested dependency versions are the `semantic` group in `pyproject.toml`. The
official SAM 2 checkout is under `work/models/sam2`, revision
`2b90b9f5ceec907a1c18123530e92e794ad901a4`, installed editable. `uv sync` builds it
with `SAM2_BUILD_CUDA=0` against the locked CPU PyTorch, both configured under
`[tool.uv]`. The optional dependencies are not needed for the classical renderer
or its synthetic tests.

```sh
./py tools/layered.py work/shots/street-busy work/layered/street-semantic \
  --semantic-repo work/models/sam2 \
  --semantic-model work/models/sam2.1_hiera_tiny.pt --lossless
```

The 16-bit source is rounded to RGB8 only for model inference; composition still
uses the original floating-point samples. Low-resolution model logits are not
treated as compositing alpha. Every proposal's signed motion evidence, selection,
and rejection are reported. Model quality scores do not certify correct masks.
Disconnected components are individually checked for dominant world-motion
evidence; a large screen-held object cannot justify a conflicting remote island.
This does not remove parts merely because they are small.

The semantic CLI also requires positive world-motion evidence before using a
pixel as a temporal background donor. Unknown support is excluded and unresolved
fill remains marked as inferred. `--semantic-donor-policy mask-only` reproduces
the older, unsafe assumption that every omitted mask pixel is clean background.
The evidence policy is still heuristic, and it does not repair a missing current
foreground mask or prove that spatial inpainting is correct.

The standalone `probes/probe_sam2.py` also accepts manually chosen points for
diagnosis; such results are not automatic-interpolation benchmarks.
Official model and API: [Meta SAM 2](https://github.com/facebookresearch/sam2).

## Legacy Model

The observed image is the reconstruction anchor. For output time `t`, the drawing
comes from `floor(t)` and camera motion comes from the continuous fitted path.
World-held drawings start from that current image, not a static background
plate. Incorrect support and donor ownership can nevertheless damage their
boundaries; the original-source invariant alone does not prevent this.

For a screen-held drawing, write the input as `I = P + (1 - alpha) B`, where `P`
is premultiplied foreground color and `B` is the background at the input camera
position. The output is:

```text
output = I + (1 - alpha) * (B_at_output_time - B_at_input_time)
```

This removes the old background contribution from antialiased edges. It is not
a crossfade between drawings. When no screen layer is present, the equation
reduces to a camera warp of the current source. Original source timestamps are
returned exactly, including their grain.

The stages are:

1. Spatially distributed feature tracking, repeated RANSAC, and whole-shot
   selection among competing motion hypotheses. Camera transforms allow
   translation, rotation, and uniform scaling.
2. Noise-aware multiframe comparisons in camera and screen coordinates,
   followed by an edge-weighted graph cut. Optical flow transports uncertain
   segmentation support across isolated redraws; it never interpolates RGB poses.
3. Closed-form color-line matting near boundaries, with temporal background
   variation as additional evidence where the drawing is held.
4. Observed temporal background donors for occluded regions. Spatially inferred
   pixels are explicitly counted; they are not called recovered observations.
5. A necessary physical opacity bound: the recovered premultiplied foreground
   must lie between zero and `255 * alpha` in every channel. This prevents
   impossible color decompositions, but does not prove the chosen layers correct.

Attaching previously unseen strokes solely because they touch a held object is
disabled by default. It repaired one bow while incorrectly pinning camera-carried
content elsewhere. `segment_screen(..., complete_redraw_support=True)` retains
that rejected approach as an explicit diagnostic, with a world-evidence veto.

## Evaluation

```sh
./py -m unittest discover -s eval -p 'test_*.py' -v
./py eval/bench_layered.py --nframes 18 --seed 17 --out work/bench/clean
./py eval/bench_layered.py --nframes 18 --seed 73 --out work/bench/other-seed
./py eval/bench_layered.py --camera similarity --jpeg-quality 85 --out work/bench/compressed
./py eval/real_layered.py work/shots/market-pan work/real-layered/market
./py eval/real_layered.py work/shots/street-busy work/real-layered/street
```

The independent fixture has a textured painting, world-held and screen-held
drawings on different redraw schedules, thin appendages, overlap, grain, and
optional compression. Ground truth exists at every fractional timestamp.
Scores include background, foreground, boundary, and drawing-change errors;
repeating frames, crossfading, and basic Farneback interpolation are controls.
Farneback is a simple optical-flow baseline, not a state-of-the-art learned VFI
comparison. Optional `--oracle` camera/mask experiments are reported separately.

Reports include source-code hashes, mask precision/recall, camera error, exact
source reconstruction, and visible inferred-pixel counts. No aggregate PASS
label hides failed regions. The previous `eval/holdout.py` is retained for
historical comparison, but its predicted-mask exclusions and neighbor-based
excuses are not acceptance criteria for this experiment.

The real-footage evaluator withholds all odd frames from camera estimation,
segmentation, and rendering. It reports raw errors without discarding redraws,
plus fixed diagnostic scopes requiring both input neighbors to match the omitted
image in camera or screen coordinates. Optional `--reference-motion` supplies
measurement geometry only, never the interpolator's camera or masks. That
reference remains an estimate, not geometric ground truth.

The scopes report error tails, worst frames, and connected error patches without
minimum-area exclusions. However, local color agreement does not establish layer
ownership. A correctly held old bow can cover pixels that became background when
the omitted source redrew it. Therefore these scopes are diagnostic evidence,
not a certificate of artifact counts. The synthetic fixture supplies the missing
fractional-time drawing identity; real defects are also checked against their
specific source drawings and rendering contributors.

`probes/probe_analysis_resolution.py` runs a controlled native-input comparison
while changing only the segmentation grid. All experiments retain their settings
and code hashes so older attractive previews are not confused with current code.
`probes/eval_semantic.py` compares the optional model against the same classical
camera and renderer with independent fixture truth or strictly withheld real
frames. `NATIVE_RESULTS.md` records measured successes and failures.

## Whole-Frame Mask Experiments

The latest bounded automatic proposal/tracking cache is
`work/shot-masks/street0-11-joint-expanded-v3/`. `cadence/shot_masks.py` combines
observed pair decisions with native-resolution retries for undersampled
objects. The proposal expansion targets uncovered repeated SCREEN evidence,
not hand-selected anatomy. Unresolved contours remain explicitly unresolved.

Reproduce the combined-mask diagnostic using a new output directory:

```sh
./py probes/recompose_native_masks.py work/shots/street-busy \
  work/layered/street-classical-v2 \
  work/shot-masks/street0-11-joint-expanded-v3/masks.npz \
  --provenance work/shot-masks/street0-11-joint-expanded-v3/report.json \
  --operation union-screen --stop 12 --candidate-context-stop 12 \
  --require-complete-masks --save-all \
  --out work/shot-renders/replay-joint-v3-union
```

Complete-mask mode requires producer artifact hashes, matching source pixels,
and mask coverage for every candidate donor. Candidate camera data, when
declared, must match the baseline. The baseline comparison retains its original
full donor context; the candidate's restricted context is recorded separately.
Final clamped holds are labeled and excluded from interpolation-only scores.

`probes/audit_shot_regions.py` checks all four reported regions plus whole-frame
and background controls. `--extra-witnesses previous_pair=PATH` can include the
hash-bound recovered preceding-frame controls separately from repeated-pair
controls. A witness used to refine masks is a constraint, not an independent
accuracy test. `probes/refine_shot_gaps.py` keeps graph-cut, small-hole, and
optional extra-observation interventions separate from the default renderer.

Those pure SCREEN/WORLD residuals diagnose the restricted legacy experiments.
They are not sufficient acceptance metrics for independently moving characters:
valid cel placement can differ from both models. Evaluate placement against its
own trajectory and compare artwork in registered cel coordinates instead.

The combined-mask candidate still fails on the glow and some background gaps.
Replacement, union, temporal-difference, and observation-gate results must not
be treated as interchangeable. See `NATIVE_RESULTS.md` for measured failures.

## Observed Light Experiments

`probes/probe_long_plate.py` builds a sparse reference plate from matching later
observations, without filling unknown RGB. `probes/probe_additive_plate.py`
compares additive, SCREEN-blended, and held-pixel models. Its component gate
requires complete 9x9 observed neighborhoods, adequate background excitation,
and a clear improvement over holding the drawing. A strongly supported held
neighbor vetoes a transmitted-light component; an unexplained redraw alone
does not count as a held observation.

`probes/light_motion_evidence.py` also tests literal camera-warped source RGB as
a competing WORLD model. It recomputes all model errors on identical observed
pixels. This prevents a positive plate residual on an ordinary forest branch
from being mistaken for additive light.

Export a bounded light diagnostic over the combined-mask baseline:

```sh
./py probes/render_observed_light.py \
  --shot work/shots/street-busy \
  --analysis work/layered/street-classical-v2/analysis.npz \
  --opaque work/shot-masks/street0-11-joint-expanded-v3/masks.npz \
  --plate work/long-plate/street-source0-neutral/observed-plate.npz \
  --baseline work/shot-renders/street0-11-joint-v3-union \
  --previous-report work/shot-audit/preceding-verified/report.json \
  --out work/shot-renders/replay-observed-light
```

The exporter checks every donor source hash, producer artifact identities,
camera equality, the exact baseline time grid, and RGB16 baseline replay.
All source anchors remain exact. Rejected/unknown regions retain the baseline
unchanged, including its defects. RGB16 PNGs and an explicitly rounded RGB8
QP0 video are saved with decoded pixel/PTS verification. Automatic component
fits are hypotheses, not pixel-perfect mattes. The bright orange core and
unobserved green-light background remain important counterexamples.

## Full-Shot Layered Review

`probes/render_full_battle.py` is a separate full-shot experimental renderer.
Every output uses per-instance desired placement minus the current original
donor's observed registration. Drawings are not temporally crossfaded, and no
previous rendered video is an input or a fallback. The source exposure clock
and final held endpoint remain explicit. This differs from older comparisons
that spliced a short placement prototype into a camera-only video.

The input chain is `probes/track_battle_instances_gpu.py`, optional declared
opaque-mask cleanup, `probes/probe_full_shot_instances.py`,
`probes/probe_full_model_matte.py`, and `probes/build_full_atlas.py`.
The renderer validates source pixel hashes and binds motion, matting and the
atlas to the supplied mask files. GPU model dependencies live in the isolated
`work/venv-gpu`; ordinary native tests still use `./py`.

The atlas selects original background donors using masked temporal color
agreement. This is conditional on segmentation, not proof of layer ownership.
Never-observed background uses explicitly inferred fixed-atlas spatial fill.
Opaque source interiors retain their original RGB; soft-edge color unmixing
can require inference. Keyed identities, contour completion, layer depth and
weak-motion completion remain assumptions. Thin accessories, occluded art and
unsegmented moving effects are not generally solved by this experiment.

The current transfer uses bounded positive `P + Q * background` offsets, so
inferred additive light is not incorrectly restricted to ordinary alpha color.
If every active layer's computed transform equals the source-to-camera warp,
the composite reduces to one original-source warp. This preserves coincident
geometry without introducing a general integer-timestamp copying exception.

Exports include compatible H.264 playback, original-versus-new comparisons,
and an RGB8 audit video. All exports are fully decoded to check frame count
and timestamps; the RGB8 audit also checks decoded pixel identity. Passing
these checks does not establish artifact-free interpolation.

## Limits

The acceptance target is no new visible artifacts, not merely a lower mean
error. The current prototype does not meet that target. Exact copying at source
timestamps is an invariant of the legacy source-anchored renderer, not proof of
correct fractional frames or a universal requirement for retimed cel placement.

This is a native research prototype, not a browser implementation or a solved
general video decomposition system. The source-driven legacy pipeline has one
camera layer and screen-held drawings. The known-layer cel renderer supports
independent similarity placement, but its layers and tracks must be supplied.
Automatic independent cel recovery, multiple parallax planes, perspective
deformation, cuts, and continuous nonrigid animation need additional work.
Fit ambiguities remain visible in camera diagnostics.

Automatic support masks can still include background or miss parts of a unique
redraw. Heavy compression weakens boundary evidence. A region hidden in every
source frame has no observed ground truth; spatial fill is an approximation.
Alpha compositing and explicit spatial fill are deliberate differences from
the older pipeline's single-source-pixel restriction.
The matte assumes ordinary bounded alpha in the working RGB values. Additive
glows and unknown production color/resampling transforms are not separately
modeled; the opacity bound only validates this assumed compositing model.

Temporal donors also assume the occluded region belongs to the camera layer.
If a separate world-held drawing changes behind a screen-held occluder, a donor
can carry the wrong drawing epoch. Reports count `temporal_background_pixels`
separately from spatial inference; an observed donor is not proof of correct
content at the target time. Exact source copying does not validate this step.

Matting reference: [Levin, Lischinski and Weiss, A Closed Form Solution to
Natural Image Matting](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Levin06.pdf).
