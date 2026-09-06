# Native Results

The no-new-visible-artifacts target is **not met** for the automatic native
pipeline. The legacy previews preserve original timestamps exactly, but masks,
layer ownership, and fractional-frame edges still fail in some regions. The
classical method remains the default; the SAM experiment is opt-in.

The earlier native previews also used an incomplete motion contract: they held
animated drawings in screen space. The intended result interpolates character
placement too, independently of discrete artwork changes. `cadence/cels.py` now
implements that separation for supplied, registered layers and sparse placement
keys; it does not yet infer those layers and keys automatically from native video.
Exact whole-source copying is therefore a legacy guarantee, not a universal
correctness test for smoothed character placement. The older clips below must
not be mistaken for full implementations of the clarified goal.

## Battle Wiggle And Market Border

### Ghosting And Missing-Character Follow-Up

The user's full-frame review identifies real failures, not a playback problem.
An [actual-RGB contribution audit](work/video-review/battle-ghost-contributions-v2/FINDINGS.md)
finds literal double-background brightness in unknown transfer pixels. At
output 6, native sky pixel (280,450) has alpha 0.011248 but P contains the entire
source sky because its extraction background is unavailable. Rendering P+Q*below
adds a second sky contribution, producing BGR [163,105,53]. There are also
separate contaminated-contour and missing-background trails without doubling.

The [new full-shot viewing control](work/video-review/battle-color-unmix-full-v1/comparison.mp4)
uses an explicitly inferred foreground-color replacement only for unknown soft
offsets. It changes the sampled sky pixel to [81,52,26]. Alpha, placement,
original opaque RGB, and known support are unchanged; all previously known output
pixels are byte-identical in five audited snapshots. All 23 unknown counts agree,
and outputs 10..22 are unchanged. See the
[decoded verification](work/video-review/battle-color-unmix-v1/verification.json).
The bright fringe is removed at the sampled site, but black gaps and broken
contours remain. This control is **not accepted** as artifact-free reconstruction.
It still uses the previous camera-only renderer outside outputs 3..25; only its
early drawing-1 portion changes relative to the prior full-shot review.

The foreground estimator's own fitted-background round trip is circular.
Against independent observed backgrounds it is worse than existing extraction
(mean soft-color error 7.117 versus 1.693 on the reported support), so supported
colors are never replaced and inferred pixels remain unknown. The fitted
background is neither exported nor used as a replacement plate.

Missing small-character motion is also confirmed: the archer and lower rear
figure use literal zero-motion `assumed_screen_reference` fallback tracks.
The front hooded caster and left-edge human are merged with other characters in
the source masks; track IDs 10 and 9 are not independent versions of those people.
Separate local-reference audits identify held drawings but do not establish
complete cross-redraw placement for these occluded figures. New runs reject
unrecovered frozen placement without explicit diagnostic opt-in. No new small-
character tracks or independent masks are claimed from this follow-up.

### Full-Shot Review Export

[Original / current result, full battle shot](work/video-review/battle-full-review-v1/comparison.mp4)
is a 251-frame, 4.183-second, 60 fps comparison with both complete fields of view.
An [unresized comparison](work/video-review/battle-full-review-v1/comparison-native.mp4)
and [result-only preview](work/video-review/battle-full-review-v1/candidate-preview.mp4)
are also available. These are compatible, lossy H.264 viewing files.

This is explicitly a mixed review, not a newly corrected full shot. Outputs
3..25 (0.050 to 0.433 seconds, end exclusive) use the current registered-placement
prototype, with its known contour and background defects. All remaining outputs
use the previous camera-only result and retain its motion limitations. Labels
outside the imagery identify the mode throughout. There are no added loops,
crossfades, or moving crops. The current interval was rerendered on the exact
full-shot clock; no nearest-frame timing substitution was used.

### Registered Placement Prototype

The measured **within-drawing position reset is removed in a native prototype**,
but the full-frame battle replacement is still not ready. Watch the
[source / previous / registered placement video](work/video-review/placement-crops-v1/comparison-loop.mp4).
It repeats a 23-frame interval six times with explicitly labeled separators;
the [unrepeated comparison](work/video-review/placement-crops-v1/comparison.mp4)
contains the actual 60 fps samples only. These are fixed native crops, not
segmented cutouts: surrounding background moves with each source raster and is
not claimed correct. The market fixed-viewport exports are unchanged.

The [decoded-video audit](work/video-review/placement-crops-audit-v1/report.json)
checks both main heads across three held drawings each. All six old-control
windows have source-change reversals of about +6.84 to +6.93 pixels. All six
corrected windows have no sampled reversal and nonzero movement: approximately
-9.5 to -9.6 pixels/output for the right reference and -6.9 to -7.3 for the left.
Measured positions agree with the declared transforms within 0.071 pixel.
This verifies raster placement during the sampled drawing holds, not the true
cel origin across redraws or complete motion recovery.

The [native placement artifact](work/placement/battle-reference-v1/report.json)
keeps drawing exposures and translation keys separate over sources 1..10.
Overlapping proposals are explicitly grouped, and unsupported links are not
quietly called measured: the first main-head intervals use continuity assumptions;
other unsupported groups retain declared screen-reference assumptions. No mask
centroid, fitted pose scale, or fitted pose rotation defines these tracks.

The initial full-frame compositing trials were rendered and inspected internally:
`battle-placement-coarse-v1`, `battle-placement-coarse-relaxed-v1`, and
`battle-placement-spatial-v1` through `v3` under `work/video-review`. They are **rejected as
user-ready output**. Moving intact drawing cores removes the sampled position
reset, but reveals black gaps behind incomplete silhouettes. Spatial coverage
completion also produces halos and perforated contours. The final spatial
control corrects the diagonal window stencil and converges in 521 CG iterations
to a relative residual of 9.95e-6; visible failures remain. This rules out an
unfinished solve as their sole cause. These trials do not replace the previously
reviewed whole-exposure control.

Observed-background support rises from about 24% to 66% of the frame in the
separate relaxed, observed-donor arm. This is not 66% verified reconstruction:
neutral-component continuity is an explicit extra assumption, and substantial
silhouette support is still missing. Strict held-cohort matting recovers only
95 exterior pixels with the conservative plate, or 1,650 with the relaxed plate;
its unknown contour is not a complete alpha matte. Opaque source cores are
preserved, but available background and independent layer ownership remain
insufficient for artifact-free recomposition.

The later all-phase arm uses all 98 eligible source observations, not every
fourth one, without widening any color or spacing threshold. Source-3 background
support rises from 1,385,954 to 1,512,959 pixels; its silhouette band rises from
85,198 to 103,683 supported pixels out of 199,546. The gain is not strictly
monotone: 622 previously supported pixels are lost through the existing
connected-component/spacing selection. The corresponding strict matte recovers
2,183 exterior pixels, still far short of a complete contour. Its spatial solve
converges in 521 iterations, but the full RGB trials retain halos and gaps.
See the [all-phase coverage audit](work/observed-background/street-allphase-coverage-v1/report.json).

Tracing four actual black holes across all available observations separates
missing evidence from exclusion-mask problems. None of these exact centers has
positive WORLD evidence suppressed solely by the legacy masks. Three expose
forest later but lack the required neutral/full-footprint support; one lower-left
region appears hidden throughout its available in-frame observations. Adding
phases recovers one of the four original background operands. These are sampled
diagnoses, not a classification of every unknown pixel. Unknown foreground-crop
exteriors can also mark a pixel uncertain even when its visible RGB is forest.

`cadence/transfer_cels.py` adds supplied registered color-transfer layers
`P + Q * below`, including additive and colored transmission. Native sensor-crop
exteriors are unknown by default; saturated or infeasible transfer inversion
cannot establish a known contribution. This renderer is not a decomposition
algorithm. The initial adapter resamples prewarped observed background plates.
Its optional direct-background path instead samples original donor RGB into
the output once. Complete native donor support is checked as well as reference
selection support, including a regression where downsampling otherwise hides an
unobserved raw sample. This validity fix leaves the current native trial pixels
unchanged; it is not a matte-quality improvement.

The final `battle-placement-atlas-v1` trial retains all supported reference-atlas
donors until output sampling, instead of transporting only a preselected winner.
It tries fully supported alternatives before declaring a pixel unknown, and
still samples one original RGB donor without cross-donor blending. At output 6,
unknown pixels decrease from 275,193 to 230,169 relative to
`battle-placement-allphase-joint-v1`. Unknown counts include cropped foreground
exteriors and are not a count of visible black holes. The inspected RGB retains
a blue halo above the left head and broken contours around several figures, so
this last trial is also rejected. Its decoded right-face check has no sampled
reversal across outputs 0..4, with horizontal steps -9.50 to -9.58 pixels;
that limited placement result does not validate the full scene.
See the [final trial review](work/video-review/battle-placement-atlas-v1/REVIEW.md).

Source RGB8 videos decode exactly to rendered references;
compatibility previews are separately lossy. These codec checks are not an
artifact-free verdict. The current regression suite passes 601 tests.

### Prior Diagnosis And Market Viewing Fix

The user reported no apparent tearing in the whole-exposure controls, but found
rapid battle-character wiggle and a jittering market border. This is useful
visual feedback, not acceptance of the complete motion contract.

An updated market viewing option removes the unavailable edge with a **fixed
trim, not reconstructed pixels**:

- [60 fps market preview](work/video-review/fixed-viewport-v2/market-pan/candidate-preview.mp4).
- [Source / result, identical trim](work/video-review/fixed-viewport-v2/market-pan/comparison.mp4).
- [Exact retained RGB8 pixels](work/video-review/fixed-viewport-v2/market-pan/candidate-rgb8.mp4).

The rectangle is (x=1, y=1, width=1894, height=1078): 25 pixels removed at the
right, one at each other edge. It retains 98.463% of the original area. The
rectangle is calculated from all 293 camera footprints, without consulting RGB
or masks. It is fixed over time, and the native file is not resized or zoomed.
This preserves the retained pixels, not the original full field of view.

The separate full-field observed-donor experiment was inspected and rejected
as a user-ready replacement. It fills 1,780,818 of 3,394,987 missing pixel-samples
(52.45%) but leaves visibly fragmented black gaps. Every retained source sample
is exact; fills come from explicitly recorded future observations without
temporal RGB blending. All nearby observations can veto the spaced supporting
donors, including an intervening one-frame redraw. An offscreen drawing already
changed before its first observation remains unidentifiable. The experiment
therefore does not establish what the unseen current drawing was.
See [internal border report](work/video-review/exposure-border-v2/market-pan/report.json).

Battle is **not fixed yet**. The new actual-video regression recovers a
6.929-pixel reversal at the held-source change while the reference patch moves
less than 0.007 pixel across the sampled original observations. This test reads
the encoded video, not its motion ledger or a segmentation map, and abstains
on weak/redrawn patches. A no-reversal result is never counted as motion quality.
See [native motion regression](work/video-review/motion-regression-v3/right-face.json).

Cross-redraw feature measurements also show why a single camera correction or
screen hold is insufficient. The right-head reference moves about -72 pixels
per three-source exposure while background moves about -34.6. Two later
intervals support local translation, but the first is weak, and head/body
disagreement does not establish a whole-character registration. Sparse fitted
scale/rotation must not be used to absorb pose changes. The figures have
different drawing schedules; freezing their positions would retain stepped
movement rather than interpolate it. These are local measurement constraints,
not newly recovered cels: [placement study](work/placement/audit-v1/README.md).

Reusing the old masks is not a solution either. An independent native review
finds zero RGB changes on 5,844,493 observed SCREEN samples more than three
pixels inside the old union. However, 97.3% of its 119,990 severe SCREEN
disagreements are outside that union. Making its already-opaque core harder
cannot repair missing claw tips, hair, limb outlines, and effects. The
[coherent-mask review](work/boundary/coherent-mask-review/report.json) remains
conditional motion evidence, not semantic ground truth. No new whole-battle
render is presented as corrected.

## Playable Native Camera Controls

The new native review exports contain actual video, not animated evidence maps:

- Battle: [source / camera-only, 60 fps](work/video-review/exposure-control-v1/street-busy/comparison.mp4),
  [full-size candidate preview](work/video-review/exposure-control-v1/street-busy/candidate-preview.mp4).
- Market: [source / camera-only, 60 fps](work/video-review/exposure-control-v1/market-pan/comparison.mp4),
  [full-size candidate preview](work/video-review/exposure-control-v1/market-pan/candidate-preview.mp4).

These are explicitly incomplete controls, **not a new automatic segmentation
result or evidence that the grain changes fixed the renderer**. Each candidate
uses a single complete native exposure and one camera similarity warp. Drawings
are neither cut into motion-label fragments nor temporally blended. However,
independent characters inherit camera motion and can reset at source changes;
their own continuous placement remains unsolved. Grain is also carried with the
source exposure. Do not accept a cleaner outline as correct independent motion.

An actual-video check demonstrates the failure, not just a synthetic warning.
In the battle's right-face window (1575,590,170,190), source pairs 1->2 and 2->3
have median matched displacement zero, with 150/152 and 146/147 matches within
one pixel. Tracking the encoded candidate at output frames 3..7 instead gives
horizontal offsets -2.271, -6.904, -11.498, -4.580, -9.148 pixels relative to
source 1 (template correlation 0.9953..0.9998). The donor change produces a
6.918-pixel reversal. The inspected market figures instead follow the camera,
so a smoother-looking market result does not validate independent motion.

Battle uses all 100 sources and 251 outputs (4.183 s); market uses all 117 sources
and 293 outputs (4.883 s). Both candidates are 1920x1080 at exactly 60 fps. Input
timing is explicitly 24000/1001, not inferred from timestamp-free PNGs. The last
source exposure holds the final measured camera position. Full-frame comparison
tiles retain the complete field of view; unknown source-border footprints are
black, not repaired or hidden by cropping. Their maximum area is 15,497 pixels
for battle and 30,157 for market out of 2,073,600 pixels per frame.

Camera ambiguity is retained in the reports: 69 of 99 battle pairs have competing
broad fits, while 30 are rated `ok`; all 116 market pairs are rated `ok` by the
existing estimator. These heuristic statuses do not establish semantic camera
identity, accurate foreground placement, or recovered hidden imagery.

Every source/candidate RGB8 export decodes byte-exact to its rendered reference,
and full comparison decodes verify frame count and exact timestamp spacing.
The RGB8 candidate decoding benchmarks measured approximately 280 fps for battle
and 356 fps for market on this machine. These are throughput measurements, not
GUI playback guarantees. RGB8 precision is explicit, not a lossless RGB16 claim.
The normal `candidate-preview.mp4` files use lossy H.264 yuv420p compatibility
encoding. All 448 regression tests pass, including 16 new exposure-control tests
and a deliberate independent-motion failure. The no-artifacts target is unmet.

## Center And Reciprocal Evidence

The latest experiment covers **103 pairs**: the previous 95 plus eight separately
frozen boundary cases. Geometric discovery, candidate matrices, grain calibration,
and the original RGB are unchanged. Two source-only restrictions test each
patch-assigned pixel at its actual center, then test the corresponding source
sample against competing target placements. Each stage can only withhold an
existing label, never add or switch one. There is no mask erosion or pixel fill.

- [Same native street pair, patch / center / reciprocal comparison](work/motion-recovery/center-native-v1/native/street-busy/pair-009/boundary-comparison.png).
- [Thin-detail grain control with error annotations](work/boundary/error-panels-v1/boundary_thin_grain-000.png).
- [Rotation/scale grain control with error annotations](work/boundary/error-panels-v1/boundary_rotated_grain-000.png).
- [Complete 70-pair controlled report](work/motion-recovery/center-controlled-v1/report.json).
- [Complete 33-pair native report](work/motion-recovery/center-native-v1/report.json).

The annotated controls show original target images with red geometry-error marks,
not reconstructed/interpolated frames. Red means wrong motion on fully opaque
support; amber means disagreement with a mixed-alpha contribution. Uncolored
pixels are not certified, and all assignment denominators remain visible.

| Synthetic split | Opaque wrong, patch | Opaque wrong, center | Opaque wrong, reciprocal | All visible assignments, patch -> reciprocal |
| --- | ---: | ---: | ---: | ---: |
| Development, 30 pairs | 27,371 | 10,131 | 395 | 167,938 -> 49,665 |
| Separate artwork, 12 pairs | 7,662 | 2,548 | 233 | 81,836 -> 24,654 |
| Grain controls, 20 pairs | 6,751 | 2,699 | 109 | 72,561 -> 19,477 |
| Fresh boundary controls, 8 pairs | 2,942 | 869 | 71 | 35,154 -> 9,562 |

Wrong still means more than one target pixel from the layer's true transform,
not a measured RGB reconstruction error. Across the 70 pairs, wrong opaque
assignments fall from **44,726 to 808**. Among mutually opaque samples (the true
source footprint and target are both fully that layer), wrong assignments fall
from 19,716 to 43. The fresh boundary set has zero remaining mutually opaque
errors, but still 71 opaque source-hidden errors and other mixed-contribution
disagreements. Native footage has no corresponding layer truth; quieter native
maps are not an accuracy verdict.

The cost is substantial: correct visible foreground assignments fall from
125,148 to 56,221. In the fresh boundary set, correct thin-detail assignments
fall from 370 to 237 out of 4,380 supplied detail pixels. The independently
isolated one-pixel line controls do survive the checks, including all 111 clean
ink samples in the separate audit; that is not full hair/prop recovery. The
weak-contrast character is missed, the occluding-pillar case still misses the
partly hidden character's motion, and the earlier faint-character cases remain
unresolved. The 188 unsupported screen-grain labels also remain because their
single candidate has no competing measured motion to veto it.
For example, the clean thin-detail figure retains only 7/510 actual detail pixels;
the partly hidden figure has 47 assigned pixels, all geometrically wrong, out of
2,180 visible pixels. The neighboring pillar's successes do not conceal that miss.

A separate [connected-support comparison](work/boundary/connected-counterfactual-v1/FINDINGS.md)
tests target-selected, center-connected aggregation before neighborhood mixing.
On five diagnosed cases, adding it after reciprocal checks removes 22 additional
opaque errors but withholds 190 correct opaque assignments. It is not integrated
as an improvement. Its implementation and source references remain an explicit
research comparison, not a segmentation model.

The new restrictions are available through `--noise-model correlated-center`
and `--noise-model correlated-reciprocal`. They remain opt-in; the existing IID
probe default and native renderer are unchanged. Complete cels, alpha, temporal
ownership, and occluded content remain unrecovered, so **no new native 60 fps
interpolation was exported and the artifact-free target is still unmet**.

The independent [103-pair audit](work/boundary/center-integrity-v1/report.json)
verifies 499 PNGs and 198 NPZ archives including the old results, reloads 36
native sources and regenerates all 70 synthetic inputs, checks exact old-95
discovery/IID/patch parity, and independently recounts every per-layer scope.
All stage-subset, prior-negative, null-label, unknown-count, and hash checks pass.
The final regression suite passes **432 tests**. A reporting-only cleanup gives
intermediate stages their correct summary types; all eight boundary cases were
then replayed with identical inference, evaluation, and artifact hashes.
That replay is retained under `work/motion-recovery/center-stages-replay-v1/`.
These integrity and regression results do not establish interpolation quality.

## Correlated-Grain Evidence Experiment

The new comparison covers **95 pairs**: the previous 42 synthetic and 33 native
pairs, plus 20 controlled grain cases. Feature discovery is unchanged. Each A/B
uses identical discovered transforms and measured/null flags; only the pixel
noise treatment differs. This is still a diagnostic experiment, not a new native
60 fps render or an artifact-free result.

- [Before/after on the user's street pair 9](work/motion-recovery/grain-aware-native-v1/native/street-busy/pair-009/grain-comparison.png).
- [Native measurements and artifact manifest](work/motion-recovery/grain-aware-native-v1/report.json).
- [Controlled geometry, grain, faint ink, and redraw measurements](work/motion-recovery/grain-aware-controlled-v1/report.json).
- [Outlined moving character with a mouth redraw and correlated grain](work/motion-recovery/grain-aware-controlled-v1/synthetic/grain_moving_mouth_redraw_correlated_partial/pair-000/grain-comparison.png).
- [Faint character whose motion is still missed](work/motion-recovery/grain-aware-controlled-v1/synthetic/grain_faint_ink_redraw_correlated_partial/pair-000/grain-comparison.png).

On street pair 9, the old high-pass white-noise estimate is **0.286** on the
0..255 scale. Source-selected low-structure patches instead show about
**1.7-1.8** levels of spatially correlated variation. The new band-matched
estimate is **1.752**, with a filtered comparison tolerance of **3.503** instead
of 1.0. Selected native patches also have substantial screen-coordinate temporal
correlation, so independent-frame noise is not assumed. These observations are
not proof that every measured fine texture is production grain.

The pair's uniquely labeled fraction changes from 15.40% to 12.52%; ambiguous
support rises from 38.38% to 63.33%, and unexplained support falls from 44.49% to
21.85%. The sky speckling is substantially suppressed, while many structural
outlines retain evidence. Neither label map represents alpha, complete objects,
or actual rendered holes. Input RGB remains untouched; filtered images are used
only for analysis.

Two screen-locked noise-only controls expose **155,675 unsupported unique labels**
under the old model versus **188** under the grain-aware model, out of 172,032
pixels. Neither flat color nor a one-dimensional gradient establishes unique
clean 2D motion. Those 188 remaining labels are failures, not successful motion
recovery. The two independent-grain controls produce no measured candidates.

Separate fine directional and opponent-color checks detect six-code ink changes
in controlled unit tests. In the automatic outlined-character cases, all 264
defined mouth-redraw pixels across four grain regimes exceed the fine residual
limit for the posthoc correctly recovered character transform. However, the
faint character's motion is missed in all four regimes, including clean input:
its 416 redraw-support pixels have no correctly registered fine evidence.
Fine compatibility is never interpreted as proof of unchanged drawing.

The broad geometry checks also expose a regression:

| Existing synthetic split | Visible denominator | IID assignments / wrong | Grain-aware assignments / wrong |
| --- | ---: | ---: | ---: |
| Development, 30 pairs | 2,997,709 | 796,018 / 19,030 | 167,938 / 39,506 |
| Separate artwork, 12 pairs | 1,351,814 | 229,299 / 10,202 | 81,836 / 11,495 |

Wrong means assigned geometry more than one target pixel from the layer oracle.
Withheld pixels remain in denominators and are not counted as correct. A quieter
map is therefore **not sufficient evidence of a better reconstruction**: the
wider fit tolerance can introduce wrong assignments, particularly when motions
are missing or pixel patches mix layer support. This experiment must not be used
as a compositing mask or a guarantee that the earlier tearing is repaired.
It remains explicit opt-in (`--noise-model correlated --compare-iid`); the probe's
IID default and the native renderer are unchanged.

A fixed-discovery [counterfactual audit](work/shot-audit/grain-regression/counterveto-report.json)
localizes the problem. In `translation_pause` pair 3, background errors increase
from 117 to 1,444: 1,058 are fully opaque background within eight pixels of
another layer and 386 lie in mixed-alpha support; none is farther away. There
are no rejected motion proposals in this pair. All 1,339 newly wrong assignments
were previously unexplained and exceeded the old fit tolerance. A patch crossing
an outline can fit character motion without establishing ownership of its center
pixel. Even a highly accurate background transform does not resolve that issue.

Retaining rejected fitted motions as unmeasured, veto-only competitors helps
some missing-background cases, but does not solve these boundary errors and can
discard correct foreground evidence. In one separate-art pair it removes 1,033
background assignments, of which only three were wrong. That counterfactual is
also not adopted as a reconstruction fix.

An independent [all-pair integrity audit](work/grain/native-audit-v1/all95/report.json)
checks all 95 new pairs and their 75 baseline counterparts: exact discovery,
candidate matrices, correspondence points, IID labels, and input pixel hash
parity; all 265 diagnostic PNGs and 170 NPZ archives decode and match their
hashes. Reloaded native source manifests and float32 pixels are unchanged, all
label counts match, and no unfitted null receives a label. Producer snapshots
match their recorded hashes. After the audit, the probe's default was restored
to IID; explicit correlated inference and the archived experiment are unchanged.
Integrity success is not a visual-quality acceptance verdict.
The final regression suite passes **378 tests**. Replaying all 20 grain cases
with explicit opt-in after restoring the default produces identical inference,
evaluation, PNG, and NPZ hashes to the original experiment. Current producer
snapshots for that replay are retained under
`work/motion-recovery/grain-explicit-replay-v1/producer/`.

## Source-Only Motion Recovery

The next-stage run is [source-only-v2](work/motion-recovery/source-only-v2-panels/MEASUREMENTS.md).
It processes **75 adjacent pairs**: thirty development pairs, twelve fresh
procedural-art pairs, and thirty-three native pairs from three local shots.
Inference receives only flattened source/target RGB, without supplied masks,
camera transforms, artwork, schedules, or ground-truth tracks. This is a
geometry/evidence stage; **no new native interpolation was exported**.

- [Fresh outlined character with a localized mouth redraw](work/motion-recovery/source-only-v2-panels/synthetic/holdout_ink_face/pair-001/diagnostic.png).
- [Fresh noisy overlap case with missed character motion](work/motion-recovery/source-only-v2-panels/synthetic/holdout_layer_overlap/pair-001/diagnostic.png).
- [Native battle, source-only feature groups and pixel evidence](work/motion-recovery/source-only-v2-panels/native/street-busy/pair-009/diagnostic.png).

The first version could let a new transform reuse a previous motion's support,
reject minority motions because they lacked majority support inside a shared
footprint, and promote an unfitted identity competitor into a pixel assignment.
The revised version uses competing training-only model proposals, distinct
support, held-out density/coverage, and an explicit measured-versus-null flag.
Independent controls check that changing validation targets cannot change fitted
proposals or their training coverage, including later proposals.

Results remain mixed. In the development rotation/redraw case, an accurate
background proposal exists in all six pairs, but competing locally equivalent
models leave only two validated. In the noisy independent-motion case, the rear
character's within-one-pixel candidate count improves from 1/6 to 5/6, while the
front falls from 5/6 to 2/6. The method is now more conservative in some useful
cases as well as in incorrect ones; these regressions remain in the report.

The separate artwork and inference code were frozen before their first combined
run. That fresh check finds a validated transform with p90 error at most one
target pixel on the defined evaluation support in **25/32 layer-pair checks**.
This is not pixel-perfect RGB reconstruction or complete object recovery.
The outlined character succeeds geometrically in 4/4 pairs. In the noisy
overlap case, the rear/front characters succeed in only 1/4 and 2/4 pairs.
Some missed cases have accurate but insufficiently supported proposals; others
lack an accurate proposal entirely.

Across the fresh cases, conditional pixel evidence assigns only
229,299/1,351,814 visible-layer pixel observations. Of those assignments, 10,202
have target-space geometric error above one pixel. Withheld pixels are not
counted as correct, and the background cannot hide missed character coverage.
These maps are therefore **not suitable as compositing masks**. Whole cels,
alpha, contours, occlusion, drawing identities, and sparse motion keys remain
unrecovered. Multiple shots from this local material do not establish
cross-anime generalization.

All 75 diagnostic PNGs and correspondence archives were checked against their
reported hashes; all nine producer snapshots match the recorded code hashes.
Every PNG decodes, no unfitted null receives a measured pixel label, and the two
identical-input ambiguity cases produce identical inference. The complete
regression suite passes **336 tests**. These are integrity/regression checks,
not an artifact-free acceptance verdict. The first development baseline remains
under `work/motion-recovery/source-only-v1/`; no holdout-driven inference tuning
was applied after the v2 run.

The linked `source-only-v2-panels` repeat only fixes diagnostic drawing order:
rejected alternatives no longer paint gray over accepted feature markers.
All 75 pairs retain identical discovery records, pixel evidence, evaluation
metrics, and NPZ archive hashes compared with frozen v2. This repeat is not a
second unseen-data test or a change to the inference algorithm.

## Independent Cel Motion

- [Continuous character placement, discrete artwork: comparison video](work/cel-motion/translation/comparison-preview.mp4).
- [Rotation and scale with discrete artwork: comparison video](work/cel-motion/similarity/comparison-preview.mp4).
- [Reference / corrected renderer / held-placement error / drawing-blend error](work/cel-motion/translation/samples/comparison-00004.png).

These are explicitly **known-layer synthetic tests**, not new versions of the
native anime shot. Two independently moving characters cross in front of a
moving background. Their artwork changes on twos and threes; their transforms
continue between and across those drawing changes. Supplied premultiplied cels,
alpha, stable registration, motion keys, and depth are inputs, not recovered
results. The adapter does not read oracle composites or source-frame pixels.

Both full 512x288 runs match the independent direct compositor exactly in
float32 across 121 output samples at 60 fps. Character translation, optional
rotation/scale, camera composition, artwork IDs, and known visibility are checked.
The deliberately wrong held-placement control has boundary MAE 23.685/23.492;
the drawing-blend control has redraw-region MAE 15.815/15.806, for translation
and similarity respectively. These controls demonstrate failures that the old
screen-held contract or ordinary pose interpolation would miss.

The `comparison-preview.mp4` files are lossy compatibility copies. Each directory
also contains exact-after-rounding RGB8 candidate/comparison videos with verified
decoded pixels and 60 fps timestamps, RGB16 samples, and a producer report.
Integer-source equality holds for this supplied fixture because its source
positions already follow the specified trajectories. It is not reintroduced as
a requirement for retiming duplicated native position exposures.

Native feature measurements are separate from that proof. Mutually matched
interior SIFT features find substantial displacements around right/lower-figure
redraws, but the useful matches are concentrated around the face or forehead,
not distributed enough to certify a whole-character transform. The central
character instead has distributed near-zero anchors across some artwork changes.
Mask centers do not supply any measured translation. Existing ten proposal
tracks also overlap and sometimes combine distinct foreground characters; they
cannot be fed directly to a per-character depth compositor as ten independent
cels. Geometry and coverage evidence are recorded in
`work/object-anchors/street0-11-native-v3/MEASUREMENTS.md`.

The current photometric diagnostics are refreshed under
`work/object-anchors/street0-11-native-v4-target-filter/`: smoothing follows the
actual source warp in target coordinates, with complete interpolation/filter
support. All 210 geometric records and cached correspondences are unchanged.
These remain conditional native measurements, not accepted rendering tracks.

## Viewing

- [Latest observed-light test at 60 fps, 0.52 seconds](work/shot-renders/street0-11-observed-light-v3/candidate-rgb8.mp4).
  This combines the all-object masks with measured light correction. The large
  orange diagonal hole is removed, but smaller flecks, incorrect glow-core
  texture, green-light tearing, and background-gap defects remain. It is not
  an accepted artifact-free result. Native RGB16 PNGs accompany the RGB8 video.
- [All four reported regions: source / previous / current](work/shot-audit/observed-light-v3-final/all-four-source-classical-current-00002.png).
- [Remaining green-light tear](work/shot-audit/observed-light-v3-final/green-light-still-torn-00023.png).
- [Whole-frame, 12-source combined-mask test at 60 fps, 0.52 seconds](work/shot-renders/street0-11-joint-v3-union/candidate-rgb8.mp4).
- [All four complaints: source / previous result / combined-mask test](work/shot-audit/v3-union-whole12/all-complaints-source-previous-union-00002.png).
  Character interiors improve; the orange glow remains visibly torn. This is
  a diagnostic clip, not an artifact-free result or a full-shot export.
- [Updated market, source timing versus 60 fps](work/layered/market-classical-v2/comparison.mp4).
- [Updated classical battle, source timing versus 60 fps](work/layered/street-classical-v2/comparison.mp4).
- [Battle, faster full-RGB8 playback](work/layered/street-classical-v2/playback-rgb8-fast-lossless.mp4).
- [Market, faster full-RGB8 playback](work/layered/market-classical-v2/playback-rgb8-fast-lossless.mp4).
- [Battle, exact RGB16 playback, 3.12 GB](work/playback16/street-full/playback-rgb16-raw.nut).
- [Experimental full-rate SAM v1 battle](work/layered/street-semantic-large-v1/comparison.mp4).
  This is a recorded experiment, not the best method or an artifact-free result.
- [Hair: source, tiny mask, large mask, refined matte](work/semantic-detail/source0/hair/source-tiny-large-alpha3-2x.png).
- [Wand: the same comparison](work/semantic-detail/source0/wand/source-tiny-large-alpha3.png).
- [Automatic object-crop hair proposals](work/semantic-crop/source0-object4/hair-comparison-3x.png).

The original MP4s are lossy viewing copies. The new `playback-rgb8-fast-lossless`
files are bit-exact after explicit RGB16-to-RGB8 rounding; they are **not 16-bit
lossless copies**. Each full-rate export also contains a
`lossless.mkv` with 16-bit RGB and `inspection/` PNG samples. Market has 293 frames;
SAM v1 battle has 251, both 1920x1080 at 60 fps. Both were fully decoded and their
aligned source/end frames checked. These older two exports predate source
manifests and rendered-pixel digests; their verifier records that limitation.
The updated classical battle also has 251 native frames at 60 fps. Its complete
lossless decode matches the renderer's pixel digest, all 100 source-file pixel
hashes match the run manifest, and aligned source/end frames are exact. No code
files changed during that run. Severe interior tears and boundary contamination
remain; lossless export integrity does not remove them.

### All-Object Native Test

All four new screenshots match output 2, at source time 0.799200799. The
previous intervention only changed the left group. Native-resolution pair
measurement recovers an archer proposal incorrectly rejected at width 640;
source-derived prompts on uncovered repeated SCREEN evidence recover the
lower creature and more of the staff. Ten automatically selected groups are
jointly tracked across sources 0 through 11. No complaint coordinates enter
mask inference. Caches, decisions, unresolved support, and artifact hashes are
under `work/shot-masks/street0-11-joint-expanded-v3/`.

Replacing classical masks outright is rejected: it discards correct fine
details on later held frames. Unioning the complete proposals with classical
support is the more useful opaque-layer candidate. It has 31 verified native
60 fps frames, including three explicitly labeled final endpoint holds.
Only the 12 source frames with candidate masks may supply its background;
the other 88 frames do not silently reuse old masks as candidate donors.
RGB16 PNGs preserve the rendered samples; RGB8 video is bit-exact only after
the declared 16-to-8-bit rounding. The default renderer is unchanged.

One genuine preceding same-shot frame was recovered from the episode. It and
15 overlapping source frames match fresh decoding byte-for-byte. The prior
frame is at 996495 ms; source 0 is at 996537 ms. This independent observation
supports SCREEN motion for the opaque figures before source 0 redraws into
source 1. `work/shot-audit/preceding-verified/` records PTS, pixel hashes,
camera hypotheses, and separately labeled single-pair witnesses.

On that independent source-0 SCREEN support, output-2 severe deviations above
10/255 decrease as follows. These are conditional pixel deviations, not a
ground-truth visual-artifact count:

| Region | Classical | Combined Mask |
| --- | ---: | ---: |
| Right creature | 3833 | 39 |
| Lower creature | 2385 | 72 |
| Armored archer | 764 | 171 |

The glow retains its obvious diagonal hole and is not accepted. Across all 27
genuinely interpolated outputs, repeated SCREEN-supported severe deviations
decrease from 1311 to 914, but WORLD-supported deviations increase from 8533
to 9944. Some semantic additions freeze real background gaps. At output 7,
286 of 294 severe left-gap errors lie in semantic-only foreground support;
eight arise in the expanded matte. Whole-frame and multi-phase inspection,
not the improved character crops, determines the failed acceptance verdict.
See `work/shot-audit/v3-union-whole12/REVIEW.md`.

Further gap and outline experiments remain separate. Small enclosed holes can
be filled only with observed SCREEN support and no WORLD counterexample;
WORLD carving preserves direct SCREEN counterexamples even across redraws.
An external thin-structure candidate uses the recovered prior observation,
raw RGB agreement, and bidirectional occlusion-footprint checks. It adds 9181
source-0 mask pixels, of which only 40 have independent future SCREEN support;
the remainder are unresolved after the redraw. Its prior observation is now
a constraint, not a held-out quality check. These refinements do not solve
alpha or light compositing.

### Rejected Light Compositors

Fourier source-difference transport reconstructs a held additive synthetic
almost exactly (0.00023/255 MAE), but opaque boundaries produce global ringing.
Localized and confidence-gated variants either ring or freeze background
motion. The explicit periodic-plate control also shows that zero observed
temporal residual need not identify the missing fractional image.
Results: `work/temporal-plate-local/`.

Rejecting inpainted background does not remove the native glow tear: many
offending pixels use the glow-bearing current source as supposedly clean
background. Stricter donor-consensus gates remove the ring but create patchwork
forest freezes. An independent additive control worsens from MAE 0.452 to
3.122 under that fallback. These gates are rejected, not integrated.
Results: `work/observed-only/street0-11-joint-v1/`.

Spaced later sources visibly reveal much of the forest behind the glow, but
the first strict WORLD classifier recovers only 1329 of 37105 diagnostic
glow-region pixels and no complete fractional sampling footprint. This is a
classifier-coverage limitation, not proof that the background was never
observed. Aligned donor images and evidence are under
`work/long-plate/street-source0/`.

### Observed Light Experiment

Extending repeated WORLD agreement through neutral components connected to
textured WORLD seeds recovers 35308 of 37105 glow-region pixels from later
observed sources. Of those diagnostic pixels, 31992 have complete current and
fractional-target sampling footprints. Unknown background is still explicit;
no RGB is filled or generated. The repeated-flat-cel control rejects neutral
agreement without a connected textured background seed.
Results: `work/long-plate/street-source0-neutral/`.

Source-anchored additive and SCREEN-blend corrections both remove the large
orange diagonal hole, but additive transmission introduces conspicuous forest
texture. On the genuine preceding/source-0 pair, the main automatic light
component has conditional photometric MAE 7.123 for held pixels, 2.542 for
additive light, and 1.978 for SCREEN blend. These are observed-pair fits, not
fractional-frame ground truth. Smaller flecks remain in the SCREEN candidate.

Positive source-minus-background residual alone is rejected as a light detector:
it also selects missed hair and fur tips. Component-level model selection now
requires adequate identified support and a clear measured improvement over
holding the pixels. An independent threshold/noise sweep retains the main glow
while rejecting the observed hair/fur false positives. This cannot certify each
pixel of an accepted component. The ungated experiment remains separately
recorded under `work/additive-plate/street-source0/`; independent component tests
and a gated native frame are under `work/shot-audit/component-gating/`.

Fit statistics require complete 9x9 observed plate neighborhoods before Gaussian
smoothing. Producer artifact hashes, source manifests, camera matrices, baseline
timing, and exact RGB16 baseline replay are checked. None of these integrity
checks prove the plate or compositing model correct.

Whole-frame sequence auditing also found a 176-pixel forest branch falsely
accepted as additive light. Both adjacent pairs passed the light-versus-hold
test, but literal camera-warped source RGB explained it better. The exporter now
compares WORLD and light models on identical observed pixels, preserving the
baseline when WORLD is a reliable competing explanation. The main glow remains
supported; the branch correction is vetoed. A separate adjacent-pair hold veto
prevents a passing light fit from overriding a reliable held observation.
The current sequence is `work/shot-renders/street0-11-observed-light-v3/`:
31 native frames, 27 genuinely interpolated samples, three labeled final holds,
exact source anchors, zero edits outside eligible support, and exact decoded
RGB8 pixels/60 fps timestamps. The first two light sequence versions remain
recorded as rejected controls. No default renderer behavior is changed.
Accepted support is not temporally stable: adjacent well-fitting held pairs
have roughly 11406 to 13388 changed support pixels (IoU 0.796 to 0.836). There
is no whole-component model switch, but the proposal and observed-hole masks
can still cause flicker. Exact frame timing does not establish smooth visual
results. Final multi-phase evidence is under
`work/shot-audit/observed-light-v3-final/`.

The remaining bright orange center is not well described by uniform SCREEN
transmission. Automatically selected bright-core held-out samples favor holding
the source (MAE 0.281/0.377 across two folds) over SCREEN (3.585/3.768). Local
transmission estimates depend strongly on spatial pooling; the smallest window
has no samples surviving the independent holdout guard. This is evidence against
the current light model, not permission to substitute an unvalidated fitted
field. See `work/transmission/street-previous-source0-local-v2/`.

A conservative local held-core diagnostic passes mixed opaque-core/translucent-
halo synthetic controls with added noise, but its native support is only 525
renderable pixels in 16 islands. Boundary corrections reach a 17.17-level 95th
percentile and leave visible flecks. It is rejected for video integration.
Results: `work/local-light-hold/street-source0-world-v2/`.

The green-light contour tear at output 23 is retained unchanged: its source-9
evaluation box has no known plate pixels. Testing all eight spacing-eight donor
cohorts covers every interior source 1 through 98 without recovering repeated
support there. Some individual forest observations exist, so this is not proof
of absolute unobservability. Non-multiple-of-eight donor pair separations remain
untested. The cross-cohort merged plate also introduces substantial disagreement
holes elsewhere and is not a replacement render plate.
Results: `work/long-plate/street-all-cohorts/`.

### Playback Stalls

The FFV1 archives have valid 60 fps timestamps but are too expensive to decode
in realtime here: about 3 Gb/s, with single-thread decoding around 3 fps and
automatic-thread decoding around 21-24 fps on the measured 60-frame windows.
Only the final held frames repeat; the encoded sequence is not freezing midway.

The new full-RGB8 QP0/fastdecode copies preserve every frame and have exact
60 fps MP4 timing. Full-clip automatic-thread decode measured 338 fps for battle
and 363 fps for market. Headless mpv decoding measured 347 and 356 fps respectively;
this is a throughput measurement, not a claim about GUI presentation on every
player. All decoded bytes match the explicitly quantized reference. Rounding
loses at most 128/65535 per channel, less than half one 8-bit level. The original
16-bit archives remain untouched. These copies preserve the existing visual
defects; they fix playback throughput only. Sidecar JSONs record commands,
hashes, timestamps, quantization error, repeats, and benchmarks.

A subsequent true RGB16 test also succeeds: uncompressed BGR48 in a NUT
container, 3,122,850,877 bytes, all 251 frames matching both the FFV1 archive and
renderer digest exactly. No quantization or subsampling occurs. Full-file
headless mpv measured 269 fps; a direct-I/O read measured about 4.82 GB/s, above
the approximately 747 MB/s required at 1080p60. Alternative FFV1 context-0/16-
and 32-slice configurations remained near 32 fps. This large local-player file
solves the measured decoding bottleneck without reducing precision. It still
contains the original tears. Details: `work/playback16/street-full/report.json`.

### Raised-Arm Interior Tears

The user's screenshot was reproduced bit-for-bit at output1 of the classical
battle export. Internal mask gaps assign different parts of one opaque figure
different motion. Background resampling across those gaps introduces the large
slits; the temporal matte and physical opacity bound do not create their geometry.

Source0-to-source1 contains a redraw, so local color coincidences there cannot
establish object motion. The following coherent face pairs support screen hold:
source1-to2 has screen MAE 0.784 versus camera-aligned MAE 30.856. A camera-only
warp looks cleaner but is not a valid ownership fix.

[The diagnosis](work/interior-tears/source0/diagnosis.md) includes stage maps and
exact pixels. A manually selected, hole-filled SAM proposal reduces deviation
from the held source on the added region from 10.895 to 0.338, but leaves face
and arm artifacts. This is a diagnostic intervention, not an automatic solution
or a ground-truth contour. Automatically filling only enclosed proposal holes
also fails to stabilize the complete figure's exterior contour.

### Tracked Crop Diagnostic

Source-derived object crops substantially improve the contour, but the largest
left-group proposal still fails the existing stability threshold (0.786 versus
0.80). A separately labeled diagnostic tracks that rejected crop from source1
back to source0 and forward through source3. Its report explicitly records
`automatic_selection_passed=false`; this is not promoted as an automatic fix.

- [Source / classical / tracked-mask crop](work/interior-tears/tracked-crop-native/source-classical-candidate-00001.png).
- [Native RGB16 candidate frame](work/interior-tears/tracked-crop-native/candidate-00001.png).
- [Four-source, 60 fps RGB8 diagnostic clip](work/interior-tears/tracked-crop-native/candidate-rgb8.mp4).

In the displayed crop, deviation from the held source falls from 3.629 to 0.404;
pixels above deviation 10 fall from 14,618 to 2,264. These are **source-deviation
controls, not ground-truth accuracy scores**: the crop includes some background
that should move. The larger mask can incorrectly cover forest gaps between
figures, and edge defects remain. The 11-frame native-size video is verified
bit-exact after RGB16-to-RGB8 rounding, with exact 60 fps timestamps.

An independent same-pair audit confirms 2,321 newly screen-masked pixels in a
forest gap consistently favor camera motion across both source1-to2 and
source2-to3. The largest connected region has 411 pixels; its camera/screen
residuals are 0.852/11.448 in the first stable pair. This is why improved torso
appearance alone cannot promote the larger mask. Maps and crops are in
`work/semantic-video/street0-3-rejected-crop1-large/pair-audit/`.

A first world-seeded gap cut is rejected: its weak foreground prior lets the
cut remove 176/1,535/235 pixels separately supported as screen-held in sources
1/2/3. Preserving known background alone is insufficient. Source0 has only 22
world witnesses that survive both conservative transport and current-patch
agreement, so its larger uncertain gap cannot be certified from this short
window. The failed experiment remains under
`work/semantic-video/street0-3-gap-carve/` and is not used by the renderer.

The subsequent symmetric cut treats unambiguous screen and world witnesses as
hard constraints, excluding conflicting labels. Its witness preservation is a
solver contract, not an independent accuracy score. The rerender is saved under
`work/interior-tears/tracked-gap-refined-native/`, including
[the latest source / classical / candidate crop](work/interior-tears/tracked-gap-refined-native/source-classical-candidate-00001.png)
and [the short RGB8 diagnostic clip](work/interior-tears/tracked-gap-refined-native/candidate-rgb8.mp4).

At source time 2.397602, 132 world-witness pixels survive the full cubic sampling
footprint. Their mean error against the current-source camera-warp control is
0.001 for classical, 5.930 for the unrefined tracked mask, and 0.098 after the
symmetric refinement. Error-above-10 counts are 0/25/0. Thus the measured local
regression is largely repaired. This does not certify the remaining pixels,
resolve source0's missing evidence, or fix the other objects/effects. Full-frame
inspection still shows defects, and the default pipeline remains unchanged.

`cadence/object_motion.py` now measures whole-object motion on common textured
support from one observed pair at a time. It explicitly abstains on redraws,
mixed motion, and insufficient evidence. A real crop test rejects source0-to1
as `neither_model_fits` and identifies the following held pair as screen motion
(0.302 versus 29.131 mean residual over the same tested pixels). It does not
automatically carry ownership through redraws, certify contours, or change the
default renderer.

One anime-specific IS-Net baseline was also tested with official pinned code
and weights. An official illustration control works, but these two video frames
yield no foreground at the normal 0.5 threshold, even with a model-input-only
gamma variant. That branch is rejected; its empty masks are not used for
composition. Reports are under `work/anime-matte/`.

## Independent Tests

All errors below use mean absolute BGR differences on the 0..255 scale.

| Experiment | Classical | SAM v1 | Interpretation |
| --- | ---: | ---: | --- |
| Clean seed17, all MAE | 1.4073 | 1.4254 | Model regression |
| Clean seed17, boundary MAE | 3.8924 | 4.2312 | Model regression |
| Street even-only, raw MAE | 5.9245 | 7.1650 | Model regression |
| Street even-only, screen-agreement MAE | 1.5413 | 5.1572 | Missing character support |

The clean fixture has 18 inputs and 34 tested fractional timestamps at 320x192.
SAM v1 improves mask IoU from 0.826 to 0.940 but introduces 5,706 newly erroneous
pixels above error 10. Better mask overlap does not establish better composition.
The street test supplies only 50 even frames at 640x360; omitted odd frames never
enter camera, masking, or rendering. Local agreement scopes are diagnostics, not
ground-truth layer ownership. Neither result measures the full-rate 1080p export.

Reports, exact outputs, and worst-error crops are under
`work/semantic-evaluation/pilot/fixture-seed17/` and
`work/semantic-evaluation/street-even100/`.

### Fresh Updated Experiment

The updated component filter was then tested with fresh inference on all 18
seed17 sources. The same resulting masks were rendered with two donor policies:

| Independent metric | Classical | Updated SAM, mask-only donors | Updated SAM, evidence donors |
| --- | ---: | ---: | ---: |
| All MAE | 1.4073 | 1.3755 | 1.4769 |
| Boundary MAE | 3.8924 | 3.7586 | 4.9104 |
| Screen foreground MAE | 0.0340 | 0.0930 | 0.2962 |

The component fix helps here, but stricter donor rejection creates more spatial
fill and worsens edges. Neither policy meets the target; even the better average
comes with new local errors. The evidence policy preserves an explicit distinction
between eligible observations and inferred fill, not a claim of superior pixels.
Results: `work/semantic-evaluation/v2-evidence/fixture-seed17/`, with the same-mask
counterfactual under `mask-only-diagnostic/`. Every source timestamp is exact.

Four classical noise/compression controls are summarized in
[the validation report](work/bench/classical-final-summary.md). Heavy noise and
compression remain failure cases, not solved by increasing compute.

## Diagnosed Defects

- Hair strands are absent in the full-frame model logits. Radius-3 matting does
  not recover them. Automatic object crops produce finer candidate contours, but
  are not yet a validated complete refinement stage.
- Radius-3 matting restores 148 of 149 enclosed wand-mask holes above alpha .95
  in the inspected source0 region. That local result does not certify the wand.
- Wider matting and motion-grown boundary masks grabbed nearby background.
  Those trials were rejected, rather than adopted for better average coverage.
- A disconnected world fragment was accepted inside a large screen proposal.
  The new component veto fixes the diagnosed target: error 127.99 to 9.96.
  A cached-mask causal A/B removes 1,994 error-above-10 pixels but adds 400 others.
  This is not a fresh run of the complete updated inference pipeline.
- Missing semantic masks could make foreground pixels eligible as background
  donors. Separate donor eligibility now prevents that controlled contamination;
  excluded content may still require explicitly marked, approximate spatial fill.

Twenty-frame SAM video tracking follows an observed object through redraws, but
one tracked torso retains conflicting motion evidence. Tracking identity alone
does not establish how its geometric motion should be interpolated.

No browser or realtime port has been attempted; native fidelity is still the
blocking problem. Future work must validate fine contours and temporal ownership
together, including accessories, transparent effects, and independently moving
layers. Missing drawings must not be silently treated as known camera background.

The updated automated suite has 124 passing tests. These protect source identity,
camera and mask contracts, donor exclusions, evaluation isolation, and export
integrity; they are not a blanket visual-quality acceptance test.

## Full-Shot Layered Review, 2026-09-06

The current complete battle render is
`work/video-review/battle-full-layered-v2/`. Its comparison contains only the
original source and the current technique for all 251 output frames at 60 fps.
It does not splice a short prototype into older camera-only output.

The source-bound pipeline now supplies 12 keyed instance tracks, full-shot
observed/desired placement arrays, native opaque-contour model mattes and a
full-camera-path background atlas. Actual within-hold registration is retained;
20 feature-poor photometric holds have explicit approximate registration priors.
The truncated first redraw is excluded from velocity-prior estimation, without
discarding its measured source registration. Some early foreground motion
still uses approximate head-reference priors.

Compositing allows positive bounded P+Q light offsets instead of forcing every
mixed pixel into ordinary alpha foreground color. Coincident layer/camera
transforms reduce to one original-source warp, with no integer-clock bypass.
All four exports passed complete decoded frame-count and 60 fps timing checks;
the RGB8 audit stream also matches the rendered pixels exactly.
The current automated suite passes all 656 tests; this is not a visual-quality
acceptance result.

The result is not artifact-free. Native review still finds clipped incoming
artwork near 0.5 s, broken occlusion regions near 1 s, and fragmented bowstring,
staff and clothing details later in the clip. Inferred opacity, incomplete
accessory ownership and missing hidden artwork remain substantive failures.
The output directory contains the detailed report, separate visual notes and
an independent decoded-motion audit. No browser port was attempted.
