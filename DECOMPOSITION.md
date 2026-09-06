# Whole-Shot Decomposition

## Contract

Recover a shot as persistent layers, each with stable local coordinates,
independent observed placement, and a discrete sequence of drawings. Interpolate
geometry, including character placement, without morphing or crossfading art.
Original source data remains immutable. Noise-insensitive analysis does not
replace output pixels or establish a perfectly separated grain layer.

The previous native implementation and its final inputs/videos are preserved at
`work/checkpoints/2026-09-06-native-layered-v2/`. The new modules do not modify the
existing conversion commands or consume the previous manually keyed masks.

## Active Test Scope

The current priority is native-HD artwork with whole-pixel placement. Query
translations are interpolated from supplied source anchors and then rounded to
the nearest native pixel; drawings still change discretely. Source observations
are never rounded into a different motion model. Rotation, scale, skew and
subpixel/blur quality remain in the earlier separate stress controls and are
not current acceptance requirements. Higher resolution alone does not resolve
grain, hidden-content or layer-identity ambiguity.

`cadence/integer_drawing.py` specializes the same constrained color/opacity
least-squares model for exact integer translations. Each texel has an independent
four-variable system, so streaming sufficient statistics replace the general
sparse image-sampling system. This changes execution cost, not the physical
objective. It rejects fractional source transforms instead of silently snapping
the observations. The earlier fractional sampler and its tests are preserved.

`eval/hd_drawing_fixture.py` now provides a lazy 1920x1080 scene with fresh
520x680 line art, whole-pixel transforms, complementary foreground occlusion,
clean/grain observations and a predeclared source holdout. The clean control
passes full-frame source and 60fps query reconstruction (maximum output error
0.000267 on a 0..255 scale). The grain control fails, with errors up to 131.667831.
The higher resolution improves the sharpness test but does not fix grain-driven
opacity/color ambiguity. Current videos and evidence: `work/decomposition-v3/README.md`.

## First Implemented Stage

- `cadence/analysis.py`: immutable supplied originals, separate spatial analysis,
  coarse cut/transition evidence, and source-selected nuisance estimates. Grain
  is explicitly not temporally calibrated. Uncertain transitions remain barriers
  to temporal aggregation, without automatically becoming confirmed shot cuts.
- `cadence/registration_graph.py`: cached spatially distributed feature matching
  over adjacent and longer observation intervals. Every rejected link and
  competing transform is retained. A reference-coordinate spanning forest and
  direct-versus-path cycle checks expose inconsistent motion. This is geometric
  candidate evidence, not recovered character identities or a camera solution.
- `cadence/drawing_recovery.py`: one canonical support/donor map for a supplied
  drawing identity, using complementary registered observations. Opaque,
  transparent, and unknown are separate states. Conflicting observations remain
  unknown. Original donor RGB is sampled directly, not temporally averaged.
- `eval/decomposition_fixture.py`: an independent two-drawing fixture with crop
  changes, occlusion, one-pixel appendages, rotation, and correlated grain.
  Recovery inputs contain observations and supplied geometry/support, never the
  hidden artwork. Evaluation alone supplies background and occluder context.
- `probes/probe_decomposition.py`: source reconstruction checks, diagnostic 60fps
  fixture exports, and source-only native registration reports. Output directories
  must be new. Producer copies, hashes and full native source manifests are saved.

## Initial Findings

The integer-placement control reconstructs all 49 original frames exactly and
recovers both complete one-pixel staffs from complementary observations. An
always-occluded body region remains unknown. This tests supplied-identity,
supplied-registration recovery, not automatic layer discovery.

The rotated/subpixel controls do not pass. Binary observation support cannot
certify their fractional-alpha appendages. More importantly, canonical sample
agreement can coexist with incorrect colors at new sampling phases: already
resampled source pixels mix fine ink and adjacent paint. Moving those source
pixels again is not the same as rendering the original latent artwork.
Correlated grain also makes a fixed color threshold less discriminating.

The `known` mask therefore means supported sampling, not accepted reconstruction
quality. Full-denominator reconstruction metrics independently report unknowns
and color violations. Failed stress controls are exported as diagnostics, never
promoted because their support masks look plausible. Red in the new review video
marks unknown output; normal colored occluders belong to the fixture itself.

This exposes the next substantive recovery requirement: fit a canonical drawing
and its sampling/compositing model to all applicable observations, with explicit
uncertainty, rather than assume a warped observed cutout is the original art.
No forward-error-driven pixel removal has been added to disguise that failure.

## Joint Inverse Drawing Recovery

The next stage is separate from the original-donor primitive above:

- `cadence/inverse_drawing.py` jointly fits canonical premultiplied color `P`
  and opacity `alpha` from the forward equation
  `I = W(P) + (1 - W(alpha)) * B`. It uses all eligible training observations of
  one supplied drawing identity, with physical bounds but no spatial smoothing,
  inpainting, residual-driven pixel exclusion, or inferred motion.
- `cadence/sampling_operator.py` models the installed OpenCV affine sampler,
  including its different float32 and float64 paths. This prevents a mismatch
  between the fitting and rendering rasterizers from masquerading as missing art.
- `cadence/inverse_observability.py` separately assesses numerical rank and
  conditioning of the undamped observed-variable system. Coverage and local
  color/opacity evidence alone cannot detect global sampling aliases.
- `eval/inverse_drawing_fixture.py` supplies independent noisy observations,
  clean below-layer plates, drawing identities, transforms, and visibility.
  Alpha labels are optional and omitted in the review run. One in four source
  frames is held out before fitting. Translucent detail and one-pixel appendages
  remain in the test; always-hidden content remains unsupported.
- `probes/probe_inverse_drawing.py` tests held-out source frames and new 60fps
  query positions. Its renderer receives background/occluder context and query
  geometry, never target artwork. Original noisy observations and producer
  code are archived alongside the results.

This is conditional recovery, not automatic decomposition. The clean background
plates, drawing partition, occlusion, and exact query transforms are supplied
controls. They are not recovered from anime. The fitted output is a signal
estimate: original grain is retained in the observation archive but **has not
been restored to the rendered result**. A correlated-noise holdout is an unseen
frame, not an independent noise realization. Numerical rank and solver
convergence do not establish faithful original artwork under a wrong model.

Canonical-crop boundaries are explicit. Unless complete transparent exterior is
supplied, observations mixing the crop with unknown exterior are not valid
fitting equations. Unknown output is shown in red; it is never filled by treating
an unobserved region as transparent.

The current clean rotated control has maximum supported 60fps output error
0.003471 on a 0..255 scale and recovers the complete thin/translucent features.
It still has unknown newly exposed output. With correlated grain, maximum
supported output error reaches 24.444237, and canonical opacity/color errors are
larger still. All fits converge, but none passes full-frame conditional recovery.
Numerical rank does not establish adequate information relative to grain.
Results, limitations and the new review video: `work/decomposition-v2/README.md`.

## Native Motion Audit

`probes/audit_registration_cycles.py` audits the retained battle registration
hypotheses without changing the renderer. All 79 failed loops in the first
registration graph switch feature identity at a neighboring-link join: one
edge follows stationary character art, another follows panning scenery.
Independent per-cycle alternatives selected by shared feature identity, not
closure error, reduce median closure error from 3.865 to 0.020 analysis pixels.
These are not a globally solved set of layer trajectories.

Native source-patch checks confirm both material cohorts. The audit also finds
a weak near-duplicate model vetoing a broad pan candidate, and two loops whose
identity switches cancel numerically. The next motion step is to connect
persistent material hypotheses before integrating reference transforms, with
separate alias handling. Smoothing the mixed graph would conceal the problem.

Details and bound input evidence: `work/decomposition-v2/motion-audit/README.md`.

## HD Grain Recovery Experiments

The unchanged native-HD integer fixture now has separate, explicitly prior-based
grain experiments in `work/decomposition-v4/`. They do not replace the archived
unregularized v3 results or recover supplied scene controls from anime.

- `cadence/noise_calibration.py` estimates training-only BGR nuisance covariance
  and spatial/temporal correlations from candidate background-null tiles. It
  reports selection assumptions and mean bias, not a proof that texture is grain.
- `cadence/material_support.py` proposes exterior-connected transparency from
  low residual evidence with a protected boundary band. Weak disconnected art can
  be erased, so these proposals must never become claimed measured opacity.
- `cadence/spatial_integer_drawing.py` adds a fixed, noise-scaled Huber-TV prior
  on alpha only. Colors are still eliminated under the original physical bounds;
  no recovered-color blur, source filtering or inferred opacity labels are added.
  Data-only support/rank remain unchanged. Zero prior reuses the exact original
  arrays and numerical certificate, including any original nonconvergence.
- `cadence/preconditioned_integer_drawing.py` solves the same objective with
  diagonally scaled variables and a larger iteration budget. Its convergence
  check remains in original alpha coordinates; scaling is not added fit damping.
- `probes/probe_hd_noise_recovery.py` keeps training calibration/fitting separate
  from evaluation, binds source bytes, scores all original and intermediate
  frames, reports thin/partial-alpha regions, and exports native-size comparisons.

The independent `eval/test_alpha_prior_limits.py` control also demonstrates a
real model limitation: small correlated residuals can favor incorrect edge alpha
while alpha-only TV has equal cost. More optimizer steps cannot resolve that
ambiguity. These are development comparisons with frozen model settings, not an
untouched final validation set. Grain restoration remains unimplemented.
Details, failed controls and actual video files: `work/decomposition-v4/README.md`.

## Offscreen Entry And Exposure Selection

`eval/hd_entry_fixture.py` adds a separate native-HD entrance without modifying
the original HD scene: the character starts at x=-520 and moves 22 pixels per
24fps source sample. Its canonical canvas is fully inside the viewport at one
second. The existing drawing changes, thin details and foreground occluders stay.

`cadence/viewport_exposure.py` selects whole canonical drawings, not patchwise
pose combinations. Prefer later observations of the same drawing when available.
When a held drawing lacks a never-observed offscreen strip that becomes visible,
the following source drawing can replace it only if all unoccluded output pixels
are supported. A different drawing ID explicitly advances the artwork exposure.
Original source anchors retain their original drawing. Selection is latched
within a source interval and reset when its source index changes, including
boundaries between output samples. Unresolved pixels inside the old viewport do
not become a viewport-clipping trigger; fractional occluders do not hide unknowns.
This policy currently accepts exact integer translations and a shared canonical
canvas, not arbitrary transforms or automatically established layer identity.

Two distinct checks are archived in `work/decomposition-v5/`:

- `entry-recovery`: full two-second clean RGB inverse recovery using 37 training
  observations and 12 held-out source frames. It reuses future same-art evidence,
  not supplied RGBA crops or early-art fallback. All 121 output frames have
  complete visible support; maximum error is 0.0003624 on a 0..255 scale.
- `entry-crop-policy-v2`: one-second component test using only supplied visible,
  unoccluded source-layer RGBA crops. All 61 output frames match the independently
  declared fallback reference exactly, with zero unknown output. Eight frames use
  the next artwork early, by up to 1/30 second. Differences from strict held-art
  timing are reported separately, not relabeled as zero-error reconstruction.

The component window ends before pillar disocclusion. Negative controls retain
unknown pixels when both candidates are incomplete, and reject using viewport
fallback to conceal foreground-disocclusion or numerical-observability failures.
Neither check establishes automatic anime decomposition or noisy recovery.
Existing grain experiments and their failures remain unchanged. The new small
`eval/color_line_fixture.py` supplies separate color/alpha ambiguity controls for
that unfinished work; no new color-line recovery result is claimed here.

## Grain Covariance And Color Consistency

The separate v6 experiments do not replace the passing clean entrance renderer.
`cadence/covariance_integer_drawing.py` uses training-calibrated BGR covariance
in the physical P/alpha data fit. A positive, explicit model-error floor avoids
treating empirically shared-channel grain as perfectly known chroma. Twenty-seven
color-face solves retain coupled color bounds; channelwise clipping would solve
the wrong weighted problem. Isotropic covariance reuses the baseline exactly.
Support and its unweighted rank diagnostics remain unchanged, not a GLS
conditioning or statistical-confidence certificate.

`cadence/color_line_integer_drawing.py` tests a different, small-canvas model:
an alpha quadratic from PyMatting color-line windows wholly inside observed,
unoccluded training support. `cadence/profiled_box_newton.py` supplies an opt-in
projected Newton-CG solve of that same objective, with original-coordinate
convergence checks. No additional ridge or changed prior is hidden in the solver.

The new evaluation in `probes/probe_color_line_recovery.py` checks recovered
P/alpha/F and fixed novel backgrounds as well as source holdouts. This exposes
wrong latent artwork that matches the original backgrounds closely. Converged
color-line fits still fail those transfer tests; their lower objective is not
evidence of correct art. No prior increases measured support or fills hidden art.

On the unchanged native-HD grain fixture, covariance weighting reduces output
pixel instances over 4 levels from 60,266 to 54,768, but maximum error remains
131.667831. Clean results remain unchanged. Grey background variation aligned
with shared grain does not acquire new alpha information from channel weighting.
The noisy candidate is not promoted and no replacement preview was generated.
Fixed settings, archived comparisons and detailed failures: `work/decomposition-v6/README.md`.

## Grain-Aware Review And Window-Scatter Control

The latest native covariance result now has full source/result and standalone
60fps playback exports in `work/decomposition-v7/covariance-review/grain/`.
These reproduce v6 source hashes, fitted arrays and scores exactly; they are
new review exports, not a claimed quality improvement. All four preview/RGB8
files have 121 decoded frames and exact timestamps. No grain restoration or
automatic anime decomposition is implied.

`cadence/local_noise_scatter.py` measures actual centered residual-window BGR
scatter from exactly the existing calibration-selected training tiles. The
small `cadence/noise_ridge_integer_drawing.py` treatment adds that measured
scatter to the color-line regression ridge. It changes only analysis guide
coordinates, leaving source pixels, physical data LS and data-only support/rank
untouched. It is an explicit robustness prior, not noise subtraction.

The six unchanged controls converge but still fail novel-background artwork
checks. Two of three noisy controls have more above-threshold errors than the
original converged color-line model. This treatment is not promoted to native
HD. A follow-up correlation-preserving aggregation corrects artificial secondary
noise directions introduced by componentwise tile medians, but still fails the
artwork checks. Both versions and their frozen producers are retained.

The covariance review runner now also accepts `--fixture entry` for the approved
offscreen-entrance scene, with correct video labels and separate scene archives.
Clean fitted arrays and decoded output remain byte-identical to v5. This does
not use supplied RGBA crops or apply the failed small-canvas priors. Videos,
exact scores, limitations and reproduction commands: `work/decomposition-v7/README.md`.

## Whole-Shot Evidence And Grain Controls

The v8 experiments preserve every prior archive. The failure audit identifies
both false opaque background and falsely transparent foreground in low-contrast
background contexts. Blanket foreground-color TV and selective shared-color
cohorts both fail adversarial artwork checks. The latter can erase genuine
foreground even while satisfying its source-cost allowance; neither prior is
promoted to the native renderer.

The original covariance audit fits 37 sources and withholds 12. A separate
`probes/probe_v8_full_input_covariance.py` final-shot refit uses all 49 available
source RGB frames without changing the solver settings. All source scores in
this experiment are explicitly in-sample. Independent 121-frame fixture scoring
starts after fit files freeze. The clean entrance remains accurate (maximum
0.000213623 code levels). Grain violations fall from 58,449 to 42,608, but maximum
error remains 130.285. Additional shot evidence helps without resolving the
low-information opacity ambiguity.

Grain transport has two separate controls. Oracle-clean subtraction isolates
sample transport; actual fitted subtraction measures how reconstruction errors
contaminate a purported noise residual. Exact source anchors after residual
readdition are algebraic identities, not heldout recovery evidence. The original
37-input fit residual contains artwork errors above 130 code levels. With the
all-input fit that falls to 4.2835, but interpolated queries still have large
errors when their backgrounds differ. Residual restoration alone is not a
grain-extraction solution. Full videos and negative results:
`work/decomposition-v8/README.md`.

`cadence/cross_art_integer_drawing.py` tests sharing individual P/alpha texels
across supplied drawing identities on a common canonical canvas. Separate
per-art source-cost budgets constrain a joint GLS candidate; no source support
or numerical rank is promoted. Two fixed budgets lower noisy fixture violations
from 42,608 to 26,278 and 25,078, but also introduce 6,271 and 6,525 new violations.
Maximum error remains at least 124 codes. Independent camouflaged-redraw controls
show that low source cost cannot certify unchanged artwork. Clean output is
unchanged. All full native videos are exported and verified; this is still an
unpromoted prior, not a solution to layer extraction.

`probes/probe_v8_current_fit_residual.py` imports the completed all-input fits
without refitting. The cross-art budget-1 residual-restored review preserves
original source anchors and has no clipping or unknown output, but still has
24,916 query pixel instances above four codes. The restored source residual
contains model error as well as grain; it is not relabeled as extracted true noise.

`cadence/contextual_color_transfer.py` is a separate source-context prediction
component, not an extracted RGBA asset. It combines same-art observed RGB using
convex source-pair weights chosen only by supplied background colors. Remaining
background change is corrected with a frozen alpha estimate. This limits the
effect of uncertain alpha near observed contexts, but still fails far outside
them. Its evidence availability is distinct from matte identifiability, and
transported grain is a convex mixture, not unchanged original noise samples.

`cadence/material_identity_graph.py` now connects cached feature identities
between retained motion hypotheses. Paths carry actual correspondence witnesses
without replacing lost ones from unrelated parts of a broad hypothesis. Equal
motion and numerical cycle closure do not establish material identity. The real
battle audit retains contradictory witnesses and rejected aliases, including two
geometrically passing loops that switch material. This stage produces evidence,
not automatically segmented layers or final motion trajectories.

## Image-Only HD Motion

`probes/probe_hd_entry_motion.py` separately consumes only the 49 original RGB
composites per case. Neither masks, clean backgrounds, target motion nor drawing
identity enters extraction. All proposals and material-identity graphs freeze
before fixture labels are used for scoring. The inverse-recovery source holdout
is not reused as a claimed independent motion-validation split.

Native-resolution proposals improve target-motion availability compared with
640-wide analysis, but strongly correlated screen-space grain creates persistent
stationary feature tracks. In grain, the global selector changes from 151
background-compatible choices at 640 to only 42 at native resolution, with 97
stationary choices. Feature identity alone does not establish authored material.

A fixed native analysis-bandwidth control suppresses much of that confound:
155 background choices and one stationary choice. It also loses fine entry
evidence, reducing validated target links from 144 to 113 out of 181. These are
controlled diagnostic outcomes, not automatically chosen settings or completed
trajectories. Source pixels and output artwork are never blurred by this analysis.
Reports and source/producer verification are in `work/decomposition-v9/`.

`cadence/alias_family_validation.py` now tests a narrowly scoped validation
overlay: complete-link parameter families and their representatives are built
only from training correspondences, then checked against other families on the
unchanged spatial holdout. Two rejected HD motions gain representative support;
2,777 complete-pool singleton checks reproduce original validation exactly.
Original estimates and flags remain unchanged. Missing original competitors
block new certification, and supported families remain explicitly unresolved,
not inferred semantic layers or unique motion. The broader-patch motion
diagnostic also remains unpromoted because filtering can erase thin-art evidence.

The separate `cadence/proposal_pool_replay.py` experiment restores all original
pre-truncation competitors using the unchanged source-only generator, original
peeling budget and explicit dependency hashes. All 1,086 original discoveries
reproduce exactly; 88 previously omitted records retain unknown historical
validation flags. Accounting for these rivals adds no further supported motion.

`probes/probe_v9_chroma_motion_witnesses.py` adds an unblurred color-difference
analysis channel on the exact same source witnesses. It removes the additive
equal-channel direction but also removes achromatic artwork differences.
Independent controls recover a colored one-pixel-wide feature that spatial
filtering loses. Native evidence is mixed: some suspect stationary preferences
weaken, but genuine stationary front-layer evidence weakens too. It is not a
safe automatic veto, a grain extraction method or a completed motion estimator.

## Run

```sh
./py -m unittest discover -s eval -p 'test_*.py'

./py probes/probe_decomposition.py fixture \
  --out work/decomposition-v1/new-fixture

./py probes/probe_decomposition.py native \
  --shot work/shots/market-pan --analysis-width 640 \
  --out work/decomposition-v1/new-market

./py probes/probe_decomposition.py native \
  --shot work/shots/street-busy --analysis-width 640 \
  --out work/decomposition-v1/new-battle

./py probes/probe_inverse_drawing.py \
  --out work/decomposition-v2/new-inverse-review

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_drawing.py \
  --out work/decomposition-v3/new-hd-review

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_recovery.py \
  --out work/decomposition-v5/new-entry-recovery

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_exposure.py \
  --out work/decomposition-v5/new-entry-crop-policy

OPENBLAS_NUM_THREADS=1 ./py probes/probe_color_line_recovery.py \
  --out work/decomposition-v6/new-color-controls --method color_line_newton

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_covariance_recovery.py \
  --out work/decomposition-v6/new-hd-covariance

OPENBLAS_NUM_THREADS=1 ./py probes/probe_v8_full_input_covariance.py \
  --out work/decomposition-v8/new-full-input --video

OPENBLAS_NUM_THREADS=1 ./py probes/probe_contextual_color_transfer.py \
  --out work/decomposition-v8/new-context-controls

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_cross_art_alias.py \
  --out work/decomposition-v8/new-cross-art --video

OPENBLAS_NUM_THREADS=1 ./py probes/probe_v8_current_fit_residual.py \
  --fit work/decomposition-v8/cross-art-alias-native/grain/budget-1 \
  --fit-format cross-art --video \
  --out work/decomposition-v8/new-cross-art-residual

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 1920 --analysis-spatial-sigma 3.845343504378597 \
  --out work/decomposition-v9/new-hd-motion
```

Native mode reads every RGB16 source frame but uses a declared, separate analysis
resolution for registration. It does not export an interpolated anime video.
The fixture's compatibility MP4 is lossy; metrics precede quantization and the
RGB8 archive is decoded and checked exactly with its 60fps timestamps.

## Remaining Work

1. Resolve scene continuity and multiple persistent layer identities jointly
   from the retained evidence, including occlusion and reappearance.
2. Infer each layer's drawing exposures and stable registration, not bounding-box
   movement. Drawing changes must not become an excuse for flexible deformation.
3. Recover canonical color, partial alpha, blending behavior, and hidden support
   against source reconstruction. Never-observed content stays explicit.
4. Separate observed placement from any intentional motion retiming. Source
   reconstruction uses observed placement; source holds are not automatically
   converted into smooth motion or interpreted as genuine stops.
5. Establish a grain reconstruction/transport rule without treating all fine
   residual detail as noise or silently synthesizing replacement texture.
6. Pass native source reconstruction and adversarial fractional/occlusion tests,
   then export full new-technique original/result videos for visual assessment.

Passing unit tests or a source reconstruction alone does not establish correct
layer recovery or artifact-free intermediate frames.
