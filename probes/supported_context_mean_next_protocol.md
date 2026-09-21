# Supported Grain Context-Mean Replacement

Status: unadmitted next-experiment proposal, not an implemented native policy.
No replacement mask, threshold, output correction, or renderer is enabled by
this note. Existing accepted results and active experiment producers stay frozen.

## Why Supported Pixels Need A Separate Experiment

The accepted restoration in `probes/audit_regression.py::restore_frame` is
`clip(Q_fit + (I_source - H_fit))`. Before clipping, its error relative to a clean
query plus the held original grain includes `fit_error_Q - fit_error_H`.
The restored residual contains held artwork-fit error as well as grain. Errors
that cancel at an original position can appear when motion changes the two
canonical coordinates. Clean-only support additions cannot repair this effect.

`probes/moving_context_validation.py::classify` collects canonical-unknown
occurrences only. Its groups and validated anchor populations are not a complete
calibration of already-supported grain outputs. The standing 2,083 supported
grain errors over four levels are an aggregate target for improvement, never
locations or colors with which to select a replacement rule. Do not read native
error maps or fixture artwork to choose candidate pixels or parameters.

## First Replacement Trial

Before scoring, freeze an all-twelve source-only census of accepted-supported
pixels. Account for every original/query clock, drawing identity, visibility,
exact-context source bitset, censorship state, and independent exterior contract.
Include good and bad accepted pixels indiscriminately; use the accepted support
mask, not native error values, as the population boundary. This is a separate
population from the currently running unknown-pixel calibration.

The proposed intervention is an atomic paired-mean swap wherever a grain pixel
is already supported, unoccluded, and both required observed contexts are
available. Use `cadence/observed_context_means.py::compose_pair` to compute
`mean_Q + (float64(I_source) - mean_H)`, clip once, and cast once to float32.
Do not replace just one side: that can destroy cancellation between existing
fitting errors. Do not treat the helper's invalid zero placeholders as output.
If either required context is absent or censored, leave the entire accepted
pair unchanged. Never select a subset of uncensored matching observations.

Keep support masks, canonical coefficients, all clean outputs, original anchors,
and pixels outside the frozen replacement mask unchanged. The helper's genuine
source-term cancellation path preserves original float32 bits, not merely equal
numerical means. Sparse same-art translation rows must be joined by source ID
when constructing the full-clock contrast stencil.

This rule removes fitted material assumptions for those observed composites,
but retains correlated mean-estimation error. Availability alone is not
reliability. A supported-population calibration must replay the actual paired
stencils on certified exterior originals with separate guarded bands and the
same fixed-screen/wrong-held-offset controls. Empirical maxima, low variance,
or mean improvements are not artifact bounds or guarantees of improvement over
the accepted fit. Do not introduce a risk threshold selected from native output.

## Novel Query Backgrounds

Exact-context means cannot answer an unseen background. The first trial must
leave the accepted pair unchanged in that case; one-sided mean/fit hybrids are
not a justified fallback.

A separate later source-only hypothesis is convex background transfer. Choose
nonnegative weights from supplied B and geometry alone satisfying `sum(w)=1`
and `sum(w*B_original)=B_query`. Under a fixed-art affine compositing model, those
same weights transfer composite observations without requiring identified alpha.
Reject extrapolation, uncertified background equality, visibility gaps, and
censored required observations. Grain correlation requires calibration of the
actual weighted query/held contrast, not reuse of uniform-mean statistics.
This extension is not an approved implementation or a clean-pixel guarantee;
source compositing roundoff and finite-precision equality need explicit treatment.

## Required Controls And Full-Pack Review

- Source-only controls must cover paired fitting-error cancellation, failure of
  one-sided swaps, spatially and temporally correlated grain, held-source
  self-inclusion, wrong held offsets, absent contexts, clipping, and exact anchors.
- Freeze the complete all-twelve source roster, candidate masks and policy before
  target scoring. No location-based or per-scene native error tuning is allowed.
- The existing post-accepted support-only evaluator refuses all grain RGB changes
  through `verify_preservation`; do not weaken those frozen guards. A separate
  replacement evaluator must first reproduce and guard the accepted frame, then
  enforce exactly unchanged support and unchanged pixels outside the replacement.
- Preserve all 49 verified originals and 25 coincident 60 Hz anchors per case.
  Record changed source-anchor and intermediate occurrences separately.
- Produce all 121 maps and six exports per case, all 72 videos across the pack,
  even on completed quality failure. Rebind all source, producer and output bytes
  and independently review maps, canonical arrays, decoded video clocks and reels.
- Retain the ordinary per-case regression gates. Report resolved, newly bad and
  amplified previously bad supported errors separately. Improvements elsewhere
  cannot excuse a regression; unchanged support must not hide unsupported holes.
- Review current original-versus-result videos. Passing source statistics or
  analytic controls is not artifact-free output, recovered layer geometry, or
  general-anime correctness.
