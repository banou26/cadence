# V21: Repeated Clean Contexts And Native Arithmetic

## Prospective Candidate

The owner requested continued autonomous work until rendered results have no
detected issues. V21 is now accepted after the native and independent checks
below. Passing arithmetic controls alone does not satisfy that request.

The first V21 rendering candidate is an exact-clean support extension, not a
grain recovery. V16 requires every observed background and image at a canonical
texel to be identical. A changing background elsewhere in the shot can therefore
discard repeated exact observations of the context actually requested.

Group same-art unoccluded observations by canonical texel and float32-bit-exact
BGR background. Keep a bucket only if at least two original sources contribute
and all their image bits match. Do not average or fit the colors. Different
background buckets do not veto each other, but an inconsistent image inside a
bucket rejects that bucket permanently. Independent clean provenance and zero
measured covariance remain mandatory. No grain bucket is allowed.

Freeze the candidate mask as the complement of V16 canonical support. Freeze
all twelve case evidence archives before rendering or quality scoring. At each
output retain every V16-supported pixel exactly. On unresolved, unoccluded
clean query pixels, a valid exact bucket may provide the full composite RGB.
Use the actual clean held original as its exact full held composite, giving
zero restored residual. Do not combine an exact query with an approximate held
fit. Artwork identity follows the unchanged source clock, with no pose mixing.

This policy intentionally does not recover RGBA, fill unobserved artwork,
resolve different-background queries, handle partially covering foregrounds,
or change grain pixels/support. The mask also leaves unresolved cases caused
only by held-coordinate support for a later experiment. Unknowns remain explicit.

## Required Checks

- Exact repeated buckets with other changing contexts must pass.
- Inconsistent colors within one exact bucket must fail.
- Noise without independent clean confirmation must never pass.
- Distinct artwork IDs, source identities, visibility and integer transforms
  remain enforced; absent/cropped observations add no data.
- Existing supported output and all grain output/support remain byte-exact.
- All twelve native cases use the same policy, fixed baseline, accepted V16
  reference, original sources, clock, support gates and four-code error gates.
- Export full original/current, standalone and source videos; inspect the new
  support and any remaining defects, not just aggregate counts.

## Parallel Research

`probes/native_render_bounds.py` separately encloses the actual float32
composition and float64 `query+(source-donor)` arithmetic. It must retain a
supplied joint contrast interval rather than multiply independent endpoint
uncertainties. This is not integrated into the bucket candidate or evidence
of justified real-video noise bounds.

The source-side investigation tests whether V16 itself remains feasible inside
empirical per-observation noise boxes, which would prevent strict robust updates.
A separate possible next architecture is temporal GLS over fixed screen-space
residual vectors, retaining cross-time coupling between different canonical
texels. Original absolute data and distinct artwork variables must remain;
pair differences must not be counted as independent extra observations.

### Source Studies

The corrected source-only empirical-box census is preserved at
`work/regression/source-diagnostics/interval-obstruction-v2`. Among all 5,373
previously source-selected V17 profiles, the old V16 model remains feasible
inside 4,609 pattern/time-specific empirical boxes and 5,351 pooled boxes.
There are 93,127 dependent validation-exceedance occurrences. These are not
certified grain bounds or independent probabilities. This census is not a
complete joint query/donor feasibility proof. The v1 predecessor is preserved;
its pooled count included unused rows and is not the corrected result.

`work/regression/source-diagnostics/screen-joint-gls-v1` records analytic controls,
the source-only covariance census and the next estimator's equations. The
largest six covariance modes explain 66-78 percent of trace in five scenes,
but only 4.8 percent in desk. This motivates retaining cross-time structure;
it does not select a rank or prove transport beneath artwork. A wrong-covariance
control explicitly makes a correct separate estimate worse.

The new bounded `probes/joint_screen_gls.py` kernel is under independent review.
It uses one coherent SPD model for null conditioning and covered-row scoring,
retains absolute observations, keeps redraw variables distinct and respects
physical premultiplied-color constraints. Existing endpoint/occupancy priors
do not automatically transfer to this coupled objective. Source covariance
validation is being refitted from disjoint original-null training trajectories,
not reused from a model calibrated partly on validation pixels. None of these
research paths has changed native grain output.

## Results

Implementation and initial reviews pass. The full suite passed 1,804 tests in
135.308 seconds before launching the first native attempt. The core has 17
new controls, the native-rounding enclosure has ten, and bucket integration
has thirteen after the startup fix below. The independent post-render map
review has six separate controls.

The first native attempt, `work/regression/runs/v21-context-buckets-v1`, failed
before any source fit or quality scoring: the archived verifier inserted an
old producer tree into `sys.path`, which spawned workers inherited. The failed
design/snapshots remain intact. The new wrapper restores the caller's path on
success and exception; all 30 bucket/integration controls pass afterward.
No numerical policy or threshold was changed based on a rendered outcome.

The complete native retry at `work/regression/runs/v21-context-buckets-v2`
finished with exit 0. All twelve source-derived evidence archives froze before
any query-truth scoring, and all twelve cases pass unchanged regression gates.
Platform-clean gains 214 pixel occurrences of support: unknowns fall from
106,641 to 106,427. No other case gains support. All previously supported output,
all grain pixels/support and canonical coefficients remain unchanged. This is
a very small coverage improvement, not a fix for the large unresolved regions
or the 2,083 old grain error occurrences.

Native audit elapsed time: 1,092.095 seconds. Its final report SHA256 is
`c46978065154e95e81f9a95693ec30041122d50b47b05960e961cfe16c7b9490`.
Remaining unknown occurrences across the pack: 144,126 clean and 30,987,066
grain. These denominators stay separate from supported-error counts.

Independent review completed with exit 0 in 279.574 seconds at
`work/regression/v21-diagnostics/independent-v2`: all 1,452 maps and 144 canonical
arrays were recounted, with 5,754 bound files unchanged. All 214 added support
occurrences have exactly zero recorded native error. No support is lost and no
old bad pixel is amplified. The independent report SHA256 is
`137bae64a13d52d2d16b1c0157137a23f36c9ec7926580fbda3b48117343764f`.

Both current-only reels contain 726 frames at exactly 60 Hz (12.1 seconds).
Every decoded BGR frame matches the current per-case previews, and timestamps
were checked. They are linked in [REGRESSION.md](REGRESSION.md).

V22 will inherit the clean extension instead of dropping its gain while fitting grain. Preserve
all V20 and older producer archives. Do not mark the overall task complete
while known artifacts or unsupported regions remain.
