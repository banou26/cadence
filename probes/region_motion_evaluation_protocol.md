# Region And RGB Motion Evaluation

This experiment tests a source-only motion proposal, not a new renderer. The
existing six-scene clean/grain pack remains unchanged. All twelve native cases
are required, including failures, empty correspondence sets and absent layers.

## Source Evidence First

1. Run the frozen `collect_region_motion_pack` on all twelve cases. Archive all
   49 original-image hashes, exact analysis images, feature tables and all 181
   temporal pairs per case (baselines 1, 2, 4, 8).
2. Run `collect_rgb_motion_baseline` on those exact archived analysis images.
   No fixture regeneration, supplied masks or region-selected RGB feature scope
   enters this baseline. Use the existing RGB SIFT/mutual-matching primitive.
3. Only after both complete packs are authenticated may the evaluator create
   fixture truth. Reproduce and check all 49 original pixel hashes per case
   before scoring. Preserve all source artifacts and proposal bytes unchanged.

The RGB baseline requires the reviewed, default, non-injected region collector
and numerical producer hashes. It checks NumPy, OpenCV, SciPy and scikit-image
runtime versions against the source pack. Every pair's recorded fitter settings
must agree. The exact minimum 12 inliers and maximum 8 motions are additionally
bound by the reviewed default call path; the original pair diagnostics do not
record those two values directly. Other shared settings: 2 analysis-pixel
RANSAC threshold, 32-pixel spatial blocks, seed 73. RGB-only extraction uses
12000 features and a 0.75 mutual ratio. These settings must not be adjusted
after inspecting native scores. This compares complete proposal methods, not
equal feature budgets or a perfectly isolated segmentation ablation.

## Truth Scope

The fixtures expose only three authored compositing slots: background, one
target canvas and a screen-fixed front occluder. They do not label every object
or disconnected region inside those slots. True placement is integer
translation, not a native test of rotation, scale or skew recovery.

`region_motion_truth.fixture_pair_truth` preserves exact zero/one opacity
ownership. Mixed-alpha pixels remain ambiguous. Positive contribution counts
and hulls include translucent pixels and retain zero-count slots. Grain and
clipping do not change authored ownership, but ownership does not prove visual
trackability. Entry also has a time-varying background brightness offset.

Endpoint drawing-ID changes and changes anywhere inside the interval are
separate: an a/b/a interval may have equal endpoint artwork. Placement remains
defined across redraws, without asserting pointwise correspondence between
different drawings.

## Geometry Scores

Convert every correspondence using the archived pixel-center resize matrices.
Convert proposal matrices with target-analysis-to-native times proposal times
source-native-to-analysis. Never substitute width-only scaling.

The reporting threshold is fixed at one native pixel. Preserve full error
populations, maximums and counts above it; it is a diagnostic threshold, not a
claim of pixel-perfect output or a renderer admission rule.

`score_center_correspondences` reports all matches against all three true
transforms, including unassigned matches. Its owner labels sample the actual
pixel-center neighborhood and retain boundary/outside ambiguity. A shape
descriptor can lie outside its originating region. Therefore, center-label
disagreement is NOT named a wrong-object match, and a compatible motion is NOT
a layer-identity certificate. Multiple compatible slots remain ambiguous.

`score_motion_proposals` reports every hypothesis, including those failing
the original spatial check. Its geometry domain is the source-coordinate union
of both endpoint positive-contribution hulls: back-project target hull vertices
using the TRUE inverse transform. Thus offscreen entry and fully translucent
slots cannot disappear merely because source opaque support is empty.

For affine transform differences the error norm is convex over position, so
its maximum on the support hull equals its maximum over all represented pixel
centers. Compute affine coefficient differences before mapping points, avoiding
cancellation from a large shared translation. This maximum is not an inlier
residual or an average over the hull vertices. Empty geometry is unassessable,
not successful recovery.

## Accounting And Limits

Publish all 2172 pairs per method, source fingerprints, dependency/producer
bindings, all hypothesis counts and unassigned populations. Recount the latter
from the union of spatially checked support. Report missing compatible motion
per slot and hypotheses compatible with no represented slot, not just the
best proposal. Never pool medians of per-pair medians as a population median.

Injected tiny test callbacks are explicit test evidence and cannot be accepted
as native source or baseline packs. Fresh outputs, partial-failure records and
final rehashes are mandatory; no complete root may conceal missing cases.

This does not yet evaluate persistent identities, selected whole-shot placement
trajectories, temporal jitter, exact descriptor ownership or general-anime
decomposition. Those still require tracking and additional real-anime evidence.
An accurate proposal somewhere in a pool is not a correctly tracked character.
Any later renderer change must still pass the unchanged twelve-case numerical,
source-preservation, support and video review workflow.

Run the numerical collection/evaluation only in a free single-worker slot.
The retained paired-mean native trial and pending native independent reviews
retain priority; do not add a third heavy worker to shorten this queue.
