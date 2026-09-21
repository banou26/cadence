# Region Shape Motion Proposals

This separate source-only experiment follows the region-correspondence idea in
the reviewed anime-interpolation transcript. It does not replace accepted
rendering or claim automatic compositing-layer recovery.

## Evidence Boundary

Only observed BGR image arrays enter feature extraction. Analysis segmentation
uses the installed scikit-image graph segmentation; OpenCV SIFT describes each
padded binary region shape rather than the region's source texture. Source
pixels remain unchanged. Every segmented region stays in the accounting,
including regions excluded by budgets or without stable shape features.
Feature coordinates are observed shape-keypoint positions, never region
centroids. Artificial viewport edges cannot provide complete shape evidence.
The conservative SIFT footprint must fit both the source viewport and the
padded binary-mask crop; the two exclusion counts remain separate.

Mutual nearest-neighbor ratio matching uses color and displacement gates BEFORE
choosing both competitors. An absolute SIFT distance limit is applied afterward
to the winner only. Fewer than two feasible competitors and exact ties are
unexplained, not unique matches. Minimum region-pair witness gates preserve
rejected counts. Settings are fixed before native evaluation; no threshold
search based on target transforms, masks or native error maps is permitted.

OpenCV's masked descriptor matcher is the matching primitive, not a new optical
flow engine. Reference: https://docs.opencv.org/4.x/d3/da1/classcv_1_1BFMatcher.html.
This is NOT an implementation of AnimeInterp's learned SGM module.

## Geometry Is Still A Proposal

The existing robust multi-motion fitter can consume the resulting coordinate
pairs unchanged. Its spatial point-fold pass is explicitly retained only as a
conditional geometric check. Features from one segmented region share evidence
and can occupy both training and checking cells. Neither that pass, the number
of matches, nor grouping several regions by the same transform certifies
layer ownership, artwork identity, correct boundaries or motion under occlusion.
No unsupported identity transform or time-gap fill is added.

This first experiment proposes translation/similarity evidence under the
existing fitter, not completed scale/skew/rotation interpolation. Persistent
whole-shot tracks and discrete artwork exposure remain separate requirements.

## Required Evaluation Before Renderer Integration

Freeze extraction across all six clean/grain scenes before reading evaluation
geometry. Hide background plates, transforms, visibility, drawing IDs and
canvases from the extractor. Compare against the existing RGB feature baseline
on the same images, spatial scale, temporal pairs and fitting settings.

Report all source pairs, motions and unassigned features, including failures.
Measure motion error, wrong-identity correspondences, missed small objects,
offscreen/occlusion coverage, redraw transitions and grain-induced false tracks.
Region correspondence positions must be scored directly; changing centroids
must not stand in for a stable layer anchor. Add unseen real-anime shots for
visual assessment without treating that as available true layer geometry.

The new `collect_region_motion_pack` driver saves all49 analysis images,
feature tables and all181 configured pairs per scene before publishing the
all12 source-only root. Native originals are rehashed after each case's
proposals; exact resized float32 analysis images are archived for the later
RGB-feature baseline. Injected tiny callbacks are explicitly labeled and do
not constitute actual native extraction. Producer/dependency bindings and
incomplete-run records are retained. CLI defaults are native1920x1080 sources,
640-pixel analysis width and source-frame baselines1,2,4,8:

```sh
./py -m probes.collect_region_motion_pack --out <new-output-directory>
```

Run only in a free single-worker slot after the existing native review jobs
have priority. Tiny feature/matching/collector controls do not establish
six-scene performance. RGB-baseline comparison, truth-based motion scoring,
persistent track integration and native visual checks are still required.
Any later rendering change must pass the unchanged all12
source-preservation, support, numerical and video regression workflow.

The first actual320x320 translated-shape control has26 retained matches, of
which5 are nonexact; maximum displacement error is1.330721850020882 input
pixels. Eleven foreground matches recover the intended shift, but this does
not excuse the other errors. The initial all-matches exactness assertion
failed. Full-population error counts remain in the tests; proposal-only status
is essential, and no fixture-specific correction was applied to the matcher.
