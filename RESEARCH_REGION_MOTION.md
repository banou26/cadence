# Region Shape Motion Proposals

## Status, 2026-09-12 19:29 UTC

The full source-only region/RGB comparison infrastructure is now implemented
and bounded-test ready. Combined readiness:
`work/regression/source-diagnostics/region-motion-evaluation-readiness-v1/report.json`,
SHA256 `e09bad9b1bfef44a73749cb75fd3068c2fb1173cb222aee89b7325c71dbaa2b7`.
All 142 tests passed in 75.201 seconds; 31 live/snapshot producer bindings were
unchanged. GNUtime wall 1:16.89, maximum RSS 289776 KiB, foreground session
25570 exited zero and was reaped. Preserve tested numerical/protocol bytes.

New components beyond the earlier source collector:

- `probes/collect_rgb_motion_baseline.py`: existing RGB feature discovery on
  the exact archived analysis images, temporal pairs and fitting settings.
- `eval/region_motion_truth.py`: evaluator-only fixture transforms and visible
  contribution geometry, kept outside both source proposal methods.
- `eval/region_motion_metrics.py` and `eval/region_motion_pair.py`: all matches
  and all hypotheses, native-coordinate errors, both-endpoint contribution
  hulls, missing slots, redraw intervals and ambiguous center labels.
- `probes/score_region_motion_pack.py`: complete authenticated all12 comparison,
  49 originals and 181 pairs per case, both methods, without selecting only
  the best compatible hypothesis or suppressing unsuccessful pairs.

The diagnostic threshold is fixed at one native pixel, not a rendering
acceptance threshold. These fixtures label three authored compositing slots
and integer translations. They do not establish descriptor/object identity,
rotation/scale/skew recovery, stable whole-shot tracks or general-anime quality.
Full protocol: `probes/region_motion_evaluation_protocol.md`.

No actual all12 region collection, RGB baseline or motion evaluation has run.
Both heavy-worker slots are occupied by independent native rendering reviews;
do not start a third heavy collector. This is readiness, not a new video result.

## Status, 2026-09-12 19:05 UTC

The transcript at `/home/banou/downloads/anime-interpolation-conversation.md`
suggested a useful additional source of motion evidence: match flat-color
regions by their shapes instead of relying only on RGB texture. This is a
separate proposal experiment, not a replacement renderer or recovered layers.

The implementation, tests and source-only collection driver are ready.
Readiness: `work/regression/source-diagnostics/region-motion-proposals-readiness-v1/report.json`,
SHA256 `b57fc71cf400d3e005d046f27d66b3b69cd9211d5fd0d46fcd10493eaf63f886`.
All 72 bounded controls passed in 10.873 seconds, with 23 producer snapshots
and seven tested files unchanged. GNUtime wall 12.70 seconds, maximum RSS
288492 KiB; foreground test and snapshot sessions exited zero and were reaped.

## What To Take From The Transcript

- Shape and contour correspondences can complement texture features on flat
  artwork. Color and position are useful ambiguity filters, not identities.
- Whole-shot agreement across several temporal baselines can help distinguish
  persistent transforms from redraws and accidental adjacent-frame matches.
- Static artwork plus a separate transform trajectory fits our intended
  representation; artwork changes must not reset the placement trajectory.
- Learned segmentation or matching can supply proposals without giving a
  generative model ownership of the final pixels.

Important corrections:

- A region centroid moves when visibility changes. It is not a stable object
  anchor under occlusion, offscreen entry or changing artwork.
- Matching motion does not prove shared layer identity: several independent
  objects can ride the same camera pan. Conversely, one object can redraw or
  have multiple independently transformed pieces.
- `original - denoised` contains removed linework as well as noise. Re-adding
  it elsewhere is not automatically grain preservation. Keep original pixels
  separate from the analysis-only image, as `cadence/analysis.py` already does.
- A redraw does not imply zero motion or require an artwork blend. Pose and
  exposure remain separate. Blending as an ambiguity fallback violates the goal.
- Recovering opacity, hidden artwork and ordering is not nearly free after
  tracking. A small reconstruction error does not prove correct decomposition.

AnimeInterp's SGM uses contour-based pieces and learned pooled features with
directional matching, not the transcript's claimed Hu-moment/Hungarian recipe.
See the [original paper](https://openaccess.thecvf.com/content/CVPR2021/papers/Siyao_Deep_Animation_Video_Interpolation_in_the_Wild_CVPR_2021_paper.pdf)
and [implementation](https://github.com/lisiyao21/AnimeInterp).

[Fast Sprite Decomposition](https://arxiv.org/html/2408.03923v1) is relevant to
static textures and transforms, but uses bounding-box guidance and tests small
design-graphics videos. It reports opacity and foreground-residue failures;
it is not evidence of automatic, artifact-free HD anime decomposition.
[Layered Neural Atlases](https://layered-neural-atlases.github.io/) optimizes
appearance, mappings and alpha per video. That supports an offline benchmark,
not the claim that feed-forward learning is impossible without studio files.

The original AnimeInterp paper is also available as
[arXiv HTML](https://arxiv.org/html/2104.02495v1). Its learned region matcher is
a source of motion proposals to evaluate, not a reason to adopt the subsequent
artwork-generating interpolation pipeline. The transcript's claim that art
changes leave no transform to interpolate conflicts with Cadence's requirement:
placement trajectories and drawing exposure must remain separate.

Likewise, held artwork is not necessarily a duplicate full frame during a pan.
Do not skip transform estimation based only on drawing cadence. Whole-shot
offline analysis is appropriate at this stage; precomputed sprite sidecars are
an optional future deployment, not a required change to the browser objective.

## Implemented Boundary

`cadence/region_motion_features.py` segments a detached analysis image and
describes padded binary region shapes using SIFT. All regions, including
budgeted-out and featureless ones, remain counted. Keypoint footprints touching
artificial viewport or crop boundaries are excluded and reported separately.

`cadence/region_motion_matching.py` applies color/displacement feasibility before
both nearest-neighbor competitors, then mutual ratio matching. The existing
multi-motion fitter consumes the correspondences. Spatial fit checks remain
geometric proposals, never independently validated layer identities.

`probes/collect_region_motion_pack.py` archives the same analysis images for a
later RGB baseline: all twelve cases, 49 originals and 181 pairs per case.
Only image observations enter extraction, never supplied layer geometry.
See `probes/region_motion_proposals_protocol.md` for the frozen experiment.

The actual 320x320 shape control is NOT exact: 5 of 26 retained matches have
nonzero displacement error, maximum 1.330721850020882 input pixels. The original
all-matches exactness assertion failed; the full population remains reported.
The tiny all-twelve collector controls use injected callbacks and are not
native feature-extraction evidence.

## Required Next

Run the actual source-only collector in a free worker after pending native
reviews. The following commands describe a sequential experiment, not jobs
already launched. Substitute actual completed report hashes, use new output
directories and retain the single-worker numerical environment:

```bash
./py -m probes.collect_region_motion_pack --out REGION_OUT
./py -m probes.collect_rgb_motion_baseline --region-report REGION_OUT/report.json --region-sha256 REGION_SHA --out RGB_OUT
./py -m probes.score_region_motion_pack --region-report REGION_OUT/report.json --region-sha256 REGION_SHA --rgb-report RGB_OUT/report.json --rgb-sha256 RGB_SHA --out SCORE_OUT
```

Then test persistent tracking and unseen real anime before renderer integration.
Future tracking controls must include independently identified objects sharing
one camera motion, small occluded objects, entry, redraws without placement
resets, and ambiguous repeated shapes. The current center-label diagnostics
cannot be presented as object-identity error rates. No full region collection,
native motion benchmark or resulting video improvement has been established.
