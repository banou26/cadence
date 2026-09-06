# Source-Only Translation Cohorts, Numerical Revision 2

This is a geometric evidence study, not a new interpolation result or a semantic
layer extractor. It reuses all 49 original clean/grain HD entrance frames through
the frozen native-resolution registration and exact proposal-pool replay. No
image, feature, motion proposal, alias family, or motion threshold was changed.

## Inputs And Provenance

- Native source extraction: `work/decomposition-v9/hd-entry-image-motion-native`.
- Exact replay: `work/decomposition-v9/full-pool-replay-v2`.
- `report.json` binds both input registrations/replay overlays, both output track
  files, and 12 archived producers. All 12 current/archive hashes were verified.
- `all-tracks-frozen.json` was written before either fixture evaluation. Fixture
  transforms, artwork alpha and drawing IDs enter evaluation only.
- Configs, candidates, raw correspondence links, cached-feature tracklets, every
  examined co-motion relation, and cohort memberships are exactly equal to v1.
  Only the numerical translation solve changed.

## Model And Solver

Each witnessed cached feature observation enters the joint model once:

`observed_xy[k,t] = canonical_xy[k] + translation_xy[t]`.

The earliest observed time in each connected cohort is its explicit zero gauge.
This is not a measured stationary position. There is no velocity prior, temporal
smoothing, trajectory selection, gap interpolation, or semantic identity claim.
Complete-link co-motion grouping prevents a compatible A-B/B-C chain from
silently joining incompatible A-C motion. Conflicting cached identities are
retained and excluded, not repaired.

V1's inner sparse solve stopped early on cost change. V2 retains the same soft-L1
objective and observation weights, tightens inner LSMR tolerances, and disables
cost/step termination. All 43 clean and 117 grain fitted cohorts now satisfy the
unchanged original-coordinate gradient gate of `1e-6`. Maximum gradients are
`3.653e-7` and `6.110e-7`. Twelve clean coordinate solves and 42 grain coordinate
solves still reached 100 evaluations before SciPy's tighter `1e-8` stopping gate;
their recorded SciPy status remains zero, not success.

## Whole-Shot Evidence

| Evidence | Clean | Grain |
| --- | ---: | ---: |
| Original frame pairs | 181 | 181 |
| Atomic cached-feature tracklets | 2444 | 7771 |
| Identity-conflicted tracklets, excluded | 2 | 53 |
| Temporally eligible tracklets | 1883 | 3364 |
| Examined co-motion relations | 405537 | 487060 |
| Cohorts / fitted cohorts | 149 / 43 | 591 / 117 |
| Supported anchors across all cohorts | 428 | 550 |
| Background any-cohort availability | 49 / 49 | 49 / 49 |
| Target any-cohort availability | 43 / 46 visible | 43 / 46 visible |
| Occluder any-cohort availability | 46 / 49 | 49 / 49 |

Availability requires at least eight post-hoc center-labeled feature witnesses
and at most three native pixels of gauge-relative translation error. It is a
diagnostic denominator, not a selected physical trajectory or pixel-perfect
acceptance. Every cohort and anchor, including competing/mixed ones, remains in
`*-evaluation.json`.

The target has no visible positive-alpha pixels at sources 0..2. It first enters
as a 21-pixel fragment at source 3, grows to 3354 pixels at 4 and 8835 pixels at 5.
Those three genuinely visible entrance frames remain unsupported; target
availability starts at source 6. The denominator was computed after freezing,
using positive-alpha target pixels inside the viewport and outside the occluder.

## Persistent Examples, Not Selected Tracks

These are diagnostic examples from the unchanged cohorts. Their layer names and
errors are post-hoc evaluation labels, never inputs to cohort formation or fit.

| Case / cohort | Tracklets | Supported source anchors | Evaluated motion error | Consecutive x steps |
| --- | ---: | --- | --- | --- |
| Clean / 0 | 326 | 0..48 | Background max 0.0089 px | -7.016..-6.983 px |
| Clean / 7 | 212 | 10..48 | Target max 0.613 px, median 0.599 px | 21.928..22.028 px |
| Grain / 25 | 129 | 12..48 | Target max 0.575 px, median 0.537 px | 21.971..22.063 px |
| Grain / 2 | 79 | 0..48 | Occluder max 0.075 px | -0.028..0.029 px |

Clean cohort 7 has at least eight target-labeled centers at sources 11..48;
source 10 passes the source-only geometric gate but not that evaluation
denominator. Its maximal per-frame empirical residual MAD is (0.013, 0.019) px;
grain cohort 25 is (0.085, 0.114) px. These are correlated residual scatter
summaries, not calibrated independent confidence intervals. Both persistent
target-motion cohorts span repeated drawing changes without fitting a velocity
curve, but this does not establish unchanged drawing identity for all pixels.

All 111 clean and 130 grain target-center anchor comparisons have errors below
1.364 and 1.020 native pixels, respectively. This includes every evaluable
target-center anchor, not just the examples above.

## Remaining Failures

- A source-only geometric fit can be locally precise but globally biased.
  Clean cohort 2 has a weak early gauge, later anchors 26..48, and 5.24 px maximum
  background error despite passing residual/coverage gates. It remains in the
  output. Any-cohort availability must not become an oracle-selected render.
- Grain creates many stationary cached descriptors. Sixteen grain cohorts and
  ten clean cohorts have at least three anchors spanning at most one pixel per
  axis. All are still `authored_material_unknown`; geometry cannot distinguish
  stationary artwork from screen-correlated grain or incidental stationary
  feature footprints.
- Feature-center labels are not full SIFT-footprint ownership. Persistent
  target-motion cohorts contain some centers on the background or occluder.
  They are not whole-character masks or segmentation outputs.
- Similarity candidates are explicitly unavailable to this pure-translation
  slice rather than approximated. Redraw gaps, disconnected identities and
  weakly supported times retain separate gauges or null anchors.
- No rendered pixels were changed and no interpolation video was produced.

## Verification

`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_translation_track_consensus eval.test_translation_track_audit -q`

Fifteen focused tests pass, including independent contradictory-cache-cycle and
complete-link-chain adversaries. Expanded replay correspondence rows are bound
exactly to the original cached IDs; malformed homogeneous matrices are rejected.
The numerical revision preserves all evidence/grouping records exactly. Both
whole-shot producer processes exited successfully; no jobs remain from this study.
