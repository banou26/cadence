# Native Research Resume: 2026-09-06

The owner resumed after checkpoint `0e978d6445e8e3815ecedcfc9218492c94b5d4cf`.
All earlier code and outputs remain preserved. These are conditional research
experiments, not a replacement real-anime renderer or an artifact-free claim.
The owner's behavioral contract is in [HANDOFF.md](HANDOFF.md).

## Current Review Videos

- [Original vs new occupancy-prior result](work/decomposition-v10/occupancy-review-v2/grain/review/comparison-preview.mp4)
- [New standalone result](work/decomposition-v10/occupancy-review-v2/grain/review/result-preview.mp4)
- [Clean control comparison](work/decomposition-v10/occupancy-review-v2/clean/review/comparison-preview.mp4)
- [Exact fixture reference vs current result, 2x detail](work/decomposition-v10/occupancy-independent-audit/occupancy-detail-preview.mp4)

These are the complete 1920x1080 offscreen-entry fixture, 121 samples at 60fps
including the two-second endpoint. The comparison holds the original 24fps
source on the left and shows only the new treatment on the right. Compatible
previews are lossy; the RGB8 masters have checked decoded pixels and timestamps.
This is not newly processed battle footage. Background, visibility, drawing IDs,
canonical canvas and exact integer placement are still supplied to this branch.

## 1. Explicit Occupancy Prior

New files: `cadence/occupancy_graph.py`, `eval/test_occupancy_graph.py`,
`probes/probe_hd_occupancy_graph.py`, `eval/test_hd_occupancy_graph_probe.py`.

The existing all49 covariance fit is imported unchanged. Original source RGB,
supplied backgrounds and visibility are replayed with whole-observation hashes.
For each canonical pixel, exact GLS profile costs determine whether opaque or
transparent endpoints fit within a declared noise-energy allowance. Strongly
fractional and unsupported pixels retain the original continuous fit. A binary
four-neighbor graph then minimizes endpoint costs plus a source-derived
common-occupancy boundary prior. This is a prior, not measured opacity.

Fixed defaults, declared before native scoring:

- Endpoint excess allowance: `.25 * observed_views * trace(W * covariance)`.
- Boundary strength: `.25 * joint_views * trace(W * covariance)`.
- Boundary contrast scale: `2 * joint_views * trace(W * covariance)`.
- At least three jointly visible source views for an edge.
- Zero calibrated covariance returns the exact original drawing object/arrays.

No support, observation-count or information-ratio value changes. Partial
opacity compatible with an endpoint can nevertheless be snapped. Counts are
observed views, not effective independent samples. Original source residuals
are restored using the existing held-residual component; these residuals still
contain model error and must not be described as isolated true grain.

Both clean/grain candidates freeze before any target evaluation. All 121 outputs
also undergo an independent integer-slice compositor audit. For the noisy clip,
errors against the exact reference with the declared grain-hold policy are:

| Treatment | Pixel instances over 4 codes | Maximum error |
| --- | ---: | ---: |
| Independent all49 GLS plus observed residual | 42,409 | 130.464 |
| Previous cross-art budget1 plus observed residual | 24,916 | 123.673 |
| New occupancy prior plus observed residual | 9,085 | 131.069 |

Relative to the independent all49 baseline, **34,326 errors are resolved and
1,002 are newly introduced**. Raw-fit error count is 8,970 versus 42,608. Unknown
output and clipping counts remain zero. The clean branch is byte-identical to
its baseline, with maximum output error 0.000213623 and zero violations.

This is not an acceptable final matte. Bright tree-tip speckles remain visible
at output54, including left of and behind the character's hair. The maximum
error is at screen `(334,223)`. The new prior incorrectly assigns opaque alpha
to 8,999/7,563 truly transparent canonical pixels in drawings a/b. It snaps
787/992 truly fractional pixels. All28 designated one-pixel ink samples remain
supported and opaque in both drawings. Zero newly transparent fully opaque
pixels does not mean all authored detail is correct.

Small controls check exhaustive binary energies, independently optimized
bounded GLS colors, partial edges, thin ink, missing joint visibility,
viewport registration, zero-noise bypass and supplied-input mutations. A
camouflaged opaque redraw is still erased in a negative control and differs
by 100 codes on a new background. Do not hide that failure behind lower counts.

Reports: `work/decomposition-v10/occupancy-review-v2/report.json` and
`work/decomposition-v10/occupancy-independent-audit/pixel-audit.json`.
The separate `video-audit.json` verifies all eight native master/preview files:
121 decoded frames each, exact `index/60` timestamps and recorded hashes.
It also independently reproduces both cases' 242 float frames and checks sampled
master/comparison pixels. The detail export is a fixed 480x360 native crop,
enlarged 2x nearest-neighbor, with only the grain-matched fixture reference and
the current treatment. It is a diagnostic, not an original-source comparison.
The original `occupancy-review` stopped before fitting: the fixture observation
adapter needed conversion to the existing `CompositeObservation` type. V2 fixes
only that adapter; solver settings were not tuned to the fixture results.

## 2. Observed Whole-Shot Translation Cohorts

New files: `cadence/translation_track_consensus.py`,
`probes/probe_translation_track_consensus.py`,
`eval/test_translation_track_consensus.py`, `eval/test_translation_track_audit.py`.

Exact cached feature identities are joined across the unchanged replayed
registration proposals. Contradictory components containing multiple features
at one frame are excluded. Co-motion grouping uses complete-link relative
offset checks at two or more shared observations, not transitive connectivity.
Each unique feature observation enters the joint model only once:

`observed_position[k,t] = canonical_feature_offset[k] + translation[t]`.

Only pure translation representatives enter. There is no velocity smoothing,
missing-frame interpolation, redraw-gauge bridging or stationary-grain veto.
An observed anchor requires spatial support, bounded residual and convergence.
Every cohort retains `authored_material_status='unknown'`.

The native clean/grain studies each consume 49 observations and 181 original
pairs. V2 produces 428/550 supported cohort anchors, not distinct layer anchors.
Post-freeze evaluation finds a background-compatible anchor in 49/49 frames
and a target-compatible anchor in 43/49 frames in both cases; stationary
occluder-compatible coverage is 46/49 clean and 49/49 grain. These are
**any-cohort availability counts**, not a selected continuous character track.
The evaluation's three-pixel tolerance is not pixel-perfect acceptance.

The target is actually visible in 46 frames; source 3 is its first 21-pixel
fragment. Target anchors cover source 6 through 48, missing visible frames
3 through 5. Example persistent target-motion cohorts have maximum evaluated
position errors 0.613 pixels clean and 0.575 grain. Consecutive horizontal steps
are 21.928..22.028 and 21.971..22.063 pixels respectively, without smoothing
(exact fixture step22). These are post-freeze examples, not truth-selected
renderer inputs. A different clean background cohort passes its local fit
gates but drifts to 5.24 pixels of gauge-relative error. Low local residual
and availability do not establish an accepted whole-shot trajectory.

V1 used a sparse solver that stopped on cost tolerance before the original
gradient gate passed. V2 tightens the same objective's inner numerical solve
and uses gradient termination; it does not loosen geometry gates or change
witnesses/groups. All 43 clean and 117 grain cohort fits pass the declared
original-coordinate gradient gate of `1e-6`. However 12/42 clean/grain scalar
axis solves reach the iteration limit before the solver's tighter `1e-8`
stop and retain status0; do not describe every SciPy call as successful.
Preserve both runs. V2 report:
`work/decomposition-v10/translation-track-consensus-v2/report.json`.

## 3. Dense Ownership: Failed First Proposal

New files: `cadence/dense_motion_ownership.py`,
`probes/probe_v10_dense_motion_ownership.py`, and their focused tests.

All frozen candidate families compete on the same six native pairs per clean
and grain case. Raw BGR, unblurred neutral-chroma and sigma4 structure are
separate cues. Discriminating nonraw patches seed labels; a fixed Potts prior
may fill locally ambiguous regions within 64 pixels of same-label seeds. Fixed
seeds, spatially filled labels and unknowns remain separate. All twelve dense
maps freeze before evaluation. No actual semantic masks are recovered.

This treatment is **not suitable for rendering**. On grainy target regions,
250,541 pixel instances are assigned correctly, 6,950 wrongly and 23,447 remain
unknown. But background wrong assignments reach 4,307,749 of 10,562,190 instances,
versus 1,047,433 wrongly assigned clean background instances. Stable graph energy
does not validate ownership. The source-only overlay visibly spreads labels
across object boundaries and flat rail regions. Grain sensitivity remains.

Across all 12,441,600 pixel instances per case, wrong assignments total
1,441,407 clean and 4,341,939 grain. Among prior-filled pixels, the wrong counts
are 1,192,528/7,823,432 clean and 4,028,749/7,977,787 grain. These are disagreement
with oracle motion-family labels, not rendered pixel errors. Euclidean seed
proximity does not enforce connected propagation: 8,382 clean and 56,080 grain
assigned pixels are in same-label components without a same-label seed.

The independent dense audit verifies 39 input bindings, nine producer hashes,
twelve fitted-array archives and four decoded six-frame videos, plus seed pins,
unknown/eligibility constraints and reconstructed Potts energy. Those checks
establish reproducibility, not acceptable ownership. No ablation establishes
which cost term causes the observed stationary preference.

Of 133 designated visible thin-ink instances, 93 are correct seeds, 2 wrong and 38
unknown in both cases. The earliest 21-pixel target exposure stays wholly
unknown under the fixed valid-footprint rule. Enlarging/loosening that rule
from fixture labels would not solve the underlying evidence limitation.

Artifacts: `work/decomposition-v10/dense-motion-ownership-v3/`. Its ownership
preview files are six-state diagnostic slides at 2fps, **not interpolated
videos**. V1 stopped before truth scoring on negative floating-point roundoff
in a nonnegative box mean; V2 stopped on OpenCV5 requiring uint8 annotation
input. V3 fixes those numerical/presentation issues, not model settings.

## Reproduce

Use fresh output paths. Imported v8/v9 arrays/registrations and most generated
artifacts remain local and ignored by Git; see the checkpoint persistence notes.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_occupancy_graph.py \
  --out work/decomposition-v10/new-occupancy --video
OPENBLAS_NUM_THREADS=1 ./py probes/probe_translation_track_consensus.py \
  --out work/decomposition-v10/new-translation-tracks
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v10_dense_motion_ownership.py \
  --out work/decomposition-v10/new-dense-ownership
OPENBLAS_NUM_THREADS=1 ./py probes/audit_occupancy_graph.py pixels \
  --run work/decomposition-v10/new-occupancy --out work/decomposition-v10/new-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_occupancy_graph.py videos \
  --run work/decomposition-v10/new-occupancy --out work/decomposition-v10/new-audit
OPENBLAS_NUM_THREADS=1 ./py probes/export_occupancy_detail.py \
  --run work/decomposition-v10/new-occupancy --out work/decomposition-v10/new-audit
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Final full-suite verification: **1,256 tests passed in 48.502 seconds**. Passing
tests protect the stated contracts and negative controls, not universal visual
correctness. New v10 source/docs are local worktree changes; generated review
videos and audit artifacts remain local under ignored `work/`.
The preserved audit/export CLIs also pass help and historical-output refusal
smoke checks. Their original executed copies remain beside the audit reports;
the relocated scripts retain the measurement logic and add explicit paths,
exclusive output guards and audit-to-run hash binding.

## Next Work

1. Determine persistent authored layer identity from the competing whole-shot
   tracks. Do not turn any-cohort oracle availability into a selected trajectory.
2. Use multi-view evidence to constrain dense ownership; pairwise spatial
   propagation currently crosses real boundaries and retains grain confounds.
3. Address remaining weakly identifiable opacity without erasing thin or
   fractional artwork. Report new defects as well as resolved defects.
4. Keep current passing clean/offscreen behavior, immutable originals and
   freeze-before-evaluation boundaries. Real-anime rendering remains blocked
   by missing automatic context/ownership, not by export or browser performance.
