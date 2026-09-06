# V13: Tree Pinholes And Broken Mortar

## Status

The user reports much better overall video, with residual pale holes in trees
and interruptions in a vertical brick joint. This round localizes those defects
and tests their source evidence. **No new drawing or video is promoted.** Keep
the [v12 endpoint-preserving comparison](work/decomposition-v12/endpoint-preserving-review-v2/grain/review/comparison-preview.mp4)
as the current baseline, not a newly fixed result. It remains a supplied-context
HD fixture, not automatic recovery of real anime. See [RESEARCH_V12.md](RESEARCH_V12.md).

The baseline still has 1,279 output-pixel occurrences above four code values,
including 643 transparent-paint errors. No claim of artifact-free output or
universal opacity identifiability is made.

## Screenshot Registration

The three new screenshots were matched against all 121 current RGB8 master
frames using RGB only, before alpha/oracle attribution. Initial broad-shape and
downsampled-template matches were wrong for some crops and are preserved as
provisional passes, not accepted evidence. Detail-preserving reprojection and
an explicitly selected interrupted-line ROI were needed for the brick joint.

Final source-only registrations are under
`work/decomposition-v13/user-defect-audit/final-registration/`:

| Screenshot Suffix | Output | Native Crop x,y,w,h | Reprojection RMSE |
| --- | ---: | --- | ---: |
| `01-15-34-150d2e` | 84 | 227,215,46,63 | 4.606 |
| `01-15-44-lycau1` | 66 | 107,193,56,66 | 3.920 |
| `01-16-24-ns0l7j` | 68 | 107,653,37,65 | 2.911 |

The residual RMSE includes lossy playback/scaling/grain differences. Root
visually verified that the second tree's pale holes and all three brick-line
interruptions align in the final registrations. Registration does not by itself
prove a specific matte or grain cause.

For the first tree, source-RGB inspection selects the upper/lower pale centers
at screen (249,242)/(249,248). Output 84 uses art b, query translation (219,200)
and held source 33 at (206,200). Thus query texels are (30,42)/(30,48), and held
source texels are (43,42)/(43,48). Current query alpha is 1 at both pale holes;
both held texels have alpha 0. The recovered opaque colors are approximately
BGR (198,200,177), carrying pale source background over the tree at query time.

Post-freeze attribution is complete for all three screenshots. These are the
worst pixels within the frozen crops, selected using oracle error only AFTER
registration, not the source-RGB probe selections above:

| Crop | Pixels >4 | Worst Query Texel | Worst Error | Null Excess / Cap |
| --- | ---: | --- | ---: | --- |
| two-hole tree | 5 | b:(30,49) | 128.4636 | .25209 / .19519 |
| several-hole tree | 14 | a:(76,26) | 111.7509 | .22936 / .19663 |
| mortar | 10 | a:(49,487) | 40.0543 | .27951 / .19937 |

All three are unchanged false-opaque query texels; their held-source counterparts
are transparent with exactly zero model error. The defects are already present
in the raw query fit, not introduced by grain restoration or video encoding.
All their conditioning predictions were available. Each worst query has only a
two-code background range over 13/12/13 source views. The observed old null
domain rejects all three, while the held-source counterparts have much richer
background variation. These exact bindings, reference/raw-fit/current panels
and reproduction commands are in
[the screenshot audit](work/decomposition-v13/user-defect-audit/AUDIT.md).

The measured null envelopes below apply to the separate source-RGB-selected
texels (30,42)/(30,48), not automatically to these worst-error texels. Replay
each texel's actual source-background design before transferring any envelope.

## Exact Moving-Path Null Evidence

The existing nuisance model predicts covered pixels from certified
outside-canvas pixels at other times. Its scalar per-view residual energies do
not measure covariance along a moving canonical texel. New controls translate
the exact integer query trajectory by fixed screen offsets and reapply the
same frozen conditional operator, donor source IDs and availability pattern.
Every original query AND conditioning donor must be visible and outside the
supplied finite canvas at its actual source time. Covered residuals are never
used as known grain. Whole BGR sequences are retained, without time shuffling.

`probes/probe_v12_moving_null_paths.py` supplies small controls;
`probes/probe_v12_native_null_transport.py` supplies fixed-grid native controls.
The v12 filenames reflect where that branch began. New selected-point work is
`probes/probe_v13_selected_null_transport.py`. Frozen inputs, all 49 original
hashes, settings, extractor/test producer bytes and output NPZs are bound.
Selected controls additionally bind the screenshot and matched native crop.

- Fixed grid: a-(129,226) has 256+256 paths, b-(129,226) has 214+214.
- The second fixed grid point (389,452) is unsupported for both drawings.
- First-tree query texels each have 250+250 paths; held texels have 256+256.
- Radius-3 spatial footprints do not overlap across selected complete paths,
  including across different source times. This is not independence proof.
- Upper/lower query controls reuse identical paths; so do the held controls.
  They MUST NOT be pooled as additional observations.
- The covariance diagnostic's fixed minimum is 256 per group. Query groups of
  250 remain descriptive only; their temporal-GLS branch abstains.

Native artifacts:
`work/decomposition-v12/moving-null-native-v1/` and
`work/decomposition-v13/tree-null-paths-v1/`. The latter's README documents
transport assumptions and the selected-probe schema adapter.

### What The Actual Tree Evidence Says

`probes/probe_v13_selected_evidence.py` replays the original physical fitter
and original channel precision, not a relaxed alpha approximation. It compares
the measured gain from fitting art instead of transparency with the same gain
obtained by putting complete matched null sequences over the same source B.
No candidate domain or alpha is changed.

At both query points, only 13 same-art source views are available and every
background channel spans just two codes. Their background excitation is
0.164065 in the old weighted metric. The old raw null admissibility cap is
`0.25*sum(energy) + 4*sum(energy)/n = 0.195191528`.

| Query Texel | Measured Art Gain | Old Null Allowed? |
| --- | ---: | --- |
| upper (30,42) | 0.211111227 | No |
| lower (30,48) | 0.192227846 | Yes |

The two matched null groups have maximum gains 0.242361420 and 0.216589404.
Thus both observed gains occur within both empirical null envelopes. The old
cap rejects 4/250 and 1/250 known-null paths in these groups. That establishes
a concrete false-rejection mechanism; it does NOT make the empirical maximum
a probability bound or prove that every compatible observation is empty.
Weak real artwork plus nuisance can have identical RGB evidence.

The held texels have much stronger background variation and remain correctly
null-admissible. Their gains are 0.022236586 and 0.006218780. Detailed arrays,
original query observations, exact physical profile costs and bindings:
`work/decomposition-v13/tree-source-evidence-v1/`.

## Temporal GLS Control

`cadence/trajectory_drawing.py` is a bounded one-texel physical fitter using a
full source-time/BGR covariance. It enumerates all 27 color faces, eliminates
free colors and minimizes the remaining feasible scalar alpha quadratic. It
also computes separate transparent/opaque costs and convex vertex-gap checks.
Signed conditioned observations are not clipped. The existing positive
0.25-code isotropic model-error floor is retained as an explicit assumption.

Tests compare against independent constrained SciPy solutions, source-order
permutations, clean/fractional/one-pixel art and persistent-mean ambiguity. A
correlated innovation control improves alpha over the diagonal metric by more
than 100x, but covariance cannot resolve source-identical artwork/noise pairs.

`probes/probe_v13_trajectory_metric.py` learns uncentered second moments from
group 0 and checks whole group-1 paths. Full and block-diagonal matrices have
identical per-view BGR blocks; only cross-time dependence changes. Both assume
zero mean and retain persistent offsets in their second moments. The Gaussian
score is explicitly a surrogate, not a confidence bound.

Native evidence does not justify replacing the current fitter:

- At the eligible grid point, full heldout score is -43.1343 versus -43.2923
  for block diagonal; lower is better, so full is slightly worse.
- At the held tree paths it is -50.6418 versus -51.0014, also worse.
- Actual tree-query paths do not meet the fixed 256/group covariance gate.
- Moving-path fitted-mean nuisance gain is close to the diagonal surrogate on
  these samples; there is no large hidden temporal-correlation gain here.

Artifacts: `work/decomposition-v13/trajectory-metric-grid/` and the combined
held-tree results in `work/decomposition-v13/tree-source-evidence-v1/`.
No endpoint prior was transplanted into the new
metric, and no raw GLS alpha was overlaid on the current drawing.

## Boundary Control

`cadence/pair_predictive_boundary.py` tests an explicitly supplied two-fold
pair fit. A shared-alpha/same-P pair must predict both untouched folds better
than a separate physical pair model before an existing positive Potts weight
can increase to its original maximum. Both pixels must already admit null.
Unaries, domains and absolute maximum weights remain unchanged. Missing loss
margins, coverage, optimizer convergence or identifiable heldout predictions
cause abstention. Upstream all-source grain conditioning is NOT cross-fitted.

Thirteen controls protect strong one-pixel, fractional and color-crossing
boundaries. A newly caught rank-deficient-fold example would erase a genuine
edge without the training-nullspace prediction guard. A source-identical weak
detail plus noise still defeats classification: this is not a no-erasure
certificate and has not been promoted to native rendering.

The lower tree hole belongs to a 2x2 opaque island. Its bottom two pixels forbid
null. Even maximizing every helpful allowed bond leaves changing the top two
pixels to null more expensive by 0.02719181, with exterior labels fixed. Thus
this bounded edge update cannot repair the local island while retaining the
current domains. Source-only calculation and controls are preserved in
`work/decomposition-v12/pair-predictive-control/NOTES.md`.

## Provenance And Reproduction

The selected transport report omitted a schema field required by the first
metric consumer. Both initial consumer commands failed before output creation.
No frozen report or producer was edited. The read-only
`probes/v13_selected_bundle_compat.py` accepts only the reviewed extractor/test
revisions, verifies 210 bindings and supplies the missing false field in copied
runtime metadata with an explicit provenance record. The combined selected
consumer archives that adapter and retains the original report hash.

Independent review found that `probe_v13_null_profile.py` does not recheck its
design hash at completion. Its completed grid artifact was independently
verified and is not mismatched. Do not rely on that runner's completion flag
alone; verify its design SHA and producer/output bindings externally. The newer
selected consumer and metric consumer both perform the final design recheck.
Keep frozen producer bytes unchanged.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v13_selected_evidence.py \
  --input work/decomposition-v13/tree-null-paths-v1 \
  --out work/decomposition-v13/fresh-tree-evidence
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Use fresh output directories. Tests, provenance checks and small positive
controls do not establish correct automatic decomposition. No grain removal,
art smoothing, motion changes, codec change or new full-video render occurred
in this round. Generated evidence remains local under ignored `work/`.

## Next Decision

The source-only reuse census in
`work/decomposition-v13/trajectory-classes-v1/` identifies 2,314 current nonzero
texels with original support, at least 12 views and null profile gain <=2 times
their marginal noise-energy sum. That last condition is an explicit heuristic
feasibility sample, not a null decision or full-canvas coverage claim.

Those texels occupy only 124 exact matching-control classes: 60 for art a and
64 for art b. There are 2,081 currently null-forbidden and 233 null-admissible
texels in the sample. Largest classes have 110 and 96 members. Every selected
donor mask was reconstructed from all original source geometry and visibility.
Class keys retain art identity, ordered visible source IDs, complete per-query
donor IDs, conditioning availability and the normalized integer screen path.
Class members may reuse nuisance sampling geometry, NOT target background
designs, observed RGB or opacity labels. The class arrays and six focused tests
make a bounded scene-wide null-evidence trial feasible without independently
extracting nuisance for every pixel.

The higher-leverage branch is a source-only null-plausibility model using exact
matching controls and an explicit material/shape prior. Merely increasing old
edge weights cannot fix hard-forbidden null states. Merely applying an empirical
noise envelope cannot distinguish weak/camouflaged real art from grain.

Before any native trial, preserve current endpoints/accepted fractional detail
where evidence is unresolved, document the prior and counterexamples, freeze
both clean/grain candidates, and measure new as well as resolved errors on the
full clip and all three registered screenshot regions. Keep current-only
original/result videos for user review; do not present unchanged output as a fix.

## Final Verification

Full suite on 2026-09-07: **1,470 tests pass in 55.614 seconds**.
The current v12 clean/grain candidate and reference reverified all 283 bindings.
Root also independently rehashed the new metric-grid, null-profile-grid and
selected-tree evidence: 208, 209 and 227 manifest/file checks respectively,
including their frozen designs and current/archived producers. The screenshot
audit and trajectory census independently replayed original source hashes and
their own output bindings. Tracked-file whitespace checks pass.

All required research/test sessions finished. Source changes and these notes
remain in the worktree; no new commit or push was made in this continuation.
No current preview was changed or represented as a newly fixed video.
