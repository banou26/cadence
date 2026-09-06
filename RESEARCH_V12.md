# Weak-Background Recovery: 2026-09-07

The owner requested autonomous continuation with periodic progress updates.
All v10/v11 code, fitted artifacts and review exports remain preserved. The
latest recommended fixture preview is the independently audited v12
endpoint-preserving color result below. It makes a narrow improvement over v11,
not a fix for all three reported screenshot defects.
This remains supplied-context native HD research, not automatic anime recovery.

## Latest Review

- [Original versus current result](work/decomposition-v12/endpoint-preserving-review-v2/grain/review/comparison-preview.mp4)
- [Current result alone](work/decomposition-v12/endpoint-preserving-review-v2/grain/review/result-preview.mp4)

Both cover the complete two-second HD offscreen-entry fixture: 121 samples at
60fps. The comparison holds original 24fps source samples on the left and shows
only the current result on the right. No old treatment is used as its reference.
RGB8 lossless masters are alongside the compatible, lossy previews.

| Treatment | Errors over four codes | Resolved vs v11 | New vs v11 |
| --- | ---: | ---: | ---: |
| Preserved v11 complexity | 1,300 | 0 | 0 |
| Spatial grain prediction | 1,299 | 8 | 7 |
| Axis-box local color | 1,300 | 0 | 0 |
| Metric color | 1,279 | 21 | 0 |
| Endpoint-preserving metric color | 1,279 | 21 | 0 |

These are output pixel occurrences, not independent failures or percentages of
the whole image. The 21 repairs concern eight unique hair-contour texels. The
last treatment also avoids the metric-only variant's 710 small opaque leaks
and 35 newly painted transparent texels. The worst error is still 129.6100.

## Diagnosis Before New Fitting

`probes/diagnose_v12_remaining.py` binds the v11 source/model artifacts and
examines its 1,300 remaining output-error occurrences. This is post-fit diagnosis,
not training data or a source-independent validation set.

Every eligible observation at all 1,071 unique bad query texels already has an
accepted temporal grain prediction: 16,922 accepted equations, zero unavailable.
Their median source background span is only three RGB codes, with weighted
excitation .4847, compared with 67 codes and excitation 1310.1163 in 512 evenly
spaced supported non-error diagnostic controls. Source-view counts are 12-23.

Prediction lowers realized grain energy at error-selected texels from 1655.6576
to 606.5448, but the remaining noise is large relative to opacity information.
Residual/background correlation predicts the archived independent alpha to
within 1e-5 at 901/1,071 bad texels; median discrepancy is 2.08e-8. Error selection
itself raises observed residual energy, so it does not establish global covariance
miscalibration. Full equations and representative cases are in
`work/decomposition-v12/remaining-diagnosis/{NOTES.md,report.json}`.

The worst transparent texel's independent alpha is .532037 and the endpoint
prior then forces opacity. The worst true opaque texel retains alpha .131318.
The worst fractional edge shifts from true .164706 to fitted .432138, then snaps
to 1. These are weak-background inference failures, not missing grain coverage,
video compression, ordinary retained grain, or a graph optimizer bug.

## Spatial Grain Control

`cadence/spatial_screen_grain.py` learns a full joint covariance over a fixed
five-point stencil, all source times and BGR channels. Every donor is explicitly
outside the supplied finite canvas and unoccluded. Covered residuals are not even
stored. Guarded alternating spatial blocks separate calibration and validation.
A prediction needs at least 5% incremental held-out improvement over both zero
prediction and a matched center-only temporal model. That matched model is not
the frozen v11 estimator. Rejected pixels retain the exact old packet via
`merge_spatial_prediction`; it never silently substitutes a recalibrated fallback.

Eight control tests cover known-null donors, no self-donation, immutable original
pixels, IID and validation-distribution-shift rejection, exact fallback, resource
limits, independently reconstructed covariance, `H*C*H.T` energies and stored
predictions. A positive control accepts 240/720 covered queries, reducing whole
covered MSE .565156 -> .491715. IID, validation-OOD and clean controls accept zero.
Covered-only distribution changes remain invisible to null-region validation.

### Native Spatial Result

`probes/probe_v12_spatial_grain.py` replays all five arrays of the preserved
independent, occupancy and complexity fits exactly before building a candidate.
The occupancy and complexity rules are unchanged. Both clean/grain candidates,
their source-only models and producer bytes freeze before any target scoring.

Artifacts: `work/decomposition-v12/spatial-review/`.
Independent audit: `work/decomposition-v12/spatial-audit/`.

The 735x735 model sees 1,347 donor patterns and accepts 78,539 source queries.
All accepted queries are exactly on the canonical canvas edge. Only 60 final
texels change: 54 on the edge and six within two pixels. It has no interior reach.
Output errors are 1,300 -> 1,299: eight resolved, seven new, all seven new failures
being painted transparent edge pixels (up to 41.4283 codes). The global maximum
remains 129.6100, opaque/fractional error counts remain 165/492, and the three
reported screenshot regions remain 4/5/1. Clean output and support are unchanged.

**Not promoted.** This is not a substantive fix, and its unchanged screenshot
videos should not be presented to the owner as progress. Current-frame innovation
cannot generally be predicted from other times when the whole stencil is covered.

## Local Foreground Color Control

`cadence/local_color_segment.py` uses source-derived foreground color envelopes
from nearby same-art texels, not copied alpha values. Each recipient independently
fits `P = alpha*F0 + beta*(F1-F0)`, with `0 <= beta <= alpha <= 1`. Point hypotheses
are allowed; a nondegenerate color segment requires a third observed intermediate
color witness. Two unrelated palette endpoints alone cannot manufacture a bridge.

Fixed controls: radius three, at most eight nearest donors, at least four source
views, donor alpha-envelope lower bound above .5 and color radii at most four
codes, original source-cost allowance `.25 * sum(conditional marginal energy)`,
and accepted union-alpha interval width at most .05. Null-compatible, unsupported,
strong-opaque, unresolved and ambiguous cases abstain. Donor color uncertainty
expands only the ambiguity audit through a norm bound; emitted float32 proposals
must still satisfy the original unexpanded per-pixel source-cost cap.

The full alpha sublevel interval spans every compatible continuous segment, not
only the selected color. The triangle optimization has a checked vertex gap;
numerically unresolved solves abstain rather than declaring a narrow interval.

A separately declared three-code-background-span control recovers alpha
.228528 -> .349974 (truth .35), with uncertainty-audited interval [.338826,.361122]
and source SSE .567162 <= cap .904490. Its 34 opaque neighbors, including a
differently colored one-pixel feature, remain byte-exact. The original .2-code-span
toy remains unsupported; its support threshold was not relaxed to make it pass.

An explicit negative remains: an unrepresented, physically valid alpha .38
palette also explains the source within the same budget (.851264 <= .904490),
but disagrees with the emitted candidate by 4.80384 codes on a novel background.
A narrow interval within the available palette is NOT a certificate over all
possible artwork. Fourteen core/independent tests preserve this distinction.
Control notes: `work/decomposition-v12/local-color-segment-control/README.md`.

### Native Color Trial

`cadence/tiled_color_segment.py` uses 58x58 interiors plus a complete three-pixel
halo, keeping each local problem at most 64x64. It slices the already accumulated
original statistics without recalibration or use of previously emitted pixels.
Local row-major donor ties and global donor IDs are preserved.

Only explicit accepted proposals replace the incoming v11 complexity drawing.
The local kernel's independent-baseline fallback is NOT copied over abstentions.
Support/count/information fields remain unchanged. Diagnostic state 3 identifies
accepted local color proposals; it is not interpreted as an opaque endpoint.
Mixed-energy supported bypass tiles have an explicit reason, not "unsupported".
Five adapter tests cover exact whole-kernel equivalence at four tile sizes,
donor remapping, preserved abstentions, source-statistic slicing and zero-noise
bypass. Clean zero-noise input returns the exact original conditioned object.

Runner: `probes/probe_v12_color_segment.py`.
Trial directory: `work/decomposition-v12/color-review/`.
Independent audit directory: `work/decomposition-v12/color-audit/`.

The complete trial accepts 69 proposals and changes 62 canonical texels. It
leaves all 1,300 output errors unchanged: zero resolved, zero new, maximum
129.6100 and screenshot crop counts 4/5/1. No bad query texel uses an accepted
color proposal. There is no new opaque erasure, AA endpoint snap or marked-thin
erasure, but 32 previously opaque fitted texels acquire slight transparency
(16 per drawing, alpha .9980943 through .99999988) below the output four-code
threshold. **Not promoted.** All eight native exports and three current/reference
detail clips pass independent decoded-pixel and exact 121-frame/60fps timing
checks; this is not an encoding or playback-timestamp defect.

`probes/audit_v12_color_caps.py` independently recomputes accepted candidate and
independent-baseline costs directly from immutable original RGB/conditioning
packets, without the fitter's sufficient statistics. It checks exact visible
view counts, archived budgets and costs, distinct accepted state, preserved
support and every abstention. All 69 accepted proposals pass: maximum direct
cost discrepancy 1.72e-14, cap discrepancy 7.73e-8, minimum cap slack .016416.
Five controls cover direct cost, metadata corruption, view-count mismatch,
unclipped signed correction, offscreen placement and occlusion. Source-cap
compliance does not imply correct artwork at new backgrounds.

## Covariance-Aware Color Bound

`cadence/metric_color_segment.py` changes only propagation of donor color
uncertainty. The original componentwise color box remains the eligibility gate;
the available palette, bridge witnesses, opacity-width gate, support and original
emission cap are unchanged. Its new joint bound retains channel correlations
that the box loses. No already frozen producer is edited for this treatment.

For a feasible donor center `(a_hat, P_hat)`, write `F_hat=P_hat/a_hat`,
`u=delta_P-B_bar*delta_a` and
`E=source_allowance+2*half_SSE_Frank_Wolfe_gap`. The source quadratic implies
`n*||u||_W^2+V_B*delta_a^2 <= E`. Therefore, when
`a_lower=a_hat-sqrt(E/V_B)>0`, every color in that source-cost set satisfies

```
||F-F_hat||_W <= sqrt(E)*sqrt(1/n+||B_bar-F_hat||_W^2/V_B)/a_lower.
```

The propagated radius is the minimum of this bound and the original maximum
box-vertex W-norm. Both contain the same feasible donor colors. A recipient
segment uses `sqrt(n_recipient)*max(endpoint_radii)` in its ambiguity audit;
the emitted center still passes the original, unexpanded source-cost cap.
This is a deterministic containment bound, not calibrated confidence or proof
that unseen artwork belongs to the local palette.

A fixed strongly correlated control reduces radius inflation by 51.6 times.
Tests include more than 20,000 feasible ellipsoid witnesses, more than 5,000
direct source-RGB witnesses, constrained opaque optima, the necessary correction
for nonoptimal centers, and unchanged fallback/gates. Independent review found
no blocking derivation issue; 27 core, adapter and parent tests pass.

`cadence/tiled_metric_color_segment.py` preserves the accepted-only merge onto
v11 and archives metric, box and selected donor radii. The separately frozen
runner is `probes/probe_v12_metric_color.py`; its native trial directory is
`work/decomposition-v12/metric-color-review/`.

### Native Metric Result

The complete trial accepts 2,024 texels, changes 1,837, and reduces full-clip
errors from 1,300 to 1,279: 21 resolved, zero new. All resolutions lie on eight
unique fractional hair-contour texels, including an old 62.52-code error. The
worst 129.6100 error and all three screenshot crop counts (4/5/1) remain.
All eight native exports pass independent 121-frame/60fps and pixel checks.

Of the accepted texels, 37 are truly transparent, 1,334 opaque and 653 fractional.
All actual selected donor uses have tighter metric bounds; average box/selected
radius ratios are 5.13 and 4.89 for the two drawings. The prior-conditional union
contains true alpha at all 2,024 accepted texels here; this is not a general or
statistical coverage guarantee. Source-only direct cap replay passes everywhere,
with maximum cost discrepancy 1.56e-11 and cap discrepancy 8.55e-8.

However, 710 previously exact-opaque texels become slightly transparent (maximum
alpha deficit .011895), and 35 previously transparent texels acquire opacity.
These changes stay below the four-code output threshold. **Do not recommend
the metric-only output over its endpoint-preserving derivative below.**
Audits: `work/decomposition-v12/metric-color-audit/`,
`metric-accepted-material-audit/`, and `metric-source-cap-audit.json`.

## Endpoint-Preserving Color Updates

`cadence/endpoint_preserving_color.py` adds one conservative rule: if an accepted
proposal's full closed union-alpha interval includes the incoming exact endpoint
(0 or 1), preserve that incoming alpha, premultiplied color and state together.
No epsilon, new threshold, alpha averaging, palette change or cap relaxation is
introduced. Incoming continuous fits are not protected by this rule. An already
incorrect endpoint can therefore remain incorrect when the interval includes it.

The rule was declared from the completed axis-box trial's small opaque leaks,
before the metric trial's quality findings were released to the fitter/root.
The metric audits ran independently but withheld findings until both derived
candidates were frozen. This is a prospective postfilter within repeated-fixture
research, not an untouched new evaluation corpus.

The helper has eight controls for endpoints inside/outside closed intervals,
unchanged continuous proposals, whole-P/alpha/state restoration, validation,
immutable inputs and zero-noise bypass. Four runner tests cover freeze ordering,
mutation refusal and the clean checkpoint's intentionally empty diagnostics.

Frozen candidate: `work/decomposition-v12/endpoint-preserving-review-v2/`.
It retains 655 changed texels: all 653 fractional proposals and two already
imperfect transparent texels. It removes all 710 new opaque leaks and all 35 new
transparent paint proposals. Every opaque texel and the marked thin appendages
are byte-exact to v11. Full output remains 1,279 errors, 21 resolved, zero new;
maximum and the three screenshot regions remain unchanged. Clean output is
byte-exact; support and visibility are unchanged, with zero unknown output.

Among the 653 accepted fractional texels, alpha MAE improves .00498079 ->
.000539924, the 99th percentile .123294 -> .00260721 and maximum .560784 ->
.00586331. Maximum-channel premultiplied-color error averages .962803 -> .149776
codes, with maximum 112.434 -> 1.11823. These are selected accepted-texel metrics,
not whole-layer averages. 198 fractional alpha estimates still worsen slightly.
One already-painted transparent texel also worsens slightly, alpha .00468949 ->
.00520152. No artifact-free or universally monotonic improvement is claimed.

Direct RGB source-cap replay passes all 655 retained proposals, minimum slack
.0049168 codes squared in the original weighted metric. Independent material
audit verifies their fractional arrays, intervals, donors and norms are exactly
the same as the metric-only proposals; the postfilter does not refit them.

### Export Recovery

The first attempt at `endpoint-preserving-review/` stopped before any fit export:
the clean v11 checkpoint intentionally has an empty diagnostics archive. The
second attempt fixes that import with explicit zero-noise independent-state
reconstruction and freezes both cases. Its first render then stopped at source
0 because JSON source IDs were strings, while the renderer expects integers.
No video frames or quality scores were produced by either failed export path.

`probes/resume_v12_candidate_export.py` resumes the already-frozen v2 arrays;
it does not change the fitter, helper, global marker, drawing arrays or policy.
It validates and normalizes source IDs only in the runtime renderer binding,
archives separate export producers before rendering, and preserves the failed
empty review under `clean/review-failed-source-id-import/`. Five export tests
cover source-ID normalization and immutable resume boundaries. All eight native
exports, all 242 independently recomposed float/support frames and the three
current/reference detail clips pass pixel and exact 121-frame/60fps checks.
The separate export-binding audit verifies 344 files and 58 current/archived
export producers. The original fitter marker remains unchanged:
`1dc7e9a6a2a89efac85e04b0357aa03a2e796b444dca1174da140906f656a947`.
See `EXPORT_RESUME.md` within the candidate directory and
`work/decomposition-v12/endpoint-preserving-audit/AUDIT.md`.

### Related Work

The local color assumption is related to prior image-matting work, not a new
identifiability result. [Bayesian matting](https://grail.cs.washington.edu/projects/digital-matting/image-matting/)
models foreground/background color distributions, with an author addendum
discussing measurement noise in those distributions.
[Closed-form matting](https://people.csail.mit.edu/alevin/papers/Matting-Levin-Lischinski-Weiss-PAMI-o.pdf)
uses local color assumptions and explicit foreground/background constraints.
These experiments use source-sequence equations and deterministic cost sets;
they do not implement either full published method or remove its assumptions.

## Other Bounded Diagnostics

`probes/audit_v12_residual_channel_geometry.py` reconstructs conditional 3x3
channel covariance from the frozen full time/channel null model. It verifies
all 1,394 accepted pattern/query pairs representing 11,050,227 source pixels;
maximum discrepancy against archived modeled energy is 2.61e-15. Channel
orientation essentially does not change: weighted normalized covariance
difference 3.82e-9, maximum principal-axis change 1.91e-6 degrees. Modeled energy
falls to .293970 of raw, agreeing with heldout scalar ratio .294500.

Thus changed RGB direction is not supported as a new fitting explanation.
Recomputing precision would instead change the balance between noise amplitude
and the existing fixed .25-code isotropic model-error floor. The archive lacks
heldout 3x3 covariances, and this fixed-screen model is NOT cross-time covariance
along a moving canonical texel. No fitter was changed. Full limits and a
nonseparable positive control are in
`work/decomposition-v12/residual-channel-geometry/AUDIT.md`.

`probes/probe_v12_blocked_art_control.py` tests three fixed chronological source
folds, fitting opaque/continuous art on training frames and scoring the held
block against a transparent null. It never changes a drawing. All folds require
view coverage, original support, background excitation and solver convergence.
Conditioning remains frozen full-input preprocessing, so this is not untouched
validation of the whole pipeline or independent folds. The art-family score
optimistically selects the better opaque/continuous score on each held block.

Eight controls preserve strong opaque, isolated one-pixel and fractional art
evidence and check direct RGB scores. But among 64 fixed independent-noise
transparent examples, only six favor null in all folds, four falsely favor art,
30 disagree and 24 are inconclusive. Persistent structured nuisance can favor
art in every fold while allowing a transparent interpretation that differs by
120 codes in a new background. **Not a native null gate.** Original source-cap
eligibility is recorded separately and never overridden. Full controls and
reproduction are in `work/decomposition-v12/blocked-art-control/README.md`.

### Chroma Information Check

`probes/audit_v12_chroma_paths.py` fixes an RGB projector orthogonal to the leading
grain direction from the original calibration, then accumulates corrected
source equations along each canonical texel's actual observed path. Projected
statistics and relaxed alpha estimates freeze before alpha-truth comparison.
It neither lowers the .25-code model-error floor nor generates new drawings.

In the latest error-selected sample, only three of 1,063 unique erroneous query
texels have chroma excitation above the fixed floating-arithmetic guard. These
represent four of the 1,279 remaining output errors. Their relaxed alpha errors
fall below 9.42e-7, versus current maximum .1191, but almost every remaining
query texel has no measurable chroma variation. Held-donor samples differ:
564/1,235 are excited, mostly with already exact endpoint opacity.

The three accurate projected profiles show a usable cue, but do not isolate the
floor's effect from the other frozen priors. Lowering it is not established as a
general solution. The 1,060 ineligible query texels have chroma variance at most
7.73e-15 against arithmetic guards 7.64e-9 through 3.64e-8: they are not marginal
threshold rejections. Four synthetic controls demonstrate exact
common-channel cancellation, retained independent chroma noise, gray-background
rank deficiency, and large bias from a slightly wrong grain axis despite tiny
fitting residual. Excitation above roundoff is not noise-aware confidence.
The error-selected set and 512 fixed supported controls are explicitly not an
independent scene-wide success estimate. Artifacts are in
`work/decomposition-v12/chroma-path-diagnostic/`.

The main remaining problem is opacity inference over source backgrounds with
too little distinguishing variation. More reliable spatial/material evidence
or additional same-art observations are needed; lowering thresholds or treating
all gray residuals as grain would not establish correct artwork.

## Reproduction And Boundaries

`probes/v12_frozen_inputs.py` imports preserved v11 dependencies and exactly
replays independent GLS, occupancy and complexity arrays before candidate work.
Its four tests exercise source identity, immutable nuisance packets, producer
and fit binding, replay mismatch and post-freeze mutation rejection.

`probes/audit_v12_candidate.py` independently composes all 242 clean/grain float
outputs, checks the old reference frame hashes, counts new/resolved errors and
the fixed screenshot crops, and attributes material damage. A separate videos
phase checks current masters/previews and emits current-only diagnostic crops.
Both-case freeze verification precedes target reference access.

Most generated artifacts remain local under ignored `work/`. Use fresh output
directories; complete fitted artifacts are never overwritten.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v12_color_segment.py \
  --out work/decomposition-v12/new-color-review --video
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v12_candidate.py pixels \
  --run work/decomposition-v12/new-color-review \
  --out work/decomposition-v12/new-color-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v12_candidate.py videos \
  --run work/decomposition-v12/new-color-review \
  --out work/decomposition-v12/new-color-audit
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Clean below-layer backgrounds, visibility, canvas, art IDs and integer transforms
are still supplied. No new automatic real-anime decomposition, subpixel rendering,
or artifact-free guarantee is established by these experiments.

Final regression run on 2026-09-07: **1,409 tests pass in 61.349 seconds**.
All required native renders, audits and test sessions completed; no research
processes or development servers were left running. The earlier v10/v11 and
frozen v12 producers remain unchanged; failed exports remain preserved. Source
and notes are worktree changes, with generated evidence under ignored `work/`.
