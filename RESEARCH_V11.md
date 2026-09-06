# Screenshot-Driven Recovery Audit: 2026-09-06

The owner reported three defects in the v10 conditioned-layer fixture:
broken masonry seams, bright tree-tip pinholes and dark coat speckles. The
previous v10 code, fitted arrays and videos are preserved. This work changes
the supplied-context recovery branch, not automatic real-anime decomposition.
The screenshots are from the synthetic HD entry fixture, not newly recovered
battle footage. The v11 work below is not a claim of general anime recovery.

Latest complete native candidate: **conditioned grain + fixed endpoint-complexity
prior**. Full-clip large-error pixel occurrences are 1,300, down from 9,085 in v10
and 5,170 in the first conditioned refit. It is still **not artifact-free**.

- [Original vs latest result](work/decomposition-v11/complexity-review/grain/review/comparison-preview.mp4)
- [Latest result alone](work/decomposition-v11/complexity-review/grain/review/result-preview.mp4)

These are full 121-sample, 60fps HD fixture videos. The comparison's left side
holds original 24fps source samples; it is not an older interpolation treatment.

## Exact Diagnosis

`probes/audit_v11_user_defects.py` registers the screenshots against all 121
frozen v10 master frames, then attributes errors from the already-fitted
source equations. No fixture truth enters screenshot matching. The zoom is
approximately 2.43x; lossy scaling leaves some adjacent-frame ambiguity for the
coat, but its central defect strongly favors output64 over source-anchor60.

| Defect | Output/source | Drawing/local pixel | Screen pixel | v10 alpha |
| --- | --- | --- | --- | ---: |
| Masonry | 79/31 | b, (26,410) | (201,610) | 1 |
| Tree | 71/28 | a, (20,15) | (125,215) | 1 |
| Coat | 64/25 | a, (200,407) | (243,607) | .167865 |

All three defects already occur before grain restoration:

- The masonry pixel copies a wall-colored premultiplied value over a dark
  mortar seam. Its correct transparent endpoint is excluded by the source-cost
  budget: excess .449061 versus allowance .301405 over 13 weak-background views.
- The tree pixel copies sky color over a tree. Both endpoints pass, but a
  coherent false-opaque region wins the graph objective. Its raw-fit error is
  113.469 codes, compared with actual held grain of about 1.25 codes.
- The coat pixel leaks the dark background through a truly opaque drawing.
  Its opaque endpoint fails the budget (.488603 versus .370961), so the graph
  retains the faulty continuous estimate even inside an opaque neighborhood.

Reports and registered crops:
`work/decomposition-v11/user-defect-audit/{AUDIT.md,diagnosis.json,matches.json}`.
The audit checks frozen producer/fit/render bindings and all 49 source hashes.

## Conditional Grain Model

New primary modules: `cadence/screen_grain_conditioning.py` and
`cadence/conditioned_drawing.py`.

The previous fit weighted correlated RGB channels, but did not remove the
predictable screen-space component of grain. The new model learns that
component from **certified null source regions only**: pixels outside the
supplied finite layer canvas that are also unoccluded. It never selects these
regions using fitted alpha, a semantic mask or the target artwork.

1. Learn means and a full time-by-BGR covariance from complete known-null pixel
   trajectories. For 49 frames this is a 147x147 covariance, without assuming
   temporal/channel separability.
2. Use guarded alternating 32-pixel spatial blocks for training and validation,
   with 16,384 training and 2,048 validation trajectories in the native run.
3. For a covered pixel at time t, predict nuisance from the same screen pixel
   at OTHER times where it was known-null. The query sample is never a donor.
4. Require at least three other null views and at least 5% held-out noise-energy
   improvement for the corresponding missing-observation pattern. Failed or
   unavailable predictions remain zero.
5. Refit physical P/alpha from original I minus predicted nuisance, preserving
   the original GLS precision, support, counts and information ratios. Corrected
   samples are not clipped even if they leave the display's 0..255 range.
6. Apply the existing occupancy-prior equations using summed conditional
   marginal noise energies rather than the old whole-noise budget. Restore the
   original observed source residual in the output, not synthetic replacement
   grain and not the predicted conditional mean alone.

The conditional operator is `A = C_qo * inverse(C_oo + .01^2 I)`. Its residual
covariance is computed as `C_qq - A*C_oq - C_qo*A.T + A*C_oo*A.T`; the simpler
unregularized Schur subtraction would be wrong with the ridge. Noise budgets
use the larger of modeled residual energy and held-out residual second moment.
These are declared prior scales, not independent-sample confidence bounds.

Native source-only validation accepts 1,394 pattern/query combinations over
72 visibility patterns and predicts 11,050,227 fitting queries. Pixel-weighted
held-out residual/raw energy ratio is .2945001, about a 70.5% reduction on those
background controls. That does not mean all grain inside artwork is known.

Important assumptions remain: clean below-layer background, visibility, drawing
IDs, finite canvas and integer registration are supplied. Noise covariance and
mean learned outside the layer must generalize under it. Conditional innovation
noise remains. The implementation is currently bounded to 63 source frames and
has explicit memory limits. No spatial blur is applied to artwork. The model
does not establish arbitrary signal-dependent grain removal or automatic masks.

## Native Experiment

`probes/probe_v11_conditioned_grain.py` imports unchanged all49 v8 observations.
It freezes both clean/grain nuisance models, independent GLS arrays and
occupancy candidates before reading target truth. It then exports full
121-frame, 60fps source/current comparisons with the existing observed-residual
renderer. The new position-fitting and dense-mask experiments are not involved.

Artifacts: `work/decomposition-v11/conditioned-grain-review/`.
Both the independent and occupancy arrays are archived. The clean output
remains byte-identical to the baseline, maximum error .000213623 with no
violations or unknown output. At the three representative pixels, the new
opacity values are respectively 0, 0 and 1. Full-clip and crop audits must be
considered before calling the defects fixed.

The independent first-pass audit reports 9,085 -> 5,170 above-four-code output
pixel errors relative to v10: 7,105 resolved and 3,190 newly introduced. Maximum
error remains 130.8493, so this is not artifact-free. Across the full frozen
screenshot crops, errors fall 151 -> 33 for masonry, 82 -> 39 for tree and
11 -> 5 for coat. Their maxima still reach 40.1503, 112.9287 and 21.4175.
All three defect classes remain visible despite corrected representative pixels.

`probes/audit_v11_conditioned_grain.py` independently composes all 242 clean/grain
float outputs, verifies 98 source fingerprints, 30 producer bindings, both
nuisance archives and all eight native video files. Frame counts, exact 60fps
timestamps, decoded hashes and sampled master/source-comparison pixels pass.
Reports and three full-clip diagnostic crop videos are under
`work/decomposition-v11/conditioned-independent-audit/`.

The separate source-only covariance audit is
`work/decomposition-v11/conditioned-grain-independent-audit/report.json`.
Direct `H*C*H.T` evaluation reproduces residual energies within 7.93e-15, and
sampled stored predictions reproduce exactly from their original donor pixels.

An independent stationarity negative changes ONLY covered-region grain signs.
The null covariance, predictions and validation reports remain identical, yet
residual grain MSE rises 1.14369 -> 4.31148. Thus outside-layer validation cannot
certify under-layer nuisance stationarity. Independent temporal noise is rejected
by the fixed validation rule, and cross-time/channel prediction controls pass.
See `eval/test_screen_grain_adversarial.py`.

The native path supplies empirically PSD covariance, integer indices and plain
Python configuration values. The experimental `conditional_operator` helper
does not fully validate arbitrary external covariance/index inputs, and NumPy
integer configuration values are not normalized for JSON. These input-validation
limits do not affect the frozen native run and must be addressed before exposing
the helper as a general API.

## Fixed Endpoint-Complexity Candidate

`cadence/endpoint_complexity_prior.py` applies a second, explicitly declared
prior to the frozen conditioned evidence. Its coefficient `k=2` was fixed before
native target scoring, not selected by searching these screenshot errors.
For each texel, let `h=k*sum(conditional marginal energy)/observed count`.
The scores are `J0=C0`, `J1=C1+h` and `Jcontinuous=Ccontinuous+2h`.
The charges discourage an opaque color or extra alpha parameter from winning
merely because that extra flexibility absorbs grain. They are NOT AIC, measured
degrees of freedom, a temporal-correlation correction or probability bounds.

Endpoint admissibility compares these scores with the old occupancy allowance.
This deliberately expands the permitted RAW source-cost increase by `2h` for
transparency and `h` for opacity. Diagnostics retain raw costs, expanded caps,
newly admitted states and the selected charge. An exact binary graph cut uses
unchanged pair profiles/noise scales on the expanded domain. Colors remain
independently fitted; neither artwork nor alpha is spatially blurred.

`probes/probe_v11_endpoint_complexity.py` imports the unchanged nuisance archive
and replays the original conditioned fit. All five independent-GLS and occupancy
arrays must match the first-v11 archive exactly for each drawing before the new
prior runs. Both clean/grain candidates and all producer bytes are frozen before
target scoring. Zero noise returns the original conditioned objects unchanged.
Artifacts are under `work/decomposition-v11/complexity-review/`.

Seven focused controls cover exhaustive graph-energy/cost-cap checks, spurious
background color, noise-forbidden opacity, strong isolated one-pixel ink and
fractional edges. They also retain explicit negatives: weak translucent or
camouflaged opaque artwork can be erased, and fully correlated nuisance can
still defeat this average-energy charge. Exact numerical optimization does not
establish that the prior's physical opacity choice is correct.

### Native Result And Independent Audit

The completed native probe and independent 121-frame pixel replay agree:

| Metric | v10 | Conditioned only | Conditioned + complexity |
| --- | ---: | ---: | ---: |
| Output errors above four codes, grain policy matched | 9,085 | 5,170 | 1,300 |
| Fixed masonry crop errors | 151 | 33 | 4 |
| Fixed tree crop errors | 82 | 39 | 5 |
| Fixed coat crop errors | 11 | 5 | 1 |

These are pixel occurrences summed over 121 outputs, not unique defects or
independent samples. Relative to conditioned-only, 3,895 occurrences resolve and
25 are new. Relative to v10, 8,288 resolve and 503 are new. Maximum error is still
129.6100 at output 69, screen (292,236). Fixed crop maxima remain 40.1503, 112.9287
and 21.4175, so none of the three defect classes is fully solved.

The raw fit has 1,301 above-four-code errors. Restored output is compared with the
exact fixture intermediate plus the same held original source-grain policy;
comparison with a clean reference alone would incorrectly count wanted grain.
The observed residual still contains model error: its signal-leakage maximum is
2.84213 codes and RMS .0463578. It is not a recovered pure grain layer.

The clean candidate is byte-identical to both preceding fitted-array sets, with
maximum float reconstruction error .000213623 and zero violations. Both native
cases have zero clipping, unknown source residual, unknown query or unknown
output pixels. Original support, counts and information ratios are unchanged.
The 33 producer bindings and imported fit/model hashes pass the final native
check. Five additional regression tests enforce replay equality, dependency
integrity and freeze-before-evaluation ordering, including post-freeze tampering.

Independent reports and current-only diagnostic crops are under
`work/decomposition-v11/complexity-independent-audit/`, produced by
`probes/audit_v11_complexity.py`. Detail panels compare the exact fixture
intermediate plus declared grain hold against THIS candidate, not an old result.

All eight native master/preview videos independently pass file/decoded hashes,
121-frame counts and exact `index/60` timestamps. The audit also checks all 242
clean/grain candidate float-frame hashes and sampled source/result master pixels.
The three current-only detail comparisons are 1024x688 at 60fps with 121 frames:

- [Masonry detail](work/decomposition-v11/complexity-independent-audit/masonry-detail-preview.mp4)
- [Tree detail](work/decomposition-v11/complexity-independent-audit/tree-detail-preview.mp4)
- [Coat detail](work/decomposition-v11/complexity-independent-audit/coat-detail-preview.mp4)

Their RGB8 masters decode exactly to supplied RGB8; compatibility previews are
lossy and preserve count/timing. The masters are not RGB16 source archives.

`probes/audit_v11_complexity_materials.py` independently attributes material
damage after candidate freeze, reconciling exactly with all 1,300 remaining,
25 new and 3,895 resolved occurrences. The remaining errors are:

- 643 truly transparent query pixels painted: 425 opaque and 218 continuous.
- 165 truly opaque query pixels leaking background: all continuous.
- 492 true antialiased/fractional query pixels altered: 335 opaque and 157
  continuous.

Of these, 1,292 already exceed four codes in the query fit; eight combine
individually subthreshold query and held-residual errors. There are no
held-residual-only errors. Class maxima remain 129.61 for transparent, 33.14 for
opaque leakage and 92.39 for fractional coverage. This is a matte-estimation
failure, not an encoding problem or ordinary grain.

There are no newly erased true opaque canonical texels. The explicitly marked
one-pixel appendage remains unerased, with 28 supported texels in each drawing
and no above-threshold output errors. However, 204 additional true fractional
texels are snapped to endpoints: 203 opaque and one transparent. Of the 25 new
output errors, 24 fall on fractional query material and one on transparent
background. Two fractional cases arise from removing old compensating donor
fit errors without changing query artwork; the other 23 involve new opaque
query states. Thus lower global error does NOT establish harmless regularization
at real antialiased boundaries. See `material-audit.json` in the same audit folder.

Next priority is reliable fractional-edge recovery and stronger source-based
evidence for ambiguous interior/exterior opacity. Do not increase the endpoint
charge against this fixture's answers, erase small components by size, or blur
the remaining pinholes. The explicit weak-opacity and nuisance-stationarity
negative controls must remain alongside any next candidate.

Full regression run on 2026-09-07: **1,305 tests pass in 56.596 seconds**.
Tracked and untracked source whitespace checks are clean. Previous v10 and
first-v11 producer files, fitted arrays and exports are preserved unchanged.

## Other Controls

`cadence/endpoint_noise_diagnostic.py` and its tests derive exact nuisance
mechanisms, without modifying output. For a truly transparent texel, allowing
opaque color buys a fitted RGB mean. The expected gain depends on full
cross-time residual covariance along the registered path, not an IID parameter
count. An eight-view analytic control shows an eightfold difference despite
identical marginal covariance. Fixed-screen covariance must not be substituted
for covariance along a moving canonical texel's path.

`cadence/shared_coverage_drawing.py` is a separate, unpromoted small control.
It uses centered same-coverage affinities across neighbors, retaining separate
physical colors and continuous alpha, with hard per-pixel source-cost caps.
Unlike the earlier same-foreground-color treatment, it can couple opacity across
palette/ink changes without smoothing color. But a weak-background partial
pixel changes from alpha .350006 to .997448 while satisfying its source cap;
novel-background error reaches 64.7448 codes. That is a converged model-bias
failure, not a numerical problem. This treatment is NOT in the new video.

## Reproduce

Use fresh output directories. Most input and generated artifacts remain local
under ignored `work/`; source, tests and this handoff are repo worktree changes.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v11_user_defects.py match \
  --out work/decomposition-v11/new-user-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v11_user_defects.py measure \
  --out work/decomposition-v11/new-user-audit
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v11_conditioned_grain.py \
  --out work/decomposition-v11/new-conditioned-review --video
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v11_endpoint_complexity.py \
  --out work/decomposition-v11/new-complexity-review --video
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v11_complexity.py pixels \
  --run work/decomposition-v11/new-complexity-review \
  --out work/decomposition-v11/new-complexity-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v11_complexity.py videos \
  --run work/decomposition-v11/new-complexity-review \
  --out work/decomposition-v11/new-complexity-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v11_complexity_materials.py \
  --run work/decomposition-v11/new-complexity-review \
  --out work/decomposition-v11/new-complexity-audit
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```
