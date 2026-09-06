# Matched Moving Null Paths

Source-only coverage and dependence diagnostic. No fitted drawing, opacity
decision, source-cost gate, renderer or noise model was changed. Original
covered query RGB is archived for a possible later fit, but is NEVER treated
as a known-noise sample in this diagnostic.

## Frozen Design

The two canvas points are fractions (1/4,1/3) and (3/4,2/3), rounded down on
the inclusive canvas dimensions, for each supplied drawing ID a/b. This gives
(129,226) and (389,452). No screenshot, target artwork or error location chose
them. Original support and at least 12 original views are required. Unsupported
points remain explicit abstentions; no replacement points were searched.

Each control follows the exact selected integer translation path plus a fixed
spatial offset. Candidate initial screen anchors are an 8-pixel regular grid.
Every query sample and every conditioning-donor sample must be visible and
outside the supplied finite canvas at its OWN source time. A null query is
insufficient if any donor-time sample is covered. Original donor masks were
independently reproduced from supplied geometry/visibility and matched to the
frozen model pattern metadata before extracting any residuals.

Each original frozen conditional operator is reapplied to translated original
null observations at the query's screen point, using the original time/channel
mean and donor subset. The query itself is never a conditioning donor. The
resulting complete corrected time sequences are retained; fixed-screen
covariance is NOT substituted for their moving-path covariance.

Greedy row-major selection requires disjoint radius-3 spatial footprints over
every visited screen location, including different times. Up to 512 complete
paths are retained and alternated into two groups. This is a fixed sampling
design, not an optimal packing calculation or independent-sample guarantee.

## Availability

| Probe | Original Views | Query-Null Paths | Query + Donor-Null Paths | Disjoint Groups |
| --- | ---: | ---: | ---: | --- |
| a-0 (129,226) | 12 | 9852 | 6252 | 256 + 256 |
| b-0 (129,226) | 16 | 6506 | 3946 | 214 + 214 |
| a-1 (389,452) | 0 | not inspected | not inspected | unsupported |
| b-1 (389,452) | 0 | not inspected | not inspected | unsupported |

Only a-0 meets the predeclared 256-path requirement in EACH group. b-0 has
enough total paths but not enough per group; its samples are preserved with
that limitation. Native original source bytes were replayed in both passes
and all 49 original fingerprints reproduced exactly.

## Dependence

All energies below use the frozen original SPD BGR metric, in code-squared
units. The complete-path fitted-mean quantity is
`mean_over_paths[T * mean_over_time(e)^T W mean_over_time(e)]`.
The displayed diagonal surrogate drops ALL cross-time second moments:
`sum_t mean_over_paths[e_t^T W e_t] / T`. It is not a calibrated likelihood.

| Probe/Group | Corrected Full-Path Mean Gain | Diagonal Surrogate | Summed Marginal Energy |
| --- | ---: | ---: | ---: |
| a-0 / 0 | 0.02821 | 0.02863 | 0.34352 |
| a-0 / 1 | 0.03204 | 0.02745 | 0.32946 |
| b-0 / 0 | 0.02642 | 0.02742 | 0.43868 |
| b-0 / 1 | 0.03049 | 0.02855 | 0.45686 |

The frozen model's summed conditional marginal energies are 0.34225 (a-0)
and 0.44225 (b-0). Gray-channel full covariance and nonzero mean are recorded
separately in each group report; full BGR sequences permit other subsequent
source-only diagnostics. These fixed supported grid points have substantial
background excitation, about 2165 and 4942, NOT the weak-background error
class. No conclusion about correcting that error class follows from this run.

## Component Controls

`eval/test_v12_moving_null_paths.py` uses one fixed 12-time spatial-grain scene.
Moving and fixed-screen paths have the same summed marginal energy, about72.
Their mean-fit gains differ: approximately0 for matching moving paths versus72
for fixed-screen paths. A grain pattern moving with the canvas retains gain72
even under correctly matched paths. Changing only covered material nuisance
leaves all exterior controls unchanged yet produces a false above-envelope
art advantage. Path matching therefore adds information but does not prove
transportability or transparency. Conditional-donor, missing-visibility and
outside-canvas exclusions are also tested. Ten new tests and seven existing
endpoint-noise tests pass.

## Archive

`a-0-sequences.npz` and `b-0-sequences.npz` contain:

- `screen_paths_xy[K,T,2]`, `groups[K]`, `source_ids[T]`.
- `raw[K,T,3]`, `corrected[K,T,3]` complete original-null trajectories.
- `target_backgrounds[T,3]`, `query_screen_xy[T,2]`.
- `query_original_images[T,3]`, `query_corrected_images[T,3]` and
  `query_nuisance_predictions[T,3]`, separate from the null controls.

Top `report.json` binds the sequence-file hashes and both freeze markers.
`design-frozen.json` binds settings, exact producer/test copies, original
source hashes and frozen conditioning source fingerprints before extraction.
`sequences-frozen.json` binds arrays before dependence summarization.

- Design SHA256: 73a04bc0230b49d840c3449bc376814ab8512b92cfe51dd77881ae4d4d1479d2
- Sequence marker SHA256: e3aab73967a94673f8b1d49bf1fa255fa3eefe2fdc92def662e5c2a1938bb02e
- Native extractor: 61d59c839ba2798fd2503ee526aabccdb15fbebb5f391a3ebfe6b269814f7d09
- Native tests: 262c0b7f84309f6e08919558f85e46fcc281c6600dfa25c6517772cfbfb38173

## Limits

Spatially disjoint paths are not statistically independent. Their shared
long-range nuisance may persist, and exterior-to-covered material transport
is an unverified premise. The original full-source conditioner is frozen,
not cross-fitted here; these control locations can overlap its prior training
locations. The two groups are therefore not untouched validation of the
whole conditioning pipeline. No Gaussian bounds, effective sample counts,
temporal precision model or automatic endpoint admissibility are asserted.

Reproduce into a NEW directory:

`OPENBLAS_NUM_THREADS=1 ./py probes/probe_v12_native_null_transport.py --out <fresh-directory>`
