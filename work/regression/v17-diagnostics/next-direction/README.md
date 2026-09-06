# V17 Coast Regression: Next-Direction Diagnosis

This is a post-freeze, error-selected diagnosis, not an independent success
estimate or another candidate. No fitter, renderer, frozen producer, policy or
pixel array was modified. All 49 original source-observation hashes were
reproduced. The six selected canonical centers and their radius-3 neighborhoods
use original B/I, archived conditioning predictions and same-art source
visibility only. Oracle material/alpha below comes solely from the already
completed audit, after candidate freeze.

## Two Different Failures

The complete coast audit reports 631 -> 265 supported bad pixel-frame
occurrences, but 23 newly bad and 2 amplified. The bounded detailed-row sample
contains only 13 of those 23 new occurrences: 12 are fractional-query /
fractional-donor, two-subthreshold-term failures; one is query-only. None of
these 13 is evidence that the newly restored query profile erased truly opaque
art. This statement is not generalized to the unsampled occurrences.

- Output 77/source 30, art b, query `(106,197)`, held donor `(125,196)`:
  new error 5.209488 versus old 1.912678. The query changed from alpha 1 to the
  stored .823626 profile; oracle alpha is .953479. The donor remains opaque.
  Query error BGR is `[-5.202377,-4.043846,-2.670662]`; held-model error is only
  `[-.007111,.085205,.054977]`. This is an inaccurate recovered edge profile.
- Output 14/source 5, art a, query `(183,34)`, donor `(197,33)`:
  new error 4.910278 versus old .401215. Query error
  `[1.182495,.938782,1.684708]` and held-model error
  `[1.956413,2.164124,3.225571]` add, although neither exceeds four alone.
- Output 6/source 2, art a, query `(195,53)`, donor `(205,53)`:
  the query stays alpha 1. The donor changes 1 -> .577066, which is closer to
  its oracle alpha .62, yet the restored result worsens 1.078873 -> 4.591064.
  The inaccurate unchanged query and old held-source error had partly cancelled.
  Individually better donor opacity therefore does not imply better output.

For this renderer the unclipped output error is the sum of query fit error
and `(clean held source - fitted held source)`. Exact source anchors remain an
algebraic identity, not evidence that either error component is absent.

## Original Source Evidence

All eligible observations at the six centers had accepted conditioning
predictions. There is no missing-prediction explanation here. Costs below are
direct corrected-original RGB residual SSE using the unchanged full BGR
precision, not oracle errors or IID confidence estimates.

| Canonical Point | Views / Distinct B | Largest View's Excitation Share | Incoming -> Profile SSE | Independent Alpha |
| --- | --- | --- | --- | --- |
| b `(106,197)` | 21 / 2 | 95.24% | 51.44564 -> 47.33373 | .823626 |
| a `(183,34)` | 24 / 2 | 95.83% | 53.57522 -> 48.90042 | .489480 |
| a `(195,53)` | 24 / 3 | 87.26% | 53.83022 -> 50.20430 | .759899, not selected |
| a `(205,53)` | 23 / 3 | 87.21% | 57.46001 -> 46.28542 | .577066 |

Excitation is `sum (B_i-mean(B))^T W (B_i-mean(B))`. The first center sees only
BGR `[176,185,176]` and `[189,195,183]`; the second sees `[167,163,96]` and
`[169,166,100]`. Many observations repeat effectively the same background.
Source SSE improvement and 21-24 views do not establish stable alpha.

Radius-3 source-derived neighborhoods contain some greater background
excitation, but are not automatically one material. The existing color stage
already returned `no_local_palette` at the four a centers and
`no_compatible_hypothesis` at b `(106,197)`. For example, its 7x7 independent
alphas range .000982 -> 1; copying or averaging these would assume the missing
material correspondence. The retained sequence archive allows examination of
better-excited neighbors without using their oracle alpha as an anchor.

## Bounded Next Direction

Before another update rule, measure source-profile stability by background
context blocks, not nominal view count. In these examples, withholding the
single contrasting B observation removes almost all alpha excitation. Combine
that diagnostic with the already available matched moving-path nuisance
controls, using each recipient's own B, visibility and conditioning-donor
pattern. This can assess how much the same empirical nuisance moves a physical
profile; it is not a Gaussian confidence bound or a new admissibility threshold.

Any subsequent neighbor-based candidate needs explicit source-supported
material/color compatibility and donor uncertainty, while retaining independent
alpha at an edge. Greater excitation in a nearby pixel alone is insufficient.
Evaluate the *paired* query/source prediction change on withheld original
source contexts, not just one canonical pixel's fitted SSE; this checks the
cancellation failure without oracle midpoint images. Repeated-context or
camouflaged inputs must remain unresolved. Thin ink, genuine fractional art,
palette boundaries and persistent correlated nuisance remain required controls.

This is not a proposal to warp the entire residual or retry generic alpha TV.
`DECOMPOSITION.md` around line 299 and `HANDOFF.md` around line 219 already record
fitted-residual artwork contamination, fractional-edge grain attenuation under
layer transport, and failed TV/color-line/cohort priors. No new method was
implemented or selected from these errors.

## Bindings And Reproduction

- Completed evidence: `replay-v2/source-evidence.json`, SHA256
  `86cd79c61c91ff51598da8add8b6f07d694c5c9982419f312cbedf9c7c6992b9`.
- Original B/I/corrected sequences: `replay-v2/source-sequences.npz`, SHA256
  `231d5cc95c6b4cb777629cb50f1c3307eb234de9b57858638cfba80a4c704b8b`.
- `replay-v2/selection.json` binds exact case/report/pipeline, model, source
  fixture and diagnostic-script hashes before extraction. It records the
  error-driven selection and separates supplied-source evidence from oracle rows.
- Run `OPENBLAS_NUM_THREADS=1 ./py work/regression/v17-diagnostics/next-direction/inspect_coast.py`
  only with a fresh output path: the completed destination intentionally refuses
  overwrite. No fitting or native target rendering is performed.
- The initial attempt's extraction completed, but JSON rejected undefined
  color-profile metadata NaNs. Its script, selection and sequences remain in
  this directory. `replay-v2` repeats all 49 hash checks and records those
  unavailable diagnostic fields as explicit nulls; source arrays are unchanged.
