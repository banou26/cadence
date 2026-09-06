# Frozen Neutral-Axis Motion Diagnostic

This adds an unblurred chromatic analysis channel to the same frozen native
motion witnesses. It is not grain extraction, a new motion estimator, or a safe
automatic veto. No source pixels, feature locations, proposals, or renderers
were changed.

## Fixed Protocol

- The same six pairs as the multiscale study: 1->2, 3->4, 8->9, 16->17, 28->29,
  40->41. All 948 sampled training rows and all competitor matrices are unchanged.
- Projection is `P = I - 11^T/3`: subtract each pixel's BGR channel mean.
  Computation is float64 followed by float32 storage. Negative analysis channel
  values are legitimate and never become output pixels.
- Each representation compares identical 25x25 source footprints against the
  frozen native/bandwidth candidates plus identity, without blur or search.
- Both representations use fixed spatial RMS 1, MAE margin
  `max(0.25, 0.1 * best_MAE)`, and 1px local geometry-family tolerance. BGR and
  projected-coordinate metrics have separately declared units; the same numeric
  thresholds do not imply equal signal energy.
- All raw BGR scores and states exactly reproduce the frozen sigma0 arm.
  Projected measurements freeze before fixture center labels and expected motion
  enter evaluation. Training patches are not independent validation samples.

## Same-Witness Results

Entries below count single-family preferences retaining the native candidate,
not verified material motions or semantic identities.

| Grain witness group | Count | Raw BGR | Sigma4 BGR | Unblurred chroma |
| --- | ---: | ---: | ---: | ---: |
| Background center, near-identity native proposal | 69 | 66 | 43 | 27 |
| Native proposal agrees with target-center motion | 70 | 65 | 70 | 69 |
| Native proposal agrees with stationary front-center motion | 142 | 125 | 107 | 58 |

For the first group, chroma leaves 24 low-contrast, 17 competing-family ambiguous,
and 1 preferring another family. All 70 target-center candidates remain
competitive, but 1 is low contrast rather than a single-family preference.
The loss from 125 to 58 on genuine stationary front-center witnesses is important:
suppressed evidence must not be relabeled as proof that a stationary proposal is
wrong. Center labels also do not establish ownership of an entire mixed patch.

## Controls And Limits

Thirteen tests pass: six original controls and seven independent post-run checks.
An independent colored 5x1 feature with common-channel stationary grain prefers
the wrong stationary candidate in raw/sigma1 scores; sigma4 becomes low contrast
(RMS about 0.6473), while unblurred chroma favors the correct 4px displacement.
The grayscale-only counterpart remains unresolved, never declared stationary.

Equal-channel additive changes cancel only up to rounding and before unequal
clipping, nonlinear transfer, or compositing changes their channel direction.
Nonneutral correlated noise remains and can still favor incorrect stationary
matches. Achromatic differences are removed too; a gray object over a colored
background can nevertheless retain a chromatic boundary. Aperture texture,
uniform regions, border failures, and mixed-layer footprints remain unresolved.

## Verification

Verified 40 original-source/proposal/study bindings, six producer copies, and
all 948 identical witness/competitor/raw-score records. Oracle fixture hashes
match both original motion archives. Measurements and report hashes:

- `measurements-frozen.json`: `52ae7b25b8253b805e54e9396a7d480a30b7acac53d62825b748bdb43c73de08`
- `report.json`: `6dc193d038197104d2d0c29d450d18e95a0ca832748cd486658917e890408050`

The independent test was archived under `post-run-tests/` after native evaluation,
not represented as a pre-run producer. Its SHA256 is
`879168d861389eac50de0094571f072d11a8f3077ac53faee2b5b8406d3798ef`.
