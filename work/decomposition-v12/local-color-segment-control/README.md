# Local Foreground Color Segment Control

Status: bounded controls completed; no native run or automatic promotion by
this producer. Existing v10/v11 modules and outputs remain unchanged.

API: `fit_local_color_segment(conditioned_result, config=None)` in
`cadence/local_color_segment.py`. Returns drawing, baseline, diagnostics and
report. Input is frozen `ConditionedDrawingResult` with original conditioned
independent GLS statistics, supplied backgrounds, visibility and integer
same-art coordinates. No estimator input contains target alpha or foreground.

Important adapter contract: the returned control drawing starts from the
conditioned INDEPENDENT baseline, not a later endpoint-complexity drawing.
Abstention is not a recommendation to replace that later drawing. An adapter
testing this addition on the current candidate must overlay ONLY pixels with
`diagnostics['reasons']==report['reason_codes']['accepted']` (currently 9),
leaving all other current pixels byte-identical.

## Fixed Method

Source-profile foreground-color bounds qualify local donor texels. Every donor
is retained as a point hypothesis. A nondegenerate segment requires a third
source-derived intermediate color witness; two palette endpoints alone cannot
invent a continuum between them. This is a local palette hypothesis, not proof
that the recipient or intermediate witness belongs to one material.

For each recipient and segment F0,F1 the physical source model is
`P=alpha*F0+beta*(F1-F0)`, with `0<=beta<=alpha<=1`. Each recipient has its OWN
alpha. No neighboring alpha, source image, matte or RGB color is averaged.
The exact source quadratic includes the varying per-frame supplied B and the
full original SPD GLS channel metric. SciPy solves the two-variable triangle;
a vertex-based convex optimality gap checks its numerical solution. Unresolved
solutions cause abstention, not a narrower inferred alpha interval.

The complete segment's alpha sublevel interval is evaluated, not only the
selected best foreground color. Donor color uncertainty is not discarded:
source-profile color boxes give a worst-case source residual norm eta, and the
ambiguity audit uses `(sqrt(original_cost_ceiling)+eta)^2`. Convexity bounds the
whole interpolated endpoint-box segment. This expansion is conservative but is
not a statistical confidence interval or independent-noise assumption.

All compatible generated hypotheses contribute to the union alpha interval.
Even though that ambiguity audit uses the expanded ceiling, an emitted central
segment candidate must satisfy the ORIGINAL unexpanded per-pixel source-cost
cap after float32 storage. Actual emitted physical color bounds are enforced.

Settings were fixed before evaluating these controls:

- Radius 3, at most 8 nearest donors, stable distance/row-major tie order.
- At least 4 original views; no support promotion.
- Donor cost-envelope alpha lower bound above 0.5; every foreground channel's
  source-profile color radius at most 4 code levels.
- Original per-pixel allowance: 0.25 times conditional marginal energy sum,
  plus separately reported scale-aware floating arithmetic slack.
- Maximum union alpha interval width 0.05.
- Original source alpha lower envelope at least 0.95: retain strong opaque
  pixels exactly. Null-compatible pixels also retain the independent baseline.
- Interior-color witness fraction strictly between 0.2 and 0.8.
- Default canvas limit 4096 pixels. No native-size limit increase was made.

Zero marginal energy returns the exact independent baseline object. Unobserved,
unsupported, null-compatible, strong-opaque, absent-palette, conflicting/broad
and numerically unresolved hypotheses do not receive palette inference.

## Results

Fourteen tests pass: eleven producer controls and three independently written
oracle checks. Independent checks compare the triangle solution and complete
alpha interval with analytic face/interior enumeration, recompute emitted SSE
directly from original RGB, and verify byte-exact 3px-halo crop/tie equivalence.
A radial foreground/background color line correctly retains broad alpha
ambiguity instead of treating a selected optimum as unique.

The 5x7 fractional-edge control uses twelve source observations, a 3-code total
background span at the recipient, and spatial neighbors with well-conditioned
foreground colors. Conditional marginal energy is explicitly supplied as an
analytic control value of 0.3 per view; it is not learned from this tiny fixture.
The recipient's foreground lies inside a witnessed color segment but is not
one of the donor endpoint colors. Its true alpha is 0.35.

| Quantity | Value |
| --- | ---: |
| Independent GLS alpha | 0.22852832 |
| Local color-segment alpha | 0.34997413 |
| Uncertainty-audited alpha interval | [0.33882576, 0.36112249] |
| Emitted source code-SSE | 0.56716172 |
| Original source cost ceiling | 0.90448998 |
| Novel-background maximum error under this interpretation | 0.00384007 codes |

All 34 opaque neighbors, including a differently colored 1px ink donor, remain
byte-identical to the independent baseline. A two-palette step without an
intermediate witness abstains. The original proposed 0.2-code-span toy remains
unsupported under the unchanged fitter threshold and is preserved as a negative
control; no estimator support threshold was relaxed to make it pass.

## Counterexample

The same accepted source RGB also admits a different physical partial palette:
alpha=0.38 and premultiplied BGR approximately
`[26.25,25.74999,52.35001]`. That explanation's source code-SSE is 0.85126403,
also below the unchanged ceiling 0.90448998. The new palette is not represented
by the local donor segment. On a novel background, its prediction differs from
the accepted candidate by 4.80384007 code levels.

Therefore a narrow interval WITHIN the proposed local palette does not certify
opacity over all physically possible artwork. Null and unsupported camouflage
controls abstain, but a source-compatible unseen fractional palette can still
violate an artifact-free requirement. An opaque-versus-fractional ambiguity may
likewise be indistinguishable where background excitation is sufficiently weak.
Strong 1px retention cannot establish protection of every weak/new palette.

## Tiling And Cost

All donor qualification and source profiles are per-texel; recipient searches
are radius3 only. A 58x58 interior plus 3px halo fits the 64x64 control limit.
The adapter must slice already frozen sufficient statistics, preserve true
image boundaries/source provenance, emit only tile interiors, and remap donor
indices globally. Row-major tie order is preserved under rectangular cropping.
Independent exact halo/tie controls pass. This supports a tested tiling adapter,
not a claim that native quality passes.

One 35-pixel field with one eligible recipient took 0.0106 seconds. There are
at most 8 point hypotheses and 28 candidate segments per recipient; only
witnessed segments invoke triangle optimization. Full alpha intervals use up
to 96 scalar profile evaluations per compatible hypothesis. Native runtime
depends strongly on the eligible-recipient count and was not extrapolated as a
measured result.

## Frozen Producers

Module SHA256:
`c4077b9d2dc1923d492381ad3aec4962e09f1b5dcd5f044624c450a543c80e4b`

Producer tests SHA256:
`6a3d8c84e00a908d9d48f85aac5f4ea85e41d9719dbc1c83db032ed77fc6954d`

Verification:
`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_local_color_segment eval.test_local_color_segment_oracle`
