# V20: Supplied-Bound Contrast Controls

## Prospective Scope

V20 starts with small analytic programs, not a native candidate. V16 remains
accepted. No coefficients, support masks, noise model, scene policy or videos
are changed. This protocol is written before running the new control suite.
The fixed saved-run protocol is
[contrast_bounds_protocol.md](probes/contrast_bounds_protocol.md); mutable results
below are deliberately not part of the numerical producer manifest.

The experiment retains a joint feasible family of physical premultiplied BGR
and alpha values, with optional explicitly bounded shared nuisance variables.
Each supplied observation constrains `P + (1-alpha)*B + nuisance` within an
explicit componentwise error bound. Artwork identities are separate variables;
absent observations add no constraints. Query and donor predictions are
subtracted inside the same family before bounding their contrast.

Use SciPy/HiGHS for candidate linear-program dual multipliers, then recompute
outer support bounds with exact float-as-rational arithmetic and outward
rounding. Solver success is numerical feasibility, not proof of nonemptiness.
Analytic controls provide and check exact witnesses separately. Compilation
roundoff must widen constraints and objective intervals, never narrow them.

The rendered-change checker must use clipped float32 outputs, not unclipped
loss or alpha confidence. Any component with both harmful and helpful possible
interpretations rejects the proposed BGR update. A successful check is
conditional on the supplied interval and rendering expression; it does not
establish a real-video grain bound or replace the native regression gates.

## Frozen Control Families

- Constant-background observations: original composite can be identified even
  though a different-background prediction remains ambiguous.
- Independent absolute observations with background diversity: identify a
  physical fractional layer and its contrast.
- Common-mode uncertainty: joint contrast can be exact despite wide individual
  endpoint intervals; independent nuisance variables must not cancel.
- Even-offset pair-only evidence: observed differences do not constrain an odd
  midpoint; an independent absolute observation alone does not join parities.
- Distinct redraw identities: observations of one artwork cannot constrain the
  next artwork just because its canonical position matches.
- Cropped visibility: no missing-pixel placeholder becomes an observation; a
  later same-art visible source may legitimately supply the missing constraint.
- Shared and independent bounded grain, plus bounded independent residuals:
  report supplied assumptions and retain their effect on the interval.
- Infeasible or out-of-model observations: no acceptance from failed solving;
  even a mathematically consistent but incorrectly narrow noise bound may
  exclude the actual truth and therefore cannot certify it.
- Clipping and float32 rounding: include the existing unclipped-improvement
  counterexample and extreme-exponent rounding cases.

No native source experiment follows automatically. Empirical covariance,
residual quantiles and transported controls are not deterministic nuisance
bounds. A useful justified source-only family, the exact native renderer's
arithmetic, and a fixed proposal policy would need separate treatment before
freezing and rerunning all twelve native cases against V16 and the baseline.

## Results

The 18 predeclared analytic records pass their exact outer-enclosure and
known-answer tightness checks. These are not native scene or pixel-error counts.

| Control | Possible BGR contrast per channel | Proposed change accepted |
| --- | --- | --- |
| Shared bounded grain | [20,20] | Yes, 0 to 35 |
| Same marginal bounds, independent grain | [12,28] | No, 0 to 35 |
| Shared grain plus independent residual bound 1 | [18,22] | Yes, 0 to 35 |
| Even-source pairs, odd midpoint | [-253,253] | No, 0 to 1 |
| One absolute parity anchor | [-100,153] | No, 0 to 1 |
| Both parity anchors | [1,1] | Yes, 0 to 1 |
| Cropped query with no observation | [-100,155] | No, 0 to 20 |
| Later visible same-art query observation | [20,20] | Yes, 0 to 20 |

The shared-grain endpoint intervals separately imply [12,28], but their joint
contrast is exactly 20. This is the intended benefit of retaining correlation.
It is not evidence that actual anime grain has the assumed shared structure.
The constant-background control identifies the observed composite exactly at
96 but leaves contrast over a different background in [0,10176/191].

The wrong-bound control is intentionally important: a perfectly consistent
supplied family claims D=0 and approves changing 4 to 0, while an excluded
physical truth has D=4. Actual output error then rises from 0 to 4. The exact
membership check confirms that truth is outside the supplied family. Neither
LP optimality nor a verified witness can establish that the family contains
the real video.

## Implementation

- `probes/contrast_physical_model.py`: independent artwork/texel identities,
  physical constraints, supplied bounded latent nuisance variables, exact
  observation expressions and joint query-minus-donor contrast.
- `probes/contrast_linear_bounds.py`: HiGHS proposes dual weights; exact rational
  dual-plus-box calculations establish outward conditional bounds. Numerical
  feasibility and exact witness membership remain distinct.
- `probes/contrast_render_check.py`: conservative componentwise checks of actual
  clipped float32 values; its source+D convenience wrapper has only an analytic
  arithmetic contract, not the native renderer's contract.
- `probes/probe_contrast_bounds.py`: fixed analytic records, producer bindings,
  exact/compiled programs, explicit witnesses and both certificate layers.
- `probes/audit_contrast_controls.py`: separate standard-library arithmetic replay
  without importing numerical producer helpers.

The native renderer computes `query + (source - donor)` in float64 after its
composites have already been formed in float32. With source=donor=128 and
query=2^-100, the native expression preserves the query but the reassociated
`source + (query - donor)` becomes zero. Float32 alpha/color composition also
differs from the exact affine expression. Tests preserve both counterexamples;
no new helper is connected to the native renderer.

Extreme float32 exponents expose another corner case: a rounded float64 midpoint
can hide a strict error increase. The checker resolves ambiguous midpoint ties
with exact dyadic integer arithmetic. This protects the declared checker, not
the validity of its input uncertainty interval.

## Verification

Completed 2026-09-12:

- [Saved analytic report](work/regression/v20-diagnostics/analytic-v1/report.json):
  18 controls, 0.181 seconds, exit 0. Python 3.13.12, NumPy 2.5.2, SciPy 1.18.0.
- [Independent replay](work/regression/v20-diagnostics/independent-v1/report.json):
  372 compiled rows, 96 exact dual support certificates, 16 exact witnesses,
  all 13 proposal decisions and 13 file bindings, exit 0. This checks conditional
  soundness, not optimality or the independently derived analytic extrema.
- [Full test log](work/regression/v20-diagnostics/tests-v1.log): **1,765 tests
  pass** in 89.474 seconds, exit 0. The 64 new tests include 24 deterministic
  randomized dyadic physical families, exact rounding controls and deliberate
  certificate/input tampering. Every known randomized witness remains enclosed.
- Eleven protocol/producer/test files were copied after completion into
  `analytic-v1/producer-snapshot`; every copy matches the before-run input hash.
  The study and audit rechecked their live bindings; no numerical files were
  changed after this run. Reports, tests and required processes are complete.

No twelve-case native rerender was performed because there is no new native
candidate or changed output. V16's accepted report hash remains
`fd49423201071c8d971adf49b9ebee4d1ca9923c31cdffb85c9ce32ee447ca06`.
Read-only preservation checks also match all 500 archived and live V18 producer
bindings and its 12 fit metadata hashes. V19's 11 archived producers and eight
completion evidence hashes match; its only two live differences are the
previously documented manifest declaration/test correction. The older
3,578-binding V19 full audit was not repeated in this bounded check.

Reproduce from the repo root using fresh paths:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.probe_contrast_bounds \
  --output work/regression/v20-diagnostics/analytic-NEW
OPENBLAS_NUM_THREADS=1 ./py -m probes.audit_contrast_controls \
  --input work/regression/v20-diagnostics/analytic-NEW/report.json \
  --output work/regression/v20-diagnostics/independent-NEW
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

SHA256 evidence:

```text
analytic report: 45158aeebc4f6ecca0aa986dc0a5bfe10f6386ee2168c2cf48052ec0ec945a94
inputs freeze:   661311114e9c3ce33f9eadd25da9f4ed39601af2ba59083c06bb82342191c831
independent:     fcadbe243f0a6a07fb13aa31a393ea4fbfdb7e4a12eb7622933ac229b728463e
```

## Next Boundary

First construct an enclosure for the actual native composition and residual
operation order. Keep exact-clean observations separate from noisy ones, and
test saturated colors: clipping can destroy an assumed shared pre-clipping
grain offset. Do not silently interpret those offsets as known post-clipping
residuals.

Then investigate whether source observations justify a useful joint nuisance
family. Explicitly supplied bounds, empirical covariance, numerical dual gaps
and a passed arithmetic replay are different things. If the family contains
both helpful and harmful interpretations, preserve V16 rather than claim a
recovery. No threshold sweep, oracle-grain calibration or scene exception is
authorized by these controls. A future native candidate must still pass all
twelve cases, unchanged support/source preservation and existing per-scene gates.
