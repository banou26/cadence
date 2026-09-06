# Correlated Nuisance And Endpoint Costs

This bounded analytic study explains failure modes of the frozen v10 occupancy
objective. It does not change that objective, select an opacity label, remove
noise, or establish artifact-free recovery.

## Exact Source Identities

Use code-value BGR samples, the original positive-definite precision W, n
chronological views, and V_B = sum ||B_t - mean(B)||_W^2. For a transparent texel
with I_t = B_t + e_t, the source-SSE advantage of an opaque fitted color over
transparent is exactly

`C_transparent - C_opaque = n ||mean(e)||_W^2 - V_B - 2 sum (B_t-mean(B))^T W e_t`.

The opaque color is the temporal mean of I, not a supplied foreground color.
For code-range input images that mean satisfies the RGB box. This fitted-mean
benefit can make a whole truly transparent flat-background region prefer an
opaque label. A constant opaque patch also pays no interior Potts boundary cost.

The expected fitted-mean benefit for zero-mean nuisance is

`trace(W sum_{t,u} Cov(e_t,e_u) / n)`.

It is not generally trace(W C) for independent observations. In an exact eight-
view sign-enumeration control with shared BGR residuals, independent temporal
signs give benefit 3, while a temporally shared sign gives 24. Both have the same
per-view BGR covariance. Nonzero means are retained by the implementation rather
than silently subtracted away.

For an opaque fixed-color texel, define

`q = sum (B_t-mean(B))^T W e_t`.

When color constraints are inactive, noise drives the fitted opacity by
`alpha_hat = 1 - q/V_B`. Its feasible one-sided drop is
`delta = clip(q/V_B, 0, 1)`, with fitted data-SSE gain `2 delta q - delta^2 V_B`.
For the continuous physical model this color-relaxed gain is an upper bound,
not a replacement for the constrained solver. At zero V_B opacity/color scale
is ambiguous and no opacity estimate is returned by the diagnostic.

## Reproduced Negative Controls

Seven focused tests are in `eval/test_endpoint_noise_diagnostic.py`:

- Exact endpoint identities agree with direct source residual sums for a dense,
  off-diagonal SPD channel precision and nonzero residual means.
- Identical per-view covariance gives an eightfold difference in temporal
  fitted-mean optimism, without Monte Carlo tolerances.
- The unchanged v10 graph makes a truly transparent 3x3 weak-background patch
  entirely opaque under a common residual lying inside the declared null-control
  envelope. Its exact endpoint costs agree with the independent diagnostic.
- The unchanged v10 graph retains alpha 0.4 at the center of an otherwise opaque
  constant-color patch when a correlated residual follows temporal background
  variation. The true opaque endpoint exceeds its noise-budget admissibility,
  so the center is left outside the graph and cannot be repaired by the cut.
- Strong isolated one-pixel opaque art and a 0.35-alpha neighbor survive the
  original graph under strongly varying background controls. The diagnostic
  never converts their scores into labels.
- The same constant-background source samples admit a transparent-plus-noise
  explanation and an opaque fixed-color explanation. No source-only diagnostic
  can distinguish those explanations without an additional assumption.
- Controls are immutable, and mismatched source times/shapes/precision are
  rejected.

## API And Calibration Scope

`NoiseTrajectoryControls(residuals, source_ids, provenance)` takes complete
`path x chronological source x BGR` residual trajectories. Inputs must come from
independently justified background-null paths; the helper does not discover
them. `diagnose_endpoint_noise(images, backgrounds, controls, source_ids=...,
precision=W)` evaluates actual source gains and the corresponding empirical
counterfactual gains using each complete residual path. It reports no opacity
decision, effective independent sample count, or probability bound.

The nuisance paths must replay the tested texel's actual registration and
visibility. A time-by-BGR covariance measured at a fixed screen pixel cannot
automatically be reused as the temporal covariance of a canonical texel moving
across different screen pixels. Background-null contamination, spatial
transportability and clipping remain explicit external checks.

## Correction Direction

The first correction should remove nuisance that is predictable from independent
source evidence, rather than infer it from fitted alpha. The separate v11
conditioner uses supplied outside-canonical-canvas and unoccluded samples at the
same screen location in other source frames. Its full time-by-BGR conditional
mean is evaluated on disjoint guarded background-null blocks. Original RGB and
source-anchor residual restoration remain unchanged.

With ridge operator A = C_qO (C_OO + lambda I)^-1, the actual modeled residual
covariance is `C_qq - A C_Oq - C_qO A^T + A C_OO A^T`, not the unregularized Schur
formula. Means must be included. Missing or rejected predictions remain zero.

The separate `conditioned_drawing.py` refits physical GLS using unmodified W and
unclipped `I - predicted_mean`. It preserves original support/count/information.
Its occupancy endpoint budgets use sums of conditional marginal noise energies;
pair budgets average neighboring marginal energies on jointly observed views.
Those remain explicit prior scales, not time-whitened likelihoods or measured
spatial difference covariances. This is a bounded treatment to test, not a proof
that weakly distinguishable one-pixel artwork or fractional edges are safe.

## Frozen Files And Tests

- `cadence/endpoint_noise_diagnostic.py`:
  `3e0bcf71129c40a6522b616296daece926ceb7feae0cfcec9cb2218d7494a4b9`
- `eval/test_endpoint_noise_diagnostic.py`:
  `d6ff6304341e89223f218a7dc706826550901f866b03ecd62678473c92d130a1`
- Initial conditioned fitter/test hashes were sent to the root before native
  binding; the native producer archive is authoritative for that treatment.

`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_endpoint_noise_diagnostic eval.test_conditioned_drawing eval.test_screen_grain_conditioning -q`

Twenty tests pass at this freeze. No native truth was used to set parameters or
select the noise-control equations in this note.
