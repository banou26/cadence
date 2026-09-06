# Shared Coverage, Independent Color Control

Status: bounded synthetic controls completed. Not promoted to native fitting.
No v10 producer or motion renderer was modified. No native experiment or video
was run for this treatment.

API: `cadence.shared_coverage_drawing.fit_shared_coverage_drawing(factory,
baseline, calibration, config=None)` returns `SharedCoverageResult` containing
the drawing, diagnostics and explicit-prior report. The default canvas limit is
16,384 texels. The input factory supplies one chronological drawing's original
CompositeObservations; baseline IDs, counts and calibrated precision are
validated and source fingerprints recorded. Callers must bind baseline files
and source fingerprints externally; counts alone do not establish provenance.

## Difference From Previous Controls

This does not reuse v8 fixed-foreground-color donors/cohorts, which erased some
weak artwork. It also does not copy binary occupancy endpoints or smooth RGB.
Every texel retains independent physical premultiplied BGR P and continuous
alpha a. Four-neighbor coupling acts only on squared alpha differences.

For simultaneous neighboring observations, x=Bp-Bq and y=(Ip-Bp)-(Iq-Bq).
Their temporal means are removed before fitting y_centered=-a*x_centered.
The removed intercept is a free constant Pp-Pq, so an opaque gray area and an
opaque ink line need not have the same color to receive coverage coupling.
The v10 occupancy affinity instead assumes that color difference is zero.

Low centered residual is compatibility, not a shared-material certificate.
With z=Bp+Bq, reported alpha-difference information is the rank-aware Schur
complement `(sum zWz - (sum xWz)^2/sum xWx)/4`, after temporal centering.
An informative neighbor beside a nearly constant-background texel can leave
this difference almost unidentifiable. Such an edge is still an explicit prior.

## Frozen Objective

The objective is unchanged full source GLS SSE plus
`sum_edges lambda_e * (alpha_p-alpha_q)^2`. The parameters, declared before
these controls, are:

- Per-pixel source allowance: `0.25*n*trace(W*C)`.
- Edge strength: `0.25*n_joint*trace(W*C)`.
- Edge multiplier: `exp(-centered_pair_SSE/(2*n_joint*trace(W*C)))`.
- At least three jointly visible observations and original support at both ends.
- No cross-drawing borrowing or support promotion.

Every texel has a hard cap at its original stored baseline source SSE plus the
allowance and a separately reported scale-aware float64 arithmetic allowance.
Profiling physical P out turns this cap into a convex alpha interval. The final
problem is convex with box constraints. The fixed pair scale is a prior scale,
not an estimated adjacent-pixel noise covariance or independent-sample count.

P is minimized by an exact 27-face SPD box projection. Its gradient includes
the moving upper bound P<=alpha. SciPy L-BFGS-B solves the profiled coverage
problem. The reported projected gradient certifies numerical stationarity only
for the float64 problem. Emitted float32 source costs are checked separately;
any rounding-induced cap failure restores that original texel and is reported,
not described as an unchanged optimization solution. Zero calibrated covariance,
no positive edge, and no originally supported texel return the baseline object
unchanged. Unknown texels never receive a graph edge.

## Results And Negative Control

Twelve focused tests pass. They include independent SPD box projection and
moving-bound gradient checks, a direct physical SLSQP quadratic-program oracle,
full source-equation/gradient/cap checks, opaque gray and palette ink, equal
fractional alpha with different colors, strong one-pixel and partial boundaries,
missing joint visibility, unsupported inputs, stream/calibration/identity
validation, physical emitted bounds, and byte-exact zero-covariance bypass.

The decisive weak-partial control uses 12 exact synthetic source equations and
an explicitly supplied analytic nuisance covariance C=I, not a noise estimate
from this tiny image. A strong opaque neighbor is beside a true 0.35-alpha
pixel whose background is only `120+0.05*t`, t in [-1,1]. With all settings fixed:

| Quantity | Weak recipient |
| --- | ---: |
| Independent baseline alpha | 0.35000646 |
| Coupled alpha | 0.99744779 |
| Source code-SSE increase | 0.01486192 |
| Allowed code-SSE increase | 9.0 |
| Neighbor difference information | 0.02836942 |
| Novel-background maximum error | 64.74478 codes |

The solver converges in three iterations with projected gradient 1.87e-11.
All emitted source caps pass. Therefore the failure is present at a converged
solution of the declared model, not explained by optimizer nonconvergence.
The control is intentionally adversarial: positive calibration allowance can
permit replacing valid weak source detail even when actual sampled noise is zero.

A second paired interpretation has exactly the same observed RGB under either
transparency or an opaque gray120 redraw plus a small allowed common-channel
perturbation. The algorithm cannot distinguish those interpretations; the
opaque interpretation differs by 100 codes on a novel background. Strong thin
and fractional positives do not excuse this camouflage failure.

The new affinity supports arbitrary color differences and avoids forced binary
snapping, but per-pixel source-cost acceptance still cannot guarantee preserving
weak partial opacity or camouflaged redraws. No native promotion is justified.

## Frozen Producers

Module SHA256:
`68fd2765dc90917d70ae7583f1df398b1c7df7ca41dcd088b30f434d70704536`

Tests SHA256:
`382192d1c894f7d9d5af31328ecf50521f6742bf62b5e82775f0ca1c40f0db1d`

Verification command:
`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_shared_coverage_drawing`
