# V22 Prospective Scalar Joint-Screen Trial

This is a restricted native candidate, not a noise or no-artifact certificate.
Freeze this protocol and every producer before fitting. Preserve all previous
runs. Fit all twelve standing clean/grain cases before scoring any native query.

## Fixed Inputs And Selection

Use accepted V16 coefficients, original source/context archives and source
hashes. Use every raw V17 `profile-result` selected texel and its raw proposed
coefficients, not V18-filtered selections, output errors, or quality-selected
coordinates. Incoming V17 coefficients must match V16 exactly. Keep original
artwork identity, geometry, backgrounds, visibility, canonical support, source
counts and information ratios. The source-selected grain total is 5,373 texels.
Clean selections are empty and must leave V16 coefficients unchanged; clean
rendered output inherits the accepted V21 extension described below.

The completed V21 exact-clean bucket extension resolves 214 additional platform
pixel occurrences without regressions. Bind that complete twelve-case run as
the clean rendering input and accepted reference after independent verification.
Retain its clean output/support byte-for-byte. This is inheritance of accepted
clean support, not a change to the scalar selection, coefficient objective or
noise model. Reproduce its bucket evidence from the same original sources before
truth access; do not copy lossy preview pixels into native rendering.

Each selected texel has one scalar lambda in [0,1], with independent variables
for different drawing IDs. Its coefficients lie on the fixed V16-to-V17
segment. Every unselected coefficient remains V16. This retains the existing
endpoint/profile proposal restriction; it does not solve general matting.

## Fixed Noise Model

Use the fresh training-only mean and full covariance archived by the complete
`screen-noise-validation-v1` source-null study. Each scene's 16,384 training
paths and 2,048 disjoint validation paths are hash-bound and certified exterior
at all 49 original times. No archived old covariance or validation residual
enters the new moments. The uniform covariance is

```
Sigma = 0.95*C_training + 0.05*blockdiag_time(C_training) + 0.25^2*I.
```

The .95/.05 shrinkage and .25-code ridge are fixed modeling choices, not measured
grain bounds. Do not switch covariance by scene name or tune these values using
the completed validation scores. The full model improved five grain scenes'
null prediction but slightly worsened desk. That counterexample remains an
explicit limitation; the trial does not assume blanket superiority.

At each screen location, use this same SPD covariance for null conditioning
and its Schur conditional precision. Only unoccluded explicitly known exterior
rows are observed grain. Missing/occluded/uncertified exterior rows are
marginalized, not zero-valued donors. Covered source residuals are never known
grain. Spatial stationarity and covariance transport beneath art remain
assumptions, and cross-screen likelihood terms are not independent samples.

## Full Absolute Objective

Replay and hash every original source twice. Form the unique union of screen
coordinates containing a visible selected original texel. At each coordinate
retain every original time, including inactive covered rows. Screen coordinates
outside the union have no selected visible variable and contribute only a
lambda-independent constant. Do not replace original rows with pair differences.

For covered original rows Q and known-null rows O:

```
mu_Q = m_Q + Sigma_QO * solve(Sigma_OO, observed_null_O - m_O)
S_Q  = Sigma_QQ - Sigma_QO * solve(Sigma_OO, Sigma_OQ)
r0   = I_Q - B_Q - mu_Q - (P_V16 - alpha_V16*B_Q)
H_i  = delta_P_i - delta_alpha_i*B_Q   (zero on inactive rows)
A   += H' * solve(S_Q, H)
b   += H' * solve(S_Q, r0)
minimize 0.5*lambda'*A*lambda - b'*lambda, subject to 0 <= lambda <= 1.
```

Retain inactive covered residuals in the full `H' S_Q^-1 r0` cross terms.
Their V16 coefficients are frozen estimates, including explicitly counted
unsupported fixed texels, not trusted clean signal. Errors in that fixed
artwork can bias selected variables through the precision matrix. The source
kernel uses ideal linear code-unit equations on stored float32 coefficients;
native composition/restore rounding is separately audited.

## Numerical And Storage Rules

- Maximum retained source-packet arrays: 512 MiB per case, no subsampling.
- Sparse normal assembly: at most 2,000,000 entries before duplicate reduction.
- Start lambda at zero. SciPy L-BFGS-B uses maxiter 2000, ftol 0, gtol 1e-12,
  maxls 40 and maxcor 20, followed by at most 100 deterministic coordinate
  sweeps. Recompute the full numerical Frank-Wolfe gap after each sweep.
- Require numerical gap <= 1e-7. An unresolved solve does not freeze a successful
  candidate and must not silently fall back, alter a threshold, or claim a
  rigorous numerical/noise certificate.
- Store the complete source packets, source identity/coordinates, sparse
  quadratic, lambda and solver report before rendering. Preserve the original
  incoming state labels as historical prior evidence, not new opacity labels.
- Lambda zero copies V16 coefficients byte-for-byte. Lambda one copies V17.
  Interior lambda uses a float64 weighted sum and one float32 storage step.
  Do not use old+lambda*delta for endpoint storage: even a float64 difference
  can lose a tiny binary32 endpoint beside a large coefficient.

## Native Acceptance

Freeze all twelve candidates before any query truth or output-error scoring.
Verify V16 and permanent-baseline frame hashes on replay. Recompose both held
and query predictions with candidate coefficients, then restore the actual
original residual using the unchanged native arithmetic. Hold artwork changes
and interpolate only the existing transformations. On independently clean input,
inherit the verified V21 exact-context fill and require full pixel/support hashes
to equal the V21 reference. Grain coefficients use the restricted joint fit;
grain support remains V16/V21-identical. Source anchors stay exact.

Keep all standing per-scene four-code, amplification and support gates against
the fixed baseline, V16 and accepted V21 reference. No aggregate gain compensates for
a failed scene. Render/export all twelve original/current comparisons and
standalone/source videos even when completed numerical candidates regress.
Independently inspect full maps and decoded previews. Passing these gates is
not pixel perfection, general-anime decomposition or completion of the owner's
artifact-free goal; old defects and unsupported regions remain explicit.
