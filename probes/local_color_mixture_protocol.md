# Conditional Local Color Mixture Primitive

Status: unadmitted analytic helper only. No actual source/query population,
collector, learned palette, mean replacement, renderer or native policy is
implemented or authorized. Old source, paint and bound helpers remain unchanged.

## Contracts And Spatial Assumption

`ConditionalLocalColorMixture` requires one to64 complete visible unchanged-art
source `(B,I)` rows, each finite float32 RGB in [0,255]. Every row and its original
bits are retained, including repeated equations and signed zero. Supplied integer
registration, source membership, exact backgrounds, clean input and their complete
provenance remain caller obligations. Boolean declarations acknowledge these
contracts; this primitive does not independently establish them.

One to four distinct immediate cardinal neighbors are explicit int64 offsets.
Each supplies a full finite float64 ideal-effective-color interval box `[L,U]`,
0<=L<=U<=255, plus individual provenance. No source RGB8, fitted alpha1, box
midpoint, widened radius, diagonal-only neighbor or nearest-color fallback is
substituted. A future collector must prove the intervals and at least two jointly
visible same-art source IDs per target/neighbor before handing them here. This
primitive has no source-ID/occlusion registry with which to prove those claims.

The explicitly added prior is that target ideal effective foreground color lies
in the convex hull of the neighboring ideal colors. This is **conditional spatial
structure**, not source-only recovery or observed material identity. It can be
false for thin new colors, hidden materials and incomplete local bases. Successful
source compatibility cannot prove it. Empty bases, unseen targets, undeclared
clean inputs, missing provenance and non-cardinal offsets refuse construction.
No fabricated zero interval or empty-family certificate is returned.

## Native Family And Shared Mixture

The native source family is the unchanged `PaintedCleanDisplayFamily` at the
uniform fixed maximum128 paints. Its separate float32 recurrence, finite stored
coverage/color operands and no-filtering applicability are caller contracts.
All its source inequality rows and its widened native P box are retained. In
particular P may exceed255; clipped B0/I255 remains one-sided. The old exact
physical `P<=255*(1-beta)` constraint is not introduced for rounded coefficients.

The independently reviewed `ideal_errors(128)` gives:

```
epsilon_P = 5/1024
epsilon_beta = 385/33554432
```

For native variables `(P_RGB,beta)` and shared weights `lambda_j`:

```
0 <= lambda_j <= 1
sum_j lambda_j <= 1
sum_j lambda_j*L_jc - epsilon_P <= P_c
P_c <= sum_j lambda_j*U_jc + epsilon_P
abs(beta + sum_j lambda_j - 1) <= epsilon_beta
```

The same lambda vector controls all three channels and ideal coverage. The
remaining `1-sum(lambda)` is transparency; no opaque target or exact foreground
color is assumed. If ideal coverage is positive, multiply convex-color weights
by coverage to obtain these lambda values. Zero coverage uses all-zero lambdas.
The native-to-ideal roundoff budgets enclose the corresponding stored P/beta.
Full interval boxes deliberately relax unknown color correlations, preserving
containment under the prior while potentially weakening bounds.

Stored box endpoints are exact float64-as-rational coefficients. Epsilon RHS
values are rounded outward through the existing exact helper. The system has
at most8 variables. Exact bitwise duplicate boxes share a lambda variable in
canonical sorted order: their summed weights and convexity of the same box prove
equivalence. All original offsets/boxes/provenance and the neighbor-to-variable
map remain retained. Permutation or duplicate-box input cannot silently change
the compiled family. Numerically similar boxes are not merged.

## Exact Nonempty Witness, Not Numerical Feasibility

`compatibility` first checks a supplied tuple of exact `Fraction` coordinates,
ordered `(P_RGB,beta,lambda_in_unique_box_order)`, against every stored inequality
and box endpoint with exact rational arithmetic. Malformed witnesses refuse;
a well-formed but invalid point yields explicit nonemptiness-unknown. There is
no tolerance and no fallback chosen to conceal an invalid supplied witness.

Optionally, one zero-objective HiGHS feasibility solve proposes a float64 point.
It has fixed1000-iteration and one-second limits. Every coordinate is converted
to its exact binary rational value and independently checked against the full
family. A numerical success label alone never establishes nonemptiness. Timeout,
exception, malformed values, an invalid exact check, or numerical infeasibility
returns unknown. This primitive supplies **no exact emptiness proof**, even for
an obviously contradictory input. The old four-variable beta-elimination witness
is not reused for this larger mixture system.

A verified point proves only that the continuous relaxed intersection is
nonempty. It is not a realizable stored paint sequence, exact agreement with raw
source bits, independently verified source membership, palette completeness or
native admission. The complete source rows enter as outer constraints, not an
assertion that each continuous family point reproduces their native bit patterns.

## Conditional Query Envelope

`query` accepts one finite float32 supplied background after the model exists.
Its witness proposal remains source/prior-only and uses no query-dependent
objective. Without a checked rational witness it returns no interval. The
unchanged `BoundedPolytope` then bounds each `P_c+beta*B_c` using numerical dual
proposals independently checked by exact rational support certificates. Failure
or nonfinite bounds returns no partial interval or singleton.

Existing native product/add error margins are added outward, clipping occurs at
[0,255], and the final endpoints use the native float32/display rounding order.
Basis and model coefficients remain float64; only native display endpoints are
cast. A singleton is named `conditional_display_singleton`: every output of this
relaxed model has the same displayed RGB8 **only if the supplied contracts and
local-color prior hold**. It is never labeled source-only recovery, identified
opacity, unconditional pixel perfection or permission to fill unknown pixels.
No bicubic/Lanczos, affine/subpixel filtering, color conversion, FMA, flush-to-zero
or partial shared footprint is covered.

## Permanent Synthetic Controls

Tests retain exact red/blue successive-paint weights and transparency, correlated
RGB weights rather than independent mattes, complete raw source rows, immutable
signed-zero/source/basis arrays, float64 one-bit interval widths, neighbor-order
and duplicate invariance, fully transparent and fractional camouflage, random
multicolor histories through128 paints, subnormal/tiny alpha and native P>255.

The thin absent-color counterexample is intentional: F80/alpha.5 over source B100
gives I90, but an incomplete neighbor-color90 basis also admits an opaque90
model. Query B200 has true140 while the restricted model can certify displayed90.
The test keeps that false conditional singleton and all limitation flags; it
does not adjust intervals or thresholds to hide the failure.

Malformed/empty bases, wrong stencils, grain and contract omissions refuse.
Invalid rational witnesses, one-ULP numerical violations, malformed/failed
proposal solvers and failed query-bound solvers cannot publish certificates.
No actual scene factory, population, target array or native error is accessed.
