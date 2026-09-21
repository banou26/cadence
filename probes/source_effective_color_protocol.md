# Source Effective Ideal Color Intervals

Unadmitted bounded primitive. No population, neighbors, palette, fitted opacity,
native query or renderer. All old producers remain unchanged. The caller must
independently bind complete visible same-art clean original samples, exact
background/registration, and the declared separate float32 paint recurrence.
These are not inferred from source equality or confirmed by this constructor.

## Ideal Variables And Rounding

The native recurrence is P=A=0 followed by at most N separate RN32 operations:
t=RN32(1-a), P'=RN32(RN32(aF)+RN32(tP)),
A'=RN32(a+RN32(tA)), beta=RN32(1-A). Coverage and colors are stored float32
operands in [0,1] and [0,255]. N is an explicit integer1..4096. Future corpus
use would separately bind the reviewed uniform N128 applicability receipt;
this helper does not inspect painter palettes, code or actual target arrays.

Define ideal P*,A* by the exact-real recurrence with the same stored coverage
and color operands and exact transmission 1-a. Thus 0<=A*<=1,
0<=P*_c<=255A*, and beta*=1-A*. This exact coupling belongs to ideal
variables only, never stored rounded P and beta.

Native A stays in [0,1]: RN32(tA)<=t and a+t<=1+2^-25. Above1 the possible
alpha addition input rounds back to1; at/below1 each alpha product/add error
is <=2^-25. Its ideal error grows by <=3*2^-25 per paint. Assuming stored
P<256, transmission rounding contributes <=256*2^-25, two color products
each <=2^-17 and color addition <=2^-16. Hence:

```
|P-P*| <= epsilon_P = 5*N*2^-17
|beta-beta*| <= epsilon_beta = (3*N+1)*2^-25
```

Induction closes the P<256 premise: ideal P*<=255 and epsilon_P<1 even at
N4096. There is no overflow. No FMA, flush-to-zero, filtering, color transfer,
or quantized alpha substitution is included. Subnormals fit the absolute
budgets. Signed-zero source bytes are preserved, although the real inequality
relaxation does not distinguish their sign or prove stored-native feasibility.

## Source Family

Unknowns are ideal (P*_RGB,beta*) with box [0,255]^3 x [0,1] and exact
P*_c+255beta*<=255. Each complete source (B,I) constrains P*+beta*B with
margin epsilon_P+B*epsilon_beta+native_composite_error. The latter is zero
for B=0, otherwise 2^-17+2^-16. Source I=255 has only a lower row; I=0 only
an upper row. In particular, B0 does not remove the paint-to-ideal margin.
Nonzero unclipped sources have both rows. RHS values are rounded outward.

Source images are declared clipped native outputs. The accepted in-range raw
clean fixture originals also satisfy this clipped model identically. Values
outside [0,255], non-float32 data and absent clean/paint provenance refuse.
Source arrays and polytope rows are immutable private copies.

Unchanged signed-unit elimination constructs and exactly checks a rational
nonempty witness for the continuous outer family before LP. A contradiction
returns empty_outer_family without a color. A witness is not a realizable
stored paint sequence or an independent source-membership certificate.

## Effective Color Transform

First obtain a certified upper bound u on beta* with unchanged BoundedPolytope
dual/support proofs. If the solver fails, the bound is not finite, or u>=1,
effective color is unavailable; transparency is not excluded. Never substitute
black, alpha1, an epsilon alpha, or a fitted color for that outcome.

For u<1, let t=1/(1-beta*) and F=P*t. An original row
rP.P*+rBeta*beta*<=b becomes rP.F+(rBeta-b)t<=rBeta. The new box is
0<=F<=255 and 1<=t<=outward_up(1/(1-u)). The coefficient (rBeta-b) is
rounded DOWN because t is positive; nearest rounding could exclude valid
points. Original coefficients/rows are otherwise retained. The exact source
witness maps rationally to (F,t), and every actual compiled row and box bound
is checked exactly before color LP. No numerical solver status substitutes
for this nonempty proof.
The lower-level `color_transform` requires an externally certified upper bound
valid for every point of its exact source family; checking one compatible
witness cannot certify that bound. `effective_color` supplies this global
bound using the source family's exact dual/support certificate.

Color objectives bound F in the transformed outer family. Bounds stay
outward float64, intersected with the physical [0,255] box. Do not cast them
to float32 and accidentally round inward. A reported RGB8 singleton means
ties-to-even rounding of every ideal effective-color value gives that RGB8;
it is NOT native query display equality, exact material paint, identified
opacity, palette completeness, or admission to an interpolated image.
All beta/color solver failures retain their phase and available witnesses,
but publish no color interval/singleton. LP feasibility alone never implies
true native feasibility. Effective mixtures of multiple paints remain valid.

No all-source census or native experiment is authorized by this primitive.
Any future neighboring-basis use must preserve interval uncertainty and an
explicit unproven local-completeness prior, including thin-color camouflage
counterexamples. This helper does not implement that spatial assumption.
