# Bounded-Paint Clean Display Envelope

Unadmitted analytic experiment. No native integration, population scoring,
palette prior, target-array access, or artifact-free claim. Frozen V1 helper,
source/demand census, scorer, and results remain unchanged.

## Model And Derivation

`PaintedCleanDisplayFamily` requires independent clean-source provenance and
explicit bounded-paint provenance. The declared per-texel painter starts with
stored float32 `P=A=0`, then performs at most `N` steps, each with float32
`0<=a<=1` and `0<=F<=255` in every channel:

```
t  = RN32(1-a)
P' = RN32(RN32(a*F) + RN32(t*P))
A' = RN32(a + RN32(t*A))
beta = RN32(1-A)
I(B) = clip(RN32(P + RN32(beta*B)), 0, 255)
```

RN32 denotes round-to-nearest, ties-to-even, including subnormals, without
flush-to-zero or fused operations. Sources must also meet the unchanged
complete-roster, exact-registration, visible-same-art, supplied-background,
and zero-noise contracts. The constructor cannot verify those declarations.

For a single product `P=RN32(F*A)`, the separate bound would be
`P+255*beta <= 255 + 2^-17 + 255*2^-25`. It must not be applied to repeated
painting as though the repeated result were one rounded product.

For the actual recurrence:

1. `0<=A<=1` is invariant. `0<=t<=1`, `RN32(t*A)<=t`, and
   `a+t<=1+2^-25`. Therefore `RN32(a+RN32(t*A))<=1`; all operands are
   nonnegative. The two alpha-operation absolute errors are each at most
   `2^-25`: the product is in `[0,1]`, and the pre-add value is at most
   `1+2^-25`, whose rounded result is still at most 1.
2. Assuming `P<256`, both color products have absolute errors at most
   `2^-17`. Their rounded sum is below 512, giving addition error at most
   `2^-16`. Write `D=P-255*A`. Subtracting 255 times the alpha recurrence
   from the color recurrence gives
   `D' <= a*(F-255) + t*D + E <= max(D,0)+E`, where
   `E = 2*2^-17 + 2^-16 + 255*2^-24 = 767/2^24`.
3. Induction gives `P<=255*A+N*E`, so `P<=255+N*E`. The explicit cap
   `N<=4096` gives `N*E<=767/4096<1`, closing the `P<256` premise. There
   is no overflow. `P+RN32(beta*B)<512` for query `0<=B<=255`, preserving
   the unchanged source/query product and addition error budgets.
4. Final transmission rounding gives `beta<=1-A+2^-25`. Hence every
   native model satisfies, separately for each color channel,
   `P+255*beta <= 255 + N*E + 255*2^-25`.

The new continuous outer family uses the box `0<=P<=255+N*E`, `0<=beta<=1`
and the last three coupling inequalities. It does NOT assume exact
`P<=255*(1-beta)`. Tiny positive alpha can round beta to 1 while P remains
positive. Nor does it assume `P<=255`: two valid white paint steps can produce
`P=255.00001525878906`, which is handled by final clipping.

## Construction And Certificates

The unchanged `CleanDisplayFamily` builds the source rows without solving an
LP. Its positive `P<=255` source rows at exactly `B=0,I=255` are removed:
with the widened P box, that clipped observation provides only `P>=255`,
not equality. Other source rows and uniform operation budgets are reused
unchanged. The widened box and depth-coupling rows form a new, separate
`BoundedPolytope`.

The old exact witness routine initializes P upper intercepts at 255, so it
cannot certify this wider family. The new exact elimination starts from
the actual P and beta box bounds, intersects every lower/upper affine pair,
constructs a rational midpoint witness, and checks all rows exactly before
LP access. Existing LP dual/support certificates and directed endpoint
rounding are reused unchanged. Empty-family and solver-failure outputs
contain no display certificate.

An outer-family witness still does not establish a realizable float32 paint
sequence or a stored-native feasible point. `source_contract_verified`,
`paint_contract_verified`, `stored_native_feasibility_verified`, and
`native_candidate` remain false. RGB8 singleton scope remains conditional,
pre-encode ties-to-even display equality, not float32 model identification.

The coupling genuinely removes old models: `B=0,I=100` previously allowed
`P=100,beta=1`, whereas a bounded physically colored paint history cannot.
For a query B of 100, the new upper envelope is over 30 levels narrower in
the small control, but remains ambiguous. This does not predict improvement
on the frozen 4,050 ambiguous occurrences; no population rescore was run.

## Current-Code Applicability

This is a separate code-bound argument, not an added palette inference prior.
The general helper uses only F in `[0,255]` and its widened P box.

The two current painters are `eval/hd_drawing_fixture.py::_Painter.paint`
and `eval/multiscene_fixture.py::_Paint.apply`. They initialize p/a to
float32 zeros and use the declared separate NumPy multiply/add recurrence.
Their uint8 masks and bounded opacity constants produce float32 coverage
in `[0,1]`. Polygon/ellipse operations perform one paint plus an optional
outline; line and direct apply/paint perform one. All masks are charged
even where their local coverage would be zero.

Static AST path/loop counting, without constructing any art arrays, yields:

| Target Function | Maximum Paint Steps | Maximum Declared F |
| --- | ---: | ---: |
| `_artwork` (entry) | 64 | 248 |
| `_platform_art` | 42 | 229 |
| `_desk_art` | 35 | 226 |
| `_coast_art` | 23 | 224 |
| `_forest_art` | 45 | 239 |
| `_courtyard_art` | 34 | 224 |

The tests inspect literal/assigned iterable lengths, range/linspace counts,
worst conditional branches, and explicit RGB expressions, including the
courtyard's bounded enumeration-index colors. Direct desk apply calls and
optional outlines are included. The deliberately conservative shared bound
N=128 covers every function and artwork identity. Unknown dynamic loops or
unrecognized painter operations refuse the static count. This is a reviewed
finite source-code proof, not a general Python static analyzer.

Entry reuses `HDDrawingTruth` artwork through `make_hd_entry_case`; its extra
rectangular never-visible mask does not repaint P/A. `MultiSceneTruth` uses
the three multiscene constructors. `RegressionSceneTruth` uses the forest
and courtyard constructors and returns those p/a arrays without repainting.
Background painting and foreground occluder rectangles are separate supplied
layers. Only target-unoccluded samples enter the source family, so they do
not increase target paint depth. Integer placement `_paste` copies P/A
without filtering. No constructor truth arrays or rendered target pixels
were opened for this argument.

The clean source path does not itself apply clip when noise sigma is zero.
`InverseObservation` requires the accepted source image to remain in `[0,255]`,
so these in-range originals also satisfy the clipped model identically.
The helper's query certificate concerns clipped display values, not an
unclipped `render_context` float32 value if it were ever outside that range.

All current target palette channels are at most 248, hence at most 254.
Using the same E as a conservative bound also gives
`P<=254*A+N*E<=254+128*E<255`. This separately establishes the original
helper's P<=255 box for this reviewed target-art code. It does not establish
the one-product coupling, identify opacity, prove any native feasible point,
or remove the old solver's other supplied-context contracts. The stricter
palette cap is not supplied to the new solver.

Reviewed producer SHA256 bindings:

```
b1ca184d2fd21bc6f5f933d89d4b5895b2e38b4137b05c3e538811df40ceee49  eval/hd_drawing_fixture.py
72a4d86bc2643cd72c9772795a8acee7bccb7722ada32a32564b33d8ed12a24e  eval/hd_entry_fixture.py
0bd7108be1122eb1c81822ae52a98513bf8564d332c1aeb25034c11304ec071c  eval/multiscene_fixture.py
b4097ffff3eeda89838795e6ebdd1037b7aa5fe27ff8bb5c0bc35f60483307d0  eval/regression_fixture.py
5c6ccbec0e6d00259c80d4b33100aef5fe3fac3b475fa79437073df1e001c8ea  probes/clean_display_envelope.py
97a164cfb365020c0494898ff63096631291dd23d9a0c8c349bc7084bf7a5c96  probes/contrast_linear_bounds.py
```

Any future population rescore must bind this applicability argument and its
independent review alongside the complete frozen source/demand population.
It must keep all failures and report request/occurrence masses separately.
Old results are not retroactively rewritten; no rescore or native admission
is authorized by this note alone.
