# Moving Context Mean Validation V1

This is a source/context-only diagnostic, not a native candidate or admission
rule. All twelve accepted V23 cases use the same rules. No fitted P/alpha,
target RGB/artwork, error maps, previous noise means or covariances enter it.
Accepted canonical support is an input defining the population, not evidence.
Grain support must reproduce all 121 accepted V23 support hashes. Clean uses
canonical-only unknowns as a zero-noise control, not accepted clean unknowns.

For each supplied integer query position and its held source, collect every
same-art, same-canonical-coordinate visible original whose background has the
same three uint32 float32 bit patterns. Use every matching original with
uniform weights. Any matching RGB channel at 0 or 255 makes that side
unavailable, rather than silently discarding potentially clipped samples.
Both sides are context means even if the canonical fit supported one side.
Only independently declared, unoccluded outside-canvas background can replace
a side with an exact known background and therefore an empty mean. Missing
contexts must never become empty means. Every eligible source-bit pair and
its full occurrence count is retained; no scene or error-coordinate switches.

For output coordinate r, query position Q, held position H and original
positions T_j, the empirical contrast is

    mean_j g_j(r + T_j - Q) - mean_k g_k(r + T_k - H).

Duplicates cancel as rational weights before residual access. Empty combined
stencils are exact algebraic controls with no fabricated sample count, not a
claim about native float32 rendering equality. Two negative controls preserve
source subsets but use fixed screen offsets, or incorrectly replace H by Q.
They are evaluated only at the same primary anchors where their complete
footprints are independently certified exterior and uncensored. Their
training-predicted moments are tested against PRIMARY paired validation
contrasts at those anchors; their own validation contrasts are secondary
diagnostics, not evidence that a wrong zero stencil predicts true zero error.

Choose the dominant source displacement axis by its range, ties favor x.
Use two half-screen bands on the perpendicular axis with an eight-pixel gap.
Every primary footprint lies wholly inside one band; training and validation
share no screen locations. Enumerate at most 8,192 evenly spaced candidate
anchors in each geometrically feasible band rectangle; retain at most 256
training and 128 validation anchors, evenly spaced among eligible candidates.
This is bounded search, not proof that no other certified anchors exist.
Selection uses geometry, visibility and the fixed endpoint-censoring rule,
not contrast values. Its censoring conditioning can change the population.
Controls never expand or alter the primary anchors. Each case archives every
group, searched/found counts, selected coordinates and control availability.
Freeze all twelve source-pattern and anchor registries before computing any
residual contrasts or moments.

Replay and hash all 49 original observations. A source artwork without an
independently declared outside-known contract provides no nuisance donors.
Read nuisance values only at the needed source pixels that are unoccluded, outside the declared moving
canvas and not clipped to 0 or 255. Save their original/background float32
values and coordinates. Residuals are float64(I)-float64(B); their weighted
time-ordered float64 sums are diagnostic arithmetic, not an exact replay of
the native query+(I-held) association or clipping. Training population moments
retain mean bias and joint RGB covariance. Score all held-out contrasts;
require at least two training and one validation sample or report unavailable.
Four-code counts are descriptive only and do not admit pixels.

Whole-footprint separation prevents literal source-pixel reuse between
training and validation; it does not establish independent spatial samples.
Transport from exterior to artwork assumes additive spatial/color stationarity
and comparable clipping/quantization behavior. These remain falsifiable model
assumptions, not pixel-perfect or Gaussian-tail certificates. The complete
accepted native report is bound, but this diagnostic rechecks its source,
support and producer subset without rereading native videos or error maps.
