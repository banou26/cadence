# V20 Analytic Contrast Protocol

This fixed analytic protocol is recorded before executing the saved V20 study.
V16 remains accepted. No native rendering, layer coefficients, support masks,
noise estimator, scene policy or videos change.

## Family And Bounds

Retain joint physical P_BGR/alpha variables with 0 <= alpha <= 1 and
0 <= P_c <= 255*alpha. A supplied visible observation constrains
P+(1-alpha)*B+nuisance within explicitly supplied componentwise error bounds.
Bounded shared nuisance variables preserve declared correlations. Artwork
identities remain separate; missing observations add no equations. Jointly
subtract query and donor expressions before computing contrast intervals.

Use SciPy/HiGHS candidate duals but verify bounds using exact rational dual
plus finite-box support arithmetic. Compile exact expressions outward and
record objective-roundoff corrections. Failure yields no usable interval.
Numerical feasibility does not certify nonemptiness. Check analytic witnesses
against the original exact equations separately.

## Fixed Controls

1. Constant-background data: identified observed composite, ambiguous unseen
   background and contrast.
2. Diverse absolute data: identified fractional coefficients and contrast.
3. Shared nuisance: exact contrast despite uncertain separate endpoints.
4. Independent nuisance: no cancellation; reject the same proposal.
5. Shared nuisance plus independent residual bounds: retain residual width.
6. Even-offset pair observations: exact observed differences but uncertain odd
   midpoint; one absolute anchor cannot connect the missing parity.
7. Distinct redraw identities: no accidental borrowing of another artwork.
8. Cropped texels: remain uncertain until a genuine same-art observation exists.
9. Inconsistent observations: no interval or fallback noise relaxation.
10. Wrong but consistent supplied error bound: can accept an actually harmful
    change, demonstrating why set validity is an indispensable premise.
11. Clipping and float32 rounding: include harmful unclipped improvements and
    extreme-exponent midpoint ties.

The runner emits 18 records across these families. Additional independent unit
controls check algebra, malformed inputs and numerical edge cases. Tiny
roundoff tolerances in known-answer tightness tests are not noise thresholds.
Exact rational outer-enclosure checks must pass separately.

## Rendering And Replay

The analytic source+D wrapper means float64 addition, clip to [0,255], then
float32. A lower-level checker accepts actual float32 outputs and justified
rendered intervals. Exact componentwise non-worsening uses the entire interval.
No check implements or replaces the existing native four-code/support gates.

Native arithmetic is query+(source-donor), with already rounded composite
values. It is not generally identical to source+(query-donor). Native use needs
its own formation enclosure, including float32 composition and operation order.
Grain bounds here describe additive observed residuals, not automatically a
pre-clipping grain process. Saturation can destroy pre-clipping correlations.

Persist exact/compiled constraints, analytic witnesses, both certificate layers
and proposal inputs. Independent replay uses standard-library rational
arithmetic and float32 conversion without importing numerical producer helpers.
Replay verifies bound soundness, witness inclusion and reported decisions;
it does not prove optimality, source-only noise validity or native performance.

Empirical covariance or transported controls cannot supply deterministic
grain/plate/registration bounds by themselves. Any later native candidate needs
separately justified premises and a frozen uniform proposal policy, then all
twelve native cases against V16 and the fixed baseline. No automatic promotion.
