# Clean Display Envelope Primitive

Status: analytic, unadmitted and unused by native rendering. There is no source
collector, native candidate, support extension or measured pack improvement.

## Model

For one independently registered same-art texel, let P be its stored float32
premultiplied color and beta the stored RN32(1-alpha). Use the outer continuous
box 0<=P<=255, 0<=beta<=1, without a material-color prior or exact P/alpha
coupling. This includes independently rounded P and alpha. It deliberately
does not identify opacity or require a neighbor to share foreground color.

Originals follow clip(RN32(P + RN32(beta*B)),0,255), with float32 B. Each
unoccluded, clean original supplies inequalities on P+beta*B. Multiplication
error is at most2^-17 over[0,255]; addition error is at most2^-16 over[0,510].
At B=0 both operations are exact. Clip endpoints give one-sided constraints,
not equalities on the unclipped sum. Bounds are compiled outward using exact
rational arithmetic, then the existing BoundedPolytope helper supplies outer
LP certificates. The continuous set may be wider than the stored-value set.

Query bounds account for the same native operation order and clipping. Admit
an analytic display certificate only when both inclusive float32 bounds give
the same ties-even rounded uint8 triple. This is exact pre-encode RGB8 under
the supplied contracts, not exact float32 reconstruction or lossy YUV identity.
Before solving, eliminate P exactly: each channel's lower affine P bound must
not exceed any upper bound, restricting the common beta interval. A rational
point from that interval is checked against every compiled row and box bound.
An empty outer family refuses before the LP, including subnormal contradictory
B=0 originals that a numerical solver can tolerate. This proves only the
continuous OUTER family nonempty, not that a native stored model generated the
inputs. Solver failure never yields a certificate or verifies caller provenance.

## Caller Contracts And Limits

All complete visible originals for the texel must be provided from the same
drawing, with independently supplied exact integer registration, background,
visibility and zero-noise declarations. The scalar API does not establish these
facts, source identities, source fingerprints or temporal completeness. It
accepts no source target opacity/color labels and reads no query truth.

The helper is NOT yet an integration-ready source collector. A later collector
must bind the complete original roster and distinguish unseen/occluded texels
from declared exterior. A later native trial must preserve accepted pixels and
original anchors, keep grain disabled, census all12 source populations before
scoring, then render all12 cases and all72 videos. No V25 gate or producer is
changed by this separate experiment.

Controls retain indistinguishable materials with different novel-background
colors; demonstrate one RGB8 color despite uncertain coefficients; exercise
midpoint ties, subnormals, clipping, independent P/alpha storage, native random
witnesses, inconsistent inputs and solver failure. These are arithmetic
controls, not automatic anime decomposition or artifact-free evidence.
