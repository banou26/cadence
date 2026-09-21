# Clean Display Equation Families

This source-only primitive groups equal sets of original equations. It does not
compile a feasible coefficient family, infer opacity, admit support or render a
native query. Frozen V25 and grain studies are unchanged.

## Source Contract

Accept one supplied artwork identity, the complete chronological source-ID/hash
roster (IDs 0 through 63), exact integer source translations, canonical shape,
and a separately bound boolean candidate mask. The intended integration passes
the complement of accepted canonical support; this helper cannot authenticate
that external archive from a mask alone. Every original must be a normalized
`CompositeObservation` with the expected full fingerprint. Missing, extra,
reordered, modified or wrong-art originals, positive opacity labels, noninteger
geometry and changed screen dimensions are errors. All originals are validated,
including those with no visible candidate pixels.

Clean confirmation is independent and requires nonempty provenance. Nonclean
calls still validate the full roster/geometry/labels but collect no equation or
visibility evidence, and mark candidates DISABLED. They do not infer clean input
from apparent color equality. Resource caps refuse a whole call, never sample
pixels or original frames to fit a budget.

## Exact Identity And Provenance

Register only unoccluded on-screen candidates by integer copying. Each equation
is exactly six uint32 words: the three supplied float32 B channel bits followed
by the three float32 I channel bits. Signed zero, channel ordering, one-bit
differences and paired B/I association all participate in identity. Clipped
I channels (numeric 0 or 255) remain in the set, with separate channel flags.
They are not silently discarded or treated as uncensored linear equalities.

Within one source/art call, globally sort unique equations and give them IDs.
For each candidate, sort and deduplicate its equation IDs. Two candidates share
a family only if these complete finite sets are exactly equal. Source count,
time ordering and repetitions do not tighten deterministic constraints. Exact
array comparisons establish identity; a digest collision cannot merge families.
Grouping families is computational reuse, not a material-identity assumption.
Different texels remain different unknowns even when their equation sets match.

Retain source-equation IDs in compact `(source, candidate)` order with -1 for
absent observations, full source-ID/time/translation metadata, per-candidate
source bitsets and counts, and the candidate's canonical flat index. Source rows
follow the stored source-ID roster; they are not a dense global-clock index.
These assignments preserve which actual original supplied each duplicate and
which originals were invisible. No missing observation becomes a black equation.

The canonical family map is -1 when no family exists. The separate state map
distinguishes NOT_CANDIDATE, UNSEEN, OBSERVED and DISABLED. An empty/unseen set is
not an observed family or an exterior/background certificate. Family equations
use CSR offsets into sorted unique equation IDs; pixel counts retain family mass.
Every exposed array is a private immutable bytes-backed copy, and report access
returns a fresh copy. No fitted alpha/P or neighbor/spatial color prior is read.

## Future Boundary

A later compiler must account for exact native operation order, float32 storage,
clipping and source formation. Numerical source equality is not an exact-real
equation. Neither repeated equations nor family membership prove nonemptiness,
true coefficient coverage, exact RGB8 output, or general-anime correctness.
