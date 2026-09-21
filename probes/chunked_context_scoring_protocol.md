# Bounded Context Scoring Primitive

Status: unadmitted preparation only. No launcher, native candidate, threshold,
source replay, import, or transition from the running V3 study is implemented.
V1/V2/V3 frozen producers remain unchanged.

The primitive consumes at most500 immutable, ordered frozen groups. Each group
provides its global ID/occurrence mass, exact anchors, train boundary, three
already resolved MeanContrastStencil objects, availability masks, axis and
guarded bands. It neither selects nor deletes groups, samples or contexts.
Missing contexts may not be supplied as cancellation by callers. Whole-source
hashes, complete group-slice coverage and geometry-policy provenance are external
frozen-input contracts, not inferred by this primitive.

Every stencil is capped at128 rows total and two rows per original source ID,
matching the query-minus-held paired-mean construction before cancellation.
Together with at most384 anchors per group, this bounds each per-source
coordinate temporary to at most768 pairs. Arbitrary general contrast stencils
outside this paired-mean contract are rejected before any provider read.

Before any provider read, every selected mode's entire footprint is checked for
screen bounds, original-source certification and its frozen train/validation
band. Referenced source IDs must exist. Primary availability is complete; masked
control samples remain zero as in V1. Group geometry and certification receive
private immutable snapshots so a provider cannot invalidate checks via aliases.

For each source ID in ascending original-time order, a screen-sized bitmap
computes the exact needed-null union. No per-source list of all group coordinate
arrays is retained. The provider receives unique sorted int64 coordinates only
for certified sites used by at least one selected stencil. The public union
iterator allows external original replay/archive construction without RGB reads.

An explicit provider returns frozen float64(original)-float64(background), with
finite residuals in[-255,255]. The included adapter requires mode='r' float64
NumPy memmaps and explicit source IDs. External file provenance, all49-original
replay, selected-site archive closure and before/after hashes remain the caller's
responsibility. A read-only mapping alone does not make its backing file immutable.

Per-source contributions retain V1's partial-stencil row order, exact
np.einsum('knc,n->kc', samples, weights), and float64 source-time accumulation.
The paired, fixed-screen and wrong-held-offset score dictionaries retain V1's
primary-target validation semantics, including zero-model controls tested against
nonzero primary errors and insufficient-donor outcomes. No score changes an
availability mask or admits a pixel. Outputs contain only bounded-group contrast
arrays, scores, and small per-source request counts.

Required controls: byte-exact arrays and exact score dictionaries against the
unchanged V1 scorer; correlated source fields, shared cancellation, sparse source
IDs and unavailable controls; exact union de-duplication; read-only memmap use;
invalid source IDs, full-footprint/band/bounds failures before any provider read;
immutable snapshots, malformed residual returns and the500-group memory bound.
Paired-mean stencil row limits are tested at the128-row boundary and refused
above the total or per-source limit before any provider read.
