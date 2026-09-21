# Supported Context Population Sizing V1

Status: new unadmitted source-only collector. No actual census, calibration,
replacement renderer or native trial is authorized by this document.

## Explicit V25 Population

The input adapter uses the completed independently accepted V25 receipts pinned
by `collect_clean_display_families.load_inputs`, then binds all 1,452 screen
support containers in both native and independent output registries. It lazily
decodes only their boolean `known` members. No error NPZ member, accepted RGB,
native target, old calibration score, or error-selected coordinate is read.
The old loader also authenticates canonical/bucket archives; their fitted
colors and states never become classification inputs.

This is explicitly a V25 population, not a premature V26 acceptance claim.
V26 changes screen support at original anchors and exact contexts. A later
V26 population requires a separate adapter bound to completed accepted V26
native and independent receipts, not relabeling this census or reusing V25
masks as V26. Canonical/source equality does not imply equal screen support.

Every fixed case and all121 outputs are retained. Clean frames and rational
coincident originals (25 indices divisible by5) are separately disabled and
counted. All accepted-supported non-anchor grain pixels enter classification,
including good pixels. The standing2083 error aggregate motivates the study,
but neither its coordinates nor its values are inputs or selection criteria.

## Original And Context Closure

The complete all-twelve source/mask contracts and producer snapshots are frozen
before any source construction. Each case replays all49 originals three times:
`SceneStream.freeze`, unchanged V3 `source_tables`, and `SceneStream.verify`.
This binds source IDs, 24Hz timestamps, artwork identity, integer geometry,
original RGB, supplied B, visibility, and absence of target opacity labels.
Full source B/visibility/censor tables, all49 translations/artwork IDs and
certified exterior-null bitsets are stored and hashed. Clean cases also replay
all originals; they are not silently skipped.

All twelve source archives complete and all source/producer hashes are rechecked
before the global source marker or any query provider. Supplied query inputs
are only background, integer translation and visibility; fractional foreground
coverage is not unoccluded. Held originals are fingerprint-checked again before
use. `context_bits` is unchanged from V3, and controls compare its membership,
censorship and exterior results to `ObservedContextMeans.query`.

Membership means every visible same-art canonical texel with equal three-channel
float32 B words, including signed zero distinctions. Any matching endpoint RGB
censors the complete side. Missing or occluded originals do not become equations.
Exterior requires the independent accepted canvas contract and visibility; empty
source bits alone do not imply availability. Absolute source IDs are retained,
never compacted or renumbered.

Source archive loading validates the exact field set, dtypes and every source,
canonical and screen dimension before combining rows. All49 translations must
round-trip through the downstream float64 matrix representation; artwork IDs
must equal the bound original roster, and exterior bitsets cannot contain foreign
source IDs. The source report's identity, three-pass/no-query declarations and
archive pointer/hash must agree. Censor flags on invisible canonical pixels are
legitimate source evidence and are not erased or rejected.

The generic classifier may report missing held-self membership diagnostically.
This complete-original collector instead refuses the entire case if any visible
in-canvas held pixel lacks its own source-ID bit, even when that pixel is censored
or unsupported. Such an absence contradicts the authenticated complete source
context, rather than representing ordinary unavailable query evidence. The guard
runs before writing the active frame and never filters out only the bad member.

## Complete Lossless Storage, No No-Op Shortcut

The unchanged `classify_supported_population` runs on bounded horizontal strips.
Both query and held Y translations are shifted by the strip origin; local shape
and source IDs are unchanged. Tests compare every reason, side state, group key,
count, source bit and B association to an unchunked primitive call.

Each active frame stores full screen query/held uint64 source bitsets and full
three-channel uint32 B words. The reason map stores all supported/unsupported,
occluded/missing/censored/available partitions. Side states and held-self-missing
are packed into one uint8 field; six original context flags are another uint8.
Sorted exact four-word group keys and full counts are retained. Screen membership
is reconstructed exactly from reason, source bits and exterior flags; canonical
coordinates follow the stored query/held integer positions. This avoids expanded
CSR members and duplicate per-candidate B triplets without discarding any member.
The NPZ compression is lossless storage, not a numerical equivalence claim.

In particular, every both-exterior `[0,0,1,1]` member remains a candidate in this
sizing census. Its complete geometry, source contract, B bits and screen location
remain present. No RGB is computed; no region is certified as unchanged. Its
count is reported separately from non-both-exterior candidates, never as repaired
artifacts or reliability evidence. The accepted-RGB byte guard described in
`supported-exterior-noop-design-v1/README.md` remains necessary before a future
collector can omit expanded intervention work on the basis of a numerical no-op.

## Resources And Completion

One process handles one case at a time. Default strips are128 rows, maximum256;
no movie-sized candidate arrays or per-occurrence Python records are retained.
The pre-source resource plan conservatively includes all49 canonical B/visibility/
censor tables, frame inputs, grouping, strip CSR, compression buffers and fixed
headroom. It refuses a peak planning estimate over8GiB, total uncompressed output
bound over128GiB, or insufficient free disk for that uncompressed bound. These
are planning estimates, not measured RSS or a claim that compressed output reaches
the bound. There is no resource-driven population truncation or scene omission.

Fresh output is mandatory. Completed source/case artifacts remain after failure
or interruption, but no global completion receipt is written until all twelve
cases, every source/input/producer snapshot and all output hashes pass final
closure. Runtime is serial and has no child workers to leave running. A full
independent artifact recount is still required after any future actual census.

This stage establishes source availability and resource sizing only. It neither
computes paired means nor selects thresholds, validates tails, reuses V3 scores,
admits replacements or addresses native arithmetic. The exact-key overlap note
still governs any later reuse of exterior diagnostics. A complete source census
does not establish that mean replacement improves accepted supported pixels.

## Bounded Controls

`eval/test_supported_context_population_collection.py` covers strip/full-primitive
equivalence, sparse source IDs, signed-zero B words, full both-exterior retention,
disabled and zero-support partitions, known-only lazy access beside an object
error member, all49 replay/ObservedContextMeans equivalence, source and label
mutation refusal, all121 output clocks, fractional foreground exclusion, resource
refusal, all-twelve source-before-query ordering, interruption and phase closure.
Only miniature synthetic fixtures are used by these controls.
