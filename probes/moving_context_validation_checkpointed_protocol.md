# Complete-Chunk Moving-Context Execution V3

V1 and V2 remain immutable. This revision changes execution persistence only;
source/context classification, source roster49, output clock121, all12 cases,
group order, fixed geometry selection, search caps/order, guarded bands, and
paired/control contrast scoring remain unchanged. No native candidate or
threshold results from this execution work.

Before any context work, freeze current producer/source inputs and snapshots.
First publish a complete49-source/all121-context checkpoint, with source hashes,
group rows and occurrence masses, frame/support/context hashes, original source
translations/art identities, and certified-null bitmaps. Its atomic completion
receipt binds its payloads, the initial input-freeze hash, source specification,
and execution/geometry policy. No partial context group table is resumed.

Then process the ordered groups in chunks of500. Each atomic receipt binds its
exact [start,stop) indices, a canonical-JSON hash of the ordered group slice,
the complete context receipt hash, the initial input-freeze hash, full geometry
policy and chunk size, array hash, and per-group search metadata. Arrays retain
all train/validation positions, per-group pointers, and interleaved control
availability. A chunk is reusable only after every binding, schema, pointer,
range, cap, and policy check passes. Corrupt completed chunks fail closed;
unreceipted partial payloads are preserved under interrupted/ and regenerated.
Unexpected published chunks outside the predetermined partition fail closed.

Final geometry is concatenated in unchanged group order with pointer offsets
adjusted only by preceding array lengths. All checkpoint payloads and receipts
are bound in the population report and an execution-checkpoint registry in the
global marker/final report, and reverified before and after scoring. Existing
independent reviewer's strict population/geometry/null-output closure stays
unchanged; its globally hashed marker also seals the recovery registry.
The unchanged numerical reviewer does not itself traverse the extra checkpoint
payloads. The V3 driver reauthenticates that registry; the numerical reviewer
independently checks the final geometry/null contrasts and binds the global
marker. These are distinct checks, not an independent replay of chunk assembly.

No scoring starts until every case's complete population/geometry is globally
frozen. Existing v1 scoring is unchanged, including final primary-target control
semantics. Scoring resumes only at completed case boundaries, not partial source
or contrast sums. Source context and anchor chunks never consume contrast values.

The V2 nonblocking OS output lock, atomic publication, full source/snapshot
rechecks, missing-initial-freeze refusal, and full completed-case receipts remain.
An observation timeout never authorizes restart. Verify old parent/worker
absence before explicit --resume; root owns the next actual long session.

Required tests: full toy old/V3 population and geometry equivalence with all49
sources/all121 queries; non-divisible chunk partitions; exact interrupted/resumed
equivalence with completed chunks left byte-unchanged and no repeated source
calls; malformed or corrupted payloads, swapped group order, wrong slice ranges,
changed context/input/policy bindings, missing source checkpoint, unexpected
published chunks, and old independent final-closure compatibility. No claims
about artifact-free rendering, reliable donor count, or general anime follow.
