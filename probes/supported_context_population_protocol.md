# Supported Context Population Primitive

Unadmitted pure classification only. No I/O, source/query provider, fitted
coefficient, original/target RGB, native error map, mean computation, calibration,
cache lookup, threshold or native intervention is present. Availability is not
reliability. No V25 or V26 population is implicitly selected.

## Explicit Inputs

`classify_supported_population` receives the independently bound accepted
screen-support bool mask. The caller names that acceptance provenance, the
case/output/art/held source identity, complete ordered same-art absolute source
IDs, exact int64 query/held translation, local canvas shape, and Python boolean
clean/anchor flags. Source IDs must be unique ascending integers in [0,63]; the
held source must belong. A source bit can never be silently renumbered. Flags
and output clock/held identity correspondence remain explicit caller contracts;
the primitive does not invent a clock or derive an anchor from a frame number.

Each side is a dictionary with exactly `bits` uint64 HxW, `censored`, `exterior`
and `visible` bool HxW, and `background_bits` uint32 HxWx3. Background words
must encode finite bounded float32 colors; signed zero words are retained
exactly. The membership declaration and provenance assert all visible original
same-art/same-canonical/exact-B matches, including every censored member. The
classifier cannot establish that declaration from a summary bitset. A later
census must bind/replay complete original fingerprints and context extraction.

Any source bit outside the declared roster is rejected. Censoring with no
member is contradictory. Observed bits outside the canonical canvas or under
side occlusion are rejected, matching `ObservedContextMeans.query` semantics.
Certified exterior requires zero membership, no censoring, side visibility,
geometric outside-canvas location, and the independently declared exterior
provenance. Exterior is never inferred from zero bits. Outside but uncertified
pixels stay missing. Python-integer clipping precedes any array indexing, so
extreme int64 translations cannot wrap into the canvas. No huge canvas is
allocated from the supplied local shape.

For an active visible in-canvas held side, omission of the held source member
is retained as `held_self_missing`, never promoted to a complete observed side.
The side becomes missing unless already censored; its censor state and supplied
bits are not changed. A separate full mask and supported count expose the
contradiction. Exterior and disabled frames require no held self-member. This
is conservative diagnostic accounting, not source authentication: the eventual
collector must reject such a reconstructed held-self contradiction as a source
integrity failure, not continue with a reduced cohort. It must verify the held
member even on censored sides instead of dropping that member.

Both contexts may be absent only for clean, anchor, or zero-supported frames.
Such frames still validate metadata and account for every pixel, but require
no context construction. One absent side is never accepted. Provided contexts
are validated completely even on disabled frames and unsupported screen pixels.

## Complete Accounting

The full reason map partitions every pixel into unsupported; disabled clean,
anchor or both; one/both side occluded; one/both side missing or censored (with
mixed missing/censored cases distinct); or candidate. Unsupported takes priority,
then disabled flags, then occlusion. Separate full query/held state maps retain
the other side's missing/censored evidence even when the primary reason is
occlusion. Side-state counts explicitly concern accepted-supported pixels.

Candidates are exactly accepted-supported, non-anchor, non-clean, unoccluded
on both sides, with each side either complete observed uncensored membership
or independently certified exterior. Neither equal bitsets, empty contrasts,
held self-inclusion nor equal numerical backgrounds bypasses missing/censoring.

## Deterministic Membership

Candidate screen flat indices are ascending row-major int64. Their group IDs
refer to lexicographically sorted uint64 rows `(query_bits, held_bits,
query_exterior, held_exterior)`. Full frame identity, same-art roster and query/
held geometry are shared in `contract`, never omitted from a future external
group/cache key. `group_ptr` and `group_members` form CSR membership: members
index the row-major candidate arrays, ordered stably within each group. Together
with the full reason map this accounts for every supported occurrence without
duplicating a separate full supported-index list. Query/held float32 B words
are retained per candidate. Canonical coordinates derive exactly from screen
index and the bound translations; outside means no canonical texel, not an
observed all-zero bitset. Source IDs are absolute and later stencil construction
must join sparse translation tables by ID, not by row position.

Returned arrays are immutable bytes-backed snapshots; caller mutation cannot
silently change an existing classification. No input array is modified. Disabled
and empty output arrays keep exact stable shapes/dtypes.

## Limits And Resources

No correspondence, censoring provenance, acceptance artifact, or exterior
declaration is authenticated by this pure helper; a separate census must do so
before using any group. A later overlap/cache proof must satisfy the full
case/source/geometry/paired-and-control-stencil/null-search equality contract
in the saved supported-mean overlap design. No old unknown-population scores
are reused here and no reliability rule is selected.

For N screen pixels, M candidates and G groups, returned array storage is about
4*N + 48*M + 40*G bytes, plus small metadata and one pointer. Exact NumPy unique
grouping and immutable snapshots require additional O(N+M+G) transient memory.
No full context bitmaps or full supported-index list are duplicated in outputs.
A future collector should persist one frame at a time and budget actual peak
memory before a full-HD all121/all12 study; this primitive launches no census.
