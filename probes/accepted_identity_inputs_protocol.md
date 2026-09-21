# Independently Accepted V26 Inputs

This is an acceptance-evidence input adapter for future, separately reviewed work. It
does not introduce a candidate, source population, renderer, support rule, or
new quality claim. `load_trial_inputs()` authenticates the completed V26 native
and independent reports at fixed SHA-256 pins, then calls the unchanged
`identity_trial_inputs.load_trial_inputs()` for the entire inherited V25 input
and acceptance chain. Older acceptance checks and reference paths are not
reassigned or monkeypatched to fit V26.

## Binding Contract

All twelve cases must be complete. The V26 prospective suite design must name
the inherited V25 run, contain its exact complete input bindings, and retain the
fixed native policy. All twelve source preflight receipts must equal the
already authenticated V25 original-only preflights, apart from elapsed time.
This binds all 49 original fingerprints, drawing memberships, evidence files,
and seven inherited plus three opaque replay passes per case. The global
all-source marker and pre-query audit must contain the exact expected source
closure, inherited reference bindings, and prospective statuses.

The native producer roster must equal inherited producers plus the frozen V26
additions. Every current producer and every archived snapshot is checked, with
an exact physical snapshot registry. Every case report, both canonical files,
all 121 maps, and all six media outputs must occur in the native output closure.
The case clock is fixed at 49 originals at 24 fps and 121 outputs at 60 fps.
All recorded V26 full-float RGB hashes must equal both their accepted-input
hashes and the corresponding V25 hashes. The recorded input-support hashes
must equal V25. Native failure flags, nonexact additions, and regressions refuse
the adapter.

The independently pinned V26 report must bind the complete native closure in
its before-recount freeze. Its prospective reviewer contract must predate any
native frame, retain the exact stronger V26 policy, and contain the complete
expected reviewer/native producer registry, all snapshots, and both codec
executable bindings. This reconstructs the expected registry rather than
trusting whichever snapshot entries happen to remain.

All 1,452 independent map receipt rows must match native additions, source
fingerprints, and original-anchor RGB hashes. The receipt must report exact
added errors for clean and grain, no eligibility or visible lossless mismatch,
unchanged canonical arrays and old error pixels, all 588 original fingerprints
and decoded originals checked, and all 1,452 lossless result pairs checked.
The adapter authenticates these completed proof receipts and their bytes; it
does not repeat their numerical or pixel computations. Source-anchor and
intermediate counts remain separately inherited and cross-checked.

`verify_media_receipts` has explicit accepted-run and independent-report path
arguments. It validates 72 distinct case/role/variant decode receipts, all 6,984
decoded-frame clock records, exact dimensions, and the accepted output hashes.
Both current-only six-scene reels must bind this V26 run's preview sources,
retain all six pixel-equal segments, and have all 726 rational timestamps. Reel
freeze files, concatenation inputs, verification reports, and media bytes are
bound. No video is decoded or original re-rendered here.

After structural and relational checks, the adapter rehashes the complete
merged input/output/proof graph. Missing, changed, incomplete, or conflicting
bindings refuse completion. This authenticates immutable evidence, not a
concurrent-filesystem lock; callers must retain and recheck the returned
bindings at their own prospective freeze and completion boundaries.

## Return Value And Limits

The return value preserves the inherited loader's case objects, source
metadata, and references `v16`, `v21`, `v23`, `v24`, and `v25`. It adds
`references['v26']` with the usual `(report_path, report)` entries, and merges
the authenticated V26 reference, producer, and complete evidence bindings.
V25 is not reset to a different run. The new V26 layer only checks metadata and
hashes, without decoding arrays. The unchanged inherited loader does decode
bound accepted error/support maps to validate finite values and shapes. It also
compares accepted canonical arrays, null evidence, and prior masks to validate
existing accepted relationships. These checks are preserved, not bypassed by a
weaker metadata substitute. Therefore the complete loader is neither array-free
nor an error-pixel-free source analysis. Archived arrays are not returned as
candidate selection inputs. No source factory, query provider, target renderer,
solver, or external codec is invoked.

The adapter's own new producer set is exposed as `NEW_PRODUCERS`; a future
driver must explicitly include it in its new prospective producer closure.
This adapter does not claim its own files were part of already frozen V26.
Reading accepted receipt metadata does not admit a future numerical method.

## Controls

`eval/test_accepted_identity_inputs.py` builds tiny all-twelve metadata graphs
with all 1,452 map paths and 72 video receipts. Map files are deliberately not
NPZ files. NumPy loading, subprocess creation, and fixture construction are
forbidden in these new-layer calls with the inherited boundary stubbed. A
separate control permits and records one real inherited-boundary map validation,
proving that the new layer adds no archive calls or bypass of that validation.
Tests cover complete inherited-object
preservation; bad pins; missing cases, stages, sources, maps, producers, media,
and proof children; native and independent quality failures; rebound incomplete
reviewer registries and source membership; omitted map registries; duplicate
videos and incorrect clocks; stale reel sources; mismatched per-frame
source/eligibility/original/lossless receipts; and late file mutation. The old
loader alone is stubbed at its documented boundary in synthetic tests; its
globals and version-specific media checks are not repurposed.

An actual read-only acceptance-evidence preflight is a separate coordinated
execution. Attempt 001 intentionally blocked all NumPy loads and stopped in
the unchanged inherited map validator; its failure is retained. The coordinated
replacement permits only exact inherited archive paths/members derived from
pinned accepted registries, checks their bytes, records every archive/member
access, and forwards the real NumPy reader. New V26 archive decoding remains
forbidden, as do source/query/render/codec calls. No actual source, query
population, or native job is part of this module.
