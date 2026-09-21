# Paired-Mean Trial Input Closure

This is a metadata and immutable-receipt loader, not a candidate, calibration
run, source collector, membership join or admission policy. It authenticates
all twelve independently accepted V26 cases exactly once, then joins completed
original-mean archives, their completed independent original replay, and a
completed published Opus calibration V2 with passing driver readiness.

## Explicit Pins

`load_trial_inputs(pins, accepted_loader=None)` requires exactly seven roles:
`source_pack`, `source_review`, `source_readiness`, `calibration`,
`calibration_freeze`, `calibration_readiness`, and `calibration_protocol`. Every role is a mapping
with a canonical absolute `path` and an externally supplied `sha256`. All seven
files are verified first. Missing pins are never populated from current bytes,
and merely finding a receipt on disk does not authenticate it. Re-pinning a
different producer or source population requires renewed external review.

The inherited accepted loader still validates already accepted canonical,
support, prior and error archives. This call is therefore not globally
array-free or error-archive-free. Those values never become new selection
inputs. This new layer does not invoke fixtures, original factories, query
providers, renderers, codecs, scoring or threshold search.

## Original Evidence

The existing work-only original archive reviewer's `load_inputs` is reused with
an injected callback returning the already-loaded accepted object. Before
importing that work reviewer, all three code/test/protocol files are verified
against the externally pinned completed source review. They become explicit
runtime producer dependencies, not just review metadata. Its `run`,
`review_case` and source factory are never invoked here.
The exact verified source bytes are compiled directly, without trusting a
timestamp-based bytecode cache.

That unchanged verifier authenticates the complete source pack, all12/49 source
contracts, both artwork archives, readiness graph, producer snapshots, and
NPZ member headers without decoding source pixels. The new loader then checks
the independent review's full pre-original frozen graph, exact reviewer
snapshot registry, all twelve proof files, every original fingerprint, all
24 archive/array/censor hashes, and the complete final binding union. Summary
flags or aggregate original counts alone are insufficient.

## Calibration And V3

The calibration readiness schema is the explicit
`opus_calibration_driver_independent_readiness_v2`, with status `complete`,
verdict `no_current_pinned_input_blocker`, no blocking findings, the complete
named control set, exact producer/protocol registry, review files and all nine
producer snapshots. A bare passing status is not sufficient.

Calibration V2 must be published and complete, have no failed controls or
native render, and retain exactly the pre-score dependency graph at completion.
Its literal V3/protocol pins, full independently reviewed V3 graph, calibration
producer bytes and `inputs-frozen.json` must agree. Every V3 source, frozen,
checkpoint and output leaf must remain in the independent closure. Full file
hashing is intentional, including large validation archives.
The calibration report does not hash its sibling input freeze, so that file
requires its own explicit external pin. A byte hash discovered during loading
would not establish its prospective publication.

All twelve population JSON records are read and associated with accepted V26
source hashes, art rosters, fixture/exterior contracts and the 121-frame clock.
Their geometry and validation file bindings, calibration case counts, and
clean-control versus grain-selection roles must agree. **Validation score JSON
documents are not parsed by this loader.** Ordered per-score row/mass checking
belongs to the later frozen decision stage, and exact pixel/geometry/context
association belongs to the later membership stage.

Both thresholds are copied unchanged from the completed calibration; no value
is searched, retuned or inferred here. Conservative and permissive policies
remain separate. Retrospective exterior calibration provides neither independent
samples nor a general artwork/no-artifact guarantee.

## Return And Execution Boundary

The result preserves the accepted loader's existing fields and references. It
adds `source_cases` in the existing `load_tables` item shape, `populations` as
case-to-`(Path, report)` pairs, `validations` as case-to-path, the calibration
report, both threshold policies, explicit receipt paths/pins, and merged full
bindings/producers. A final full binding recheck precedes return.

No large validation JSON or movie array is retained. Source population metadata
is retained for the caller's upcoming all12 decision/membership freeze. Actual
source tables and native renderer working memory must be budgeted separately.
Completing this loader does not authorize a native run. All sources and both
policies' complete per-pixel membership joins must freeze globally before any
native target access; the accepted replay iterator is not a source-only query
provider.

## Tests

Focused tests construct tiny all12 source archives and independent proofs plus
synthetic V3/calibration/readiness graphs. The accepted loader is injected and
counted exactly once; source NPZ payload decoding is forbidden. Validation files
are deliberately invalid JSON to prove the loader only hashes them. Controls
cover missing/wrong/aliased pins, failed readiness, missing snapshots, incomplete
original proofs, changed source archives, dropped V3 dependency leaves,
unpublished calibration, wrong counts/thresholds and late mutation. No actual
accepted/source/query/calibration population is loaded by these tests.
