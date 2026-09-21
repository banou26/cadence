# Frozen Clean Display Demand Scoring

This is an unadmitted diagnostic, not a renderer or an artifact-free claim.
It changes neither accepted support nor any source, grain, or query pixels.

## Ordering And Inputs

`score_clean_display_demands.py` accepts only the fully frozen all-twelve
clean-display source-family and query-demand censuses, plus a pinned complete
independent source/context replay receipt. The latter binds all 49 originals,
121 support masks and applicable supplied query contexts per case. Its output
bindings extend the pre-replay input freeze with that freeze and all twelve
case receipts. Both closures and the per-case replay identities, request-array
hashes, frame context hashes, and masses are checked before scoring.

The scorer decodes only new source-family, request, and independent-review
artifacts. Inherited accepted native containers and historical dependencies
are hashed for closure, never decoded. It does not call the demand collector's
output verifier, which reads accepted masks, nor any fixture, query-context
provider, renderer, target image, or error-array reader. Source/context replay
is inherited from the pinned independent receipt, not claimed as a fresh
scorer computation. All twelve contracts and producers are frozen in a new
suite design before the first envelope construction. Grain has zero requests
and no family construction, query, or LP. Clean zero-demand artworks also
produce explicit empty artifacts.

## Computation And Results

Each exact `(case, art, family_id, query_background_float32_bits)` request is
scored once by the unchanged `CleanDisplayFamily`. Exact deduplicated `(B,I)`
equations are taken from the same-art source census. Repeated identical source
equations do not tighten this deterministic family; original source membership
and complete visibility provenance remain separately bound in that census.
The helper's source count means unique equation rows, not all originals.
Signed-zero and single-bit query distinctions are retained. Family objects
are cached only within one case/art, then released; cases run serially.

The report preserves every request ID, exact background words, source family,
original/intermediate occurrence masses, unchanged detailed envelope result,
certificates and solver diagnostics. Possible outcomes are empty continuous
outer family, solver failure, nonfinite envelope, bounded non-singleton, and
RGB8 singleton. No failed request is dropped. Infrastructure exceptions abort
without a completion receipt; partial evidence is preserved, not mislabeled
as a solver answer. Nonfinite diagnostic scalars use explicit JSON tags,
never nonstandard NaN/Infinity tokens.

Continuous-outer nonemptiness is verified by the unchanged helper's exact
rational witness. It does not prove a feasible stored-native model. Independent
coefficient ranges deliberately retain the conservative outer relaxation;
there is no new physical-opacity coupling or opacity prior. Source/model
correctness remains an external contract. `stored_native_feasibility_verified`,
`native_candidate`, and `source_contract_verified` remain false in every helper
report. An RGB8 singleton means that all conditional clipped float32 bounds
map to one pre-encode ties-to-even RGB8 triplet, not that coefficients or
float32 outputs have been identified or that native admission is justified.

Every artwork writes one NPZ with request identities, family/background bits,
weights, outcome enum, nonempty/finite/singleton flags, float32 lower/upper,
and optional RGB8 values, plus a JSON with full per-request helper reports.
Zero array values outside their corresponding finite/singleton masks are
invalid placeholders, not exact black or admitted support. Outcome totals
are separately weighted by unique requests, all occurrences, original-anchor
occurrences, and intermediate occurrences. These are request-eligible masses,
not all remaining unknowns: the frozen demand census also retains reasons
for unknown occurrences with no usable source family.

## Completion And Review

Output verification checks exact request completeness, all array dtypes and
dimensions, request/family/background associations, helper/result consistency,
bit-preserved finite endpoints, singleton endpoint rounding, per-request
weights and recomputed artwork/case summaries. It does not independently solve
LPs or re-prove the retained LP certificates. Global completion is written
only after all twelve cases and every input, producer, and output binding are
rechecked. Existing or partial output directories are refused unchanged.

Actual scoring requires the parent-owned independent-review pins; no result
is a candidate-selection or quality decision. A later independent score
recount and any eventual separately frozen full-pack native trial remain
distinct obligations. No source or request collection is performed by this
program, and no reliability threshold is introduced.

Command, only after complete review pins and independent readiness:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py -m probes.score_clean_display_demands --out work/regression/source-diagnostics/clean-display-demand-scores-v1
```
