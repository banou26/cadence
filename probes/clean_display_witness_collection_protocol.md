# All-Family Exact Paint Witness Diagnostic

This is an unadmitted per-texel ambiguity diagnostic, not a renderer or a
uniqueness test. It uses no older score selection, native support/error array,
target artwork, original/query renderer, or LP. Supplied source and query
contexts remain inherited contracts, not automatic scene decomposition.

## Complete Inputs And Source Stage

The unchanged score input loader and source/request array validator bind the
complete all-twelve original source-family, frozen demand, and independent
source/context replay closure. No older score report or result array is used.
Independent receipts additionally bind the actual painter recurrence and the
unchanged finite witness helper, including its corrected signed-zero first
paint operation. All input and producer files are frozen before source search.
The reused validator reads frozen demand arrays, including background words,
during source validation. Source-stage `query_access=False` means no model
query replay or query-based witness selection, not absence of request-artifact
reads. Every source family is searched using only its original equations.

Every dense source family ID in both artworks of every case is visited, even
when it has no query requests or the finite search returns zero paints. The
fixed helper alpha grid is k/1024 for k=0..1024, with its unchanged two-neighbor
color search. The helper chooses at most one RGB color triplet per retained
alpha. It is deliberately incomplete, including within one-paint models.
No search parameter is selected from a query, old score, scene error, or grain.

Each artwork persists all family IDs, source-equation counts, witness CSR
offsets, float32 alphas and RGB colors. Its report includes every family and
zero-witness rows. Original/canonical membership remains in the bound source
census, separate from the deduplicated equation sets. Every returned and
persisted paint is reconstructed and replayed against every raw source
equation with exact float32-bit equality. Source clipping is not used to hide
a mismatch. Saved alphas must remain on the fixed grid. Grain produces explicit
disabled empty artifacts without constructing a witness model or searching.

Only after every source family in all twelve cases has completed and its files
and raw replays have verified is `all-witnesses-frozen.json` written. This marker
binds the global suite design, all source case/artifact files and complete family
counts. Its complete all-twelve structural closure is checked before any query
replay. No witness model's query method is used during source collection.
Both live and snapshot producer bytes are rechecked at this global source
freeze and before each query case, as well as at final completion.

## Frozen Query Stage

Every frozen exact family/background request is visited, not only ambiguous
requests from an older diagnostic. The source-family witness alpha/color table
is loaded unchanged and cached per family within an artwork. Each request
persists all witnesses' raw float32 query outputs and clipped ties-to-even
RGB8 results in CSR arrays, plus the exact request key, occurrence weights,
witness/display counts, and optional local witness-pair indices. Those pair
indices refer directly to the saved family alpha/color order.

Outcomes are `no_witness`, `one_display_inconclusive`, and
`different_display_pair`. Only the last is a positive counterexample: two
retained paints reproduce every raw source equation yet disagree in query
RGB8. One witness or many equal-display witnesses never proves uniqueness;
no witnesses never proves infeasibility. All query arrays, pairs, and summaries
are checked by replaying the frozen source witnesses again. This is production
replay consistency, not an independent proof review of the whole collector.

Totals distinguish unique requests, all occurrences, coincident original
occurrences, and intermediate occurrences. Complete family totals are reported
separately from request-weighted totals. No invalid output pixel, black fill,
replacement color, or native support mask is produced.

A single paint is a narrower physically realizable subset of bounded paint
histories. Different paints prove only a per-texel ambiguity under the supplied
contexts and geometry, not whole-image or whole-layer ambiguity: no spatially
coherent complete artwork hypotheses are assembled. No palette/material prior
or opacity label is introduced, and the code-bound palette argument is not used
to restrict witness colors.

## Completion And Resources

Execution is serial, with separate artwork caches and a cap of 8,388,608 stored
source paints or query paint evaluations per artwork. Hitting a cap aborts
without truncating families/requests or publishing completion. The present
7,200-family/3,391-request pack fits the cap even if each retains all 1,025
grid paints. Full arrays may occupy tens to hundreds of MB in the worst case.
Existing or partial output directories are preserved and refused. All inputs,
global freezes, producers and output bytes are rechecked before completion.

Parent-owned command, only after readiness review:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py -m probes.collect_clean_display_witnesses --out work/regression/source-diagnostics/clean-display-witnesses-v1
```
