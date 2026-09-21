# Clean Display Source Census: Next Experiment

Status: unadmitted design and source-archive sizing only. No renderer change,
query RGB inspection, native trial, or reliability claim is authorized here.

## Measured Sizing

The reproducible probe and hash-bound report live in
`work/regression/source-diagnostics/clean-display-sizing-v1/`. Run from the repo:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py work/regression/source-diagnostics/clean-display-sizing-v1/probe.py --output work/regression/source-diagnostics/clean-display-sizing-v1/report.json
```

The probe refuses to overwrite its output. It reads existing V21 source bucket
archives, not newly generated sources. All 12 archived source hash maps match
V25 preflight, and all 24 candidate masks equal the complement of V25's current
canonical `supported` arrays. It verifies fit/bucket/preflight receipts and
rehashes its inputs on completion. This does not repeat V25 acceptance or replace
a future full original-source replay. Only `supported` is loaded from canonical
NPZ files; coefficients, query RGB, error maps, and videos are not inspected.

Clean-case totals from the initial cheap measurement (about 1.3 seconds):

- 542,083 canonical-unsupported texels; 492,636 have archived visible evidence.
- 492,634 observed texels have one exact background/image bucket. Only two
  platform-a texels have multiple buckets; all clean buckets are consistent.
- 7,198 distinct single `(B,I)` equation families across separate drawing
  namespaces, plus at most two multi-context families: at most 7,200 solver
  families, rather than nearly half a million per-texel LP problems.
- 10,104 groups after also considering bucket count and first source. This is
  only a lower-bound diversity estimate, not complete chronological membership.
- 166,490 full-visibility single-context texels provably reduce to 2,882 complete
  source signatures. Other full signatures require a new complete replay.

| Clean case/art | Candidates | Observed | Single BI families | Full-visible pixels | Full-visible signature groups | Multi-context pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| coast/a | 14,851 | 14,851 | 495 | 9,039 | 429 | 0 |
| coast/b | 19,350 | 19,350 | 704 | 3,045 | 35 | 0 |
| courtyard-lift/a | 3,384 | 116 | 4 | 0 | 0 | 0 |
| courtyard-lift/b | 3,590 | 51 | 4 | 0 | 0 | 0 |
| desk/a | 8,455 | 8,455 | 4 | 3,411 | 2 | 0 |
| desk/b | 11,518 | 11,518 | 6 | 4,937 | 2 | 0 |
| entry/a | 21,320 | 0 | 0 | 0 | 0 | 0 |
| entry/b | 21,320 | 0 | 0 | 0 | 0 | 0 |
| forest-scout/a | 0 | 0 | 0 | 0 | 0 | 0 |
| forest-scout/b | 0 | 0 | 0 | 0 | 0 | 0 |
| platform/a | 219,353 | 219,353 | 2,988 | 55,668 | 1,562 | 2 |
| platform/b | 218,942 | 218,942 | 2,993 | 90,390 | 852 | 0 |

The six grain archives have zero buckets because collection was independently
disabled for grain, not because grain has no uncertainty. Entry's unobserved
candidates must remain unobserved. Existing contextual/opaque overlays can cover
some canonical-unsupported texels; this census is not a count of remaining
unsupported output occurrences or a selection from native failure locations.

## Source Collection Contract

Use `probes.probe_v15_multiscene.source_only` and
`probes.v15_scene_pipeline.SceneStream`: `freeze()` binds all 49 originals,
`stream(art)` here means calling that `SceneStream` instance with its art ID,
and `verify()` repeats the complete original stream at the end. Keep the existing
normalization, source fingerprints, chronological roster, strictly integer
translations, and refusal of positive target-opacity labels. Bind the case/art
identity, dimensions, original visibility, exact source IDs and hashes, clean
declaration/calibration, and current V25 canonical NPZ hashes. Candidate eligibility
is only `~supported`, never an alpha value or an opaque-component proposal.

The clean declaration must come from the existing independent `case_contract`
in `probes.run_bucket_regression`, not apparent RGB constancy. Include all 12
cases in the collection closure; six grain cases are explicit disabled controls
whose originals and contracts still require verification. Freeze all source
evidence and candidate/group files before any target query scoring.

`collect_clean_opaque_components.py` supplies useful all-case orchestration,
not an opacity prior to inherit. `collect_observed_context_means` illustrates
immutable, private local I/B/visibility collection and exact original binding;
its grain-oriented endpoint-censorship gate must not be reused. Clean I=0/255
are valid one-sided clipping constraints for `CleanDisplayFamily`.

## Two Different Equalities

Keep provenance and solver reuse separate:

1. A complete source signature retains the fixed same-art roster, each original's
   visibility, and all visible BGR float32 B/I bits in original source order.
   Hidden placeholders cannot act as observed zeros. Exact provenance signatures
   cannot merge different visibility patterns or skip a missing source to match.
2. A solver equation family is the exact **set** of all visible `(B,I)` equations
   in that complete signature. Repeating an identical deterministic inequality
   does not tighten the envelope, so multiplicity/chronology need not duplicate
   solver rows. Different provenance signatures may reuse one solver family only
   when their entire visible equation sets are exactly equal. Do not discard an
   extra differing observation or borrow another texel's evidence to force this.

An economical representation is a per-texel source-ID visibility bitset plus a
source-to-equation mapping, a family ID, and separately frozen full art rosters
and fingerprints. Keep art/case namespaces distinct. Preserve total source count,
visible count, and unique solver-row count as separate fields.

Canonical equation keys are sorted unique rows of six uint32 words (B then I).
This is bit equality, including signed zero, with no tolerance or color rounding.
Use exact structured-array/byte equality. A digest may index a candidate group
but must never establish equality alone: compare complete bytes on collisions.
An empty observation set has no observed support and cannot inherit a neighbor's
family merely because both have hidden placeholders.

## Computation and Evaluation

Compile one `CleanDisplayFamily` per exact equation family. A subsequent query
cache may use `(case, art, family ID, exact query-background bits)`; query B is an
allowed supplied context, not target RGB. Defer query demand and all target
scoring until the complete all-case source census is frozen. Even then, select
only by source eligibility and existing support, never bad/error maps.

The archive lacks full source membership. Its sizing cannot be used as the new
collector's final evidence. A new collector must exhaust original streams,
verify every expected fingerprint, and preserve per-texel provenance even when
deduplicating equations. Tests must exercise noncontiguous source IDs, partial
visibility and offscreen entry, repeated equations with different memberships,
one extra differing equation, signed zero, clipped endpoints, missing/duplicate
or mutated originals, positive opacity-label refusal, and immutable copies.

Process one case/art at a time. Avoid retaining all HD originals or Python
tuples per texel/time. Platform candidate-only raw I/B signatures are roughly
132 MB per art (219,000 texels x 25 sources x 24 bytes), before visibility and
sorting copies. Full local source tables plus signatures and sort temporaries
can push one worker toward 1 GB. Structured arrays, chunked exact interning, or
source-wise partition refinement avoid a per-pixel LP and unbounded Python
object overhead. A second verified replay can reconstruct representative rows.
No end-to-end runtime estimate is established by the cheap archive pass; source
generation/hashing may dominate, and query-context diversity remains unmeasured.

This primitive certifies pre-encode RGB8 display singletons, not float32
reconstruction or YUV equality. A future native trial must explicitly distinguish
display-exact additions from existing float32-exact admission, preserve all
already supported pixels and original anchors, keep grain unchanged, and finish
the fixed all-12/121-frame/72-export evaluation with independent review. No
native candidate or alternate quality gate is approved by this note.
