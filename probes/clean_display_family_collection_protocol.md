# Clean Display Family Source Collection

Status: unadmitted source-only census. No LP compilation, query evaluation,
native candidate, threshold selection, or quality claim.

## Fixed Inputs

`collect_clean_display_families.py` authenticates these V25 acceptance receipts:

- Native SHA256 `95d313ff6057851d011a236b3d77ef320ee0a006c08779145c183d90adfbcbc6`.
- Independent SHA256 `740ea071c053a12077882643a22ce52e6d09422bdd2aed9c41a246cce2a06eb2`.

Their prior acceptance is relied upon, not rerun. The census rechecks the
independently bound source-dependency closure: original V21 source bucket
registries and arrays, original V16 source-fit/calibration metadata, V25 original
preflight receipts, current V25 canonical arrays, and producer bytes. It does not
read old rendered pixels, frame error maps, query backgrounds, or video exports.
Hashing the accepted producer manifest is a conservative dependency superset,
not a claim that old native rendering was replayed. New family/collector and
observed-context geometry dependencies are added to the producer freeze.

Every one of the 12 metadata contracts must pass before `suite-design.json` is
published and before any original fixture is constructed. Contracts retain all
49 exact normalized source hashes, chronological same-art ownership, supplied
geometry, independently confirmed clean provenance/calibration, and both current
canonical NPZ hashes. Canonical `supported` is the only field used for inference;
all six archived fields, including state, are preserved byte-for-byte. Candidates
are exactly its complement, not native error locations or inferred opacity.

## Original Evidence

Each case uses the restricted `source_only` facade. `SceneStream.freeze()`, the
two complete same-art helper calls, and `SceneStream.verify()` together exhaust
three complete 49-original passes. Every pass validates normalized original
hashes, identity, screen shape, whole-pixel translations, and absence of positive
target-opacity labels. The new helper retains original times/translations,
absolute source-ID membership, and every visible original-to-equation assignment.
Missing, changed, reordered, or mislabeled originals refuse completion.

The six grain cases also replay every original three times; their independent
clean contract disables equation collection. Disabled state is distinct from
unseen clean candidates and from noncandidates. Clipped clean RGB endpoints
remain source equations; they are not removed using grain-mean censorship.

The helper's exact equation-set compression retains source provenance separately.
The collector independently expands its families into `(canonical index, B bits,
I bits)` rows and compares the complete sorted sets to the bound V21 bucket
arrays. This checks every texel/equation association, not merely counts or family
IDs. Different visibility may yield identical sets but must retain different
source membership. An inconsistent archive bucket fails closed because its first
image cannot represent every source equation. Grain arrays must remain empty.

## Files and Completion

Each case saves immutable evidence NPZ arrays, the complete helper report, exact
copies of both canonical inputs, and a final case receipt including the frozen
source contract and archive comparison. NPZ round-trips compare every field's
dtype, shape, and bytes. Input bindings are verified before/after source work.

Only a complete all-12 set of valid case receipts can produce the global report.
The final step rechecks all original dependencies, producer snapshots/current
bytes, frozen design, canonical copies, and evidence/report hashes. Worker
failure leaves partial artifacts and no global completion receipt. The runner
requires a fresh output directory and never silently resumes or overwrites an
incomplete collection. All JSON receipts are atomically published.

## Launch and Scope

After independent review, the root agent may run:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py -m probes.collect_clean_display_families --out work/regression/source-diagnostics/clean-display-families-v1 --workers 1
```

The default single worker limits concurrent source-generation memory. The
helper's explicit candidate/source resource cap remains unchanged. The archived
sizing estimate of 7,200 clean families is a comparison expectation, not a gate
or target: actual counts come solely from complete source evidence. No fresh
full census was launched during implementation or its miniature fixture tests.

These families do not certify physical opacity, feasible native coefficients,
nonempty envelopes, RGB8 output uniqueness, or reliability. A later compiler/query
experiment must freeze this all-case source evidence before access to supplied
query contexts and before target scoring. Any native change requires its own
protocol, preserved accepted support/source anchors, explicit RGB8-versus-float32
admission semantics, all 12 cases and 72 exports, and independent review.
