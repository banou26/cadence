# Accepted Opaque Trial Inputs

This document records the existing `probes/opaque_trial_inputs.py` contract.
It was added on2026-09-12 for the original-GLS producer manifest; it is not an
older acceptance receipt, a numerical change or a new opaque-layer policy.

`load_trial_inputs` authenticates the pinned accepted V24 run, its independent
review and decoded-export receipts, and the clean opaque-component source
collection. It validates the inherited complete six-scene clean/grain suite,
reference chain, source evidence, producer snapshots and file bindings. It
does not construct original source observations or query targets. Its inherited
archive checks may decode saved numeric arrays; this is not a metadata-only
or cheap operation. V25 and V26 acceptance are added by their separate loaders,
not claimed by this helper alone.

`prepare_trial_case(row, opaque_item)` takes the complete accepted eight-item
case and its bound opaque-collection record. It creates the matching fixture
and reproduces inherited seven-pass original evidence through a source-only
facade, followed by three-pass opaque evidence using expected source hashes,
artwork roster, canonical data and explicit clean provenance. No target scoring
occurs in this preparation path. All49 originals participate in each required
pass; their source hashes and same-artwork associations must match the records.

`verify_replayed_opaque` compares every archived evidence array, its field
roster and the complete helper report with the regenerated proposal. Bound
files are verified before and after those comparisons. A mismatch is an
integrity error, not a reason to silently regenerate or replace accepted data.

The preparation result is `(case, prepared, proposals, replay_bindings)`.
Downstream callers own complete trial acceptance, global source-before-target
ordering, reference selection, target iteration and final file verification.
The presence of this API or a passing source replay does not certify unknown
pixels, held-out prediction, automatic anime decomposition or artifact-free
intermediate frames.
