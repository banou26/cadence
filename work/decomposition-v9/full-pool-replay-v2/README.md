# Guarded exact training-pool replay

This revision binds both the original motion_discovery source and its transitive
camera fitting dependency to audited current code and original producer archives.
The camera hash matches all three original reports, all three original camera
archives and current source:

`7f9d3fc507d1ee1dbbb5a25a1c01e3b8292b03649ac2d581876cac201a1d799c`.

The first run's recovered proposals were unchanged; its missing dependency
guard was a provenance limitation, not an observed numerical mismatch.

## Verified Outcome

-All1086 pair discoveries reproduce exactly with zero refusals.
-88 original pre-truncation candidates recovered from86 previously incomplete
  pairs; their historical validation flags remainNone.
-All3201 retained-candidate geometry diagnostics reproduce exactly.
-No additional newly exposed candidate becomes a supported representative.
-The only support gains remain640-clean14->18 target and native-bandwidth-clean
 15->16 background, both unresolved parameter families.

The original max_motions, seed, training partition, descriptor correspondences,
matrices and validation flags are unchanged. All training pools freeze before
original validation replay; all expanded overlays freeze before fixture truth.
No source features, semantic layers, camera paths or rendered frames are added.

The full counts and interpretation are in
`../full-pool-replay-v1/README.md`. Unlike the earlier incomplete-pool overlay,
all181 pairs in each of the six cases now have their original rivals available.
This removes an evidence-availability limitation; it is not a new motion-quality
breakthrough or a pixel-perfect result.

## Verification

All13 producer archives match their report and current files. Original graph
and evaluation bindings, every frozen training-pool hash, and every expanded
overlay hash were checked. Across all1086 pairs, every reconstructed proposal
record, expanded discovery and alias overlay is exactly equal tov1 under
canonical JSON serialization. All six complete geometry-evaluation files are
byte-identical tov1. Only dependency-provenance fields/digests and runtime
metadata differ.

The61 combined focused tests pass, including refusal for an incompatible original
camera hash or changed current fitting dependency. Runtime is NumPy2.5.2 and
OpenCV5.0.0. Those binary versions are recorded, not binary-hash-attested; future
replay must still refuse any failure of exact original reproduction.

Frozen replay module SHA256:
`16480895408fec6fe50764e862f65ad7399c9c17666773c3d7d6c174215be807`.

All extraction, replay and verification sessions have exited. Earlier source,
proposal, alias-v2 and replay-v1 artifacts remain unchanged.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_proposal_pool_replay.py --out NEW_DIRECTORY
./py -m unittest eval.test_proposal_pool_replay eval.test_proposal_pool_probe -q
```
