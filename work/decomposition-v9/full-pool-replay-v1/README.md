# Exact original training-pool replay

This experiment reconstructs original pre-output-truncation motion proposals.
It does not extract new features, increase the original peeling budget, change
max_motions, fit to heldout points, select by fixture truth or change a renderer.

The original raw training rows, seed, thresholds, max_motions and audited
motion_discovery implementation are replayed. Training-only distinct-support
ranking must reproduce the exact original retained model order and matrices.
All six full training pools are frozen before original-discovery verification.
The entire original discovery, including validation fields, diagnostics and
unassigned rows, must then reproduce exactly before expanded candidates may
enter the separate alias-family overlay. All overlays freeze before truth.

## Results

-1086/1086 original HD pair discoveries reproduced exactly, with zero refusals.
-88 original pre-truncation candidates recovered from86 incomplete-pool pairs.
-All3201 retained-candidate geometry diagnostics reproduced exactly afterward.
-No historical validation flag is invented for the88 added records: each isNone.
-No newly exposed candidate becomes a newly supported family representative.

| Frozen case | Recovered candidates | Background original->overlay | Target original->overlay | Occluder original->overlay |
| --- | ---: | ---: | ---: | ---: |
| 640 clean |12|181->181|112->113|175->175|
| 640 grain |8|178->178|113->113|174->174|
| Native clean |23|181->181|144->144|63->63|
| Native grain |31|181->181|144->144|179->179|
| Native bandwidth clean |9|180->181|116->116|104->104|
| Native bandwidth grain |5|181->181|113->113|152->152|

All denominators now contain all181 pairs per case. Full competitor replay
removes the incomplete-pool exclusions without turning unknown historical flags
into old successes. The only support gains remain640-clean14->18 target and
native-bandwidth-clean15->16 background, both explicit unresolved parameter
families from the previous study. Geometric support is not a unique physical
motion, material identity, semantic mask or pixel-perfect quality certificate.

## Provenance Review

This first runner explicitly checked the original motion_discovery producer
hash, but did not explicitly bind its camera._fit/_refine/_errors dependency to
the original camera archive. A subsequent check confirmed that all three
original reports, all three camera archives and the current camera source have
the same SHA256:

`7f9d3fc507d1ee1dbbb5a25a1c01e3b8292b03649ac2d581876cac201a1d799c`.

There is no observed numerical mismatch in this run. A new guarded revision
requires both source hashes and original archives explicitly; this first
artifact and its producer copies remain unchanged. Exact reproducibility is
required in the current runtime, not promised across arbitrary NumPy/OpenCV
binary versions.
