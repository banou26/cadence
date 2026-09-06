# Frozen Multiscale Motion-Witness Diagnostic

This is an image-only patch diagnostic on existing motion proposals, not a new
extractor, material classifier, trajectory, or renderer. Coarse evidence weakens
some stationary confounds but cannot safely veto all of them. No automatic gate
is promoted.

## Fixed Treatment

- Original archived float32 BGR only, from the native and matched-bandwidth HD
  entry motion runs. Both proposal archives use native 1080p coordinates and the
  same original source pixels.
- Pairs fixed before oracle labeling: 1->2, 3->4, 8->9, 16->17, 28->29, 40->41.
- Native training witnesses only. Deterministic 32px spatial cells, at most 32
  witnesses per native hypothesis; empty and unsampled cohorts are recorded.
- Every candidate competes at exactly the same source patch location: all frozen
  native proposals, all matched-bandwidth proposals for that pair, and identity.
- Gaussian sigmas 0, 1, 4 native pixels; patch radius 12, giving 25x25 samples.
  Filtering uses analysis copies, not modified originals. Full four-sigma filter
  halos and bilinear sample support must lie inside the viewport. Border or
  invalid competitors remain explicit, not silently filled or reflected.
- Source spatial RMS below 1 code value is low contrast. Competitive MAE is within
  max(0.25 code values, 10% of the best MAE). Competitive transforms are one local
  geometry family only when predictions across the patch differ by at most 1 pixel.
  None of these settings is a statistical confidence or unique-motion test.

All clean/grain measurements and settings were written to
`measurements-frozen.json` before fixture center labels or expected motions were
read. `report.json` contains the subsequent oracle diagnostics. Locations are
training evidence, not an independent feature-validation set.

## Observations

- Measured 414 clean and 534 grain training witnesses over the six fixed pairs.
- All 79 clean and 70 grain witnesses with native proposals agreeing with their
  target-center geometry remain competitive at sigma 4. Five of those grain
  witnesses were not competitive under raw-patch MAE.
- Among 69 grain witnesses with near-identity native motion and a background
  center, raw evidence gives 66 single-family stationary preferences. At sigma 4,
  43 retain that preference, 21 become competing-family ambiguous, 3 prefer another
  family, and 2 have incomplete border coverage. Those 3 were already
  noncompetitive under raw evidence; this is mainly weakening evidence, not a
  demonstration that coarse scoring chooses the correct motion.
- Even clean input has 20 analogous near-identity/background-center witnesses.
  A center label does not establish descriptor or whole-patch ownership. Nearby
  stationary occluders can dominate a patch; filtering expands its effective
  footprint and can introduce additional neighboring structure.
- A fixed 5x1 moving ink control is correctly distinguished at native scale but
  becomes low contrast at sigma 4. Stationary art, moving structured background
  with correlated screen-space grain, uniform ambiguity, and invalid/border
  controls are also covered. All six focused tests pass.

The retained target witnesses do not prove retention of every entrance detail.
These pairs exclude redraw transitions, and source-center labels are not masks
for the complete patch. Filtering is not affine-photometric invariance, and no
clean/noise decomposition or semantic assignment is inferred.

## Verification

Verified 38 original-source/proposal/report bindings, five archived producer
copies, and the frozen-measurement hash. Oracle fixture producer hashes match
both original motion runs. No original images, graphs, producers, or renderers
were modified.

Probe SHA256:
`e577606a9f05e1c6b0c0bf1da5710c4fe2200fdc3ab2db587b223941c5093288`

Focused-test SHA256:
`98fbc8bd54b679869ec21681c0fa7d24d10420a09cb44798855086685bfb4096`

Report SHA256:
`7f3f3cd208e990986339666f84bca05bf7c810f6130148caf00e70f469157aca`
