# V15: Cross-Scene Transfer Tests

## Question

The owner reports remaining tree/mortar artifacts and explicitly raised the risk
of overfitting the repeatedly inspected entry fixture. That concern is justified:
v14 is a useful development checkpoint, not evidence of general anime recovery.
Keep its arrays, videos and defects intact while testing fresh scene inputs.

This experiment transfers the current policies without parameter changes. It
does not start by optimizing the old screenshot crops or by copying fitted
drawings/noise from that scene into a new render.

## Fixed Protocol

1. Independently draw three native HD scenes with separate seeds, background
   structure, target scale/trajectory, redraw exposure and grain families.
2. Freeze the scene declarations, all numerical policy settings and producer
   bytes before fitting any new scene. Platform is development; desk and coast
   are held out from parameter tuning. Generate clean and noisy variants of all
   three, for six cases total.
3. Refit noise calibration, original covariance recovery, screen-grain
   conditioning, occupancy, endpoint complexity, metric-color profiles and
   endpoint preservation from each case's original source observations.
4. Recompute the existing v13 census and v14 control profiles for each new scene.
   Members may share exact path/donor geometry but never their own background
   equations. Preserve group-0-only empirical caps, the 128/control-group gate,
   the original domain/edge policies and two-cut null-only update rule.
5. Freeze ALL six baseline/current candidate sets before oracle scoring. The
   baseline within each scene is freshly fitted v12 endpoint-preserving output;
   the current result additionally applies the unchanged v14 null policy.
6. Independently audit every scene and condition, including worst errors,
   newly introduced errors, genuine opaque/fractional/thin-art erasure, unknown
   support, source anchors and full output videos. Do not hide a failed scene
   in an aggregate improvement or label baseline defects as v14 regressions.

The roles are scene holdouts, not held-out source frames: all 49 source frames
are fitting inputs. The full suite's first measurement is untuned transfer;
after inspection it is a regression suite, not perpetually unseen validation.
Future parameter selection must use development cases and fresh reserved tests.

## Scene Declarations

All source clips have 49 samples at 24fps from 0 to 2 seconds, rendered directly
at 1920x1080. Intermediates use 121 samples at 60fps. Source/query placements are
integer-only. Authored changes switch entire a/b drawings without morphing.

| Scene | Role | New stress | Grain |
| --- | --- | --- | --- |
| Platform | Development | Partial offscreen entry, translucent umbrella, thin ribs, tram/platform lines | Neutral correlated, new seed/frequency/spatial scale |
| Desk | Held out | Diagonal/upward placement, fan cage, discrete blade drawings every three sources | Independent BGR channels over time |
| Coast | Held out | Small distant character, translucent flag, slow vertical drift, crossing pier post | Colored correlated channels |

`eval/multiscene_fixture.py` contains the fixed declarations and a lazy factory.
These are independently rasterized procedural scenes, not recolored versions
of the previous wizard/trees and not arbitrary real-anime footage. Background,
visibility, finite canonical canvas, drawing identity and transforms remain
supplied controls. Rank loss or unavailable support must remain visible in
evaluation; the fixture is not adjusted after fitting to remove difficulty.

Original-source inspection videos, not interpolation results:

- [Platform source](work/decomposition-v15/scene-source-inspection/platform-source-preview.mp4)
- [Desk source](work/decomposition-v15/scene-source-inspection/desk-source-preview.mp4)
- [Coast source](work/decomposition-v15/scene-source-inspection/coast-source-preview.mp4)

## Portability Controls

The old experiment entry points imported scene-specific fitted NPZs, models and
fixture reconstruction helpers. New files replace that orchestration while
retaining the numerical kernels and their settings:

- `probes/v15_scene_pipeline.py`: source-only fresh pipeline through v12.
- `probes/v15_null_stage.py`: fresh exact trajectory classes and v14 profiles.
- `probes/probe_v15_multiscene.py`: source-only facade, producer/settings freeze,
  independent per-case processes and global all-case freeze before evaluation.
- `probes/probe_v15_null_parity.py`: replay the portable null stage on old source
  evidence and compare every resulting drawing array/state against v14.
- `probes/audit_v15_scenes.py`: separate post-freeze renderer and evaluator.

Fresh old-scene pipeline parity is required before interpreting new-scene
failures. Exact source hashes and array comparisons are portability checks,
not target-artwork scoring. New runs never overwrite frozen evidence. Source
grain is still restored as the original observed fitted residual; that residual
is not guaranteed to contain grain alone.

Completed portable null-stage parity:
`work/decomposition-v15/null-port-parity-v1/report.json`. All five arrays and
states in both drawings reproduce v14 byte-for-byte, with the same 124 classes
and 1,051 changes. This uses archived source-fit inputs, not target alpha.
The separate full-pipeline parity refits clean/noisy originals from scratch.

Both fresh-source portability gates completed successfully:

- `work/decomposition-v15/old-scene-parity/report.json`: all 98 source hashes,
  both drawings' five complexity/final-color arrays and all archived diagnostics
  match exactly (22 clean and 136 grain array comparisons). The only additional
  clean diagnostics are the two explicitly declared complexity state arrays.
- `work/decomposition-v15/old-scene-noise-parity/report.json`: calibration and
  temporal-model JSON match exactly, along with every byte of all six model
  arrays in both conditions. This includes the full-resolution predictions,
  not just a summary metric.

The parity report SHA256 values are
`8a60a998c54c5990412cff0659f01f90025649d6ca38e18961fcb3ac22c6b653`
and `fbb519d2f0ab9883997ca8944d71b146fbf05d91f0c84967e404af4980262947`.
These checks establish unchanged numerical behavior on old inputs; they do not
establish correctness on the new scenes.

## Source Identifiability

An independent read-only audit of the three frozen clean fits is preserved at
`work/decomposition-v15/source-identifiability/report.json`, with a readable
`SUMMARY.md` alongside it. This audit does not construct target artwork or score
intermediate frames. Its report SHA256 is
`3e289c7ba00eaf0c46e19a23b1f93b642660010414db91fe69048a686a65cee9`.

| Clean scene | Unsupported drawing A texels | Unsupported drawing B texels |
| --- | ---: | ---: |
| Platform | 219,353 | 218,942 |
| Desk | 8,455 | 11,518 |
| Coast | 14,851 | 19,350 |

Every canonical texel has at least 19 eligible source observations. None is
never-observed or below the minimum-view gate. All but two unsupported texels
have exactly zero archived background-information ratio; platform A also has
two positive ratios below the fixed `1e-5` support threshold. These are source
design limitations, not grain effects or incomplete viewport coverage.

Do not simply mark those RGBA fits supported. Distinguish a context-independent
drawing from a contextually observable composite: if repeated sources show
`C0 = P + (1-alpha)*B0`, then at a new background
`Cq = C0 + (1-alpha)*(Bq-B0)`. Exact `Bq == B0` can determine composite appearance
without determining alpha. Changed backgrounds may still require information
that the sources never provided. A separate query-identifiability diagnostic
will measure that distinction without changing this trial's fitted candidates.

## Real Footage Boundary

Available distinct local shot starts are `market-pan` (117 HD frames),
`street-busy` (100), `cart-parallax` (105), `long-pan` (169), `s1-day-busy` (56)
and `s1-day-pan` (43), under `work/shots/`. Some other `pan-*` directories duplicate
the older shots and are not additional scene evidence.

These real clips can test image-only motion/identity/noise analysis, but they do
not supply the clean below-layer background, reliable masks and canonical
drawings required by this inverse-fit experiment. The legacy imperfect
segmentation/plate renderer is not silently substituted for those inputs.
The new controlled suite cannot establish automatic decomposition of real anime,
rotation/scale/skew handling or realtime browser performance.

## Execution

Use fresh paths; existing frozen outputs intentionally refuse overwrites.

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v15_null_parity.py \
  --out work/decomposition-v15/null-port-parity-v1
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v15_multiscene.py \
  --out work/decomposition-v15/unchanged-policy-suite-v1
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v15_scenes.py \
  --run work/decomposition-v15/unchanged-policy-suite-v1 \
  --out work/decomposition-v15/unchanged-policy-audit-v1 --video --workers 3
```

Full unit/regression suite after freezing the v15 producers:
`./py -m unittest discover -s eval`: **1,545 tests passed** in 106.894 seconds
while the native scene fits were running. Native quality results remain a
separate requirement, not implied by these unit tests.

## Completed Native Results

All six fresh fits and independent audits completed. No policy was adjusted
after seeing these outcomes. Authoritative artifacts:

- `work/decomposition-v15/unchanged-policy-suite-v1/all-fits-frozen.json`
  SHA256 `f93bcb086a968dc60ec3071aa1060365f0c20b10271ba9d12e0892fc49f62718`.
- `work/decomposition-v15/unchanged-policy-audit-v1/report.json`
  SHA256 `838ae6c285bd88fa23e4706ded5730a3873ae5d91d73eaa93b4f0b00f8527b28`.
  `AUDIT.md` alongside it contains the independent review.
- `work/decomposition-v15/source-preservation-audit/report.json`
  SHA256 `2602089284ad89f01d9fc14647d57552820cecaa30b7e41327f09335d2fdf926`.

Errors use the maximum absolute BGR channel difference on the 0..255 scale.
Counts are pixel-output occurrences across 121 frames, not unique pixels.
**All six cases fail full coverage. Do not present supported-only accuracy as
accuracy of the complete frame.**

| Case | Supported errors >4 | Supported maximum | Unknown occurrences | Unknown fitted values >4 |
| --- | ---: | ---: | ---: | ---: |
| Platform clean | 0 | 0.000061 | 27,050,824 | 848 |
| Platform grain | 31 | 34.317947 | 27,050,824 | 13,821 |
| Desk clean | 0 | 0.000061 | 1,304,498 | 0 |
| Desk grain | 39 | 11.863091 | 1,304,498 | 3 |
| Coast clean | 0 | 0.000275 | 2,630,487 | 371 |
| Coast grain | 631 | 50.494171 | 2,630,487 | 14,732 |

There are 250,905,600 screen pixel-output occurrences per case. Unknown fractions
are 10.78% platform, 0.52% desk and 1.05% coast. Unknown fitted values are measured
diagnostically but never counted as valid output or silently included as correct.
The platform video has large red bands over the umbrella/body, not just tiny
edge gaps. Coast's unmarked worst-frame diagnostic visibly breaks pavement
lines around/below the small character relative to its reference.

The freshly fitted v12 baseline and the same fit plus v14 have identical
four-code violation sets in every case: **zero new and zero resolved**. Only
eight canonical texels change, all truly transparent platform pixels (5 A/3 B).
No desk/coast drawing changes. No newly erased opaque/fractional/marked-thin
artwork is found among the audited supported texels. This is not a statement
that unsupported artwork has been recovered. All incoming state-3 refinements
and support/count/information metadata remain byte-exact.

The 31 platform errors comprise 17 transparent and 14 fractional occurrences;
desk has 35 fractional and 4 opaque; coast has 32 transparent, 591 fractional
and 8 opaque. The worst grain error in each case is a query-fit error with zero
held-source model-error contribution at that location:

| Scene | Output index | Screen x,y | Art / local x,y | Fitted alpha | Reference alpha |
| --- | ---: | --- | --- | ---: | ---: |
| Platform | 8 | 61,962 | A / 183,638 | 1 | 0 |
| Desk | 56 | 899,673 | B / 355,396 | 1 | 0.533333 |
| Coast | 16 | 573,914 | A / 150,237 | 1 | 0.015625 |

All are incoming state 1. These are overconfident opaque endpoint choices, not
subpixel blur or lossless playback stutter. Other errors do include contaminated
held residuals; the three worst locations do not establish that residual
transport is generally solved.

## New Review Videos

Original 24fps holds are on the left; the current 60fps result is on the right.
There is no older treatment in these comparisons. Red is an explicit unresolved
support overlay, not source grain and not successfully recovered content.

| Scene | Grain comparison | Clean control |
| --- | --- | --- |
| Platform | [Original/current](work/decomposition-v15/unchanged-policy-audit-v1/platform-grain/comparison-preview.mp4) | [Clean](work/decomposition-v15/unchanged-policy-audit-v1/platform-clean/comparison-preview.mp4) |
| Desk | [Original/current](work/decomposition-v15/unchanged-policy-audit-v1/desk-grain/comparison-preview.mp4) | [Clean](work/decomposition-v15/unchanged-policy-audit-v1/desk-clean/comparison-preview.mp4) |
| Coast | [Original/current](work/decomposition-v15/unchanged-policy-audit-v1/coast-grain/comparison-preview.mp4) | [Clean](work/decomposition-v15/unchanged-policy-audit-v1/coast-clean/comparison-preview.mp4) |

Each case directory also contains separate `original-preview.mp4` and
`result-preview.mp4`, exact RGB8 masters and worst-original/oracle/result PNGs.
All 18 masters and 18 compatible previews passed decoding and rational timing
checks. Original videos have 49 frames at 24fps; result/comparison videos have
121 at 60fps. RGB8 masters are lossless relative to their supplied, annotated
RGB8 frames, not RGB16 originals. The 294 float source anchors are exact by
residual readdition before annotation; red overlays intentionally alter displayed
unknown regions even at source anchors. This is not held-out anchor validation.

## Exact-Context Diagnostic

`work/decomposition-v15/query-identifiability/report.json`, SHA256
`bbe7f6197472773a1819bb1d221901a2c94750124f4c975082184d00f43beffc`, records a
separate post-freeze, clean-only diagnostic. Its work-only producer and five
literal controls were fixed before query evaluation. All 147 clean originals
were rehashed; all six source-derived evidence archives were frozen before
query backgrounds were evaluated. No target P/alpha was scored and no drawing
or render was changed.

Among visible, unoccluded unsupported query texels, exact constant source B,
exact constant source I and an exactly matching query B identify contextual
composite appearance in 99.568% of platform, 99.447% of desk and 98.405% of coast
occurrences across all 121 samples. Excluding the 25 coincident source samples:

| Clean scene | Exact-context query occurrences | Visible unsupported queries | Changed-context queries |
| --- | ---: | ---: | ---: |
| Platform | 19,476,958 | 19,583,479 | 106,425 |
| Desk | 892,399 | 898,587 | 6,188 |
| Coast | 1,520,751 | 1,551,926 | 31,175 |

Platform additionally has 96 variable-source-B intermediate occurrences from
its two weak-information texels. Never-seen and inconsistent-I counts are zero.
These query-only counts do not equal the renderer's combined query/held-source
support mask. They are not a prediction that this fraction of red output has
already been repaired. The test is clean-only; do not extend exact I equality
to grain by increasing a tolerance until it passes.

## Decision And Next Work

Keep v14 as the reviewed old-scene checkpoint. V15 is a completed, untuned
transfer-test checkpoint, **not an artifact-free or full-coverage promotion**.
Its portable pipeline reproduces the old method exactly and provides independent
new inputs, but the latest null addition does not remove the new scenes' measured
violations. The old tree/mortar defects remain unfixed by this transfer run.

Next work should separate two issues: contextually observable appearance that
the current global RGBA support flag rejects, and incorrect opaque endpoint
choices in weak/noisy source evidence. Implement any query-context renderer as
a new version with explicit support semantics, preserve source grain/anchors,
and verify both query and held-source residual terms. Keep genuinely novel
contexts unresolved until a tested inference method provides evidence. A global
alpha threshold or wider noise allowance is not a demonstrated fix.

Use the old fixture and platform for development. Desk/coast have now been
inspected, so retain them as fixed regression cases and reserve fresh unseen
scenes before claiming a subsequent method generalizes. Automatic real-anime
background/mask/identity/geometry recovery remains a separate unfinished track.

The source-only preservation audit verified 456 artifact bindings, 197 exact
trajectory member keys, 4,421 corrected-source equations and every changed
member's own-background group-0 cap. It initially observed a partially written
per-case manifest and failed JSON parsing. The failure is preserved separately;
the unchanged checker passed after the fit process exited. Future runners should
publish completion manifests atomically. Do not edit this trial's bound producer
bytes to repair that orchestration issue retroactively.

All required fitting, audit and export processes finished. No development server
is needed for these native experiments.
