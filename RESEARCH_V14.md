# V14: Empirical Null-Domain Trial

## Scope

The owner accepted the documented v13 tree/mortar limitations for now and asked
to continue. Those defects remain tracked, not dismissed or declared solved.
The current baseline is the v12 endpoint-preserving HD fixture. General anime
decomposition and browser performance remain separate, unsolved work.

This trial tests a practical, explicitly conditional prior rather than another
temporal whitening model: can measured, motion-matched background-only grain
reopen mistaken transparent endpoints without harming existing detail?

## Decision And Videos

Retain v14 as the preferred reviewed **fixture checkpoint**: it resolves 245
four-code output-error occurrences with none newly introduced, while preserving
genuine artwork in the audited fixture. The previous v12 result is preserved.
This does not establish general transparency recovery or artifact-free anime.

- [Full original versus current result](work/decomposition-v14/empirical-null-review-v1/grain/review/comparison-preview.mp4)
- [Current standalone result](work/decomposition-v14/empirical-null-review-v1/grain/review/result-preview.mp4)
- [Current tree detail versus fixture reference](work/decomposition-v14/null-domain-audit/new_tree_many-detail-preview.mp4)
- [Current mortar detail versus fixture reference](work/decomposition-v14/null-domain-audit/new_masonry-detail-preview.mp4)

The full comparison holds original 24fps samples on the left and shows current
60fps output on the right. Preview MP4s are compatible lossy playback copies;
the corresponding RGB8 masters are lossless relative to RGB8, not original
RGB16. Neither comparison shows an obsolete treatment as the current output.

## Fixed Design

- Start from the frozen v13 census: 2,314 supported, current nonzero-alpha texels
  with at least 12 source views and old null gain <=2 times their noise energy.
  The 124 classes share exact trajectory/conditioning geometry, not background
  design, RGB, opacity or a directly reusable cost threshold.
- Extract complete original-null control trajectories with each class's exact
  source IDs, integer path, conditioning donors and availability. Keep the
  existing 512-path cap and radius-3 disjoint spatial footprints.
- Fix alternating control groups before fitting. Require at least 128 paths in
  EACH group for this new empirical-profile prior. This is not the earlier
  covariance diagnostic: its separate 256/group criterion remains unchanged.
- For EACH member's own B sequence, fit the same physical P/alpha model and
  original channel metric to group-0 null residuals. The empirical maximum
  null-versus-art cost gain is the proposed null allowance. Group 1 measures
  transfer behavior and never adjusts that threshold.
- Never shrink old null allowances. Preserve opaque allowances, binary unaries
  and original maximum edge strengths. No RGB filtering, new grain, alpha
  smoothing, transform changes or source-timing changes.
- Preserve current exact transparency, unsupported regions, noncandidate art
  and every v12 state-3 color-refined texel. The only permitted drawing update
  is a candidate's entire P/alpha changing to exact zero.
- Use two exact graph cuts with identical boundary handling: the original null
  domains and the expanded domains. Apply a transparent result only where the
  expansion changes the cut to null. Thus altered fixed-boundary handling alone
  cannot modify the current drawing.
- Both clean/grain candidates and producers freeze before oracle evaluation.
  Full-frame new/resolved errors, thin artwork, state-3 preservation, all source
  anchors and all three registered v13 screenshot crops must be checked.

## Known Limits

An empirical maximum does not bound unseen grain or prove transparency.
Spatially disjoint paths need not be independent, and outside-to-covered grain
transport is an assumption. Weak or camouflaged real art can be indistinguishable
from background plus grain. Tests retain that counterexample rather than claiming
a universal no-erasure guarantee. Candidate support remains the supplied-context
fixture support, not an inferred semantic mask.

The design above was recorded before the native outcome. The empirical maximum
is deliberately not enlarged after seeing validation or oracle results.

## Native Result

Candidate: `work/decomposition-v14/empirical-null-review-v1/`.
Both clean/grain drawing sets were frozen before any oracle scoring, then the
full 121-frame, 1920x1080, 60fps offscreen-entry fixture was rendered. This remains
a supplied-context fixture, not a newly recovered real-anime scene.

- All 124 classes / 2,314 candidate texels have archived source controls.
  The 128-path-per-group requirement admits 77 classes / 1,828 texels; the other
  47 classes / 486 texels abstain and remain unchanged.
- New null permissions: 808 for drawing a, 444 for b. Two matched graph cuts
  emit 663 and 388 transparent changes, respectively, for 1,051 total.
- The original-domain control cuts reproduce the incoming endpoint labels
  exactly. No change is attributable merely to using updated fixed boundaries.
- All 655 v12 refined-color texels, existing exact transparency, unsupported
  regions, noncandidates and unavailable-control candidates remain byte-exact.
  Support, observation counts and information ratios are unchanged everywhere.
- Clean bypass preserves all five drawing arrays exactly. No transforms,
  authored-art timing, grain restoration or viewport-exposure rules changed.

Independent full-frame float audit against the latest v12 checkpoint:

| Measure | V12 | V14 |
| --- | ---: | ---: |
| Grain output pixel occurrences above 4 codes | 1,279 | 1,034 |
| Newly introduced occurrences above 4 codes | - | 0 |
| Resolved occurrences | - | 245 |
| Maximum grain error | 129.610046 | 129.610046 |
| Unknown output pixels | 0 | 0 |
| Clean occurrences above 4 codes | 0 | 0 |

No newly erased true opaque/fractional artwork, newly snapped fractional
endpoints, or newly erased marked thin details were found. Clean maximum error
remains 0.000213623 codes. All 98 source anchors across the two cases reconstruct
exactly; this is residual/geometry consistency by construction, not independent
validation of the recovered artwork.

Remaining grain errors comprise 398 transparent, 471 fractional and 165 opaque
output pixel occurrences. The worst is still output 69, screen `[292,236]`.
Residual readdition still carries fitted-model contamination: maximum 2.78917
codes and supported RMS 0.045276 in the source residual audit. Do not describe
that residual as perfectly isolated grain.

### User-Reported Regions

These crops were fixed on earlier results, not selected after inspecting v14.
They are useful regression evidence, not untouched validation.

| Registered crop | Output | V12 occurrences >4 | V14 occurrences >4 |
| --- | ---: | ---: | ---: |
| New tree, many pinholes | 66 | 14 | 8 |
| New tree, two prominent holes | 84 | 5 | 4 |
| New mortar interruptions | 68 | 10 | 8 |
| Older tree | 71 | 5 | 2 |
| Older masonry | 79 | 4 | 4 |
| Older coat | 64 | 1 | 1 |

The former worst point in the output-66 crop is now exact. Other strong defects
remain in that crop; the worst reported output-84 and output-68 points are
unchanged. The owner's acceptance of these limitations is not a claim that the
algorithm has solved them.

## Independent Checks

- `work/decomposition-v14/source-null-domain-audit/report.json`: independently
  reproduced all 1,828 eligible member-specific caps and all 1,051 changed-source
  equations. Maximum cap discrepancy 1.65e-14; minimum changed-source cap slack
  0.000187943 codes squared. Reverified 721 input bindings. Group 1 never tunes
  the cap. Query residuals do not enter control-noise fitting, and target artwork
  is not read by the fitter.
  The replay shares the established block solver; it independently reconstructs
  the inputs/equations, not the optimizer implementation. Validation maxima exceed
  the retained empirical cap for 710 of 1,828 members, reinforcing that this is
  an observed prior rather than a future-noise confidence bound.
- `work/decomposition-v14/graph-preservation-audit/report.json`: byte-level
  protected-region checks, exact original/expanded-control attribution, original
  mutable opaque domains/unaries and original-formula pair weights. Only bonds
  for newly active nodes are restored; existing common-edge weights do not grow.
- `work/decomposition-v14/null-domain-audit/pixel-audit.json` and
  `v14-audit.json`: independently replay all 242 native float/support frames,
  six screenshot regions, canonical material risks and all source anchors.
- `work/decomposition-v14/null-domain-audit/video-audit.json` and
  `v14-video-binding.json`: all eight native exports decode to the bound outputs
  with 121 frames and exact index/60 timestamps. Six new current-versus-fixture
  detail videos are also available. The comparison reference in these detail
  clips is exact fixture art plus held source grain, not original 24fps footage.
- Independent small-problem physical optimization agrees with the batched
  profile kernel within 3.24e-11. Unit tests explicitly retain weak-art erasure
  counterexamples and malformed/overflow/complex-input rejection.
- Full suite after adding byte-preservation audit rejection tests:
  **1,508 tests pass**, 54.038 seconds. Command below.

## Reproduce

Existing frozen directories refuse overwrites. Use fresh output paths and retain
the earlier v11/v12/v13 source artifacts required by these probes.

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v14_class_null_controls.py \
  --out work/decomposition-v14/class-null-controls-v1
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v14_null_domain.py \
  --out work/decomposition-v14/empirical-null-review-v1 --video
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v14_candidate.py pixels \
  --run work/decomposition-v14/empirical-null-review-v1 \
  --out work/decomposition-v14/null-domain-audit
OPENBLAS_NUM_THREADS=1 ./py probes/audit_v14_candidate.py videos \
  --run work/decomposition-v14/empirical-null-review-v1 \
  --out work/decomposition-v14/null-domain-audit
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Bindings:

- Global candidate freeze:
  `57f028c92e0a7540a442725f12b2a9c45c9044319fab3ed56cb2f28e53df8e60`
- Completed fit/export report:
  `d9c02afccb4729c65e132738ccebdc85ae47608a6f1a09447e5084d5e9840366`
- Source-only profile report:
  `95c196bce8681b9bb0b17419d550dbce3c2900ab413cab65fb805243f2829a7c`

No frozen producer bytes or completed earlier experiment outputs were edited.
The native arrays, reports and videos are local ignored research artifacts, not
implicitly included in Git merely because these notes link them.

## Continue From Here

Keep the remaining screenshot defects as explicit regressions, but do not keep
loosening opacity thresholds until this one fixture looks clean. The same
source evidence can also describe weak genuine art; that counterexample remains
unresolved even though this particular trial preserves all fixture materials.

The next architectural track remains source-only persistent layer ownership and
drawing-exposure inference. Preserve the current supplied-context renderer as a
control, then remove supplied geometry/visibility assumptions one at a time with
heldout motion and occlusion checks. Do not merge image-only motion evidence into
the reviewed renderer until its identities, support and whole-shot placements
are independently checked. General anime, missing small/background characters,
colored grain and noninteger/affine motion still need separate evidence.
