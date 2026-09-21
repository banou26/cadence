# V18: Background-Context Prediction Control

## Prospective Contract

Research resumed on 2026-09-12 from commit `9435591`. V16 remains the accepted
output. V17 is still rejected. No previous candidate, source array, baseline or
frozen producer is overwritten. The rule below was recorded before the new
native diagnostic or candidate output was evaluated. The native case results
are now available: **V18 is not promoted**. It introduces new errors in entry,
coast and courtyard grain.

The first question is whether V17's fractional estimates can predict complete
background contexts absent from their local fitting data. Nominal source count
is insufficient when nearly every observation repeats one background color.
The diagnostic covers every V17-recovered texel across all six grain scenes,
not a selection of known output defects. Exact background BGR equality defines
the context groups; no scene-specific similarity threshold is introduced.

For each texel and each complete held-out context:

1. Exclude every visible same-art observation with that background value.
2. Fit the existing physical P/alpha model and the matched opaque model to
   the identical remaining corrected original observations.
3. Report loss of alpha identifiability explicitly. Do not select an arbitrary
   alpha from a constant-background training family and call it a prediction.
4. Compare the two models on the untouched context using the original BGR
   precision. Retain the individual fold losses and numerical allowances.

One opt-in native candidate is specified in advance: retain a raw V17 recovery
only if all its context holdouts are informative and every held-context source
loss strictly favors the physical fit over the opaque fit beyond the arithmetic
allowance. Otherwise restore incoming V16 P, alpha and state byte for byte.
Do not rerun the spatial graph on the retained subset, refit emitted artwork,
average alpha, alter support, or tune the rule after observing scene errors.
Confirmed zero-noise controls remain byte-exact. Default behavior stays V16.
The filtered subset is not the original V17 graph optimum; its raw graph-energy
certificate does not transfer to the final filtered artwork.

## What This Does Not Prove

This is a necessary local predictive stress test, not cross-validation of the
entire V17 pipeline. V17 selection and its emitted coefficients were originally
fitted on all sources, and its spatial graph and nuisance estimator are not
refitted per fold. The local physical/opaque comparisons are train-only; their
aggregate is not an unbiased performance estimate for the full candidate.
All scenes remain inspected regression cases, not fresh holdouts.

Persistent nuisance can pass every context fold. An independent control uses
opaque BGR artwork `[100,120,140]` over gray backgrounds `[122,126,130,134]`,
with residual grain `0.25*(B-128)`. The grain is zero-mean and at most 1.5 codes,
yet the same observations also exactly describe alpha 0.75 and premultiplied
artwork `F-32`. No source-only rule can distinguish those worlds without another
assumption. Passing these folds is not a guarantee of true opacity or no artifacts.

Individually better profiles can also worsen the composed result. The current
unclipped renderer uses `query_fit + original_source - held_source_fit`.
Its error is query-fit error minus held-fit error, plus retained source grain.
Improving only one fit can break accidental cancellation. Separate controls
exercise this directly, including source anchors, independent noise and repeated
contexts. A genuine source-pair cross-validation of local hypotheses must exclude
the target context blocks at both canonical texels before either local fit.

## Evaluation Plan

The completed source study must bind the original observations, conditioning
model, selected texels, archived inputs and diagnostic producers. The candidate
must replay the raw V17 stage and then independently recompute its filtering
decision before evaluation, rather than trusting stored acceptance booleans.
All twelve clean/grain fits must be frozen before any candidate midpoint truth
or quality metrics are accessed.

Run the unchanged full six-scene clean/grain regression pack and compare with
both the fixed upstream baseline and accepted V16. New supported errors, lost
support or amplification of existing errors fail independently per scene.
Lower aggregate error does not authorize promotion. Preserve complete reports
and original/current videos even if the candidate is rejected. Red unknown
regions remain explicit and are not counted as successes.

The case results and rejection below follow this frozen protocol. Passing unit
tests or a source-only prediction rule did not imply native visual acceptance.

## Preflight Controls

Independent source-pair controls verify the actual unclipped restoration
identity. A donor fit can lower its training SSE from 50 to zero and its held
source error from five codes to zero while worsening paired output error from
zero to five codes. Exact source anchors remain a vacuous test of fit accuracy:
the wrong query and held-source model cancel there by construction.

The numerical review also found a reporting bug in the new diagnostic before
native extraction: four distinct backgrounds separated by `2**-28` yielded an
arbitrary alpha near 0.305 rather than the analytic optimum 0.625. Such designs
now report numerical abstention at the existing solver's `1e-18` normalized
curvature cutoff. Formal context count and numerical resolution are separate.
The strict comparison allowance includes code-level prediction roundoff and
training convex-gap displacement propagated through held-context leverage.
It is a numerical allowance, not interval-certified arithmetic or noise confidence.

Independent tests cover genuinely fractional and opaque art, repeated contexts,
invisible sources, background-correlated grain, nearconstant backgrounds, and
long-double analytic full/held GLS comparisons. No source quality result was
used to set a scene-specific threshold or to choose these cases.

## Source Census

The complete source-only study finished in 109.994 seconds. It verified 294
original source hashes and 108,417 visible observations for all 5,373 V17-selected
texels, evaluating 27,163 exact-background context holdouts. No midpoint truth,
output error maps or error-selected coordinates were read. Of those texels, 756
had only two exact contexts, producing 1,512 rank-loss folds. Repeated views did
not supply the missing background contrast.

The prospective rule retains 670 raw recoveries:

| Grain Scene | Raw V17 Recoveries | Retained By Source Rule |
| --- | ---: | ---: |
| Entry | 2,078 | 217 |
| Platform | 271 | 35 |
| Desk | 1,056 | 183 |
| Coast | 977 | 213 |
| Forest scout | 62 | 2 |
| Courtyard lift | 929 | 20 |
| Total | 5,373 | 670 |

These are canonical texels, not output-error occurrences or quality improvements.
An early prose total of 770 was a manual addition error, corrected by summing the
unchanged per-case source reports. No diagnostic decisions or candidate arrays
were changed by this correction.
Exact grouping uses the fixture's supplied clean backgrounds; estimated noisy
real-anime plates do not automatically satisfy that prerequisite.

Study report: `work/regression/v18-diagnostics/source-contexts-v1/report.json`,
SHA256 `255615b118132688013926adf9fd8b1ccd41b2757afe7ce9dad9d03ee48c67e8`.
Diagnostic helper SHA256:
`dec18b383db736581c69c3e024def2405d73b58b48db4ff5f4c2d209342984d8`.
Extraction probe SHA256:
`28033e0a1f9b90e8f1c3cf3030caaa6d18025e8f25fe3cb079aa5aeccd6349cf`.
Per-drawing original/background/corrected sequences, full fold diagnostics,
decision arrays and bindings are preserved below that directory.

## Implementation Verification

The optional adapter is `probes/regression_context_stage.py`, enabled through
`--profile-context-study` together with `--profile-recovery`. The default path,
upstream fit cache identity, corpus and regression gates are unchanged. Raw V17
outputs are copied before filtering and replayed with the unchanged V17 adapter.
The final filter independently reconstructs every selected original B/I,
visibility and conditioned value from all 49 original source observations before
recomputing the context decisions. Failed decisions restore P, alpha and state
exactly; every support/count/information array remains unchanged.

The full unit suite passed **1,650 tests in 62.218 seconds**:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Log: `work/regression/v18-diagnostics/unit-tests.log`. Focused mutation tests
reject changed output bytes, changed decisions, missing provenance, inconsistent
clean declarations and changed source sequences. A failing context replay stops
before any query artwork is accessed. The source-only preflight and full native
candidate run are separate from these unit-test results.

The real-archive preflight passed on entry-clean, coast-grain and
courtyard-lift-grain in 104.644 seconds. It copied case files rather than hardlinking them,
verified archive/replay and independent byte preservation, checked 147 distinct
original source hashes and rehashed all 2,420 bound original/cache/producer files
unchanged. No query rendering was performed. Report:
`work/regression/v18-diagnostics/context-stage-preflight-v1/report.json`, SHA256
`c349c360e3f15a7c392922c39ddc1fc722b9a39949bf3f5127ef9ef5522b1238`.

## Native Trial

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/run_regression.py \
  --out work/regression/runs/v18-context-filter-v1 \
  --reference work/regression/runs/v16-context-v2-gates/review \
  --profile-recovery \
  --profile-context-study work/regression/v18-diagnostics/source-contexts-v1
```

Log: `work/regression/v18-diagnostics/native-run.log`. All twelve case reports,
72 videos and final native cross-file verification are complete. The process
was reaped with exit 1 after publishing the completed report, intentionally
rejecting coast-grain, courtyard-lift-grain and entry-grain. This is a completed
regression failure, not a partial render or failed source replay.

## Native Case Results

**Rejected. Keep V16 as the default and previous-accepted reference.**
The counts below are supported pixel-frame occurrences above four maximum-channel
code values, not counts of distinct visible artifacts. Every scene is tested
against accepted V16 and the permanent upstream baseline independently.

| Grain Scene | V16 Bad | V18 Bad | Newly Bad | Amplified | Resolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Entry | 1,034 | 1,082 | 55 | 1 | 7 |
| Platform | 31 | 31 | 0 | 0 | 0 |
| Desk | 39 | 22 | 0 | 0 | 17 |
| Coast | 631 | 533 | 11 | 1 | 109 |
| Forest scout | 0 | 0 | 0 | 0 | 0 |
| Courtyard lift | 348 | 344 | 1 | 0 | 5 |
| Total | 2,083 | 2,012 | 67 | 2 | 138 |

All six clean cases retain zero supported errors above the threshold. No case
gains or loses support relative to V16. In particular, the grain platform's
27,050,824 unknown occurrences remain unresolved. The two retained forest
recoveries do not change its already-zero threshold count; that is not a claim
that its floating-point output is unchanged.

The filter reduces V17's new-error count from 442 to 67, but also discards many
of its useful changes. Entry still worsens overall. This result rejects the
predeclared rule; it does not authorize changing its threshold, enabling it only
for desk, or relabeling unknown output as successful. Existing large errors,
including entry's 129.610-code maximum, remain.

The largest increase over V16 is entry output 97 at screen `(467,673)`:
0.257858 -> 24.637802 codes. The native RGB8 crop shows a narrow brighter
disturbance along the coat outline below the foreground rail. Coast's largest
increase is 0.318970 -> 4.412659 at output 7, screen `(524,732)`. These are
post-freeze, quality-selected diagnostics, not independent validation examples.

## Independent Verification

The independent audit recounted all 3,010,867,200 query-pixel occurrences across
1,452 frames and verified 7,081 bound files unchanged. All 670 retained profiles
equal the raw V17 bytes; all 4,703 rejected profiles restore incoming V16 P,
alpha and state exactly. Support, counts and information remain unchanged.
All six clean canonical arrays and native rendered-frame hashes equal V16.

The independent checker verifies source metadata and hashes; the native adapter
performs direct original-observation reconstruction. The checker does not claim
a second regeneration of every source frame or a decoded-preview pixel match.
Its initial process exited 143 without a Python traceback. The preserved resume
recomputed every case, matched existing partial reports exactly and completed
with exit 0. The cause of that initial signal is not established.

- Native report: `work/regression/runs/v18-context-filter-v1/review/report.json`,
  SHA256 `020ee3aa115b9fc70de95c6e8847bdb49df89141f10a6e3aced66f491ee718c7`.
- Global freeze: `work/regression/runs/v18-context-filter-v1/all-fits-frozen.json`,
  SHA256 `528c3a17f2e143d2056d8a4bc1c36eafd56688c691340d5a5d850c3591f4d166`.
- Independent report: `work/regression/v18-diagnostics/independent-v1/report.json`,
  SHA256 `5c860b853bf40950a4f7c0e189ff98f081ab1a1432edd602ea08e892e4df8fad`.

## Review Videos

- [Six grain scenes, original versus V18](work/regression/runs/v18-context-filter-v1/reels/grain-six-comparison-preview.mp4)
- [Six clean scenes, original versus V18](work/regression/runs/v18-context-filter-v1/reels/clean-six-comparison-preview.mp4)
- [Reel assembly and full-frame verification](work/regression/runs/v18-context-filter-v1/reels/report.json)

Each reel contains 726 frames at exactly 60 fps, 12.1 seconds, 3840x1128. Scene
order is entry, platform, desk, coast, forest scout, courtyard lift. The left
side is the held original; the right side is this V18 trial, not an older
treatment. Red marks unresolved support. The trial is rejected despite the
video export passing its checks.

The assembly uses stream-copy concatenation of all current case previews.
Every decoded frame and rational timestamp matches its case preview. These
are compatible lossy YUV420 viewing copies, not lossless source archives.
Per-case RGB8 masters remain available. The assembly process exited 0 and was
reaped. Report SHA256:
`f13dfb9dd30d198ba1513d60468f6bc20a2cdfe64512fdd924c0cfd8ee5dc4d7`.

```sh
OPENBLAS_NUM_THREADS=1 ./py work/regression/v17-diagnostics/build_reels.py \
  --run work/regression/runs/v18-context-filter-v1
```

This wrapper reuses the preserved, hash-checked generic assembler; it does not
substitute V17 output. It requires a fresh `reels` directory, so preserve this
completed assembly rather than rerunning the command in place.

## Visual Inspection

`work/regression/v18-diagnostics/visual-review-v2` contains exact 192x192 RGB8
crops for each grain case's largest increase, largest decrease and largest
remaining error, selected from all 121 full error maps. The 54 unmodified crops
and separate nearest-neighbor enlarged panels bind 18 decoded masters. Original
crops use the held source frame, not unavailable intermediate source artwork.
Earlier V16 columns are private diagnostics only; the review reels above show
original/V18 exclusively.

Inspection confirms that remaining tree/mortar and outline defects are not
solved. A large numerical decrease does not necessarily repair its pixel: the
entry best-decrease example still has a 74.347313-code error. Unknown red areas
remain separate from supported errors. This is selective visual diagnosis plus
full-map numerical verification, not a claim that every video frame was manually
watched or judged artifact-free.

The first visual process also exited 143; its completed partial files remain
in `visual-review-v1`, with the interruption recorded. A fresh run of the
unchanged helper completed all six cases in `visual-review-v2`, exited 0 and
was reaped. Completed report SHA256:
`e2b664fe0e27066f064983c0f2f13cb7682e7d0be51372ef200733fe7683b838`.

All required native, verification and packaging sessions are finished. No
candidate producer, old source array, accepted output or frozen baseline was
changed after the V18 global freeze.

## Next Diagnostic

The source-context test is insufficient for the paired residual renderer.
The next bounded experiment is specified in
`work/regression/v18-diagnostics/paired-source-next-protocol.md`, written before
inspecting V18 quality. It compares all four opaque/free query-donor hypotheses
on same-art original-source pairs after a joint target-context exclusion. It
does not pick a winner from its own evaluation scores or modify native output.

The stronger version must also exclude held source IDs from nuisance-conditioning
donor values and use matched two-path null controls. Missing excitation or
controls means unavailable evidence, not certified opacity. Its local fits are
not a refit of the complete spatial pipeline. Adjacent original-frame movement
differs from midpoint movement, and redraw transitions lack comparable held-art
source truth. These limits must remain explicit.

Paired costs are not generally submodular: their interaction is
`-2 * delta_query.T @ W @ delta_donor`, whose sign can vary. Do not insert them
into the existing opacity graph and assume its exact-cut guarantee still holds.
The eight executable paired controls are already included in the passing suite;
the proposed native source-pair study has not been implemented or evaluated.
