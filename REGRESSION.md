# Standing Scene Regression Pack

Every candidate change is evaluated on **six distinct scenes**, not on a
rotating showcase or on whichever scene was just edited. Each scene has clean
and grainy input versions, making twelve required cases:

1. Entry: original wizard/trees/masonry/offscreen-entry control.
2. Platform: commuter, translucent umbrella and horizontal pan.
3. Desk: diagonal motion, fan cage/blade redraws and independent BGR grain.
4. Coast: small flag-carrying character, fine details and colored grain.
5. Forest scout: reverse horizontal motion through dense foliage.
6. Courtyard lift: predominantly vertical movement across masonry courses.

All are native-HD controlled fixtures. Backgrounds, visibility, drawing IDs,
canonical canvases and integer transforms are still supplied. Passing this pack
does not establish automatic decomposition of real anime. Every scene is now a
standing regression case; do not call repeatedly inspected scenes unseen tests.
Keep this set stable while comparing candidates. Periodically adding genuinely
new, policy-frozen scenes is still necessary to assess broader generalization;
a repeatedly inspected regression pack alone cannot establish it.

## Run Every Candidate

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.run_composite_identity_trial \
  --out work/regression/runs/NEXT-UNIQUE-IDENTITY-NAME --workers 1
```

This freezes the candidate and all twelve cases, runs independent full-frame
error/support checks, and exports original/current videos for every case.
No scene-subset option is provided. Use a new output name for each candidate,
and bind the previous accepted candidate's audit as the reference. Rejected
trials remain archived for diagnostics, but do not replace that reference. The first
pack was bootstrapped without a reference; subsequent comparisons should retain
both the previous candidate and the fixed upstream base.

The command above reproduces accepted V26 held-composite identity support.
Its fixed defaults require independently accepted V25, preserve its RGB and
check the permanent baseline with exact zero error on every addition. Source
preflight, all twelve native cases, independent RGB/map/reel review and decoding
of all72 exports pass. Its5686274 grain additions are original-anchor support
corrections only, with zero intermediate additions and unchanged full native RGB.
Current unknowns are4134 clean/25300792 grain;2083 prior supported grain errors
remain. See `RESEARCH_V26.md` for receipts and current video links. Subsequent
candidates must inherit V26, not reset to this reproduction command's V25 input.
`PAUSE_2026-09-12.md` preserves the
historical overnight checkpoint.
Coordinate active runs through `coms.md`. The older general
`probes/run_regression.py` supports `--reference` but does not implement V21
bucket inheritance; it will lose accepted clean coverage unless extended.
Do not lower the reference to bypass a gate.

The reference must have the same corpus, original source fingerprints and query
clock/geometry. Each scene has its own regression result. New errors on shared
support, errors on newly claimed support and lost support are reported separately.
Amplification of an already-bad shared pixel also fails, using a fixed 0.0001-code
arithmetic allowance. Both the permanent baseline and previous-candidate
comparisons must pass independently. Failures preserve completed reports and
videos, then return a nonzero command status.
An improvement elsewhere cannot cancel a failed scene. Remaining old errors and
unknown regions remain explicit even when a candidate introduces no regressions.
The current error gate is four code values on a 0..255 scale, with maximum errors
also reported. Passing that gate is not a pixel-perfect or perceptual guarantee.

`work/regression/baseline-v1.json` preserves the first upstream RGBA baseline for
the entire pack. It is not replaced after each run. `--baseline` is available
only to explicitly start a different pack/version; do not use it to reset a bad
candidate's comparisons. Every run requires a fresh output directory.

## Cache Rules

Expensive upstream fits may be reused only when original source pixels,
backgrounds, visibility, geometry, numerical settings and fit-producer hashes
are identical. A rendering-only change does not need to repeat unchanged inverse
solves, but all twelve candidates are rendered and scored again. Changing a fit
kernel invalidates its cache. Corrupt cache artifacts fail verification.

The first pack can import the six exact matching v15 platform/desk/coast fits.
The other six cases are fitted from their original inputs. Such imports are
recorded as same-scene cache reuse, never described as fresh recomputation.
Completion manifests are published atomically to avoid partially written files
being mistaken for completed fits. No earlier frozen v15 producer is edited.
Cache reuse currently assumes the same native dependency environment; Python
package or native-library upgrades require a new cache directory and an explicit
compatibility check. Dependency-version fingerprinting is not implemented yet.

## Candidate History

The v16 candidate adds exact contextual composite support only for explicitly
clean inputs whose source calibration independently measures zero noise. It
requires multiple same-art observations with bit-identical B and I, and an
exactly matching query B. It does not infer or modify alpha, blend poses, or
apply a tolerance to grain. Query and held-source compositions are each resolved
before source residual readdition. Noisy cases deliberately remain unchanged.

This is one limited correction to support semantics, not a solution for all
remaining tree/brick artifacts. Native results and limitations are recorded in
`RESEARCH_V16.md`. The full twelve-case pack has completed twice, including the
cache/previous-candidate path under the strengthened regression policy.

The completed V17 `--profile-recovery` trial is **not promoted**. It reduces
some grain errors but introduces new ones in four scenes. Keep the command above
without that optional flag. V16 was the accepted reference at that stage.
Trial videos, exact results
and the next source-evidence investigation are in [RESEARCH_V17.md](RESEARCH_V17.md).

The V18 source-context filter is also **not promoted**: it retains 670 of the
5,373 raw V17 proposals, but introduces 67 new error occurrences and amplifies
two. It is opt-in through `--profile-context-study` together with
`--profile-recovery` in the older general runner; neither is an accepted default.
The prospective rule, source controls, twelve-case results and subsequent
verification are recorded in [RESEARCH_V18.md](RESEARCH_V18.md).

V19 is a diagnostic-only paired-source study, not a candidate or a replacement
reference. All twelve cases and 59,904 fixed witnesses completed; independent
replays and the explicitly disclosed late helper bindings are tracked in
[RESEARCH_V19.md](RESEARCH_V19.md). Local fit improvement does not establish
recomposed improvement, and grain controls still produce misleading score gains.
No V19 videos exist because no output was changed. V16 remained accepted then.

V20 adds analytic joint-contrast bounds and a conditional rendered-change
checker, not a native candidate. Its 18 controls and independent arithmetic
replay are recorded in [RESEARCH_V20.md](RESEARCH_V20.md). Supplied noise bounds
are not inferred grain confidence, and the analytic source+D wrapper is not
bit-identical to native composition. No V20 render or video replaces V16.

V21 is an earlier accepted exact-clean support extension, not a grain fix. It allows
separate repeated bit-exact background/image contexts at a texel while keeping
every V16-supported output unchanged. Its dedicated all-twelve runner reuses
V16's verified coefficient archives without modifying them:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.run_bucket_regression \
  --out work/regression/runs/NEXT-UNIQUE-BUCKET-NAME --workers 3
```

The completed trial is `v21-context-buckets-v2`; the earlier v1 startup failure
is preserved. Native and independent reviews pass: 214 additional clean platform
pixel occurrences have exactly zero error, with all prior support/output intact.
Protocol and scope: [RESEARCH_V21.md](RESEARCH_V21.md).

V22 is a rejected grain candidate. Its dedicated runner binds accepted
V21 clean rendering independently from the new source-only coefficient fit:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.run_segment_regression \
  --out work/regression/runs/NEXT-UNIQUE-SEGMENT-NAME --workers 3
```

Its fixed defaults bind V16 coefficients, raw V17 proposals, fresh training-only
noise models and V21 clean support. All twelve source fits freeze before native
quality scoring. The complete v3 run reduces grain bad occurrences from 2,083
to 1,815 but introduces 431 new ones and amplifies 12. Four grain scenes fail;
all twelve native cases and 72 videos are preserved. See
[RESEARCH_V22.md](RESEARCH_V22.md). It does not replace accepted V21.

V23 is the previous accepted conditional clean transparency-component prior.
Its complete native and independent reviews pass: 113,468 additional clean
support occurrences have exactly zero error, reducing clean unknowns to 30,658.
It preserves prior V21 support and all grain, with a separate exact-zero-error
requirement for newly supported clean pixels.
The spatial prior can fail on opaque camouflage; it is not a transparency
certificate. Source evidence and integration status are in
[RESEARCH_V23.md](RESEARCH_V23.md).

V24 is a prior accepted result. Its singleton exact-context extension adds 121 exactly
correct clean output occurrences (22 source-anchor, 99 intermediate), leaving
30,537 clean unknowns. All grain remains unchanged at 2,083 bad occurrences and
30,987,066 unknowns. All native and independent gates pass, including a separate
complete decode of the 72 exports. See [RESEARCH_V24.md](RESEARCH_V24.md).

V25 is a prior accepted result after full native and independent map/video/reel review.
Its conditional opaque-component prior adds26,403 exact clean intermediate
occurrences (coast4,940, desk4, platform21,459), leaving4,134 clean unknowns.
All earlier supported RGB/support, canonical arrays, source anchors and grain
remain unchanged. The material-continuity assumption can fail on camouflage;
it is not identified opacity or a general-anime guarantee. See [RESEARCH_V25.md](RESEARCH_V25.md).

## Review Reels

The accepted V26 pack has two original/current reels, in the scene order
listed above. Each contains 726 frames at 60fps (12.1 seconds). Red denotes
unresolved support, not source artwork.

- [All six grain scenes](work/regression/runs/v26-composite-identity-v1/reels/grain-six-comparison-preview.mp4)
- [All six clean scenes](work/regression/runs/v26-composite-identity-v1/reels/clean-six-comparison-preview.mp4)
- [Independent map and reel verification](work/regression/v26-diagnostics/independent-v1/report.json)
- [Complete 72-video decode verification](work/regression/v26-diagnostics/independent-v1/all-exports/report.json)

They are stream-copy concatenations of the current per-scene viewing previews,
not comparisons against earlier treatments. The case directories also contain
individual full-HD original and result videos and lossless RGB8 masters.
All twelve segments were checked against this run's freshly decoded previews.
V26 corrects grain support at original anchors only; its full native RGB is
unchanged from V25 and its clean reel is byte-identical. These current links
do not imply an interpolation improvement or an artifact-free result.
