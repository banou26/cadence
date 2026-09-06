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
OPENBLAS_NUM_THREADS=1 ./py probes/run_regression.py \
  --out work/regression/runs/NEXT-UNIQUE-NAME \
  --reference work/regression/runs/v16-context-v2-gates/review
```

This freezes the candidate and all twelve cases, runs independent full-frame
error/support checks, and exports original/current videos for every case.
No scene-subset option is provided. Use a new output name for each candidate,
and update `--reference` to the previous accepted candidate's audit. Rejected
trials remain archived for diagnostics, but do not replace that reference. The first
pack was bootstrapped without a reference; subsequent comparisons should retain
both the previous candidate and the fixed upstream base.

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

## Current Candidate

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
pointed at accepted V16, without that optional flag. Trial videos, exact results
and the next source-evidence investigation are in [RESEARCH_V17.md](RESEARCH_V17.md).

## Review Reels

The latest completed pack has two original/current reels, in the scene order
listed above. Each contains 726 frames at 60fps (12.1 seconds). Red denotes
unresolved support, not source artwork.

- [All six grain scenes](work/regression/runs/v16-context-v2-gates/reels/grain-six-comparison-preview.mp4)
- [All six clean scenes](work/regression/runs/v16-context-v2-gates/reels/clean-six-comparison-preview.mp4)
- [Assembly and full decoded-frame verification](work/regression/runs/v16-context-v1/reels/report.json)
- [Latest-run equivalence verification](work/regression/runs/v16-context-v2-gates/replay-equivalence.json)

They are stream-copy concatenations of the current per-scene viewing previews,
not comparisons against earlier treatments. The case directories also contain
individual full-HD original and result videos and lossless RGB8 masters.
The latest reels are byte-identical copies of the first assembly: all twelve
segments were verified against the second run's freshly decoded previews.
