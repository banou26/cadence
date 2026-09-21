# V22: Joint Screen-Time Segment Fit

This native candidate is rejected. The full twelve-case native audit completed
at `work/regression/runs/v22-joint-segments-v3/review`, including all 72 videos
and final file verification. Actual source-stage replay and byte-equivalence
checks passed before launching the audit. Four grain scenes regress, despite
a lower aggregate error count. Independent full-map recount and review exports
are also complete and confirm rejection. The earlier adapter failures and source-only runs below remain
preserved separately.
The completed V21 native pack adds 214 exact clean platform support occurrences
without regressions; its independent review also passes.
V22 will inherit that clean rendering exactly and compare
against V21, V16 and the permanent baseline. The frozen numerical/source policy
is [segment_trial_protocol.md](probes/segment_trial_protocol.md).

The new fit jointly weights original observations at the same screen location,
retaining cross-time noise correlations. Each raw source-selected V17 texel
can move only between its V16 and archived V17 coefficients. Other artwork stays
fixed. This is a conditional trial with a restricted prior, not a new claim of
identifiable alpha or guaranteed output improvement.

The affected-source footprint is 101,190 unique screen locations across the six
grain scenes, with 108,417 active source rows and at most four selected variables
at one screen location. All inactive covered source rows at those locations
remain in the objective. Sparse compilation is therefore practical without
building a dense whole-image matrix or dropping original equations.

Completed source-only covariance study:
`work/regression/source-diagnostics/screen-noise-validation-v1`. Fresh mean/C
use only 16,384 training paths per case, with 2,048 spatially disjoint validation
paths. Full temporal weighting improves null prediction in five grain cases but
worsens desk slightly. The prospective trial retains the same fixed covariance
rule for every scene; it does not tune a desk-specific exception.

Implemented pieces include the source-only extractor, full-row sparse quadratic,
numerical box solve and endpoint-safe coefficient storage. Independent reviews
and focused controls cover crop/identity handling, retained inactive rows,
Schur conditioning, sparse duplicate sums, physical controls and subnormal
endpoint preservation. Numerical convergence does not establish image quality.

The all-twelve source fitter and native auditor are implemented. Source/noise
compatibility checks pass on all twelve actual archives: 81 noise input/output
bindings, all 5,373 grain selections and no clean selections. The actual default
solver benchmark reaches numerical gap 1.99e-10 against the required 1e-7,
without changing its policy. Inputs, sparse quadratic, solution and stored
candidate coefficients are replayed before any native query truth access.

The full unit suite passed 1,921 tests in 142.338 seconds after integrating
V21 clean-support inheritance. That integration adds separate negative controls
for losing accepted support or emitting the wrong clean color. An independent
final review found no launch blockers; all 37 runner/auditor controls pass.
The actual accepted-context loader verified twelve fits and 5,313 bindings in
127.667 seconds. Results, videos, gate decisions and remaining defects will be
recorded here after the full frozen trial, not inferred from the smaller source
controls.

## Preserved Startup Failure

`work/regression/runs/v22-joint-segments-v1` failed before any source packet,
candidate coefficients or output scoring. Native fixture observations use the
existing `InverseObservation` wrapper, while the new extractor incorrectly
required an existing `CompositeObservation` instance. Actual entry-source hashes
are identical before and after the established `SceneStream` normalization;
the input pixels had not changed.

The extractor now performs that same wrapper normalization before validating
identity and the unchanged original fingerprint. Two regression controls cover
byte-identical packets from alternate wrappers and all 49 actual fixture sources.
All 55 extractor/fit/runner/auditor controls pass in 5.721 seconds. The v1 design
and producer snapshots remain intact. No source selection, numerical policy,
noise model, acceptance gate or output-dependent threshold changed. The retry
must use a fresh `v22-joint-segments-v2` directory.

The retry started after independent patch review, 18 independent helper controls
and all twelve native first-original fingerprint/identity preflights passed.
That preflight is preserved at
`work/regression/source-diagnostics/segment-native-facade-preflight-v1/report.json`.
The post-fix `unittest discover -s eval -q` run passed 1,920 tests in 158.817
seconds. This is the observed count for that discovery run, not an inference
from earlier counts while new diagnostic tests were being developed.

## V2 Source Fits And Pre-Render Stop

All twelve source candidates froze successfully in 334.502 seconds. All 5,373
grain variables satisfy the fixed numerical gap of 1e-7; the largest gap is
3.52644e-8. There are 2,948 unit weights, 2,425 interior weights and no zero
weights. Clean selections remain empty. These numbers establish solver
completion, not native quality.

Before the native workers launched, review found that the separate accepted
bucket verifier also forwarded raw fixture wrappers into a strict
`CompositeObservation` API. The parent process was intentionally terminated
while verifying the audit inputs (exit 143); no `review` directory, query score
or video was produced. The v2 source-fit marker and every producer snapshot are
preserved. The new auditor will use the same existing normalization there,
with real-fixture controls and all-twelve source/packet/quadratic/solver/bucket
replays before the v3 retry. This does not alter the coefficients' objective,
selection, numerical settings, clean evidence or native acceptance gates.

The second adapter correction and its independent review pass. Its real-wrapper
test exercises all 49 originals in each of six small fixture families and checks
raw/normalized fingerprints. All 20 auditor tests pass; the full unit suite
passes 1,932 tests in 140.422 seconds. The complete HD source-stage replay is
running at `work/regression/v22-diagnostics/source-adapter-preflight-v2`, with
composition and restore calls forbidden. It checks all twelve source packets,
quadratics, solutions, stored coefficients, V21 buckets and V16 contexts.
Historical v2 snapshots remain enforced; exactly the two live auditor/test
adapter files are explicitly allowed to differ for this diagnostic only.

Fresh fitting was launched in parallel:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.run_segment_regression \
  --out work/regression/runs/v22-joint-segments-v3 --workers 3 --fit-only
```

Before native rendering, require the preflight to pass and independently compare
all v3 source/numerical evidence with v2. Then use the normal full twelve-case
auditor with videos; no quality scoring has preceded the prospective fit rules.

Both requirements are now met. The all-twelve HD preflight completed with exit
0 in 517.534 seconds: 588 originals, all 5,373 fitted variables and all three
source-replay stages pass. No query/render was called. Report SHA256:
`884c8e247546f0f87c140e70bc1603ad1f42f1a62b7a92f4dd447fa3ecce2605`.
The preflight marker hash was independently captured before case completion
and remained unchanged, supplementing its underlying input closure checks.

V3 fresh fitting completed with exit 0 in 375.095 seconds. The separate
`work/regression/v22-diagnostics/compare_adapter_retries.py` check verified all
twelve fit JSONs and every source/numerical/candidate artifact byte-for-byte
against v2, with 1,796 file bindings and exactly the two adapter producer changes.
Its report `v2-v3-source-equivalence.json` has SHA256
`fa7133c9798f642279fa028d6291150b0d19943fd439618235a1744e0d27fc2f`.

The complete native audit used:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.audit_segment_regression \
  --run work/regression/runs/v22-joint-segments-v3 \
  --out work/regression/runs/v22-joint-segments-v3/review --workers 3 --video
```

### Complete Native Outcomes

All twelve case reports, 72 videos and final input/output verification completed
in 1,525.982 seconds. The process exited 1 after writing the complete report,
as required for detected regressions. Report SHA256:
`1e12eaa3bed5f197dea23be8eb5175a4429ed7d5e1dcce004fabe77991e2e73b`.

Grain bad occurrences total 1,815 versus accepted V21's 2,083: 699 resolved,
431 newly bad and 12 already-bad amplified. Unknown grain support stays
30,987,066 occurrences. Every clean output and support mask remains exactly V21,
including its 214 added exact platform occurrences and 144,126 total unknowns.

Coast grain changes 631 supported bad occurrences to 259: 391 resolved, 19
newly bad and two previously bad amplified. Courtyard grain changes 348 to
168: 185 resolved, five newly bad and one amplified. Both fail the unchanged
per-case gates. Desk grain changes 39 to three, resolving 36 without new or
amplified errors. Entry grain worsens from 1,034 to 1,361: 76 resolved, 403 newly
bad and nine amplified. Forest grain retains zero errors above the standing
threshold and full support. Platform grain changes 31 to 24, with 11 resolved
and four new errors. Coast, courtyard, entry and platform fail the unchanged
gates. These cases preserve support exactly. No scene-specific treatment will
be selected from these outcomes. Accepted V21 remains unchanged.

Fresh partial review: `review/coast-grain/comparison-preview.mp4` under the v3
run. Original is left, this trial is right, and red marks unresolved support.
Native frame inspection still shows thin edge defects; full-frame viewing can
hide these.

### Independent Review And Videos

`work/regression/v22-diagnostics/independent-v1` completed in 272.886 seconds
(exit 0) and independently confirms every reported V21/V16 comparison from
1,452 full maps, with 8,383 file bindings unchanged. Its report SHA256 is
`3654ba3aa0b7a0dfa70afb946ba95c352182eaf930413cc4e8e994ed6775eaa5`.
Exit 0 here means the audit agrees with the rejected result, not acceptance.

Fresh original/current reels, each 726 decoded frames at exact 60 Hz:

- [Grain six-scene comparison](work/regression/runs/v22-joint-segments-v3/reels/grain-six-comparison-preview.mp4)
- [Clean six-scene comparison](work/regression/runs/v22-joint-segments-v3/reels/clean-six-comparison-preview.mp4)
- [Strongest adverse change](work/regression/v22-diagnostics/independent-v1/crop-worse/comparison-preview.mp4)
- [Strongest error reduction, still incorrect](work/regression/v22-diagnostics/independent-v1/crop-better/comparison-preview.mp4)

The adverse event is entry frame 71 at screen (222,584), on a thin sleeve
outline: error rises from 0.115173 to 27.913757. The strongest reduction is
entry frame 64 at (148,231), a tree tip with remaining bright flecks: 111.477119
falls to 37.461555, still bad. Both reviewers inspected decoded native crop
frames. Crops use only original/new-trial video pixels, not an older treatment.

Grain reel SHA256:
`cd022913236a6d67a3d8d0dcff2cfc11689122376a5fba9768382b134aaae0b0`.
The newly rendered clean reel is byte-identical to accepted V21, SHA256
`df1c7ccaae95aa844dcea6a91fd069c587ccaff08167ee0a941bab85e01e3a23`.

### Separate Spatial Noise Diagnostic

`work/regression/source-diagnostics/spatial-noise-validation-v1/README.md`
records all twelve original-source cases, with guarded train/validation patches
and fixed radii 1, 4 and 16. Four immediately observed null neighbors reduce
equal-case leave-one prediction MSE from 1.290257 (matched temporal model) to
0.818232. When those neighbors share the hidden target times, MSE instead rises
to 1.404140. Wrong-location donors and larger radii also fail to help.

The favorable complete four-neighbor configuration is not available beneath
these native canonical canvases. Null certification is exterior to the entire
canvas, not the unknown silhouette. This is evidence of local correlation,
not a deployable solution for covered interiors. No covariance or native policy
was changed based on it. Report SHA256:
`c590511b6ca2d1f058999ed1731b250c146fa1bb8e638a7e6a9abf997aba1ed2`.

A complete source-only availability census confirms that limitation on the
actual frozen V22 population: of 5,373 selected texels and 108,417 visible
original occurrences, radius 1 supplies any certified donor to only three
texels / 40 occurrences; radius 4 to ten / 142; radius 16 to 47 / 769. Every
eligible occurrence has exactly one donor, never two through four. This census
does not use fitted weights, rendered maps or error coordinates. Report:
`work/regression/source-diagnostics/spatial-donor-availability-v1/results/report.json`,
SHA256 `a8db0b11c50e56021edff03f8a673cd24498bae408b9ae8a8ab11f1b52fb5b37`.

## Separate Clean Census

The completed source/context-only follow-up is
`work/regression/source-diagnostics/clean-support-census-v1/README.md`.
All 294 original hashes and six accepted support totals agree. Of 144,126
remaining clean occurrences, 143,953 are observed texels requested over a
background absent from their source observations; 28 more were never observed.
The small exact-transfer opportunities and ideal interval calculations are
separate from native error guarantees. This diagnostic neither changes the V22
candidate nor supplies output-error coordinates to its source fit.
