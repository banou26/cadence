# V16: Standing Six-Scene Regression Pack

## Request And Frozen Protocol

The owner clarified that "try other scenes" means a permanent set of five or
six scenes, with every candidate retried on every scene. This version establishes
six distinct native-HD fixture scenes, each with clean and grain input variants.
The reproducible entry point and comparison rules are in [REGRESSION.md](REGRESSION.md).

The fixed cases are entry, platform, desk, coast, forest-scout and courtyard-lift.
All twelve are mandatory. All use 49 source frames at 24fps and 121 output samples
at 60fps, including the two-second endpoint. Forest-scout introduces reverse
horizontal motion and foliage; courtyard-lift introduces vertical motion and
masonry. These are controlled fixtures, not real-anime automatic decomposition.
Clean backgrounds, visibility, drawing IDs, finite canvases and integer geometry
are still supplied. No layer masks, alpha or query artwork are exposed to fitting.

All source fits and candidate evidence are frozen before any query truth is
scored. The original RGBA policy is a permanent baseline, and later runs can also
compare with a previous candidate. New errors on common support, errors on newly
claimed support and lost support are separate per-case regression failures.
Previously existing errors and unresolved support are not hidden by a
"no regressions" outcome. Every run exports original-versus-current video.

## Candidate: Exact Clean Context

An unknown RGBA decomposition need not imply an unknown composite RGB value.
When multiple visible observations of one drawing have identical background and
identical composite RGB, the composite can be reused at a query with exactly the
same background. This candidate supports that specific query without inventing
an alpha value or modifying the recovered drawing arrays.

This requires an explicit clean-input contract plus independent zero-covariance
source calibration. All source observations must agree, at least two must be
visible, and float32 BGR values must match bit for bit. Grain cases abstain;
stationary grain and approximate background equality do not authorize reuse.
Query and held-source compositions are resolved independently before restoring
the held source residual. Existing supported RGB values remain untouched.

This is deliberately narrower than solving the remaining tree/brick artifacts.
It does not solve grain uncertainty, missing observations, background changes,
subpixel sampling or automatic layer tracking. Clean-input calibration is not a
general proof that arbitrary video has no noise.

## Cache And Integrity

Fits are bound to source fingerprints, canvas/scene identity, numerical settings
and upstream producer hashes. Renderer-only changes may reuse unchanged inverse
fits, but still rerender and evaluate every case. V15's exact matching
platform/desk/coast fits may be imported with complete provenance. New scenes and
entry are otherwise fitted from their own originals. The source-only platform
preflight happened before query scoring; it caught a JSON list-versus-Python
tuple cache-settings comparison bug, now covered by cache tests.

Incomplete cache directories are preserved under an explicit incomplete name
and retried under a per-fingerprint process lock. Completed corrupt caches fail.
The permanent baseline is atomically published without overwriting an existing
baseline. Producer snapshots, arrays, imported dependencies and all twelve
per-case manifests are checked at global freeze and again by the auditor.
Native library versions are not yet part of the cache identity; reuse assumes
the same dependency environment.

## Native Evaluation

The first full run, `work/regression/runs/v16-context-v1`, finished successfully.
All twelve fits froze before query scoring. All twelve audits completed with no
new errors above four codes, no errors on newly supported pixels, and no support
loss against the permanent upstream baseline. This is not artifact-free output.

Counts below are pixel occurrences across all 121 full-HD output samples, not
unique texels. Maximum error is measured only where the combined query/held
composition is supported. Red video annotations identify unresolved support.

| Case | Baseline unknown | Current unknown | Supported errors >4 | Maximum error |
| --- | ---: | ---: | ---: | ---: |
| Entry clean | 0 | 0 | 0 | 0.000214 |
| Entry grain | 0 | 0 | 1,034 | 129.610046 |
| Platform clean | 27,050,824 | 106,641 | 0 | 0.000061 |
| Platform grain | 27,050,824 | 27,050,824 | 31 | 34.317947 |
| Desk clean | 1,304,498 | 6,188 | 0 | 0.000061 |
| Desk grain | 1,304,498 | 1,304,498 | 39 | 11.863091 |
| Coast clean | 2,630,487 | 31,175 | 0 | 0.000275 |
| Coast grain | 2,630,487 | 2,630,487 | 631 | 50.494171 |
| Forest scout clean | 0 | 0 | 0 | 0.000031 |
| Forest scout grain | 0 | 0 | 0 | 1.530106 |
| Courtyard lift clean | 1,257 | 336 | 0 | 0.000046 |
| Courtyard lift grain | 1,257 | 1,257 | 348 | 14.645813 |

The clean platform support gain is 99.606% of its previous unknown occurrences;
desk is 99.526%, coast 98.815%, and courtyard 73.270%. The grainy platform's large
unsupported region is unchanged. Hypothetical errors inside unknown regions
are separately recorded in each report; they are not counted as successful
output merely because the renderer abstains there.

Five fits were imported from the exact same v15 cases. Platform-clean reused the
fresh source-only preflight cache; its ten canonical array fields independently
matched v15 byte for byte. The other six fits were newly computed for this pack.
Independent comparison of platform/desk/coast grain against v15 verified all
363 current RGB frames and 363 support masks, 30 canonical fields, 147 original
source fingerprints and their error/coverage totals exactly. The new contextual
rule applied to zero noisy pixels. Entry's accepted color refinements still
total 655, and its previous 1,034 violations and maximum error are reproduced.

All 588 original observations and their source-anchor checks passed. The 72
original/result/comparison master and preview files passed full decoded-frame
and rational-timestamp checks. RGB8 masters are lossless relative to their
supplied RGB8 pixels; preview MP4s are compatible lossy viewing copies.
The frozen code passed all 1,594 unit tests in 115.184 seconds during fitting.

Per-case videos and machine-readable reports are in
`work/regression/runs/v16-context-v1/review/<scene>-<condition>/`.

## Evaluator Hardening And Replay

After the first complete run, two generic evaluator checks were added:
amplification of an already-bad common-supported pixel must fail (with a
documented 0.0001-code arithmetic allowance), and both the permanent baseline
and optional previous candidate must pass independently. An unchanged bad-pixel
count or a bad reference candidate must not hide a regression. No fitter,
renderer, corpus or noise threshold was changed for this follow-up. Seventeen
focused auditor tests pass, including deliberate amplification and dual-baseline
failure controls.

The second full run, `work/regression/runs/v16-context-v2-gates`, completed with
exit status zero. All twelve cases reused the exact upstream caches, regenerated
source evidence, and rerendered/re-exported all outputs. Every case passed both
the permanent-baseline and previous-candidate comparisons, including the stricter
amplification rule. No support or error-classification changes occurred against
the first candidate. All 1,598 unit tests passed in 115.655 seconds.

Completed second-run bindings:

- All-fits manifest: `df6f0b57fa9f38ba66d0fa953ea9782afbf3786920d186e184703408c9d3df3b`.
- Audit report: `fd49423201071c8d971adf49b9ebee4d1ca9923c31cdffb85c9ce32ee447ca06`.
- Permanent baseline: `035e31509bcf8744402e8c0ebd2b5021edd5275bd9c3e4767a1ad09d3d4c86ba`.

Independent replay verification also completed successfully: all twelve cases,
588 source rows, 1,452 render/support/geometry rows, 1,305 error-detail rows,
588 source-anchor rows and 144 NPZ pairs (1,776 raw NPY members) match. All 72
video pairs are complete-file byte-identical. Fresh decoding of all 72 second-run
videos checked 6,984 frames, their pixels and exact timestamps. Only the auditor
and its test file differ among archived producers. The first suite-design record
has a null baseline hash from bootstrapping; both completed global freezes bind
the same actual permanent baseline. No required jobs remain running.

Report: `work/regression/runs/v16-context-v2-gates/replay-equivalence.json`,
SHA256 `df7cfa2b7d9df3244d0b4a95b5a11846b09f4d5bbac2c29daf8d2759f448fd33`.

## Review Reels

- [Six grain scenes, original versus current](work/regression/runs/v16-context-v2-gates/reels/grain-six-comparison-preview.mp4)
- [Six clean scenes, original versus current](work/regression/runs/v16-context-v2-gates/reels/clean-six-comparison-preview.mp4)

Order: entry, platform, desk, coast, forest-scout, courtyard-lift. Each reel is
3840x1128, 726 frames and 12.1 seconds at exactly 60fps. Assembly uses stream copy
without additional reencoding. Every decoded BGR frame and all five joins match
the ordered preview inputs exactly; source report/file bindings are unchanged.
This is exactness to the existing lossy previews, not to the RGB8 masters.
Verification is in `work/regression/runs/v16-context-v1/reels/report.json`.
The latest-run reels are verified byte-identical copies, not a new encode;
every segment also matches freshly decoded second-run previews. Copy provenance
and hashes are in `work/regression/runs/v16-context-v2-gates/reels/README.md`.

## New Cross-Scene Failure

The new courtyard grain case confirms an overly confident opacity decision on
translucent cloth. At art b / canonical (169,360), alpha changes from 0.735384 in
the original fit to 0.739895 in the conditioned fit, then to 1.0 in occupancy.
Later complexity, color, null and contextual stages leave it unchanged.

There are 18 visible observations, but 17 see exactly the same background.
One source supplies 94.44% of centered background excitation. The opaque model's
extra source SSE is 6.23404, below its 10.50718 allowance, so it is admissible
before the later complexity bonus. Color recovery has no qualified local donor.
The failing intermediate query sees a darker background outside every observed
channel range; fixture-only audit establishes true alpha 0.56 and error 14.645813.

This is a shared distinction to address next: a model can be admissible on noisy
source observations without being reliable on a different query background.
Do not patch the cloth coordinate or lower a threshold only for this scene.
Source-only evidence and the separately labelled oracle diagnostic are recorded
in `work/regression/source-diagnostics/courtyard-lift-grain.md`.
