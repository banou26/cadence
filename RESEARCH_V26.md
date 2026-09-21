# V26: Exact Held-Composite Identity

Future inheritance: new `probes/accepted_identity_stream.py` supplies guarded
one-case V26 frames and separate source-only candidate packets. Independent
miniature actual V24/V25/V26 clean+grain integration passes, including direct
expected pixel/support calculation, whole-frame occluded anchors, intermediate
visibility, immutable fields, late input/map mutation and final iterator closure.
68 focused plus4 independent controls pass; receipt
`work/regression/source-diagnostics/accepted-identity-stream-independent-review-v1/report.json`
SHA256 `ddabdf7d1a125a688e3b0304037b353067ae7089f3dd5bc83b6ff1ba2f54d2a8`.
The separate all12 loader `probes/accepted_identity_inputs.py` now passes its
guarded actual archive preflight (358.639s, agent74759 exit0/reaped). Receipt
`source-diagnostics/accepted-identity-inputs-readiness-v1/report-v2.json` has SHA256
`2b843459c6b6c028e138669834bfecd4577494aec74cb45eb0af12ceb16fd482`:
all12,15997 bindings,9006 reference bindings and558 producers;7380 inherited
accepted archives in13260 opens/27888 member reads. Source/query/codec calls and
new V26 array decoding remain zero. The whole inherited loader is NOT array-free.
Independent synthetic/code review fc786c9b and actual-receipt recount a0a021a6
pass under `source-diagnostics/accepted-identity-inputs-independent-review-v1`.
No new native candidate is launched by either the adapter or loader.

Status at11:39 UTC: accepted after full native and independent review.
Root20003 completed4534.486s, exit0/reaped, parent302996,
worker347870 and tracker313707 confirmed absent. Output is
`work/regression/runs/v26-composite-identity-v1`; log/session journal are under
`work/regression/v26-diagnostics`. V26 is now the current native reference.
V25 had4,134 clean and30,987,066 grain unknown occurrences, with2,083
already-supported grain errors.

Full accepted metadata and all12 ten-pass original-only preflights passed.
All twelve native cases pass with no regressions or nonexact additions. The
5686274 grain additions are original-anchor support corrections only: coast
402843, courtyard155, desk221113, platform5062163. Every case has zero
intermediate additions. Clean unknowns remain4134; grain unknowns are25300792,
with the previous2083 supported grain errors unchanged. Native report SHA256
`57058ebe3ec49824b1db55f9850e2b6384a421c26bba45efbc383351f5b928dd`.
The unchanged prospectively frozen independent reviewer completed822.894s,
session66134 exit0/reaped, former PIDs645738/645737 absent. All15996 bindings,
1452 full RGB hashes/maps,144 canonical arrays,300 coincident-anchor RGB hashes,
588 original fingerprints and588 decoded originals pass. All1452 native RGB
hashes equal V25; all1452 lossless frames verify expected original-copy behavior.
All72 exports decode and both current-only six-scene reels pass segment/pixel
and timestamp verification. Independent report SHA256
`9253b63e6615aec6df8bb4165770efa3da9ce8c962e328ac3453bdc3141386cb` under
`work/regression/v26-diagnostics/independent-v1`. Export receipt SHA256
`0020161c9f7bfd562032fce91190ca1a869d50680c6f118c7d602a0d499b43b7`;
reel receipt `93926328919ec44ff38d19e140b6e74ff6fa7c6d49b397299eee702ac4472207`.
Current videos live under `work/regression/runs/v26-composite-identity-v1/reels/`:
`grain-six-comparison-preview.mp4` and `clean-six-comparison-preview.mp4`.
Each has726 frames at60fps,12.1s. Clean is byte-identical to V25. Root also
decoded and inspected the current grain platform frame; large red unresolved
regions remain. Lossy previews are not pixel-exact proof. No visual interpolation
gain is claimed. Full-frame native RGB and source preservation are unchanged.

## Operation

Sometimes the output color is known even though the decomposed layer's alpha is
not. This experiment handles two narrowly defined cases without solving alpha:

1. At an actual original-frame timestamp, the full output is already an exact
   copy of that observed original. Mark its output observation support complete.
   This includes pixels under foreground occluders and clipped grain.
2. Between originals, require the same held drawing, the same integer placement,
   exact background bits at that screen pixel, and no foreground coverage in
   either source or query. These conditions make the clean composite unchanged.
   Copy that pixel from the held original, retaining its observed grain.

Only previously unsupported output can be changed. Previously accepted pixels,
canonical arrays and original-frame RGB stay untouched. This does not move
drawings or alter the existing interpolation geometry. It does not average grain,
guess colors, recover alpha, or use a new material-continuity assumption.

The first operation is a coverage correction, not interpolation improvement.
An independent accepted-mask recount found5,686,274 grain unknown occurrences at
the25 genuine coincident timestamps per case, with no clean unknowns there.
These numbers are not prospective intermediate gains or a V26 acceptance claim.
Intermediate gains require an actual full-pack trial and separate counting.

## Arithmetic Scope

Under the held screen-residual model, clean query Q equals held clean H at an
identical context. The real-arithmetic expression Q+(I-H) then equals observed I.
The implementation copies I directly, avoiding a subtract/add round trip.

That real identity is not universal float64 arithmetic: arbitrary float32 I=1e-30
and H=Q=64 lose I during the evaluator's residual calculation. This permanent
counterexample remains. Independent controls using the actual native compositor,
integer paste, clipped float32 grain and offscreen placements pass; actual all12
native additions must still have exactly zero target error. Do not relax that
gate if any real case fails it.

## Verification

The new loader binds independently accepted V25 plus all inherited stages and
source evidence. All12 original-only preflights finish before any query. The
new wrapper reproduces V24 and then the unchanged V25 opaque overlay, verifying
each full RGB/support/error map before exposing a restricted source/context view.
The candidate never receives target RGB or error maps.

A separate evaluator independently reconstructs the eligibility mask and
requires exact original bits on the entire eligible unknown set, with all other
pixels preserved. It retains ordinary baseline/reference regression gates and
requires zero added error for both clean and grain. Anchor and intermediate
counts remain separate. Quality failures still finish all12 cases and72 exports;
integrity failures cannot publish successful completion.

Readiness:15 primitive,9 evaluator,16 wrapper,15 acceptance-loader and5
orchestration tests pass. Independent native miniature controls cover200
compositing cases and full small clean/grain V24-to-V25-to-identity streams.
Independent final60 controls pass3.317 seconds. Root full2,389-test suite passes
84.944 seconds, session5492 exit0/reaped. No native coverage or video improvement
is claimed by those controls. A separate prospective independent reviewer also
requires every full float32 RGB hash to remain equal to V25; any unexpected
change requires explicit replay instead of assuming unknown-pixel changes valid.

That reviewer was frozen at10:13:25 UTC, before the native query-audit marker or
any case output directory existed, with checks both before and after publishing.
Its15 controls pass2.170 seconds, including actual lossless RGB codecs and a
freeze-race rejection. Freeze:
`work/regression/v26-diagnostics/reviewer-policy-v1/verifier-frozen.json`, SHA256
`115ea573ec935782f2125caceaa58576fb5e8d30c4896da8ff95f5f176bab3ed`.
At prelaunch, all568 producer snapshots and1,138 bindings were fixed. The native
metadata closure and all original-only preflights subsequently passed.

Core files: `cadence/composite_identity.py`,
`probes/accepted_opaque_stream.py`, `probes/composite_identity_audit.py`,
`probes/identity_trial_inputs.py`, `probes/run_composite_identity_trial.py`.
Their separate protocol documents define the complete caller contracts. Frozen
V25 producers, especially its clean-only/grain-unchanged evaluator, are untouched.

The supplied backgrounds, art identity, integer motion, visibility and source
clock remain prerequisites. This is not automatic real-anime decomposition or
an artifact-free guarantee outside the fixed model and evaluated pack.
