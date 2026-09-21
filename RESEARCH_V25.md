# V25: Conditional Clean Opaque Components

Status on2026-09-12 09:23 UTC: all-twelve native run completed with all72 video
exports and no regression or nonexact-addition failures. Root session58700
exited0 and was reaped; elapsed1781.104 seconds. Output:
`work/regression/runs/v25-clean-opaque-prior-v1`. The persistent log and owned
process journal are under `work/regression/v25-diagnostics`. The run performs
complete input verification and all12 original-only preflights before queries.
The independent frozen map/video/reel review completed219.556 seconds,
agent-owned session49382 exit0/reaped. V25 is now accepted. All13,140 bindings,
1452 maps,144 canonical arrays,300 original-anchor hashes,726 grain RGB hashes,
72 videos/6984 decoded frames and both726-frame current-only reels pass.
Independent report:
`work/regression/v25-diagnostics/independent-v1/report.json`, SHA256
`740ea071c053a12077882643a22ce52e6d09422bdd2aed9c41a246cce2a06eb2`.
Full video report SHA256:
`a1e89318561ceb6df405fa04c56caab01e71d6672dc9ce84407ab4aff9519c75`.
Reel report SHA256:
`14403a44ca5c2bebd1451080f97e6bec34c09b9bed717d681eecdf1be15a324e`.

Native additions:26,403 exactly correct clean pixel occurrences, all on
intermediate frames and none on source anchors. Coast adds4,940, desk4 and
platform21,459. Clean unknowns fall30,537 to4,134: coast1,524, courtyard97,
desk3, entry0, forest0, platform2,510. All grain is unchanged, retaining2,083
bad occurrences and30,987,066 unknowns. Previous supported RGB/support,
canonical arrays and original anchors remain unchanged.

Native report SHA256:
`95d313ff6057851d011a236b3d77ef320ee0a006c08779145c183d90adfbcbc6`.

Readiness:2,204 full-suite tests passed in77.612 seconds, exit0 and reaped.
Independent final54 focused tests passed, including all12/all72 failure-order
controls. Actual metadata-only preflight passed12 cases/10,865 bindings and526
inherited producers in287.247 seconds without constructing a fixture.

Earlier partial native evidence at09:10 UTC: coast-clean completed all121 frames and
its six exports, adding4,940 exact-zero-error occurrences, all on intermediate
frames and none on source anchors. Its unknown count falls6,464 to1,524;
ordinary regression gates pass. Coast-grain and courtyard-lift-clean also
complete unchanged. Remaining cases and independent full-pack review are still
pending; this is not promotion. A fresh coast comparison is available at
`work/regression/runs/v25-clean-opaque-prior-v1/review/coast-clean/comparison-preview.mp4`.

The source-only collection at
`work/regression/source-diagnostics/clean-opaque-component-prior-v1` has75,085
canonical proposals across all twelve cases. Grain produces none. A proposal
requires repeated exact observed RGB, repeated jointly visible equal-color
adjacency, and connection to accepted exact-alpha-one paint of identical RGB.
The complete evidence and helper reports are reproduced from all49 originals.

This is an opaque-material continuity assumption, not an opacity proof.
Transparent/fractional same-color camouflage counterexamples still produce
64/32-code errors. The candidate does not use native error coordinates or tune
the source proposals after target scoring.

## Integration

The frozen historical V24 auditor has no frame callback. New
`probes/accepted_context_stream.py` reproduces its existing compose, context,
source-residual restoration, bucket, null-prior and singleton operations.
Every inherited reference frame/map is verified before the next stage; the
final accepted V24 frame is verified before a candidate can see it. Candidate
views exclude target truth and errors. The stream is fully exhausted to run
final input checks.

`probes/post_accepted_overlay_audit.py` owns one scoring/export loop. The new
`probes/run_opaque_component_trial.py` freezes all12 candidates and performs
all12 ten-pass original-only preflights before query access. Each worker then
replays its inputs to reconstruct accepted float32 output, not RGB8 video.

The opaque overlay copies only stored original float32 paint at supplied
integer positions into unsupported, unoccluded output. It cannot change
accepted pixels, canonical coefficients or grain. Both permanent-baseline and
accepted-V24 gates stay unchanged. Any nonzero added clean error is a separate
failure, and original-anchor gains are counted apart from intermediate gains.
Quality failures still produce all12 cases and all72 video exports.

The fixed-reference loader `probes/opaque_trial_inputs.py` pins the reviewed
V24 native, independent map and full72-video decode reports by SHA256, verifies
their complete file closures, and checks collection source/art/canonical
compatibility. This intentionally does not accept arbitrary self-reported
success or substitute a source-only fit marker for native acceptance.

At09:20 UTC, ten native cases had completed. Both platform cases subsequently
finished with all remaining exports. The separate grain diagnostic termination
did not stop this native run.

V25 promotion follows completed full-pack rendering and independent review,
not source proposal counts or unit tests alone. These fixtures still supply clean backgrounds, visibility, artwork
identity, integer transforms and independent clean/noisy declarations.

## Separate Next Experiment

`probes/clean_display_envelope.py` tests whether all source-compatible clean
models produce the same pre-encode RGB8 query color, even without identifying
P/alpha. It uses stored P and beta=RN32(1-alpha) with independent range bounds,
outward native-rounding constraints and existing exact-rational LP certificates.
No material-color prior, grain handling, collector or native integration exists.
Independent review found and fixed a tiny contradictory-source family that a
numerical LP tolerated. An exact rational continuous-family feasibility check
now rejects it before solving. All17 envelope tests plus15 unchanged polytope
tests pass independently; full2,269 tests pass77.799s. Stored-native feasibility
and caller provenance remain unverified. This does not alter V25, change its
exact-float addition gate, or claim new rendered coverage.
See `probes/clean_display_envelope_protocol.md` for the caller contracts.

At09:49:53 UTC the separate original-only clean family census completed all12
cases in186.481 seconds. Root session6148 exited0/reaped; no query or LP was
called. The full three-pass original replay produces7,200 exact equation sets
for492,636 observed candidates out of542,083 canonical candidates. Each texel's
equations match the bound V21 source archive exactly; grain is independently
disabled while still consuming every original. Canonical arrays are unchanged.
Output: `work/regression/source-diagnostics/clean-display-families-v1`.
Report SHA256 `4e197345e9b11581ebf778dd3bb0cbb8f35ee8bd2cd7c91c74bc8b400502b7ef`.
This is source evidence, not7,200 recovered pixels or new native coverage.

A separate direct-composite identity experiment is also unadmitted. Authentic
original timestamps need output observation support even when inferred alpha
is unknown; an independent support-only recount found5,686,274 grain unknown
occurrences on those25 timestamps per case. None is an interpolation gain.
Between originals, equal held art/integer placement, exact background bits and
both unoccluded masks can establish identical clean composite context. The new
`cadence/composite_identity.py` copies the held original into eligible unknowns,
preserving grain and every accepted pixel. New V25 replay/evaluation modules
are being reviewed; no native candidate has run. Keep the arbitrary-float
I=1e-30/H=64 cancellation counterexample: copying original bits is not a universal
proof of equality to a float64 subtract/add oracle. Full native gates remain.

The later clean query-demand freeze completed all12 cases in29.865 seconds,
root session55188 exit0/reaped. It contains3,391 exact family/background requests
for4,082 remaining clean intermediate occurrences. All other52 are courtyard
pixels:24 have supported query canonical coefficients but unresolved inherited
output, and28 have no observed source family. No queries were silently dropped.
Report: `work/regression/source-diagnostics/clean-display-demands-v1/report.json`,
SHA256 `284137dc23167cf6562bc45dde3c3021512dc09a13847d122057002667eb1159`.
Independent source/query-context replay completed at10:18:29 UTC,71.316s,
agent session54799 exit0/reaped. All588 originals,1452 known masks,190 visibility
and187 background contexts, and all nine occurrence arrays match exactly.
Review report:
`work/regression/source-diagnostics/clean-display-demands-context-review-v1/report.json`,
SHA256 `d37cb4735f6c312b30982e3b75b050e028df25cb6e7d93f1165e0b48544d2a65`.
Its input freeze SHA256 is
`39fdf00a6f78a812e76006b0725aebf96c43b88ec7ce2d9c7cba6562351140a1`.
All3912 final bindings match. Grain made zero query calls.

The separately frozen all-request score run completed20.435s, root80783
exit0/reaped, at about10:22 UTC. All3,391 requests were scored, with no empty
families, solver failures or nonfinite intervals. Only30 requests covering32
intermediate occurrences are conditional RGB8 singletons:19 coast,13 platform.
The other3,361 requests/4,050 occurrences remain ambiguous. No source anchors
are included. This is not a native improvement or inferred-alpha result.
Score report:
`work/regression/source-diagnostics/clean-display-demand-scores-v1/report.json`,
SHA256 `fc4d5342be5bcd93d94c45caca779a00ce8d1cfe01717d8c4fdc73c8917802f4`;
design SHA256 `fc82ad8a11a9ef3fa623e0331d95791cb08bc840e1b4ea52c4be89f790a25bba`.
An independent exact-rational proof verifier then passed all3,391 requests and
20,346 dual certificates in4.407s, agent51885 exit0/reaped. All4,567 final bindings,
source inequalities, witnesses, outward bounds, native/RGB8 mappings and masses
match. Report:
`work/regression/source-diagnostics/clean-display-demand-scores-independent-v1/report.json`,
SHA256 `acb1db9ec297fbeb88bf7edaa34c8d72cf91a51753e5224e954551113f0e6b1a`;
input freeze `4495d371e1026f5b46122d96f32bb521f474578b35273c7bd7b8d4ce7ab2a51c`.
The proof is conditional on the declared model; it does not establish stored
coefficient existence or numerical solver provenance that was not archived.

Any tighter physical coupling must respect how premultiplied artwork is built.
The fixture painters accumulate separately rounded alpha-over operations; they
do not universally do one final `P=RN32(F*alpha)`. A single-premultiplication
rounding bound cannot be applied to this existing corpus without an additional
proof. A separate bounded paint-recurrence helper now has42 passing controls,
including root0.873s, and six independent controls. It uses a conservative
depth-dependent rounding allowance and widened P box, not an exact unrounded
coupling. Independent source-code applicability review binds all six constructors
to a shared depth128 prerequisite; actual maximum code depths range23..64.
The palette inspection proves only the older P<=255 box for the current bound
code and is NOT a color prior in the new model. Applicability report SHA256
`7ea2331593877f41fa2d2bdc87670b63d077a784d4fc9d4f39ab4b95c5740f1e` under
`source-diagnostics/painted-display-envelope-independent-review-v1`.
The new all3391-request rescore driver preserves every old request/result and
uses uniformN128, including explicit empty grain cases. Independent driver
review is underway; root31 controls pass13.783s, session6351 exit0/reaped.
The actual uniformN128 all-request rescore completed22.780s, root95061 exit0/reaped,
parent440929 absent. It preserves exactly the same30 requests/32 singleton
occurrences, with zero gained/lost/conflicting singletons.78 requests/538
occurrences have narrower intervals;3313 requests/3544 occurrences are unchanged.
All3391 requests are finite and nonempty, with no solver failures. This branch
does not justify a new native candidate. Report SHA256
`9e17d7362e47a3bbb020209208708a6d3434ab7852f96db32c1dd0a566f8d875` and design
`70f2485160fbbdfc16cb65012922c2249544e2d9ca4b534eddc7b54af42e5c41` under
`source-diagnostics/painted-display-demand-scores-v1`. Separate independent new
source/coupling/witness/dual/endpoint proof review is running; no native change.

A separate source-only `clean_display_witnesses.py` primitive now searches
actual single-paint alternatives on a fixed alpha grid, never claiming search
completeness. Every retained paint reproduces every raw original equation
bit-for-bit; differing query RGB8 values are constructive per-texel ambiguity
evidence, not output replacements or whole-image semantic counterexamples.
The actual initial-zero paint additions are explicit to handle signed zero;
the first shorthand implementation was corrected before any population run.
Root12 controls pass0.036s, independent review underway. No actual all-family
witness census, request classification or native operation has run.

### Residual Clean Gaps

A read-only archive inspection explains the24 supported-canonical exclusions.
All are courtyard artwork a: output12 has4 at source4, and output29 has20 at
source11. Query translations are(1076,833)/(1077,697); held-source translations
are(1075,849)/(1076,709). Every query canonical texel is supported in state2,
but the different canonical texel occupying the same held screen location is
unsupported, state-1, with one original observation. The inherited renderer
intersects query support with held-screen source-fit support because it restores
`query + (original - source_fit)`. Query canonical support alone cannot justify
that residual. This identifies an architectural dependency, not a certificate
that directly rendering those coefficients would be exact. Do not simply flip
the mask or weaken the grain restoration contract. A later clean-only direct
query path needs complete source evidence and its own output verification.

The28 source-unseen occurrences are at screen x1427 along the bottom edge:
art a/output11:8; a/output28:4; b/output23:4; b/output24:12. They remain separate
from the24 held-support exclusions and4,082 requested envelope occurrences.
No original shows those same-art canonical texels unobscured. This census does
not justify borrowing another drawing or inferring transparency there.

### Actual Paint Ambiguity Proof, 2026-09-12 11:08 UTC

The later independent rounded-envelope rescore verified all3391 requests and
20346 dual objectives, with5229 unchanged bindings. Its report under
`source-diagnostics/painted-display-demand-scores-independent-v1` has SHA256
`56513cc714314216cc21241d1526df0723c85c1eb56018e635398dd1e890205a`.
It confirms no gained singletons, so no native trial was launched from that rescore.

The separately frozen actual-paint witness collector then completed all7200
source families before any query replay. It retained3089629 actual paints and
tested1517546 query paints for all3391 requests. Every retained alternative
reproduces all its source equation float32 bits using explicit first-paint
additions over positive zero. All3361 requests covering4050 intermediate
occurrences have differing query RGB8 witnesses. The other30 requests/32
occurrences have one observed display in this finite search; independently,
the earlier outer certificates establish their singleton result. There are no
empty source families or requests lacking witnesses. No native RGB changed.

Collection completed9.712s, root81748 exit0/reaped, parent548616 absent. Report:
`work/regression/source-diagnostics/clean-display-witnesses-v1/report.json`,
SHA256 `64f477253f5dd5cd0c76e889c09edfe6bf742a941b2e1948bfa8cfdf28d0a780`.
The reviewer was frozen before reading actual witness output. Its independent
raw paint/source/query replay completed3.723s, agent54062 exit0/reaped,
parent575988 absent. All4649 bindings match, with3089631 paint/source-equation
checks and1517546 query-paint checks. Report:
`work/regression/source-diagnostics/clean-display-witnesses-independent-v1/report.json`,
SHA256 `c6564a855307ad84caa632149271fec9a1c648f83d251138b1a50c5223a28e01`.
Root also crosschecked all request keys, backgrounds, masses and query paint
values against both interval reports: zero out-of-bound paints or singleton
display conflicts. The finite search is not asserted complete; constructive
differing pairs suffice for the positive ambiguity claim.

Thus more numerical tightening cannot uniquely decide those4050 occurrences
inside this per-texel paint model. This is not whole-image impossibility:
additional spatial, material or semantic evidence can restrict the model.
The next source-only experiment considers effective-color intervals and a
fixed local basis, explicitly as an additional prior. Estimated alpha1 pixels
are not proven opaque, and a nearby palette is not proven complete. The
transparent/camouflaged and unique-color counterexamples remain required.

Latest complete suite before this census:2453 tests passed109.487s, root44209
exit0/reaped. No native admission follows from witness counts.
