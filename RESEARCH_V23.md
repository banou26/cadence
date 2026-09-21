# V23: Conditional Clean Null Components

This frozen conditional shape-prior trial completed all twelve native cases and
72 exports without a regression or nonexact addition. Independent full-map and
reel verification also passes. V23 was accepted and is now superseded by the
small exact-context extension in [RESEARCH_V24.md](RESEARCH_V24.md). It inherits
V21 unchanged outside its additions. The separate V22
trial remains rejected. V23 is not an artifact-free general-anime result.

## Source Rule

The source-only method is frozen in
[clean_null_component_protocol.md](probes/clean_null_component_protocol.md).
For each artwork identity, nodes must equal their known clean background
bit-for-bit in every visible original and be observed in at least two distinct
originals. Four-neighbor connections require repeated joint observations.
Existing supported nontransparent texels form barriers. Seeds use repeated
visible contact with the declared transparent canonical exterior or an excited
exact-null background. Screen boundaries do not establish transparency.

Only currently unsupported canonical texels in seeded components are proposed.
This is a spatial continuity assumption, not recovered alpha. Opaque artwork
matching its original background can connect to a seed and be erased on a new
background. The automated counterexample explicitly retains a 64-code error;
there is no claim that source equality proves a transparent layer.

## Completed Collection

`work/regression/source-diagnostics/clean-null-component-prior-v2` completed all
twelve source-only cases in 312.071 seconds, with 588 distinct original sources
replayed in three passes. The report binds 2,262 input files, 502 producers and
84 output artifacts. Report SHA256:
`cdb25aeb03def88dcfd62fe44fa592add865def673922ba2be417414c12102ee`.

An independent archive recount checks all 24 masks and 2,867 bound files,
including complete source rosters and untouched canonical inputs. It does not
regenerate sources or validate the shape assumption. Report:
`work/regression/source-diagnostics/clean-null-component-prior-v2-independent.json`,
SHA256 `e74332fe2719fb3f4f87e03bbd7355b3947b33e52feb1a02fe97ef6a4d99d2a1`.

Clean proposals across both artwork identities:

| Scene | Canonical Texels |
| --- | ---: |
| Coast | 26,654 |
| Courtyard Lift | 107 |
| Desk | 19,969 |
| Entry | 0 |
| Forest | 0 |
| Platform | 311,337 |
| Total | 358,067 |

Of those, 3,333 are direct exterior-contact seeds and 354,734 are propagated.
None are newly excited direct seeds. All six grain cases propose zero. These
canonical counts are not native output gains. Never-observed or unseeded texels
remain untouched.

The earlier v1 failed before generating any original or proposal because its
collector read the corpus hash from the wrong V21 metadata document. Only its
producer snapshots exist; they remain preserved. The collector now reads the
verified suite design and has an actual-layout regression control. No numerical
helper or shape-prior protocol changed.

## Native Integration

New `cadence/null_component_overlay.py` projects the verified proposal at the
integer query transform and intersects it with query visibility and currently
unsupported output. With an independent clean declaration and explicit prior
opt-in, those pixels receive query background exactly, without transporting an
approximate held-source residual. Grain and previously supported RGB/support
stay unchanged. The 11 focused overlay controls and independent review pass.

New `probes/audit_null_component_regression.py` replays accepted V21 canonical,
context and bucket rendering before each prospective fill. The candidate's
complete original evidence must be reproduced before query truth access.
Permanent-baseline and accepted-reference gates are unchanged. All twelve cases
and 72 videos must complete even if a scene regresses. Added exact, nonzero and
over-threshold pixels are reported separately. The initial 18 overlay/auditor
controls passed initially. Review then tightened two verification boundaries:
the accepted full error map is now checked before the new fill callback, and
completion rechecks every worker report, 121 maps, canonical files, video role
and preview-source binding against the frozen pre-worker inputs. Those changes
were independently reviewed. All 25 overlay/auditor controls pass in 0.204 s.

Before any V23 output scoring, the prospective native protocol adds a separate
exactness requirement: every newly supported clean pixel must have zero stored
error. Ordinary four-code baseline/reference statistics remain unchanged, but
even smaller nonzero added errors fail this extra requirement. The auditor
reports `prior_exactness_failed` separately and completes all twelve cases and
videos before its failure exit. This requirement must not be relaxed after
native outcomes. The runner/protocol and all-twelve actual source preflight
subsequently completed before launch, as recorded below.

## Frozen Candidate And Preflight

The reviewed runner, auditor and overlay pass 41 focused controls. The actual
accepted-reference and collection loader preflight passes all twelve cases,
including accepted V21 native completion, unchanged gates, canonical arrays,
maps and video bindings. The full suite passes 2,028 tests in 89.179 seconds.

Fresh fit-only freeze completed in 101.533 seconds at
`work/regression/runs/v23-clean-null-prior-v1`, with 509 bound producers and all
twelve source masks fixed before native scoring. All-fits marker SHA256:
`28db0d70700b833412aba61c062185d6282d321bc1c0358b22351c83592fc9ad`.
Design SHA256:
`543b36d2d11c2b533709085c53fa1d7c76304f5d19b64dc4f3340b23fb03396d`.

The reviewed work-only `work/regression/v23-diagnostics/preflight_source_stages.py`
completed all twelve actual source cases at
`work/regression/v23-diagnostics/source-stage-preflight-v1`. It reproduces all
original fingerprints, every prior evidence array/mask, accepted buckets and
V16 contexts before any query/render call. Its pre-worker marker was captured
before source outcomes with SHA256
`989658862cd1c81c4260ef4743e17821bb4c89760b3f2bf0af42d9d382d716f6`.
That preflight completed in 304.391 seconds with all twelve cases, 588 originals
and 6,472 input bindings exact. Each original was regenerated seven times across
the three replay stages; no native query/composition/restoration was invoked.
Report SHA256:
`0fff95ac22c6d6c7c78d266aa23da7cbf6264ddebdc53997d0c7f65ad3c45db3`.

The complete native audit and all 72 video exports ran with:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.audit_null_component_regression \
  --run work/regression/runs/v23-clean-null-prior-v1 \
  --out work/regression/runs/v23-clean-null-prior-v1/review --workers 3 --video
```

All twelve cases completed in 804.785 seconds; the process exited zero after
closing and verifying every export. Both unchanged regression gates and the
separate exact-zero-added-error check pass. Native report SHA256:
`ff97fa1e1e16ae3bc52a7ba28305f9f440508bb0de8a075b3354978a75086e11`.

| Clean Scene | Added Support Occurrences | Remaining Unknown |
| --- | ---: | ---: |
| Coast | 24,711 | 6,464 |
| Courtyard Lift | 120 | 216 |
| Desk | 6,181 | 7 |
| Entry | 0 | 0 |
| Forest Scout | 0 | 0 |
| Platform | 82,456 | 23,971 |
| Total | 113,468 | 30,658 |

Every added occurrence has exactly zero error. All grain RGB/support remains
unchanged, including 2,083 existing over-four-code supported error occurrences
and 30,987,066 unknown occurrences. Prior supported pixels, canonical arrays and
source anchors are unchanged. A roughly 79 percent reduction of clean unknowns
is not full coverage or an artifact-free general-anime claim.

The separately reviewed `probes/review_null_component_pack.py` completed at
`work/regression/v23-diagnostics/independent-v2` in 174.606 seconds. It confirms
all counts and exactness across 1,452 maps, 144 canonical arrays and 8,053 bound
files. Report SHA256:
`012330f3781c89f1ac5110c56f0404597bfa30abadec7cdb9ba360b3228cc5fc`.
The exact reviewer/reel processes are gone. Its tool session ID was lost across
context compaction, so the exit status was not observed; complete reports and
output closure were independently inspected, rather than assuming an exit code.
The first independent-v1 process ended with SIGTERM/exit 143 after eight case
reports and before completion or reel assembly. No root or internal review
worker intentionally sent a signal; the cause is unknown. Preserve its partial
artifacts and `INTERRUPTED.md`. The unchanged reviewer is retried in fresh v2;
v1 is not a successful independent review.
Native RGB8 spot checks still show red unsupported segments on the coast
character's coat/leg and platform character's bag/coat/trousers. Current frame
captures are under `work/regression/v23-diagnostics/current-frame-inspection`.

Both fresh current-only reels have 726 frames, exact 60 Hz timestamps and pixels
identical to the corresponding decoded per-case previews:

- [Six clean scenes](work/regression/runs/v23-clean-null-prior-v1/reels/clean-six-comparison-preview.mp4),
  SHA256 `9e43ae436d077e3d8a65e2ae02feb804026563512b00752002b33d29b7b2d10b`.
- [Six grain scenes](work/regression/runs/v23-clean-null-prior-v1/reels/grain-six-comparison-preview.mp4),
  SHA256 `03151442561a43d658a56e10b30313571349e6400f15789f37832fa2973abdd6`.

Grain scene pixels are unchanged from V21; comparison labels differ. These are
fresh original/current reels, not evidence of improved grain reconstruction.

## Separate Singleton Follow-up

The unintegrated `cadence/singleton_context_overlay.py` and
[singleton_context_protocol.md](probes/singleton_context_protocol.md) use exact
same-background composite evidence even when that context appears in only one
independently clean original. This does not infer alpha or transparency, and
does not extrapolate to another background. It directly copies the stored
float32 RGB after restoration, preserving all existing supported output.

The unchanged V21 archive already retains 62 singleton canonical texels: 60 in
courtyard and two in platform. Every other clean case and all grain tables have
none. This source-only count is not a native support gain; the earlier 121
output occurrences may also overlap a future accepted extension. Findings and
limitations are saved at
`work/regression/source-diagnostics/singleton-context-design-v1/README.md`.
The helper passed independent review and 17 focused controls, with 45 related
controls passing. It does not alter this frozen V23 experiment.
