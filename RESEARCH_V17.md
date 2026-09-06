# V17: Reconsidering Opaque Profile Choices

## Prospective Question

The accepted visual checkpoint remains the v16 six-scene pack. The owner reports
remaining artifacts and asks to continue. All twelve standing clean/grain cases
must be rerendered and compared independently with the permanent upstream
baseline and `work/regression/runs/v16-context-v2-gates/review`. No corpus,
noise threshold, coverage policy or regression gate is changed for this trial.

The old endpoint graph admits transparent and opaque states using a continuous
source fit, but removes that continuous option as soon as an endpoint is
admissible. Admissibility permits a source-cost allowance; it does not imply the
endpoint has the lowest declared penalized score. This can force full opacity
even when the preserved fractional fit scores better.

A read-only census of the frozen v16 grain arrays finds current opaque texels
whose continuous penalized source score is lower in every scene: entry 6,243,
platform 465, desk 1,374, coast 1,080, forest-scout 69, courtyard-lift 1,158.
These counts precede downstream-preservation and boundary checks. They are not
counts of incorrect artwork or predicted improvements.

## Candidate Contract

Try a one-way choice between an unchanged opaque pixel and its existing
conditioned-independent P/alpha estimate. Only opaque pixels still identical to
the old complexity result are eligible; later color/null refinements and all
existing transparent, unsupported and fractional pixels are protected.
No neighboring P/alpha values are averaged or copied. Original support, source
counts, drawing identity, timing, contextual clean support and grain restoration
remain unchanged.

The candidate uses the existing penalized source scores and boundary weights.
For fractional alternatives, the binary alpha boundary cost is extended as
`weight * abs(alpha_i - alpha_j)`. Because eligible pixels can move only from
alpha 1 downward to one fixed alternative, this binary move is submodular.
This is an explicitly declared extension of the prior, not a new opacity
certificate or a global solution over every possible matte.

Both original endpoint and proposed fractional interpretations can be wrong
under weak background contrast or structured grain. Lower source/prior energy
does not guarantee lower novel-background error. The full pack, including the
currently passing forest case, decides whether this candidate is retained.
Any failed case rejects promotion; gains elsewhere cannot cancel it.

## Preservation And Evaluation

Implementation is opt-in and case-local after the unchanged upstream cache.
Preserve v16 artifacts, permanent baseline and old producer bytes. Archive and
bind the independent fit, complexity fit and diagnostic energies used by the
new stage. Freeze all twelve candidates before scoring query truth. Replay the
candidate from its bound inputs in the independent auditor before truth access.

Required controls include exhaustive small-graph energy checks, exact unchanged
outputs outside eligibility, protected downstream refinements, source/support
metadata parity, zero-noise bypass, malformed/nonphysical inputs, and a negative
control showing that lower declared energy does not establish ground truth.

The completed native results below reject this candidate. V16 remains the
accepted checkpoint; this option stays off by default.

## Implementation And Preflight

Core: `cadence/profile_recovery.py`. Source-bound cache adapter:
`probes/regression_profile_stage.py`. The standing runner exposes this trial via
`--profile-recovery`, default off. The auditor requires the same optional policy
on all twelve cases and replays all candidate arrays, diagnostics and reports
before accessing query artwork.

The continuous source score was originally measured before float32 storage.
The new unary adds a conservative coefficient-rounding residual bound, using
the supplied source precision, original count and [0,255] background domain.
It does not silently clip or recompute the archived P/alpha coefficients.
Boundary costs use the actual stored alpha. The declaration covers full-energy
ties; a separate test checks a tied disconnected component next to a strict-gain
component with the current graph backend.

Native source-archive preflights passed on entry-clean, imported desk-clean and
courtyard-lift-grain, without constructing fixtures or scoring truth. Clean
arrays are unchanged; noisy candidate arrays and reports replay exactly.
The preflight report is
`work/regression/source-diagnostics/profile-stage-preflight-v1/report.json`.

All 1,618 tests passed in 70.141 seconds:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```

Full twelve-case trial command:

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/run_regression.py \
  --out work/regression/runs/v17-profile-v1 \
  --reference work/regression/runs/v16-context-v2-gates/review \
  --profile-recovery
```

Log: `work/regression/v17-diagnostics/native-run.log`. The run completed all
twelve audits and 72 videos, then deliberately exited nonzero because four
grain cases failed the unchanged regression gates. This is a completed quality
rejection, not an interrupted render or an implementation-test failure.

All twelve fits are now frozen. Global manifest SHA256:
`fc49fce27df9638ff585e4801e63528e09e1c235e5001bf74301aa57d17fc121`.
Suite design SHA256:
`4945804e0e96c8f261068ff0e90974f413d74317ec145461e690893cefb26e96`.

## Independent Source-Cost Replay

The separate work-only auditor in
`work/regression/v17-diagnostics/source-costs/audit_source_costs.py` completed
successfully. It reconstructs actual corrected-source RGB residuals, not just
the cached optimizer's score. It reads no query truth and performs no refitting.
Report: `work/regression/v17-diagnostics/source-costs/review-v1/report.json`.

It checks all 5,373 selected texels, 108,417 visible source-pixel observations,
294 original source hashes and 2,417 bound files. There are zero storage-bound
violations. Actual penalized source-plus-boundary energy falls for all twelve
grain drawing identities and is bounded by the conservative declared change.
All unselected coefficients, support/count/information metadata and selected
independent-profile bytes are preserved exactly.

Selected canonical texels: entry 2,078, platform 271, desk 1,056, coast 977,
forest-scout 62, courtyard-lift 929. Every clean case changes zero texels.
These are algorithm decisions, not counts of visually corrected artifacts.

## Native Results: Not Promoted

All six clean cases remain byte-identical to V16 in canonical artwork and all
121 output RGB frames. Support masks, original observation counts, information
metadata, geometry and source anchors remain unchanged across all twelve cases.
The six grain cases give the following full-frame counts relative to accepted
V16. Counts are pixel occurrences across 121 full-HD outputs, not unique defects.
The unchanged gate is maximum-channel error above four codes on a 0..255 scale.

| Grain case | V16 errors | V17 errors | Newly bad | Resolved | Already-bad amplified | Maximum error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Entry | 1,034 | 1,370 | 408 | 72 | 10 | 128.721893 |
| Platform | 31 | 24 | 4 | 11 | 0 | 32.165237 |
| Desk | 39 | 3 | 0 | 36 | 0 | 9.410866 |
| Coast | 631 | 265 | 23 | 389 | 2 | 50.494171 |
| Forest scout | 0 | 0 | 0 | 0 | 0 | 1.530106 |
| Courtyard lift | 348 | 170 | 7 | 185 | 1 | 9.293259 |

The aggregate falls from 2,083 to 1,832, but includes 442 new errors and 13
amplified errors versus 693 resolved. Entry's worst per-pixel increase is
27.7986 codes. The lower aggregate and slightly lower overall maximum therefore
do not authorize promotion. Desk and forest pass the current output-error gate;
entry, platform, coast and courtyard fail both baseline comparisons. No scene
name is used to selectively enable this candidate. Unknown regions are unchanged,
including the large grainy platform region; they are not counted as successes.

Native report: `work/regression/runs/v17-profile-v1/review/report.json`, SHA256
`e5dc03c3ba8e662fdcfc952805c0153732eff32e9ae27dab2f421a1949005a79`.
Every case exports original/result/comparison RGB8 masters and compatible
previews with full decoded-frame and timestamp checks. Masters are lossless to
supplied RGB8, not original RGB16; previews are lossy viewing copies.

An independent full-map recount and preservation audit completed across all
twelve cases, 588 source rows, 1,452 query rows and 3,010,867,200 query-pixel
occurrences. It rehashed all 3,509 bound inputs and producers unchanged. Report:
`work/regression/v17-diagnostics/independent-audit/report.json`, SHA256
`2f952462c407587306ffcebe95db06d420bba1fcb78475e95026c090beef2512`.
Its interpretation supplement
clarifies that `reference_canonical_risks` is a current-candidate transition
comparison, not the prior candidate's absolute risk count. Use full-frame maps
for regression counts; bounded diagnostic rows are not a census of causes.

## What Failed And Next Direction

The source-only implementation checks pass, but source/prior energy is not a
reliable acceptance test for interpolated appearance. The same failure has two
concrete forms in the newly inspected coast examples:

1. A recovered fractional edge is itself inaccurate. A 21-view source design
   contains just two background colors, with one contrast providing 95.24% of
   excitation. The free profile lowers source SSE from 51.44564 to 47.33373,
   yet alpha 0.82363 undershoots the separately evaluated true 0.95348.
2. A genuinely better held-source matte can still worsen the restored output.
   At another sampled donor, alpha 0.57707 is closer to true 0.62 than old 1,
   but its unchanged query-side neighbor remains wrong. Previous errors had
   partly cancelled in `query_fit + original_source - held_source_fit`.

Entry's new sampled errors predominantly affect true opaque query artwork.
These diagnoses do not authorize coordinate-specific repairs or weakening the
regression gate. Source binding, exact coefficient replay and optimizer accuracy
do not remove weak-background ambiguity or residual contamination.

The next investigation should measure source-context diversity and matched-path
nuisance fitting gains, then assess source-derived shared material evidence and
the coupled query/held-source prediction. Do not just increase a prior coefficient
until this pack passes, average alpha, or warp the whole fitted residual. Earlier
TV/cohort and grain-transport failures remain applicable. No new estimator is
implemented or validated by this diagnosis.

Detailed bounded source replay and prior-work references:
`work/regression/v17-diagnostics/next-direction/README.md`.

## Trial Videos

These compare originals with the rejected V17 trial, not a replacement for V16.
Red still means unresolved support. The full reels are assembled from all six
current per-case previews without another encode and checked frame by frame.

- [Six grain scenes, rejected trial](work/regression/runs/v17-profile-v1/reels/grain-six-comparison-preview.mp4)
- [Six clean scenes, unchanged control](work/regression/runs/v17-profile-v1/reels/clean-six-comparison-preview.mp4)

Assembly verification completed. Each reel contains 726 frames at exactly
60 fps (12.1 seconds), 3840 x 1128, with every decoded frame matching the
corresponding newly generated per-case preview. Source and producer bindings
remain unchanged. The clean reel is also byte-identical to V16's clean reel.
These are compatible lossy viewing copies, not pixel-exact measurement inputs.

Reel report: `work/regression/runs/v17-profile-v1/reels/report.json`, SHA256
`0d4810bfb9c6be215e094898d8bcfc6146c47e2fb8667760f2c245e45aa5da79`.
Grain reel SHA256:
`a5a5ee686b110bf3ca173441c3041759d5a569b08108bd4b3bdb601226f45309`.
Clean reel SHA256:
`a59f73faec92773d3b723d9a43575dd7c36895e2ff5e11c148245158b55d720f`.

Selected native stills and an enlarged entry output-71 crop were visually
inspected in addition to the full programmatic checks. This is not a claim of
manual playback inspection of every output frame. All required jobs completed
and their sessions were reaped; V16 remains the accepted reference.
