# Source Decomposition Track

## Goal And Ownership

Latest owner output rule: write under three reusable subdirectories of
`test/out/layers-market-pan/`: `original/`, `aligned/`, and `diagnostics/`.
Do not write new artifacts directly in the parent, and do not add per-run,
versioned, or hidden folders. Existing results stay where they are. Producers
overwrite their own filenames while preserving unrelated files. Historical
flat paths below are provenance only. A diagnostic may be shown without
replacing accepted layers.

Latest owner direction: use the native `test/` workflow and the actual clips
Claude used under `work/shots`. Browser feasibility remains a constraint only;
the browser checks and synthetic suite below are archived diagnostic work, not
the current primary experiment or a replacement for reviewing real anime.

Recover a background plate, artwork states and per-frame layer placements;
retime the placements without morphing the drawings. Original grain, thin
details, offscreen entry, occlusion and translucent edges remain requirements.
Candidates must be pure-browser capable; native code is an offline test harness.
Correctness comes before browser speed. Good recomposition alone does not prove
that the recovered layers are correct.

Claude's detailed handoff is in `coms.md`, dated 2026-09-19 17:15 UTC.
Its three files remain unchanged: `test/extract.py`, `test/reconstruct.py`,
`test/score.py`. The new baseline pins their SHA256 values in
`probes/run_source_decomposition_baseline.py` and snapshots its producers.
Do not trust the older `test/out/layers-s1-day-pan` without regenerating it.
The direct extractor takes a directory path, for example
`./py test/extract.py work/shots/market-pan`, not a bare shot name. Its output
writer now preserves unrelated files when refreshing its own export. The latest
native driver can write flat named state files and manifests in the reusable
output directory; old instructions to isolate runs in fresh folders are obsolete.

Source recovery is still inverse estimation. A permanently hidden background
can have several equally consistent explanations; inpainting is a hypothesis,
not newly observed evidence. Held observations can share correlated grain.

## Current Real-Clip Native Results

### White Character Outline: Confirmed Extraction Failure (2026-09-21)

Owner flagged the hooded figure on the right in the latest clear-outline video.
Exact replay shows missing actual dark source ink, not an opaque white RGB fringe:
most white is checkerboard visible through missingFG and unknown plate coverage;
some gaps expose bright inherited plate pixels. Zero-phase source homes already
fail. All6 inspected missing strokes lie1..2px outside saved masks. Filling the
background or changing only fractional sampling would address the wrong cause.

Narrow rawRGB GrabCut restores0/6. Unrestricted local ridge growth restores4/6
and reduces measured halo43.8%, but newly claims350 known background pixels and
both reviewed canvas folds. A source-exterior/observedB guarded version reduces
halo27.1% and avoids those350 pixels, but restores only1/6 and still claims the
folds. Neither is promoted. Current diagnostics/source-contour-completion.* and
its audit describe the guarded failed control. No new full video was rendered;
the latest published video still has the reported halo. Current layers unchanged.

The independent audit checks17frames and exactly reproduces the preceding
preview's metrics. Existing909positive/3620gap/wall controls remain unchanged.
502 native tests pass. HANDOFF.md has commands, exact witnesses and remaining
ownership ambiguity. Pure joint cell-sampling code fixes a synthetic coverage
coupling defect but could explain at most0.37% of the measured white coverage;
it is unintegrated and not the halo solution.

### Clear Background Support And Outline Recovery (2026-09-21)

Latest experimental video: diagnostics/source-clear-outline-comparison.mp4,
original LEFT/new result RIGHT,117frames/source24fps. This adds clear-view
background evidence without requiring covered-source contradictions, which
belong to plate replacement rather than evidence availability. All existing
source-eligibility/noise/span gates remain unchanged. Stable supported sites
grow17376->29471; all old donor selections remain exact. No plate update.

With the SAME contour and held-source phase checks,10499 additional fringe
pixels pass, total21920. Fullshot versus previous joint:7197healed/0new>30,
23980healed/63new>10,0newlyunknown. Independent sparse audit recovers the F99gray
rim, but flags NEW partialFG at F36(1184,672), below the10code error threshold.
Subsequent native donor tracing places that point on the blurred hair boundary:
its old pure-background label is uncertain, NOT proof of wrong ownership. The
measured darkening and inherited F88canvas-fold contamination remain. The
current aligned files stay fixed. This is improved but not ownership-safe.

Two read-only source-eligibility extensions do not recover the wagon: visible
ink lacks qualifying clear flat neighbors, while some genuine snow is still
inside contaminated foreground masks. Zero eligible observations is NOT proof
of invisible background. A limited color-line matte primitive passes17synthetic
tests but cannot legitimately run on the reviewed edges: independent background
support or local foreground uniformity is missing. It has NOT been applied.

See HANDOFF.md newest section for commands/numbers, source-clear-outline-audit.png
for native before/after crops, and source-background-support-audit.json for the
failed eligibility alternatives.463 native tests pass. Next: registration-aware
background evidence and mask ownership, not noise-threshold relaxation.

A pure direct-donor/footprint-contrast control adds11 synthetic tests but is not
integrated. F36 donor tracing specifically rules out double-atlas filtering as
the main explanation: direct source-to-home colors still differ31.8..38.6codes,
whereas the second filter changes them only0.1..0.5. Do not call it a fix.
The34 common-clear donors also leave30.76code direct-envelope and29.27code raw-
footprint distance. See source-clear-edge-bias.json/png for source/target colors
and the corrected interpretation of the F36 witness. Frozen old controls remain
unchanged; no coordinate-specific inference fix was applied.

### Joint Edge, Plate And Placement Review (2026-09-21)

Latest experimental video: diagnostics/source-phase-joint-comparison.mp4,
original versus joint reconstruction, all117frames/source24fps. It uses the
source-observed plate, all11421 frozen proposed fringe pixels, and independently
validated fractional placements. Additions occur only in render RAM; accepted
state/manifest/plate files stay unchanged. No drawing interpolation.

This actually repairs the reviewed coat boundary: F93 error40.80->1.79,
F94 20.31->13.22, both now represented by foreground alpha. Native crops also
show the adjacent stale coat-shaped background mostly cleared. Fullshot versus
current:48369healed/2928new>30codes;11602newlyunknown,2397newlyobserved(4>30).
The F88canvas fold wrongly acquires partial foreground alpha and the F99gray
object edge is still absent. Better aggregate scores are not correct ownership.
No promotion; current aligned result stays fixed.399 native tests pass.

Review source-phase-joint-audit.png/json for sparse foreground/background checks
and source-phase-joint-report.json for both current-to-joint and previous-
supported-to-joint fullshot comparisons. Details/commands are in HANDOFF.md.

### Independent Fractional Placement (2026-09-21)

New diagnostic video: diagnostics/source-phase-comparison.mp4, original versus
position-only control at source24fps. Frozen current masks and plate; no drawing
blend. Bounded source-only translation fitting accepts74 of204nonhome placements
after spatially independent checks; chosen originals and130refusals stay exact.
Camera pose is a comparison, not the fit answer. Analysis is denoised; stored
source RGB is untouched. Browser-feasible matching/resampling primitives only.

Across117frames:11347 healed/1097 new>30code discrepancies,421495 healed/25433
new>10, and11745 newlyunknown occurrences. Improved aggregate RGB error is NOT
an ownership or artifact-free result. The F88 background-fold negative becomes
partially covered by an already-contaminated mask. Coat sampling-phase mismatch
is independently confirmed, but missing alpha and dirty plate remain. Detached
small parts can refuse motion while the adjacent larger layer moves; no general
jitter improvement measured. Current aligned results remain unchanged.

Independent full replay localizes1095/1097 new severe errors to matte edges;
all new unknowns are partial internal-mask-edge exposure, not crop truncation.
Separately, fitted phase resolves all40 previously rejected supported fringe
components at the original test coordinates without relaxing30codes. This
qualifies the phase explanation, not the shifted matte or semantic ownership.
There are1589 such pixels in addition to9832 already passing. The next combined
test must evaluate actual composition, not assume these raw-RGB checks transfer.

Reproduce: ./py test/source_phase_fit.py; ./py test/review_source_phase.py.
Source_phase_render separates strict source validity from matte opacity, expands
fractional extents, and preserves the exact zero path. HANDOFF.md has receipts,
source-coordinate conventions, independent audit findings and remaining risks.

### Edge And Plate Controls (2026-09-21)

Current aligned layers remain unchanged. New fullclip experimental review is
diagnostics/supported-outline-comparison.mp4, original versus observed-plate plus
supported-edge reconstruction at24fps, not60fps. It heals35174 common-known>30
occurrences but introduces2381; no promotion.332 native tests pass. HANDOFF.md
has exact commands, evidence bounds, rejected alternatives and next steps.

Source-color fringe growth alone repairs real edges AND expands inherited wagon/
awning background. Its zero new>30 error result is not an ownership guarantee.
Temporal clear-view plate recovery removes genuine stale-character contamination,
but then exposes missing character edges that the old contaminated plate hid.
The combined control only proposes edges whose source color cannot be explained
by independently observed background; it does not consult old plate color.
Missing background support stays a refusal, not an invitation to hallucinate.

An actual rejected coat fringe is chiefly an integer sampling-phase mismatch:
existing camera fractional offsets, without fitting, reduce a30.35-code worst
held-frame error to13.89. No threshold relaxation or pose change was applied.
Recovering alpha and using consistent fractional placement are different from
morphing drawings. Copied binary-alpha edge RGB already contains its original
background and is not a physically correct matte for arbitrary new placement.

Motion-only ownership also fails the controls: both a genuine boot and a wagon
fold can stay camera-consistent. The held-run camera/object offsets differ by
less than a pixel, and fractional sampling can dominate apparent fit advantage.
Do not classify every static patch as background.

### Source Silhouette Repair (2026-09-20)

The missing sleeve is a segmentation error: the supposed background plate
contains the held character itself, making418 visible sleeve pixels "match
background". Mask pooling cannot recover a region absent in every input mask.
Source-only GrabCut with inferred foreground cores and source-flat exterior
background anchors restores reviewed sleeve/collar regions without closing the
real opening by the staff. Unanchored GrabCut instead floods the adjacent wall.

The raw unpromoted full hypothesis is aligned/source-layers.json. All77
source homes and physical placements remain fixed; inference alters only alpha.
909/909 sparse reviewed positive pixels recovered and0/3508 negative-gap pixels
wrong. The owner likes the hooded silhouette, but spotted a112-pixel wall triangle
included at a clipped right frame edge. Larger-context later originals reject
that triangle while matching its actual source RGB. The temporal-context control
now removes114 pixels in that state only, including the entire112-pixel triangle.
Current candidate is aligned/layers.json; corrected sprite is
aligned/context-layer-3-state-005.png. Two distinct matching source homes with
fully observed background masks are required; four support this decision.
Reviewed foreground909/909 and negative-gap0/3508 results remain unchanged.
Actual clipped sleeve/hand proposals are refused. This is not a license to treat
every clipped edge as background, and agreement between inferred donor masks
is not proof of correct ownership. All other76 states and all sourceRGB,
placements and plate are unchanged.273 native tests pass.

The owner deleted parent-level result files after these controls finished.
Current aligned/diagnostics exports remain; historical guarded ancestry must be
regenerated in a subfolder and the producers' input routing adjusted if needed
for a new full inference run. Do not silently rewrite old provenance receipts.

Full recomposition is still mixed: the raw source pass heals145551 common-known
>30 errors but creates50759 and48754 new unknown occurrences. Those can include
real alpha mistakes AND exposed bad background. Layer1 still contains wagon
material. Do not claim a correct decomposition or undo true background removal
just to make the old contaminated plate recompose better. See HANDOFF.md for
paths and the current local repair target. The standalone original shot is at
original/original.mp4 under the same result root.

### Source-State Geometry Controls (2026-09-20)

Current experiments are in `test/refine_layer_states.py`,
`test/fixed_state_geometry.py`, and their tests. Raw masks must be pooled through
the actual fitted artwork placements, not camera coordinates followed by a
separate fit. This fixes the model/evidence coordinate mismatch without assuming
that the camera and every character have identical integer motion.

Joint source selection/refitting regressed badly; replacing masks erased valid
coverage. The useful controlled variant freezes source RGB and physical motion
and retains all existing alpha. Independent verification confirms exact inherited
foreground preservation. Whole new connected alpha regions can then be refused
if any held original contradicts their chosen source by >30 codes or lacks data.
The original1200-pixel whole-state budget must not admit a tiny entirely wrong
new region merely because the rest of the character agrees.

Source identity is still not ownership: actual background lines pass this test
and the one-pixel boundary-adjacency test. The unguarded aligned proposal has
3740 new state pixels;3357 have only one raw mask witness. Guarded additions
remain experimental until foreground/background evidence is addressed. Do not
turn a successful reconstruction score into a pixel-perfect layer claim.

Historical held-run boundaries are also not immutable drawing truth: the market
layer4 frame14/16 split was caused by missing detection15. Hard cuts restore
missing coverage instead of demonstrating different artwork. Runs should be
tested against actual source drawings, with RGB state identity and mask-evidence
membership kept conceptually separate. HANDOFF.md has full control receipts.

Final guarded review uses `guarded-layers.json` and `comparison.mp4` in the one
output folder. All117 original frames,24fps, native1920px comparison panels:
1447 common-known>30 errors healed,0 new>30;4269>10 healed,301 new>10;
4603 newlyobserved(mean4.23111,max29.61868codes),0 newlyunknown.
77states,3571 added unique state pixels,169pixels rejected as whole connected
regions. Existing alpha/RGB and the plate remain unchanged. These counts show
bounded source-identity progress, not solved ownership; the candidate remains
experimental. The transparent state sheets make actual layer defects visible
without allowing the background composite to conceal them.216 native tests pass.
Offscreen entry still includes inherited clipped singleton states; this control
does not solve later-full-drawing reuse at the screen boundary.

### Source Visibility Correction (2026-09-20)

The earlier explanation that the market group never moves off the wagon is
incorrect. Actual registered originals show the red figure moving about 75 px
relative to the wagon and building; selected exposed cloth, rails and wheels
are available in the footage. The stable review contains
`wagon-source-evidence.png`, its JSON and `wagon-source-motion.json`.
This does not establish that every hole is exposed: some areas remain covered
by figures in all inspected views. Zero accepted `clear_seen` is an inference
outcome, not proof of permanent occlusion.

Exact replay in `test/out/.market-rejection-diagnostic` reproduces the initial
contested envelope without differences and saves reusable initial RGB/evidence.
At plate (2403,760) and (2434,818), originals 84/116 already MATCH the initial
plate. The baseline nevertheless rejects them: tiny enclosed flat regions
inherit a foreground verdict, which spreads onto the surrounding ink. The
second point agrees in all 95 covering frames, but lies inside the closed
contested envelope and thus is not trusted. Elsewhere, positive raw background
decisions are removed by the subsequent 3x3 foreground dilation. Merely
relaxing color tolerance or replacing median matching with pair matching while
retaining the same disconnected tiny-region topology does not fix this.

The first local anchored-match correction reproduces old clear counts exactly
but restores zero transparent pixels (8 weak opaque pixels only); it is not
published. Source-pair non-ink matching likewise remains too restrictive.
Current experiments separate affirmative-clear mask priority from motion-based
linework ownership. Motion is only classification evidence; original source
samples, not optical-flow-warped artwork or inpainting, supply candidate RGB.
The accepted output still preserves all Claude drawings and placements.

### Transparent Missing Data

The owner requested transparent output where foreground never reveals the plate,
and reiterated that Claude's baseline is better than the rejected fill. The
accepted export now uses that exact baseline with data-coverage alpha, no fill.
`test/out/layers-market-pan/layer-0-plate.png` is 16-bit BGRA, with 52,992
transparent pixels. The 3,927,250 other RGB pixels, all 78 drawing files and the
placement manifest are unchanged. `layer-0-preview.png` shows checkerboard.

The rule is contested & clear_seen<=0; -1 means unmeasured and is reported
separately from zero accepted clear observations. In this actual clip all holes
are measured zero. The 33,347 pixels with 1-9 accepted views remain opaque but
explicitly low confidence. This is conditional on current segmentation, not
proof that the inferred background is correct or that these are the only holes.

`test/plate_alpha.py` exports alpha, reads legacy RGB and BGRA, resamples
premultiplied color/coverage, and composites clipped 8/16-bit states. Exterior
samples have zero color/alpha. Previews, sheets and both native judges now honor
coverage. RGB comparisons use only fully supported samples, with every unknown
still counted; entirely unknown results have null error metrics, never zero.
The extractor always writes evidence and exports transparent plate pixels after
all segmentation/state inference, so alpha cannot feed back into layer decisions.

All 58 native controls pass (0.461s). The current stable review includes all117
originals at24fps. Common-known RGB is unchanged over242,417,875 occurrences;
179,885 newly unknown occurrences and13,440 shared exterior-support unknowns are
reported, not called improved errors. No newly bad or healed comparable pixels.
Report `test/out/layers-market-pan/review/report.json` SHA256
`df134a700c271677d4836d1a2e4af1b01878d7f3329539b4fe94a714c2a0a705`.
Root rehashed all286 bound files and inspected the actual checkerboard PNGs.
The old opaque scores are retained as review/opaque-baseline-scores.json; the
heuristic reference was not rerun for this alpha-only export.

### Claude Market Continuation

The owner clarified that using Claude's clips for a separate diagnostic track
was not enough: continue his actual extraction work. His explicit next real-clip
experiment was inpainting the 52,992 plate pixels no frame showed clear.

`test/extract.py` now supports `--out FRESH --plate-evidence`, without changing
numerical extraction. The latter records first raw-verdict relearn clear-view
counts, the contested envelope, recovered pixels and exact camera poses.
Unmeasured columns use -1, never zero. Three focused tests pass.

The full native market run in `test/out/claude-market-plate-v1/baseline` matches
all 80 original Claude plate, state and manifest files byte for byte. It also
reproduces 52,992 zero-view pixels, 33,347 pixels with 1-9 accepted clear views,
and 72,562 pixels with at least 10 views that the plate relearns. Unit
`cadence-claude-market-plate-v1.service` completed exit 0 in 3:48.83,
RSS 4530180 KiB. No legacy results were overwritten.

`test/repair_plate.py` runs the proposed fill separately, so guessed colors
cannot affect masks, state extraction, placement or trust. Only contested pixels
with measured zero clear views change; the other uint16 pixels and every state
and placement file remain exact. Per-channel float32 OpenCV NS inpainting uses
radius 3; old RGB inside the hole is zeroed first. Seven controls pass.
Candidate `filled/` explicitly retains its unknown-mask/hypothesis provenance.

This candidate is rejected. Full-frame recomposition over 117 originals yields
927,572 baseline vs 938,216 candidate >30-code errors, 17,441 newly bad and
6,797 healed, out of 242,611,200 pixel occurrences. There are 179,885 changed
composited pixels. The mean max-channel error goes 2.697695 -> 2.700704 codes.
Inspected plate detail remains visibly fragmented: zero-clear pixels alone are
not an entire cleanly separated foreground silhouette, and unmasked context can
still contain figure artwork. This is not restored hidden scenery. The test
does not establish that a larger hole or lower reveal threshold would be safe.

`test/compare_layers.py` makes fresh original/baseline/candidate recompositions,
never reuses copied scores, and preserves actual soft alpha and clipped states.
Ten focused controls pass, including actual encoding, timestamp verification and
the case where opaque artwork hides all plate changes. Current media:
- `test/out/claude-market-plate-v1/review/comparison-24fps.mp4`: 117 frames,
  H.264 1920x392, 4.875 seconds, original24fps, not retiming.
- `test/out/claude-market-plate-v1/review/plate-unknown-detail.png`: before/guess.
- `test/out/claude-market-plate-v1/review/worst-new-damage.png`: full-resolution
  original7 comparison. Root inspected both stills, not a full-motion verdict.

Reports in that root:
- `baseline-report.json`: `e105fb9133f45f373311b32c9a440dee833be9c8d3839993f7f827d7e5d254e3`.
- `filled/repair-report.json`: `6a06e55edb8f02ea90e70f4a2230003be82e2d8d31f1fb19a08ec9fd2d80430c`.
- `review/report.json`: `29ec9d05410145aa77a721096a9dbd126bbb1c439c9559c86c527ceeb9083950`.

### Earlier S1 Diagnosis

After the owner redirected testing back to Claude's native files and footage,
the unchanged extractor was rerun on all 43 `work/shots/s1-day-pan` originals.
The fresh run is `test/out/native-resume-20260920-s1-day-pan-v1`, including
producer copies, source hashes, extracted PNGs and a fresh private legacy
scoring reference. Its report SHA256 is
`9859dbf566216d6192651542ad74590a715109f3362befa1a27eacfa69c26b3b`.
The retained `cadence-native-s1-resume-v1.service` exited 0 in 6:04.20 with
3664596 KiB maximum RSS; source and producer hashes are unchanged.

This produced 16 inferred layers/87 states, not semantic object identities.
Inspected sheets show narrow clothing/scenery fragments. Fresh heuristic
recomposition median is 1.786 codes, but 11.454% of scored interior pixels
exceed 30 codes. The reference judge is approximate, omits a 40-pixel border
and skips partly offscreen sprites, so these are not truth metrics.

`test/sheets.py` makes alpha-aware checkerboard previews without changing any
saved layer; seven focused controls pass. Actual sheets and input/output hashes:

- `test/out/native-sheets-20260920-v1/market-pan/`: Claude's saved four-layer,
  78-state result, not a new extraction. Layer 1 carries wagon/background parts.
- `test/out/native-sheets-20260920-v1/s1-day-pan/`: all 87 fresh states.

The native manifest's rounded camera geometry implies two disconnected plate
bands eligible for the fixed 20-observation rule. The lower band first enters
the image at frame 23, matching several thin layer births. Originals 22/23
show a continuous pan, not a cut. This suggests an observability problem but
does not establish which omissions cause RGB errors: unchanged same-motion
artwork can legitimately remain in a plate.

`test/support_diagnostic.py` now measures that distinction on all 43 actual
originals. Nine focused tests pass. Unit `cadence-native-s1-support-v1.service`
completed exit 0 in 14.07s, RSS 491212 KiB. Report:
`test/out/native-resume-20260920-s1-day-pan-support-v1/report.json`, SHA256
`57fb29388af02bc53b644eb47a367b1d7f2ec414d32a9cbd6e537a76dca3713e`.
Root independently rehashed all 139 bound input/output files without mismatch.

Full-frame max-channel errors, with clipped soft-alpha composition and no rim
excluded: 10,774,186 / 89,164,800 pixel occurrences exceed 30 codes (12.083%).
Of those, 9,886,039 (91.757%) are unpainted and below the 20-view rule;
882,284 are unpainted with sufficient support, and only 5,863 are painted.
Unpainted/low-support is 71.477% of the full population, with 15.512% exceeding
30 codes, compared with 5.473% in unpainted/high-support. Geometric plate-remap
support is complete in every frame; that does not mean the plate is correct.
These counts localize large errors, not semantic omissions or grain artifacts,
and differ in scope from the older judge. The observation gate is a strong lead,
not a proven sole cause. No threshold changes or replacement masks were applied.

Next native step: make insufficient observations an explicit uncertainty rather
than silently assuming background, test the extraction consequence, and retain
Claude's other real clips as regression cases. Do not simply lower the fixed
threshold or promote better source recomposition as correct recovered layers.

## Archived Synthetic Diagnostic Work

The following sections predate the native real-clip redirect. They remain
useful records, not the primary current experiment or new anime results.

## Measured Limits

Isolated controls in `eval/source_decomposition_controls.py` demonstrate:

- Camera-aligned pooling is exact for the camera-only control. The same held
  sprite moving 2 px/frame relative to the plate gains 200 extra pixels across
  five frames, even with perfect input masks and known holds.
- Two backgrounds differing at 20 permanently hidden pixels produce identical
  input frames. The input alone cannot distinguish them.
- Exporting a half-transparent composite crop with binary alpha produces a
  30-code error when placed over a different background.
- The old judge skips 42 visible pixels of a sprite partly outside the frame.

Receipt: `work/regression/source-diagnostics/source-decomposition-controls-v1/report.json`,
SHA256 `c1ddd0e2bff1df4fa0495827614fcd8fc963681a374c6428ccd87b8fc7ac8d5d`.
These are isolated falsification controls, not full-scene extraction results.
No threshold or algorithm changes were made to the extractor to conceal them.

## Cross-Scene Baseline

`probes/run_source_decomposition_baseline.py` runs the unchanged extractor on
all six existing fixtures, clean and grain, at native 1080p: 49 original frames
per case at 24 fps. Inference receives only image pixels, never fixture masks,
transforms, drawing IDs or clean backgrounds. Every refusal and exception stays
in the all12 result. No native threshold tuning or case exclusion is allowed.

Inputs are uint16 PNGs made directly from float32 source observations using
`round(float64(image) * 257)`. Maximum quantization error is 1/514 of an 8-bit
code; there is no 8-bit intermediate. Source hashes and round trips are checked.

The separate evaluator, `probes/score_source_decomposition_baseline.py`, binds
the complete all12 extraction graph before opening fixture truth. Its reader
in `eval/source_decomposition_manifest.py` composites actual PNG alpha, clips
offscreen sprites and checks full sampling coverage. Metrics in
`eval/source_decomposition_metrics.py` charge both missing foreground and
carried scenery, with empty/everything/perfect controls, plus RGB error.
Sampling coverage is geometric, not proof that an inferred plate is clean.
Aggregate silhouette metrics do not prove object identity or correct motion.

Initial combined readiness: 44 controls, 20 unchanged live/snapshot producer
pairs; `work/regression/source-diagnostics/source-decomposition-baseline-readiness-v1/report.json`,
SHA256 `79fbc83863360e73ff1c3e9b6836ff966dd99318f2232065086ecd7c5e2d7ce5`.
The subsequent evaluator has its own focused controls; it is not in that
initial readiness receipt. Do not edit frozen producers while jobs run.

Evaluator combined readiness subsequently passed all 57 controls in 7.710 s,
with 22 unchanged producer pairs. Receipt:
`work/regression/source-diagnostics/source-decomposition-evaluation-readiness-v1/report.json`,
SHA256 `cc8a7966144e7c81e716d51c1c5e590c864a1867a26764ab2f1f0a1c90cb459b`.
Session 25607 exited 0 and was reaped; GNU time 9.19 s, maximum RSS 212592 KiB.
This validates test orchestration, not the actual native extraction results.

Native extraction launched 2026-09-19 17:19:48 UTC in retained user unit
`cadence-source-decomposition-baseline-v1.service`, invocation
`02e21c62e9774b0784c08394d8b86f4e`, GNU time PID 2842874.
Output: `work/decomposition-bench/runs/source-baseline-v1`.
It completed exit 0 at 17:35:38 UTC, GNU time 15:49.61, maximum RSS 2653688 KiB.
All12 outcomes: four extractions (coast and courtyard-lift, clean/grain), eight
refusals, no crashes. Final root SHA256:
`aed5a791480517844eb7bc7e49778163ef0b9aeae14bc2f13f9eece848c50ef0`.
These are source decompositions, not new 60 fps videos. Reproduction command
(use a NEW output directory; the shown evaluation already exists):

```bash
./py -m probes.score_source_decomposition_baseline \
  --baseline work/decomposition-bench/runs/source-baseline-v1 \
  --baseline-sha256 REPLACE_WITH_ROOT_SHA256 \
  --out work/decomposition-bench/evaluations/source-baseline-v1
```

The root must be complete and hashed before evaluation. Do not run a third
heavy worker to evaluate it.

First partial native outcomes: entry clean/grain refuse at 59.33%/60.67%
contested plate area; platform clean/grain at 44.42%/45.23%. The existing gate
is `contested.mean() > 0.25`, after witness aggregation and mask morphology,
before segmentation, hold grouping or placements. Each retained all 49 inputs;
no output manifest exists. This gate measures applicability of the current
heuristic, not impossibility of a background or a test of recovered layer
motion. Clean cases refuse too, so grain alone does not explain the result.
Desk and forest-scout clean/grain also refused in the final run. Coast and
courtyard-lift clean/grain produced manifests. No gate was relaxed.

## Native Verdict

The independent evaluator completed exit 0 at 17:37:26 UTC, GNU time 1:14.89,
maximum RSS 1782356 KiB. It checked all 196 originals for the four extracted
cases; the other 392 expected originals remain attached to refused cases.
No input-preservation, malformed-manifest or evaluation failure was recorded.
Root: `work/decomposition-bench/evaluations/source-baseline-v1/report.json`,
SHA256 `94553f935339fe9eb5ff2654bf54c52704a27c7b4a1c1afb390206234c092ab2`.

| Case | Missing Foreground | True Foreground | Carried Scenery | RGB Error >4 |
| --- | ---: | ---: | ---: | ---: |
| Coast clean | 646492 | 2269952 | 1890075 | 4922879 |
| Coast grain | 1018359 | 2269952 | 3192694 | 9229289 |
| Courtyard clean | 1701834 | 6372912 | 948964 | 7799647 |
| Courtyard grain | 1720611 | 6372912 | 818048 | 13183315 |

Counts are pixel-frame occurrences across 49 originals per case, with
101606400 screen occurrences per case. Missing foreground is 27-45% of the
visible foreground union. This baseline is not close to pixel-perfect and is
not promoted. These measurements do not identify individual recovered layers.

The diagnostic review export completed exit 0 at 17:38:51 UTC, GNU time 37.33 s,
maximum RSS 1573528 KiB. Four videos and eight refusal records; each video has
49 frames at exact 24 fps, 1920x580 including labels. These are lossy resized
viewing aids, not pixel-perfect archives or interpolated results.
Root: `work/decomposition-bench/reviews/source-baseline-v1/report.json`, SHA256
`773436f7a29f41d69924c357d8fd3ab2d7591e5e4d1ca60359b054f34d1b0ec3`.
Videos: `cases/<key>/source-vs-recomposition-preview.mp4` beneath that root.
Worst-frame48 sample inspection of the grain cases shows a mostly absent coast
character and a partly removed courtyard sign. This is sparse frame inspection,
not a full-motion human review; numerical evaluation covers every original.

A separate two-frame contribution check rules out later-sprite overwrite at
those sampled pixels. Coast frame48 leaves 12749/14764 visible target pixels
without any sprite; courtyard leaves 20993/67288. All these uncovered target
pixels have plate contribution exactly one. Neither frame has a sprite pixel
completely hidden by a later sprite. Painted target/front pixels are within
four codes of their originals in these two frames only. The check reproduced
the saved full-frame metrics exactly. This locates the visible loss before
final compositing, but not yet before segmentation, pooling or state placement.
Receipt: `work/decomposition-bench/inspection/source-baseline-v1/frame48-coverage-diagnosis-20260920-v1.json`,
SHA256 `b9ff28ef8ae07fe9f4d5821cfeef449a5e6e2bcd575c2405bd802bf801cf1a17`.

## Registration Before Pooling

`cadence/held_layer_pooling.py` tests bounded masked SSD at integer placements,
then unions masks in the fitted reference-drawing coordinates. The masks,
held group and reference are supplied; they are not recovered by this module.
Source pixels stay unchanged and no RGB output is generated.

Sixteen focused tests pass. In the fixed three-frame control, camera-coordinate
pooling grows a 203-pixel drawing to 581 pixels; fitted-reference pooling keeps
exactly 203. Integer placements remain exact with the fixed 1.7-code independent
grain control. Scalar SSD agrees with every search candidate within 0.0001 RMSE.
Ambiguous, textureless, clipped, badly mismatched and boundary-winning searches
refuse the whole pool. A redraw outside the reference mask deliberately still
matches: this is a placement proposal, not an identity proof or calibrated
grain guarantee. This has not improved the native baseline yet.

Combined baseline/evaluation/pooling/review readiness: 83 tests in 11.199 s,
26 unchanged producer pairs, session25484 exit0/reaped. Receipt
`work/regression/source-diagnostics/held-pooling-review-readiness-v1/report.json`,
SHA256 `57f661b8459fd96f0c72ec28b9a6287159f2383d9ae71601edc6c634f95d95c3`.
An observation-only capture of inferred unpooled masks and holds completed with
four byte-identical baseline replays and eight retained refusals. It also saves
all49 final split masks before component grouping/filtering, so missing coverage
can be traced through split, unpooled entries and saved states.

Combined97 tests passed13.681s (GNUtime15.15s/RSS216640KiB),29 producer pairs
unchanged, session57478exit0/reaped. Readiness
`work/regression/source-diagnostics/source-hold-capture-readiness-v1/report.json`,
SHA256 `acdb3b4ea58a5a1147dcd3f049b58c38611a5e6a5f4bdee69d09eac574c7e291`.
Read-only review found no actionable blocker; fresh29-pair preflight26694exit0.
Capture unit `cadence-source-hold-capture-v2.service`, invocation
`2e18503867404298b42cc5e1a3a757b6`, output
`work/decomposition-bench/captures/source-baseline-v1`.
The first unit v1 failed because its CLI root SHA was mistyped; it created no
capture output and remains retained with its failure log. This is not a failed
algorithm replay. The v2 unit uses the freshly verified actual baseline SHA.
Capture elapsed6:09.18/RSS2653452KiB,58 inferred layers/542 runs, no mismatch
or failed replay. Root SHA256
`8272db0bac3a700f4e4f0224a120036c1c4dde76b2775f151653381fa6cb1387`.

## Captured Native Tests

Newest combined readiness:117 controls21.372s,33 producer pairs unchanged,
session15274exit0/reaped; GNUtime22.76s/RSS220384KiB. Receipt
`work/regression/source-diagnostics/captured-pooling-stage-readiness-v1/report.json`,
SHA256 `7a17bccd8f9797fd77ecdf6731b903e8d5e52db7eb366e405526520e8ec5989f`.
Fresh33-pair preflight64527exit0/reaped. All jobs below completed exit0 with
one numerical thread, retained active/exited; no heavy jobs remain running.

`probes/trial_captured_hold_pooling.py` authenticates the complete capture before
decoding originals and uses the fixed matching configuration. Largest inferred
mask chooses the reference, ties earliest. No truth enters inference. All542
runs retained:167 registration proposals,293 unchanged singletons,82 refused;
the eight baseline-refused cases also remain. Courtyard has zero proposals:
32 of its39 multi-frame runs have a clipped reference; the rest mismatch or
are ambiguous. No new mask is emitted for refused runs.

Native root `work/decomposition-bench/pooling/source-baseline-v1/report.json`,
SHA256 `35d333536ae73c589a89102df6990cda9d45b313a51400d8eda33217f8497b7a`.
Unit `cadence-captured-pooling-v1.service`, invocation
`0e07725c508148f78615436fb51bd78e`, elapsed1:36.63/RSS1177092KiB.
Among coast's167 proposals,153 masks shrink,11 grow,3 retain area. These are
shape changes, NOT native accuracy improvements. No RGB or new60fps rendering.
Metadata summary with full inherited/output byte-graph verification:
`work/decomposition-bench/inspection/source-baseline-v1/pooling-summary-v1.json`,
SHA256 `99732471d0fa88171fe0be45cdb1d2120f67df94e80cd98724a4725dd6aa7981`.

`probes/diagnose_decomposition_stage_coverage.py` evaluated all49 originals in
all4 extracted cases after verifying original pixels against independently
regenerated fixtures. Twelve-case/588-frame denominator retained:196 evaluated,
392 unavailable due to8 refusals. Missing visible-foreground pixel occurrences:

| Case | Final Split | Retained Unpooled | Saved Alpha |
| --- | ---: | ---: | ---: |
| coast-clean | 641214 | 646466 | 646492 |
| coast-grain | 1011968 | 1018325 | 1018359 |
| courtyard-lift-clean | 1742097 | 1742097 | 1701834 |
| courtyard-lift-grain | 1764553 | 1764553 | 1720611 |

The dominant omission is already upstream of grouping/pooling. In grain frame48,
the exact12749 missing coast target pixels and20993 courtyard target pixels are
already absent from final split masks; target coverage does not change in either
later transition. Across all49, coast grouping loses5252/6357 target occurrences,
and later steps lose net26/34; courtyard target coverage does not change at all.
Saved placement adds scenery coverage too, but its individual downstream causes
are not captured. Semantic mask absence alone is not an RGB-error claim.

Native root `work/decomposition-bench/stage-coverage/source-baseline-v1/report.json`,
SHA256 `2a6fa31bed13a741e47d9ca81ef9b3fd55e50538216bbbd8395956d5962be080`.
Unit `cadence-decomposition-stage-coverage-v1.service`, invocation
`f07dea8d9b1a4e83886d583947934db4`, elapsed51.72s/RSS1167252KiB.
Independent metadata-only postcheck joins every frame to the prior evaluator:
196 frames/1764 counter equalities, zero mismatches,92 JSON files rehashed.
No binary pixel recomputation in that postcheck. Summary
`work/decomposition-bench/inspection/source-baseline-v1/stage-summary-v1.json`,
SHA256 `8fb3e574b604368645a37d652278cdd83cab8141415a4f0d3bfa7218b5145eab`.

Next: source-only capture of the exact envelope/observability mask, region verdict
and pre/post cleanup, with faithful unchanged baseline replay. This distinguishes
late-entry/low-witness exclusion from region voting and size cleanup. Preserve
thin-strand and offscreen-entry controls, clean/grain pairs and all12 outcomes.
Do not grow masks or weaken refusal gates based on one scene. New pooling also
needs independent native mask/placement scoring before RGB use; smaller is not
automatically correct. Clipped-reference handling remains unsolved by this trial.

## Loss Decisions

Read-only inspection of unchanged `test/extract.py` identifies hypotheses, not
measured causes. The captured-stage evaluator must distinguish them before any
threshold changes. A semantic foreground mask is not always necessary: unchanged
artwork with the same camera transform and ownership can legitimately remain in
the plate. The two inspected targets are actual image failures, however:12737
unpainted coast target pixels and20960 unpainted courtyard target pixels exceed
four color codes in original-frame recomposition.

- Envelope: extract98-106 requires20 witnesses, more than10% disagreement and
  a2000-pixel connected blob. Final masks are clipped to that fixed envelope.
- Region verdict: reconstruct288-295 uses blurred8-bit luminance gradients;
  extract207-226 labels whole regions using outside/inside plate agreement.
  Weak or chromatic outlines may merge object and scenery before that verdict.
- Size/lifetime: extract185-191 removes components below400 pixels before
  envelope clipping; patches_of262-270 applies400 again after clipping can
  fragment them. layers_from606-611 requires at least3 observed frames.
- Association: layers_of312-324 uses first overlapping accumulated footprint
  in rounded camera coordinates, not independent object motion or identity.
- Pooling/placement: union_over_hold494-535 assumes camera-relative stationarity;
  states_of later chooses a home crop, fits within10 pixels, or saves own crop.
  Binary PNG alpha at630-632 also bakes fractional-edge composite colors.

Absent in final split marks means upstream segmentation/envelope/relearning;
present there but absent in retained unpooled entries means grouping/filtering;
present in unpooled entries but absent in saved placed alpha means downstream
pooling/state extraction/placement. These masks need not be nested. The capture
does not separate every substage: envelope_boxes are padded rectangles, not the
exact envelope; raw region votes and selected home IDs are not recorded.

The kernels are credible portable array/OpenCV operations, not hardware-specific
APIs. Components, label transforms and remapping now have tiny actual browser
checks below. The current49x1080p uint16 BGR stack alone costs
609638400 bytes; whole-scene allocations/latency are an offline harness, not a
demonstrated real-time browser implementation.

## Optical Flow Options

Owner clarification, 2026-09-19: candidates must be usable in a pure browser.
Native programs remain an offline test harness, not a license to depend on
native-only hardware APIs or a local helper. NVOF is excluded from the candidate
list. Prefer operations already exposed through OpenCV.js/WASM or ordinary
WebGPU compute. Browser feasibility and browser performance are separate checks.

The user's suggested methods are candidates for motion proposals, not a reason
to warp artwork densely. Estimate correspondences, group coherent motion,
fit layer transforms robustly, validate independently, then place held artwork.
Flow itself does not solve drawing changes, segmentation or hidden content.

Local inspection: RTX 5090, driver 610.57.04; OpenCV 5.0.0 exposes native DIS,
Farneback and PyrLK, but this build reports no CUDA devices and no NVIDIA
Optical Flow binding. That is a build limitation, not proof the GPU is unsuitable.
This capability inventory is historical, not approval to use NVOF. The next
small experiment uses bounded masked SSD template matching and integer mask
placement, both ordinary browser-implementable operations. Register unpooled
observations to one drawing reference, then pool in that drawing's coordinates
instead of camera coordinates. Masks and held groups are explicitly supplied
for these isolated controls; identity inference and subpixel alpha are not
solved by this experiment. No browser performance benchmark has run yet.

Actual browser primitive check completed in headless Chromium 152.0.7977.64,
using official OpenCV.js 4.13.0, with no Python/native matcher. Four controls
compare all 240 float32 masked-SSD score cells to a scalar JavaScript oracle:
unique translation, masked nuisance, equal minima and small deterministic grain.
All pass; three maps are exact, grain maximum absolute SSD discrepancy is
0.001953125. Equal minima are retained as ambiguous, not converted into a
motion decision. This verifies the primitive, not the complete pooling module,
native/browser bit equality, full-range conditioning or real-time performance.
Helper: `probes/browser_masked_ssd_smoke.js`. Receipt:
`work/browser-tests/masked-ssd-v1/report.json`, SHA256
`ddeef3b8095d67617c0deaf19fd5671389172acf4f68a621f20f930c83139356`.
Pinned asset `https://docs.opencv.org/4.13.0/opencv.js`, SHA256
`63366510248adf3a7eddf3e793dd825404efb7df3749f4d6f8557c7fa4ca8aa0`.
Initialization caveat: poll for `cv.Mat`, do not blindly await this build's
legacy self-resolving `cv.then`. The initial failed initialization was discarded;
the successful run used a separate headless browser, closed after completion.

Five further tiny actual-browser checks pass on the same asset/browser:
connectedComponents, connectedComponentsWithStats, distanceTransformWithLabels,
morphologyEx and fractional float32 BGR remap with explicit ones/border coverage.
All five default exports are available. Receipt
`work/browser-tests/extractor-kernels-v1/report.json`, SHA256
`ab3692c0eed889e5398c0073dfb1a51f55b21ee36e186dc53afd11e55ee2b34b`.
Control script lives beside the receipt, SHA256
`9586a30b730ca563444a49d5344f0edc554e0fd4acdd973be0d45d7d768abaa1`.
All18 Mats deleted, owned headless browser/shared tooltab closed. These do not
port the full pipeline, prove full-size numeric parity or establish performance.

Primary-source checks, 2026-09-19:

- [NVIDIA's application note](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note/index.html):
  NVOFA is native and available from Turing except TU117, not just RTX-branded GPUs.
  Excluded by the owner's pure-browser constraint.
- [WebGPU](https://gpuweb.github.io/gpuweb/) exposes programmable GPU work,
  not a standard NVOFA endpoint; the
  [WebCodecs metadata registry](https://www.w3.org/TR/webcodecs-video-frame-metadata-registry/)
  does not expose codec motion vectors.
- [OpenCV's default JS exports](https://github.com/opencv/opencv/blob/4.x/platforms/js/opencv_js.config.py)
  include Farneback and PyrLK, but not DIS.
- [ORT WebGPU](https://onnxruntime.ai/docs/tutorials/web/ep-webgpu.html) and its
  [operator list](https://github.com/microsoft/onnxruntime/blob/main/js/web/docs/webgpu-operators.md)
  establish a backend, not compatibility or real-time performance for a
  particular RIFE export. RIFE is a separate comparison, not approved artwork.
- [FFmpeg's motion-vector example](https://ffmpeg.org/doxygen/trunk/extract_mvs_8c-example.html)
  uses `flags2=+export_mvs` for supported decoders. Compression vectors are
  proposals, not necessarily adjacent-frame physical motion; their
  [source field](https://github.com/FFmpeg/FFmpeg/blob/master/libavutil/motion_vector.h)
  encodes past/future direction, not an exact reference index.

## Native Wagon Recovery Experiments (2026-09-20)

The source-visibility correction near the top of this document is decisive:
zero inferred clear observations does not mean the real footage never exposes
the wagon. Existing segmentation was rejecting visible cloth, rails and wheels.
No inpainting is part of this continuation. All experiments use actual native
`work/shots/market-pan` originals and retain the accepted baseline separately.

Negative branches, retained for reproducibility rather than promotion:

- `.market-pan-recovery`: local matching non-ink components restore no holes.
  Tiny flat regions enclosed by wagon ink still cannot reach exterior anchors.
- `.market-clear-priority`: preserve affirmative clear evidence after dilation;
  283 holes restored, but the main raw-verdict rejection remains.
- `.market-final-observations`: using the final split rather than the first
  relearn adds236 holes and changes7426 opaque pixels; full comparison adds4202
  common-known >30-code errors. Do not replace counts without accounting for
  their nonmonotonicity across splits.
- Pure source-pair flat-region agreement retains the same topology bottleneck.
- DIS stationarity evidence, even with coherent morphological foreground
  protection, wrongly restores real foreground arms/boots/skirts. Flow is
  classification evidence only, never an artwork warp. These candidates fail.
- GrabCut from automatic frame evidence misses the standing hooded figure.
  Full-frame anime segmentation also fails; automatic component-context crops
  protect the large walking group much better but can miss distant figures.
  SAM tiny automatic prompts are incomplete; unioning all variants consumes
  scenery. Neither mask family is physical alpha or background certification.

The useful partial candidate is `.market-coherent-recovery/layers`:
automatic largest-two contested-component crops,25% context, CPU ISNet at1024;
foreground probability>=.5, enclosed holes filled,3px rim, used only as veto.
Failed/unprocessed components refuse. Appearance support can cross ink but
must connect to >=300 uncontested pixels and >=25% exterior share. Source
samples first match the authenticated initial plate under existing tolerance;
then per-channel median/MAD rejects inconsistent eligible samples and requires
>=10 distinct ORIGINAL inliers. The accepted RGB is one actual registered
inlier source, never an average or generated completion. The initial21 target
frames are0,6,...114,116.

Appearance-only gives2700 additions but allows severe competing colors at
steep edges: one claimed ten-view pixel has nine light observations and one
dark occluder. Filtering observations before counting retains2015 additions,
rejecting1364 observations and685 pixel proposals. Maximum retained deviation
falls203.13->34.09 codes;69 retained pixels still have broad MAD limits above30,
so even this is not certified ownership.

Independent complete review: all2015 RGB values equal the recorded registered
inlier originals. All117 originals compared at24fps; common-known242417875
occurrences are RGB-exact unchanged.53633 occurrences become fully observed,
mean max-channel error5.01894,248>30. Every248 high-error occurrence has saved
sprite alpha0. Actual donor inspection shows wagon background where original
frames require foreground gloves/arms. This proves a second segmentation bug,
not a reason to contaminate correct background to conceal incomplete sprites.
Review roots `.market-coherent-comparison`, `.market-coherent-background-review`,
`.market-coherent-inspection`. Public unsuffixed aliases currently
`test/out/market-pan-comparison.mp4`, `market-pan-background.mp4` and
`market-pan-background-detail.png`.

Foreground diagnosis: global exterior agreement makes a whole flat-color region
scenery even where interior foreground contradicts a reliable plate. Source22
(1868,748),27(1765,784),28(1741,784) all fail before grouping/hold extraction,
inside their saved sprite boxes. State RGB already contains the correct source
art but alpha discards it. A private correction tests local trusted-plate
contradictions attached to existing foreground, then rebuilds drawing holds
using existing extraction APIs. Never expand alpha under old holds without
rechecking their drawing correspondence.

`guarded_background_reconstruction.py` tests removing the initial-color gate
and allowing opaque contested pixels to change. With21 targets it restores1946
holes and changes18559 opaque RGB pixels, but median opaque change is only0.56
codes: mostly grain/resampling, not removal of the baked-in figures. Do not
equate more changed pixels with better separation. Its broad-MAD ambiguity
ceiling refuses competing populations, not proof that the remaining population
is background. All unaccepted RGBA and original states remain unchanged.

The117-original semantic cache and foreground-mask experiment both completed.
The all117 pass must report temporal support too: ten adjacent originals do
not provide the same ownership diversity as ten of the previous sampled21.
Inherited any-hit component success is weak; e.g. original61 has only6 confident
pixels in a32261-pixel component. The full candidate retains8786 additions but
is REJECTED: it restores foreground clothing/hands. Example(3199,600) passes14
originals55..70 withMAD3.6-4.3codes while being foreground.1271 new additions
span fewer12frames. This is ownership failure, not grain/outlier failure.

Foreground-only full117 comparison heals17347 >30 errors, introduces1, exposes
2284 supported occurrences (none>30), loses7. New frame15 foreground joins
former separate14/16 drawing runs; existing hold budget reuses original14 on16,
causing that regression and all7 new unknowns. Future fixes must preserve old
drawing boundaries or strengthen source-only identity, not cherry-pick score
fallbacks. Separately original48's valid wrist mask is lost when camera-space
silhouette pooling meets a fitted state translation1px left. Pool in the same
state-local transform space used by the renderer, then recheck holds.

Combined experimental review `.market-combined-review` uses only the conservative
2015 plate plus the completed corrected foreground. It heals17347 common-known
>30 occurrences, introduces1;55801 become supported,164 of those>30. Unknown
193325->137531. This is improved but NOT a strict no-regression result. Current
public comparison alias is original/latest only at3840x1112, native1080p panels,
all117 frames/24fps.135 native tests passed. Accepted extraction remains frozen;
all workers/renders completed and no jobs remain running at close-out.

## Parallel Existing Track

The fresh V26 supported-context census completed exit0 in
`cadence-supported-v26-census-v1.service`, invocation
`bfb82e152fed442ea9be1b578787bdac`; retained active/exited, old PIDs gone.
Output: `work/regression/source-diagnostics/supported-context-population-v26-v1`.
Root SHA256 `925f84d84cf63e0559a4463c947c4e73020ef23e3f5610a7dd441036659255bc`.
Elapsed30:58.58/RSS1383160KiB. All12 counts:3010867200 total query pixels,
2985562274 accepted supported,1095478885 candidate occurrences,997731016
both-exterior and97747869 non-both-exterior. This is a census, not a new render,
calibration or proof of quality. Recipe freeze has not run.
Readiness SHA256 `9ca68a27fc39692655187d52de139845f28bf7696970402de58c4acbf6509dfe`.
Keep the two-heavy-worker limit, single numerical threads, retained units and
fresh output directories. Quiet logs do not establish a failed job.

Both previous independent reviewers finished successfully during the pause.
Paired mean V3 has no new measured regressions, but still leaves 233,856 unknown
pixel-frame occurrences and 2,083 inherited supported errors. GLS is rejected
for five grain-scene regressions. This is not an artifact-free result.
Nine supported-null replay drafts remain preserved but lack joint readiness;
the interrupted integration test has no recovered completion and is not a pass.
