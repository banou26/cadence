# Cadence Checkpoint: 2026-09-07

## Start Here

Owner paused research on 2026-09-07 until next weekend. Resume from
[PAUSE_2026-09-07.md](PAUSE_2026-09-07.md), then this file and RESEARCH_V17.md.
Do not start another experiment just to finish the checkpoint.

Latest experiment: [RESEARCH_V17.md](RESEARCH_V17.md), an opt-in one-way recovery
of stored fractional profiles from opaque endpoints. **Not promoted.** All twelve
cases and 72 videos completed, then the unchanged gate correctly returned a
nonzero status: entry, platform, coast and courtyard grain regress. Aggregate
errors fall 2,083 -> 1,832, but there are 442 newly bad occurrences and 13
amplified ones. Entry adds 408 new errors, with a worst increase of 27.7986 codes.
Desk improves 39 -> 3 without regressions; this does not permit scene-specific
enablement. All six clean cases and all support masks remain unchanged.

Keep V16 below as the accepted checkpoint and default comparison reference.
`--profile-recovery` stays off. All 1,618 tests pass; independent source-cost
replay checks all 5,373 selected texels with zero rounding-bound violations.
The implementation is numerically verified, but its visual acceptance fails.
The source-bound diagnosis in `work/regression/v17-diagnostics/next-direction/README.md`
distinguishes weak-background alpha errors from broken query/held-source error
cancellation. Investigate source-context diversity and matched-path nuisance
evidence next, not a scene-name switch, threshold sweep or whole-residual warp.
Independent full-map verification completed: 3,010,867,200 query-pixel occurrences
recounted across all twelve cases, with all 3,509 bound inputs/producers unchanged.
Both full six-scene reels are verified: 726 frames each at exactly 60 fps,
12.1 seconds, matching every current per-case decoded preview frame. Trial video
links and report hashes are in RESEARCH_V17.md. The complete native run is in
`work/regression/runs/v17-profile-v1`; all required sessions were reaped and no
required jobs remain running.

### Accepted V16 Checkpoint

Latest request: maintain six distinct regression scenes and rerun every candidate
on the whole set, not a rotating showcase. [REGRESSION.md](REGRESSION.md) gives the
new one-command twelve-case clean/grain runner and fixed-baseline rules.
[RESEARCH_V16.md](RESEARCH_V16.md) records the protocol and current exact-clean
contextual-composite candidate. The first full pack is complete: clean platform
unknown occurrences fall from 27,050,824 to 106,641, with no new supported errors.
Other clean cases also retain their prior supported accuracy. Grain output is
unchanged, including its existing defects and large platform unknown region.
Both original/current six-scene reels are linked in REGRESSION.md. The full pack
completed again through the cache with stricter dual-baseline and existing
error-amplification checks; every case passes both comparisons. All 1,598 unit
tests pass. The newest completed audit is
`work/regression/runs/v16-context-v2-gates/review/report.json`; use that directory
as the reference for the next full-pack candidate. Independent replay verification
also passed: all twelve cases, 588 sources, 1,452 render rows, 144 NPZ pairs and
all 72 video pairs match. Full decoding checked 6,984 frames and timestamps.
The two complete native runs are preserved; no required jobs remain running.
Latest-run reels are verified byte-identical copies of the original assembly,
bound to freshly decoded second-run previews by `replay-equivalence.json`.

The new courtyard case identifies another false-opaque decision on translucent
cloth, caused by weak background evidence despite 18 visible observations.
Detailed source-only evidence and the separately labelled oracle diagnostic are
in `work/regression/source-diagnostics/courtyard-lift-grain.md`. Address this shared
confidence problem across the full pack, not with a coordinate-specific fix.

### Previous V15 Checkpoint

The owner has now explicitly requested tests on other scenes to check
overfitting. Read [RESEARCH_V15.md](RESEARCH_V15.md) for the frozen-policy transfer
suite, fresh-source portability checks and independent-scene protocol. The six
native clean/grain trials and all audits are complete; the unchanged pipeline
does not achieve full coverage on any new scene. Grain supported-error counts
are 31 platform, 39 desk and 631 coast, with large separate unknown regions.
The v14 addition changes eight true-transparent platform texels but resolves
zero four-code output violations on the new scenes. Do not
continue tuning only the old tree/mortar crops or advertise this fixture as
evidence of general anime decomposition.

New original/current videos are linked in the v15 report. Red overlays mark
unresolved support; platform has large unresolved bands. A separate clean-only
exact-context audit finds that most rejected query pixels have identifiable
composite appearance despite unknown RGBA. The v15 renderer does not use that
result; the new v16 candidate implements the limited clean-only rule.
The other concrete next target is overly confident opaque endpoints: all three
worst grain errors use alpha 1 for truly transparent/fractional material.
Preserve this untuned trial; desk/coast are now inspected regression cases, not
fresh holdouts for future tuning. All 36 videos decoded/timing-checked, all
source/control checks passed, and no required processes remain running.

The owner accepted the remaining tree/mortar artifacts as documented limitations
for now and asked to continue. Read [RESEARCH_V14.md](RESEARCH_V14.md) for the
new empirical null-domain trial and its promotion decision;
[RESEARCH_V13.md](RESEARCH_V13.md) for exact screenshot localization,
moving-path grain controls and remaining false-foreground diagnosis;
[RESEARCH_V12.md](RESEARCH_V12.md) for the latest autonomous weak-background
recovery trials, [RESEARCH_V11.md](RESEARCH_V11.md) for the screenshot-driven grain-aware
refit, and [RESEARCH_V10.md](RESEARCH_V10.md) for the preceding experiments,
videos, remaining failures and reproduction commands. The v8/v9 results below remain the preserved
checkpoint history, not the newest experimental output. The project is
**not artifact-free or ready for general anime**.

Earlier v14 reviewed fixture video:
[Original versus empirical-null result](work/decomposition-v14/empirical-null-review-v1/grain/review/comparison-preview.mp4).
V14 lowers four-code output-error occurrences from 1,279 to 1,034: 245 resolved,
zero new. The source-only prior changes 1,051 false-painted canonical texels to
transparent; independent fixture audit finds no newly erased genuine artwork or
thin detail. All 655 v12 color refinements remain exact. Both clean/grain videos
pass full frame/timing checks, and the clean drawing arrays are unchanged.
The three newly reported tree/brick screenshot regions improve but still fail;
the worst error remains 129.610 codes. V13's precise diagnosis and v12's previous
reviewed video are preserved. Read the v14 limitations before continuing: these
are supplied-context fixture results, not recovered battle footage or a general
transparency certificate. Remaining artifacts are accepted for now, not solved.
V15 full suite: **1,545 tests pass** in 106.894 seconds during the v15 native
fits. The earlier v14 suite had 1,508 tests. Native fitting, rendering and
independent audits finished; no required jobs remain running.

The earlier pause checkpoint was pushed as `0e978d6445e8e3815ecedcfc9218492c94b5d4cf`
with **1,215 tests** passing in 48.544 seconds. No required jobs or development
servers were left running at that checkpoint.

Read this file, then [DECOMPOSITION.md](DECOMPOSITION.md). Detailed preserved
experiment notes are linked below. The README's plate pipeline and
[NATIVE.md](NATIVE.md) / [NATIVE_RESULTS.md](NATIVE_RESULTS.md) describe older
approaches; they are retained, not the current architectural direction.

## Owner's Contract

- Native/offline correctness comes first, with unrestricted compute/time for
  research. Browser/realtime optimization comes only after convincing results.
- Work per scene, recover persistent composited layers and their transforms,
  extract each layer's discrete drawings, then recompose intermediate placements.
- Character positions must interpolate too. Hold authored art changes; do not
  morph drawings, crossfade poses, or keep every character stationary on screen.
- Preserve grain in output, but keep it from driving motion or drawing changes.
  Exact source-pixel comparison alone is invalid under changing grain.
- The target is no visible artifacts, not a good average score. Tearing, missing
  thin details, ghosting and left-right placement jitter are unacceptable.
- Native HD integer placement is the approved current scope. Subpixel movement,
  blur, rotation/scale/skew stresses are deferred, not declared solved.
- For offscreen entry, prefer complete same-art observations from elsewhere in
  the shot. If a held drawing is viewport-truncated and interpolation exposes
  missing content, the next complete drawing may be used early as a whole.
  Never splice parts of different poses to hide the missing strip.
- Provide actual full videos for review, with original vs current result, not
  comparisons against outdated treatments. Inspect results independently too.
- Preserve previous work, proceed without repeated permission questions, and
  distinguish verified results from hypotheses.
- Every reconstruction candidate must run all six standing scenes in both clean
  and grain conditions. Preserve the fixed baseline, compare with the previous
  candidate as well, and report each scene separately. Do not tune only the
  latest screenshot or let gains on one scene cancel regressions on another.

## Checkpoint Videos

These three fixture videos are explicitly included in Git for this checkpoint:

1. [Source vs latest result](work/decomposition-v8/cross-art-budget1-observed-residual/entry/comparison-preview.mp4)
2. [Latest standalone result](work/decomposition-v8/cross-art-budget1-observed-residual/entry/result-preview.mp4)
3. [2x detail vs exact fixture reference](work/decomposition-v8/current-artifact-detail/detail-preview.mp4)

They cover the full two-second 1920x1080 offscreen-entry fixture at 60fps,
121 samples including the endpoint. They are not newly solved battle footage.
The source comparison holds original 24fps samples on the left. The detail
comparison instead uses exact intermediate fixture truth plus declared held
source grain on the left; labels make this distinction explicit.

Preview MP4s are compatible lossy playback copies. The local RGB8 masters are
lossless relative to supplied RGB8, not original RGB16. Their decoded bytes and
exact rational timestamps were verified. Earlier lossless playback stutter was
not evidence that encoded timestamps were wrong; use the preview for viewing.

## Architecture And Boundaries

1. `cadence/analysis.py`: immutable originals, separate spatial analysis,
   conservative temporal barriers and candidate scene scopes. It is a heuristic
   cut/transition screen, not solved dissolve detection or clean grain extraction.
2. `registration_graph.py` / `motion_discovery.py`: cached features, retained
   competing transforms, spatial training/holdout split and geometric cycles.
3. `material_identity_graph.py`: exact cached correspondence identities through
   paths. Lost witnesses cannot be replenished from unrelated parts of a model.
   Numerical closure and equal transforms do not establish one physical layer.
4. `integer_drawing.py` / `covariance_integer_drawing.py`: physical per-texel
   inverse fit `I = P + (1-alpha)*B` for exact integer translations, with
   `0 <= alpha <= 1` and `0 <= P <= 255*alpha`. Covariance weighting changes the
   objective, not measured support or numerical rank. General affine sampling
   remains separately implemented in `sampling_operator.py` / `inverse_drawing.py`.
5. `viewport_exposure.py`: whole-drawing offscreen exposure selection, latched
   within source intervals, with explicit unknown support and source anchors.

The successful artwork fixtures still supply clean below-layer backgrounds,
visibility/occluders, drawing IDs, canonical canvas and exact geometry. Those
inputs have NOT been recovered automatically from arbitrary anime. Image-only
motion experiments have a separate RGB-only boundary and do not feed the current
review renderer. Do not conflate those two experimental tracks.

## Reliable Results To Preserve

- The clean HD inverse-recovery and offscreen-entry controls work at integer
  placements, including thin/translucent details and complementary observations.
  v5 clean entry: 121 frames, no unknown output, maximum error 0.0003624 codes.
  Full-input clean covariance: maximum 0.000213623, no violations or unknowns.
- v5 crop-policy-v2 uses the whole next art early on eight of 61 frames, at most
  1/30 second. It matches its declared fallback reference exactly. That is not
  strict held-art timing. Occlusion gaps and numerical unknowns do not trigger
  viewport fallback. Do not regress this component while changing motion.
- The historical covariance audit fits 37 sources and holds out 12. The separate
  all-input experiment fits all 49. Its source scores are explicitly in-sample;
  never advertise the additional-input gain as a same-input solver improvement.
- Original source anchors with residual readdition are exact by construction,
  not independent heldout validation. All 49 float anchors were checked; the
  25 anchors shared by 24fps and 60fps grids are exact in standalone RGB8 masters.

## Noisy Artwork: Latest Numbers

All errors below use a 0..255 code scale and a four-code threshold. Counts are
output pixel instances across the whole clip, not unique canonical texels.

| Treatment | Maximum error | Pixel instances over 4 |
| --- | ---: | ---: |
| Historical 37-input covariance, no restored residual | 130.735 | 58,449 |
| All 49 inputs, independent covariance, no residual | 130.285 | 42,608 |
| Cross-art alias budget 0.25, no residual | 130.285 | 26,278 |
| Cross-art alias budget 1, no residual | 124.085 | 25,078 |
| All-input covariance plus actual source residual | 130.464 | 42,409 |
| Cross-art budget 1 plus actual source residual | 123.673 | 24,916 |

`cross_art_integer_drawing.py` fits independent per-art candidates and one shared
P/alpha candidate in supplied common coordinates. Each drawing must separately
pass a fixed source-cost budget before sharing a texel. Both budgets reuse the
same fitted candidates; target truth never chooses the budget. Support/count/rank
remain unchanged. Zero-noise bypass preserves independent arrays exactly.

This is an explicit unchanged-pixel prior, not an identity certificate. The
0.25 and 1 budgets introduce 6,271 and 6,525 NEW violations while resolving more
old ones. A camouflaged-redraw counterexample passes both budgets and still has
about 180 codes of novel-context error. Do not promote it because the average
improves or a selected earlier failure disappears.

Source residual artwork contamination falls from max 130.434 / RMS 0.32203 with
the old fit to max 4.28350 / RMS 0.13519 with all-input GLS, and max 4.24016 /
RMS 0.09799 with cross-art budget 1. These residuals are still not isolated true
grain. Readding them does not resolve uncertain opacity over new backgrounds.
The latest restored clip has zero clipping and unknown output, but real defects.

The connected-defect audit reproduces all 24,916 violations. Its largest
eight-connected region has 70 pixels in a 10x23 box at output 54, screen
`[5,202,10,23]`, max 123.673. The detail video visibly shows a damaged tree tip.
Independent audit checked source/producer hashes, all timestamps, and exact
sampled current-master crops and reference crops. This is not export corruption.

## Failed Approaches And Why

- Low-variation backgrounds plus grain make opacity/color weakly identifiable.
  At fixed failed pixels, alpha values 0, .25, .5, .75 and 1 can all satisfy the
  calibrated noise-energy scale yet differ by about 130 codes at a new background.
  Solver convergence and numerical rank are not artwork correctness.
- Alpha TV, foreground-color TV, color-line matting, scatter/ridge controls and
  selective foreground-color cohorts remain unpromoted. Some lower average error
  while erasing genuine material or damaging thin features. Read the frozen
  negative controls before retrying a generic smoothing prior.
- `contextual_color_transfer.py` limits uncertain-alpha error near observed
  backgrounds using convex same-art source pairs. Native novel contexts still
  fail at max 128 codes. Availability is not context-independent RGBA recovery.
- Oracle-clean grain subtraction tests only transport. Moving grain with layers
  can attenuate fractional-edge noise even when whole-frame RMS looks preserved.
- Mixed feature identities cause false trajectories; smoothing such trajectories
  conceals the cause and can produce the left-right jitter the owner rejected.

## Image-Only Motion: Latest Results

- Real battle: all 79 originally failing cycles switch feature identity at a
  join. Two numerically passing cycles also lack identity continuity. The graph
  preserves contradictions rather than treating loop closure as proof.
- HD RGB-only target availability at native resolution is 144/181 links in both
  clean and grain cases, versus 112/113 at 640-wide analysis. But persistent
  screen-space grain creates misleading stationary feature tracks.
- In grain, native global selection has 42 background-compatible and 97
  stationary choices. A fixed matched-bandwidth control changes these to 155/1,
  but loses fine entry evidence: target availability drops to 113/181.
- `alias_family_validation.py` forms complete-link parameter families on training
  correspondences, picks representatives by training fit/parsimony, and validates
  against other families on the unchanged holdout. It gains only two motions:
  640-clean 14->18 target, bandwidth-clean 15->16 background. Families remain
  unresolved, not semantic layers or uniquely certified physical motion.
- `proposal_pool_replay.py` restores the original bounded generator's omitted
  rivals without increasing its peeling budget. Guarded v2 reproduces all 1,086
  original discoveries and 3,201 retained geometry diagnostics, restores 88
  records from 86 incomplete pools, and adds no further supported motion.
  Historical flags on newly serialized records stay `None`. Both original
  `motion_discovery.py` and `camera.py` hashes are mandatory; v1's later camera
  audit confirmed unchanged inputs, but v2 enforces this before running.
- The fixed six-pair multiscale patch test weakens some stationary confounds but
  loses five-by-one-pixel moving ink after sigma-4 filtering. Patch-center labels
  are not ownership of an entire descriptor, filter halo or patch.
- The fixed neutral-axis projection `P = I - 11^T/3` adds unblurred color evidence.
  It removes additive equal-channel changes, not arbitrary grain. On the same
  69 questionable stationary/background-center witnesses, single-family
  stationary preferences are 66 raw, 43 sigma-4 and 27 chroma. But genuine front
  stationary preferences also fall 125 -> 107 -> 58. It is not a safe veto.
- Independent colored 5x1 ink: raw grain favors the wrong stationary candidate,
  sigma-4 loses contrast, chroma recovers the correct four-pixel displacement.
  Grayscale-only art remains unresolved; colored grain and clipping still fail.
  All 948 raw witness/competitor/score records replay exactly in the chroma study.

## Continue From Here

1. Keep the passing clean/offscreen behavior and the current explicit uncertainty.
2. The next architectural work is persistent layer ownership and drawing-exposure
   inference from RGB. The motion graph currently supplies evidence, not complete
   masks or trajectories. Integrate color/structure cues without equating absence
   of one cue with a stationary or transparent layer.
3. Address low-information opacity with an explicit, tested material/shape model,
   or retain uncertainty. More per-pixel optimization or looser thresholds cannot
   distinguish the demonstrated equal-evidence explanations by themselves.
4. Freeze source/candidate/settings hashes before oracle evaluation, retain all
   denominators and unknowns, and inspect full videos plus adverse crops.
5. Do not install a treatment into real-anime rendering on mean error, apparent
   support, exact source anchors or passing unit tests alone. Do not select
   transforms, masks, donors or thresholds using fixture truth.

## Files, Reproduction And Persistence

- Development root on this machine: `/home/banou/dev/cadence`.
- Use `OPENBLAS_NUM_THREADS=1 ./py ...`; this is the NixOS Python wrapper.
  `requirements*.txt` preserve native/optional model requirements. Heavy semantic
  model weights are not required for the synthetic unit suite.
- Full tests: `OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q`.
- The checkpoint's staged whitespace check reports one existing extra EOF blank
  line in `cadence/foreground_cohort_clustering.py`. It was retained to preserve
  that frozen experiment producer's bytes; it is not a test or runtime failure.
- Main reproduction commands and supplied-input caveats: [DECOMPOSITION.md](DECOMPOSITION.md).
- Detailed histories: [v2](work/decomposition-v2/README.md),
  [v3](work/decomposition-v3/README.md), [v4](work/decomposition-v4/README.md),
  [v5](work/decomposition-v5/README.md), [v6](work/decomposition-v6/README.md),
  [v7](work/decomposition-v7/README.md), [v8](work/decomposition-v8/README.md),
  [v9](work/decomposition-v9/README.md).
- Real source clips remain at `work/shots/street-busy` and `work/shots/market-pan`.
  The original implementation/input checkpoint is
  `work/checkpoints/2026-09-06-native-layered-v2/`. Preserve it.
- All pending native modules, probes, fixtures and tests are part of this Git
  checkpoint, including older experiments. Root `object_motion.py` is a retained
  legacy variant; active implementations are under `cadence/`. Do not mistake
  its presence for a second current API.
- **Git does not contain the entire 166 GB local `work/` tree** (measured at the
  2026-09-07 pause). Existing ignore rules remain, with explicit exceptions for
  selected research notes, audit evidence, frozen producer archives and preview
  reels. See PAUSE_2026-09-07.md for the latest preserved set. Raw footage, RGB
  masters, source arrays, fitted NPZs, model weights and most intermediate files
  remain local and were not deleted. A fresh clone has code, notes and selected
  reviews, not complete historical experiment inputs. Linked local-only artifacts
  may therefore be absent until regenerated or copied from this machine.
- Use new output directories: probes intentionally refuse overwriting frozen
  evidence. Some later probes import earlier `work/` fits/graphs; regenerate
  those prerequisites first on a fresh machine and pass their paths explicitly.
- Portable workshop conventions live in `/home/banou/dev/agent`. This file is
  the project-local technical checkpoint requested by the owner.
