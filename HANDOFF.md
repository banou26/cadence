# Cadence Research Handoff

## Output Location Override

Latest owner instruction (during the source-silhouette work): stop writing new
results directly in `test/out/layers-market-pan/`. Reuse exactly three
purpose-based subdirectories: `original/` for source videos, `aligned/` for
current candidate layers/media, `diagnostics/` for experimental controls and
reports. No numbered, dated, hidden, or per-run directories. Leave historical
results where they are; no cleanup/archive/migration was requested. This
supersedes ALL older flat-output rules below. See AGENTS.md.

## Current Resume Point: 2026-09-21

### Owner-Reported White Halo: Unresolved

The owner reports a white outline around the lone hooded character on the
right in source-clear-outline-comparison.mp4. This is a real extraction defect,
not merely low-resolution playback or source grain. The published latest video
has NOT been fixed or replaced in this continuation. Current aligned files
remain unchanged. Do not present a rejected contour trial as a corrected video.

test/audit_source_halo.py exactly replays11 layer3 frames against the published
review. Most bright contour pixels expose checkerboard through missing source
foreground alpha and unknown plate coverage. Some expose a known but incorrectly
bright plate. None of the sampled bright contour pixels has opaque foreground
alpha. Source homes with exactly zero fractional phase already fail:
F63(1631,483) source26.85/30.64/35.11, FGalpha0, platecoverage0, display208;
F98(1430,633) source17.89/25.38/25.85 with the same coverage failure.
F98(1315,691) is dark35..39 source ink but missingFG exposes plate141..155.
All6 reviewed halo positives are source ink1..2pixels outside both old and
expanded masks, not source-flat exterior anchors. See source-halo-seeds.json
and source-halo-frame-056/098/099/116.png, all in diagnostics/.

source_hood_background_audit.py examines all25 layer3 source states:9326 outer
3px-band sites lack complete render-plate coverage; only136 already have full
independent background support. All24 atlas taps of the6 critical foreground
omissions have zero eligible-clear votes despite63..68 visible source samples.
Do not loosen the clear-background gate to fill these genuine character strokes
as scenery. Zero eligible votes does not assert zero physical visibility.

Three contour controls were tried, with no promotion:
- Narrow raw-RGB GrabCut: existing alpha fixed, original3px ink band only,
  exterior/other-owner vetoes, then unchanged held-phase component checks.
  It restores NONE of6 critical points; global color models still discard the
  dark outlines. Its pure helper and counterexample tests remain in
  source_contour_completion.py; current output no longer represents this mode.
- Unrestricted outward dark-ridge prior: restores4/6, bright halo5250->2949
  across11 fixed native contours, but absorbs both reviewed canvas folds and
  adds350 actual background pixels inside L1S39 boxes. REJECTED. Intermediate
  masks/audit were overwritten by the next run, per owner output policy.
- Current diagnostic files source-contour-completion.json/npz use guarded
  ridge: original3px band;6px outward ray; dark contrast>=8each/12maxchannel;
  monotone outward with12code running slack; no bright bridge from seed;
  >=2 of last3 ray pixels must be unconflicted exterior source-flat anchors;
  strict independently observed B matching C within12 vetoes new additions;
  unique nearby ownership and unchanged whole-component phase source checks.
  Bright halo5250->3829(-27.1%), missingcoverage3194.18->2325.46(-27.2%). Only
  F63(1722,558) of6 critical positives is restored. The350 new box pixels are
  prevented, BUT F68canvas(896,765) stillalpha0->1 and F88(658,673).371->1.
  This also remains REJECTED for promotion, despite lower composite errors.

Independent audit_source_contour_completion.py saves source-contour-completion-
audit.json/png. All17 before-frame metrics exactly replay the published preview;
old909foreground and3620gap/wall controls stay unchanged. F36 remains an
uncertain mixed-edge label. A full video driver review_source_contour_completion.py
and6tests are ready but deliberately NOT run because of those ownership failures.
No new contour video exists.502 native tests pass with ResourceWarning as error.

Separate generic renderer issue: filtering complementary foreground and missing-
background support separately then compositing can invent partial coverage loss.
source_joint_sampling.py is an UNINTEGRATED exact sparse translated-texel
composition-before-integration control with14 tests. In the half-FG/half-BG
synthetic example it preserves coverage1 rather than .75. But an upper bound
on the actual11-frame halo says any joint coupling could recover only0.37% of
missing bright-contour coverage;3291/3858 bright unknown pixels have FGalpha0.
Therefore this renderer change is NOT a fix for the reported halo.

Next work must distinguish real attached character ink from scenery attached
to contaminated foreground seeds. Source RGB consistency or prettier source
recomposition alone cannot make that distinction, especially with co-motion.
Keep plate transparency honest; do not hide the problem with blur, a different
checker color, hard-coded layer IDs or coordinate-specific mask patches.

Final eight-spot topology audit (source_halo_topology.py, diagnostics/
source-halo-topology.json): F86canvas source(670,673) anchors to a detached255px
strip with no5x5/7x7 erodedcore, so a core guard could reject that one. However
F70canvas source(865,765) belongs to the110564px character-connected component;
its7x7 core has103428pixels and remains one connected component. Nearest7core
is4px away, overlapping genuine hood positives'4..5.39px distances. Thus a
generic thin-component/core test does NOT solve the important connected BG
contamination. No such gate was installed. All sessions completed/reaped.

### Latest Clear-View Outline Review

Latest experiment: diagnostics/source-clear-outline-comparison.mp4, original
LEFT/new experiment RIGHT, all117frames/source24fps/3840x1112, 4.875seconds.
This supersedes the joint video below only as the latest EXPERIMENT. Current
aligned layers/plate/manifest/comparison remain unchanged. Not60fps, not promoted.

The clear-background producer incorrectly coupled two questions: whether a
stable background observation exists, and whether foreground-covered samples
contradict it enough to replace the old plate. source_clear_support.py separates
them WITHOUT weakening the existing4clear/18span/12code-range gates or source
eligibility. Stable support grows17376->29471 atlas sites (+12095); all17376 old
chosen donor slots and RGB remain exact. Each RGB is one registered original
observation, not a temporal mean. Unknown support remains transparent. This is
conditional background evidence, not a certified background or a plate update.

source_clear_outline.py applies the SAME source-ink,2px-distance,>12code
contrast, strict background-tap support and unique-layer checks to the ORIGINAL
alpha seeds. Frozen independent phases and whole-component<=30source checks
remain unchanged. All11421 old joint fringe pixels survive;10499 additional
pixels in1292 new components pass, total21920. No RGB, plate, pose or source-home
change; the new masks are applied only in diagnostic render RAM.

Full117 review versus the prior joint control:7197 healed/0new>30codes,
23980healed/63new>10;0newlyunknown,2newlyobserved(neither>10). Mean max-channel
error2.5782068->2.5754953. Independent audit exactly replays9 frames. F99gray
object rim(275,874) is recovered(alpha0->1,error124.897->11.681); previous coat
repairs remain. The F36witness(1184,672) newly gains alpha0.394 and error
0.962->7.776. IMPORTANT: the native donor trace below places it on the blurred
hair silhouette; its old strict-background label is uncertain, not established
ownership truth. The numerical darkening remains measured. F88canvas-fold wrong
alpha0.371 is inherited and unchanged. Thus zero new>30 is NOT an artifact-free
or ownership-safe result. Native crops:
source-clear-outline-audit.png; full measurements:source-clear-outline-review.json.

Read-only source_background_support_audit.py exactly replays all117 donor
eligibility masks. Bracketed exterior ink adds329 stable sites but loses35;
remote exterior flats add128/lose3; combined457/38. None solves reviewed wagon
canvas/wood/wheel regions or F25snow/F72edge. The wagon fold is source ink in
all96 visibleframes,49 distant enough from currentFG, but lacks bracketing clear
flats. F25snow is incorrectly inside currentFG in97/100 or97/107 visibleframes.
No distant-clear donor there. These alternatives remain audits, NOT support
exports or mask fixes. Zero eligible votes still does not mean never exposed.

source_edge_matte.py has17 passing synthetic controls for a limited conditional
matte primitive, but is NOT applied to the clip. It requires independently known
B, a tightly uniform localF core, contrast and source-color-line consistency;
it preserves exact binary source fallback and refuses gamut violations. The
identifiability audit shows reviewed edges lack B support or violate localF
uniformity by50-203codes. At the newly recovered gray rim alpha is still only
bounded0.460..1 physically; a narrower0.545..0.712 assumes an invalid uniformF
core. Opaque intermediate-color ink is also indistinguishable from partialalpha
in a single observation. Do not describe the recovered binary fringe as matte.

Reproduce, after the preceding frozen source/phase controls exist:
./py test/source_clear_support.py
./py test/source_clear_outline.py
./py test/review_source_clear_outline.py
./py test/audit_source_clear_outline.py
./py test/source_edge_identifiability.py
./py test/source_background_support_audit.py
All outputs reuse diagnostics/.463 native tests pass with ResourceWarning as
error; full video decodes117frames and git diff --check passes. The next useful
work is registration-aware background contrast and repairing contaminated
ownership that vetoes genuine clear observations. Do not loosen thresholds or
infer semantic success from source recomposition alone.

source_clear_contrast.py is an UNINTEGRATED pure control with11 synthetic tests:
one-pass original donor reprojection versus the channelwise color envelope of
the exact positive bilinear source taps. It retains4/span18/range12 and>12
contrast, handles tiny positive invalid taps strictly, and demonstrates how a
conservative envelope can refuse genuine foreground. It is not a scene fix.
Initial F36 trace contradicts double-atlas filtering as the main cause: source
home35 C=(103.615,103.728,119.163), direct donor-to-home mismatch31.8..38.6codes,
while the second atlas sampling changes those donors only0.1..0.5code. The
previously quoted C=(122.545,121.121,137.416) belongs to TARGET36, not the home
source tap. Do not conflate the two or report direct reprojection as fixing it.

Final read-only trace: ./py test/source_clear_edge_bias.py, saved as
diagnostics/source-clear-edge-bias.json/png. Across34 common-clear original
donors F83..116, even the full direct color envelope stays30.7597codes away from
home35 C; the raw-positive-tap envelope stays29.2685away. Native enlarged views
show the point on the blurred upper-left braided-hair boundary, while later
drawings reveal awning there. Therefore the earlier strict-negative F36 label
in frozen audits is UNCERTAIN/mixed-edge, not proof the new alpha is wrong. The
old audit inputs are preserved, not silently relabeled. The higher composite
error remains real, and neither direct reprojection nor footprint contrast
solves it. Binary source-edge RGB, partial coverage and residual plate colors
still need joint validation. No special-case pixel correction was applied.

A possible next bounded control is to test the newly observed background RGB
jointly with these expanded fringes, rather than leaving the old render plate
fixed. Only303 newly supported sites differ from that plate by>6codes,22 by>30,
and9 were previously unknown. This replacement has NOT run and must retain
the ownership/coverage audit; stable inferred clear views are not ground truth.

### Latest Joint Review

Latest video: diagnostics/source-phase-joint-comparison.mp4, original LEFT,
joint experiment RIGHT, all117frames/source24fps/3840x1112 with exact clock
verified. Not60fps. Current aligned files are unchanged. This combines the
authenticated observed plate, all11421 already-proposed source fringe pixels
(9832prioraccepted plus1589newlypassing), and independent fractional placement.
Source RGB, homes, placement files and state files are unchanged; alpha additions
exist only in render RAM. It is still UNPROMOTED, not an artifact-free result.

Relative to current integer layers:48369 healed/2928 new>30codes;482204 healed/
29723new>10. Coverage:11602 newlyunknown,2397newlyobserved(4>30,54>10,mean2.277).
Relative to the previous observed-plate+9832fringe integer experiment:13625healed/
975new>30,429746healed/25121new>10,11607newunknown/0newobserved. Counts are
pixel/frame occurrences on common-known support, never pure artifact counts.
Worst frame by new>30 relative to prior supported control is25.

Independent actual-compositor audit (audit_source_phase_joint.py) confirms the
flagged coat edge now gains full alpha: F93(569,913) error40.80->1.79codes,
F94(568,913)20.31->13.22. Native crops show most stale red coat contamination
removed, with residual specks. F99snow(561,876)204.61->26.05; gray-object edge
(275,874) is still absent/error124.90. The F88wagon-fold background witness
still wrongly gains alpha0.371/error0.63->9.33. This ownership regression is
below the30code threshold, a concrete reason NOT to promote from aggregate RGB
scores. All909original positive and3620negative witnesses pass, but these six
are source-home frames, so do not generalize that pass to fractional motion.

Reproduce after the retained plate/proposal controls exist:
./py test/source_phase_fit.py
./py test/source_phase_outline_check.py
./py test/review_source_phase_joint.py --shot work/shots/market-pan
./py test/audit_source_phase_joint.py

Reports: source-phase-joint-report.json and source-phase-joint-audit.json;
native point/region review source-phase-joint-audit.png. The joint driver checks
exact state, mask, connected-component and held-frame phase rosters, original
RGB crops, and all producer/source hashes before rendering. Independent
source-phase-joint-bounds.json checks all281placements and finds zero positive-
alpha samples outside whole source-rectangle support, onscreen or offscreen;
this is not a matte/ownership guarantee.399 native tests pass
with ResourceWarning treated as an error. No new directories or parent-level
result files. The next work is proper edge matte/background ownership under the
measured transforms, not looser grain tolerances or blindly copying camera
motion. Do not merge the new fringe pixels into current layers before solving
the actual-compositor regressions and validating shifted ownership/coverage.

### Fractional Drawing Registration Control

Isolated experiment: diagnostics/source-phase-comparison.mp4, all117 originals
versus fractional single-drawing placement, source24fps,3840x1112, verified clock.
This uses the UNCHANGED current plate and masks, not the previous observed-plate
trial. Current aligned/layers.json, states, plate and comparison.mp4 are unchanged.
Do not promote the new video: it improves many RGB mismatches but does not solve
silhouette ownership, missing matte, or temporal jitter.

test/source_phase_fit.py uses OpenCV translation ECC with bounded local search,
analysis-only sigma0.8 denoising, eroded alpha cores, spatially separated16px
training/heldout blocks, rank-two texture checks on both partitions and independent
64px tile agreement. Camera residual is scored only, NEVER seeded or selected.
Fit physical translation is added to integer placement; rendering sampling phase
is its negative. Source homes and refusals remain exactly zero; bound is0.75px.
Source RGB is authenticated against chosen original crops. All77states and281
placements checked:77zero homes,74nonhome fits accepted,130refused. Accepted
heldout capped RGB error3.419->1.757 codes. This validates registration inside
an inferred mask, not that the mask is foreground. L1S39 includes demonstrable
canvas/wood/wheel pixels even in a7x7-eroded core. Tiny L2/L4 fits all refuse.

test/source_phase_render.py preserves exact zero/integer compositing, resamples
premultiplied single-source color and matte, expands fractional crop bounds and
keeps source-rectangle coverage separate from matte alpha. Strict source support
does not infer validity from a rounded alpha==1. No blend between drawing states.
test/review_source_phase.py checks all source/fit/state bindings, original homes,
held runs and exact placement roster, then evaluates native pre-quantized frames.
Commands: ./py test/source_phase_fit.py; ./py test/review_source_phase.py.

Full-shot common-known errors:11347 healed/1097 new>30codes;421495 healed/25433
new>10. There are11745 newlyunknown pixel/frame occurrences and0newlyobserved;
do not hide coverage loss in the common-known score. Worst frame by new>30 is25.
Receipts: source-phase-fit.json, source-phase-comparison-report.json; visual
diagnostics: source-phase-core-ownership.png, source-phase-coat.png.

Measured F93/F94 sampling offsets are(+0.31393,+0.02396)/(-0.28125,0), independently
confirming the earlier camera-phase clue. However the full actual compositor
still leaves the flagged coat point essentially unchanged: the missing mask and
stale coat-colored background are different defects. Motion-only control does
not remove the plate contamination. F88 background-fold witness(658,673) instead
changes alpha0->0.371 because the shifted inherited canvas fragment reaches it.
The old909positive and3620negative immutable witness pixels are source homes,
so their passing here is by construction, NOT independent motion validation.

Within-state acceleration proxy is not better: mean0.55262->0.55378px/frame^2,
maximum2 unchanged;30/158 triplets increase and21decrease. L1S41 center93 changes
0->0.9104, not proof of physical jitter but not a stability improvement either.
Ten held runs mix nonhome accept/refuse decisions. L1/L2 touch in67frames;28 have
different selected shifts, up to0.5px. Normal-size contact review shows no clear
open tear, so this is a structural risk rather than proven visible damage.

Exact independent replay (test/source_phase_damage.py) attributes1095 of1097 new
>30 errors to matte edges; only2 have opaque foreground on both arms. All11745
newlyunknowns are internal matte edges, none a source-crop/frame-boundary loss.
Their missing-opacity mass is1639.71pixels, none fullyempty or opacity<0.25;
this is partial exposure of an unknown plate, not floating-point roundoff.
Explicit source-bounds audit finds zero visible nonzero-alpha samples with an
out-of-original tap in this trial, including where known background could hide
missing foreground support. This does NOT implement the general offscreen-entry
next-drawing rule. Worst snow regressions reveal old foot/coat RGB in the plate
previously hidden by the binary source mask. F72 has a genuine contour-lightening
error, and F59(803,965/966) has two opaque boot/shin resampling regressions.

test/source_phase_outline_check.py replays ALL1071 frozen proposed components on
all77states at the SAME old target pixel coordinates, sampling raw original RGB
with independently fitted phase and strict source-tap support. Threshold30 is
unchanged. All40 previouslyrefused components (1589pixels) pass; all1031 previously
passing components (9832pixels) still pass, zero missing taps. F41component11 max
30.350->17.946. This is NOT an actually shifted-matte test and exports NO masks.
Do not call it recovered ownership or append these pixels to current layers on
that evidence alone. Receipt: source-phase-outline-check.json/png.

### Remaining Defects: Separate Ownership, Plate, And Sampling

Owner liked the corrected hooded silhouette but asked to continue fixing defects.
Current aligned/layers.json, sprites, plate and comparison.mp4 are UNCHANGED.
All new controls remain experimental in diagnostics/, no new directories. Native
market-pan originals only; no browser work, learned models, invented RGB or
manual inference regions.332 native tests pass with ResourceWarning as error.

The latest experimental video is diagnostics/supported-outline-comparison.mp4,
original versus observed-plate plus supported-edge reconstruction, all117frames,
source24fps,3840x1112, exact presentation clock verified. NOT60fps and NOT a
replacement for the current layers. Decoded frame99 visually reviewed. Fullclip:
35174 common-known >30 errors healed,2381 new;53321 >10 healed,5456 new;
2402 newlyobserved(6>30,63>10),0 newlyunknown. Still unpromoted. Comparison report
binds all sources, layers, plate, proposal masks and producers. Worst frame by
new>30 count is9(72 new). Reported counts are pixel/frame occurrences.

Three bounded controls explain the remaining issues:

1. Source-color fringe growth: test/source_outline_context.py, all77states,
   21391 proposed/20759 accepted/632 rejected pixels. Color-line and monotone
   outward-ramp checks recover the reviewed gray-object rim. But independent
   native crops prove they also expand wagon/awning background already embedded
   in foreground masks. Full117 review:11116 healed/0 new>30;26821 healed/623
   new>10;9146 newlyobserved(430>10,0>30). REJECT broad promotion despite lower
   error. Eroded-core inward guards do not solve this: they remove real gray
   fringe while keeping broad contaminated regions. Saved control includes
   exterior-region core-conflict veto and a running-minimum ramp constraint;
   comparing only to the previous sample allowed noise slack to accumulate into
   a darkening background stroke. Receipt source-outline-independent-audit.json
   and source-outline-independent-regressions.png expose the false positives.

2. Observed background recovery: test/source_plate_context.py, full117 uniform
   originals, whole saved-foreground envelope, no hand ROI. Source-flat exterior
   anchors plus <=4px color-compatible neighboring ink; never jump over a closer
   nonclear flat region. Need4 clear frames spanning18frames, <=12code range,
   and2 foreground-covered contradictions. Uses one registered original sample,
   not temporal averaging, inpainting or the old plate as ownership evidence.
   Float bilinear registration is still used and is NOT an exact source-pixel
   copy. Full-source control has17376 accepted atlas sites and1020 replacements
   (954opaque,66unknown). F99 snow error204.61->26.1. Plate-only full117:
   24850 healed/3264 new>30,6642 new>10,2391 newlyobserved(29>30). Its worst
   error F94(568,913),20.31->186.36, exposes a missing coat contour: the old
   plate was accidentally supplying character-colored edge pixels. Do NOT
   preserve dirty background or re-add scenery to masks to hide that problem.
   diagnostics/source-edge-context-plate-* holds fullsource trial; the separate
   source-context-plate-* is the stricter flat-only21-frame control. Every-sixth
   sampling missed valid clear-interval endpoints; all117 were examined WITHOUT
   relaxing thresholds. render_source_plate_context.py makes its full video.

3. Supported fringe recovery: test/source_supported_outline.py uses ONLY chosen
   accepted source observations from the plate evidence, never legacy plate RGB.
   Require every bilinear tap supported, source-ink within2px of current alpha,
   >12code C-B residual, no competing layer owner across the run, and entire
   connected additions consistent with all held originals<=30codes. All77states,
   11421 proposed/9832 accepted/1589 rejected. Saved masks/report:
   diagnostics/source-supported-outline.{npz,json}. It does NOT morph sourceRGB,
   change source home, state roster or poses. The reviewed false background
   fringes stay absent because they LACK accepted background support, not because
   ownership there was solved. The good gray-object rim is likewise unsupported.
   Root review: ./py test/review_source_outline.py --supported. Omitting the flag
   reviews the rejected broad fringe control in outline-comparison.mp4.

Specific phase finding, NOT an applied fix: F94 coat-cut pixel is inL1S41/home92.
Its21-pixel supported component is rejected by two F93 samples just over30codes
(maximum30.3502); F94 component max27.5058. Existing camera fractional offsets
relative to frozen integer placements are(+.31,+.02) forF93 and(-.33,+.02) forF94.
Using ONLY those offsets diagnostically reduces component mean/max source error
from21.33/30.35 to6.16/13.89(F93), and18.75/27.51 to6.08/16.53(F94). Same drawing,
shifted edge sampling; do not lower the threshold to force this component in.
Binary copied source fringes also mix the original background. Proper alpha
matting and phase-consistent placement are distinct from drawing interpolation.
Authenticated native trace: diagnostics/source-supported-outline-phase.json/png,
reproduce with ./py test/trace_source_outline_phase.py. It is evaluation only.
Independent source-supported-outline-audit.json/png/-f94.png confirms27396 added
held-frame occurrences, none offscreen or>30codes, all77 sourceRGB exact, and
retained sparse controls. Actual gray-object, boot and coat-hem edges are still
missing; existing wagon ownership errors are untouched. All owned render/test
and agent sessions completed/reaped; no work left running at close-out.

Other checks now reusable without deleted ancestry:
- source_ownership_controls.py --current authenticates retained witness receipts,
  original hashes and frozen boxes, then rederives regions. It does not regenerate
  guarded alpha or pretend deleted provenance exists. Current positives909/909;
  BG gap3508 and wall112 clear; extra F99 gray-edge positive still absent, snow/
  awning negative points correct. New receipt current-source-ownership-controls.json.
- review_source_defects.py scans all117 for coherent known-pixel mismatches,
  writes source-defects.png/JSON. Largest native failures are stale red-coat/boot
  pieces on snow, not grain. This is a judge, never an inference mask.
- source-motion-ownership.json/png: camera versus object prediction preferences
  are confounded by fractional camera sampling versus integer sprite placement.
  Both true boot and BG fold favor camera; their shifts differ only.05-.90px.
  Wider comparisons detect gray-object drawing change but the boot remains
  camera-consistent. Stationarity is NOT background ownership. Cross-state crop
  origin changes were not falsely treated as object transforms.
- strict_sample in source_plate_context.py rejects ANY forbidden contributing
  bilinear tap, including exterior. Previous cover>.999 admitted a1/1024 bad tap.
  Direct float maps preserved; aliased x/y arrays are copied independently to
  avoid the installed OpenCV5 alias issue. Shared reconstruct.py was not changed.

Next bounded work: phase-consistent drawing placement and foreground-edge
transparency against independently observed background, with true foreground AND
background-stroke controls. Keep source identity separate from ownership. Do not
take current good-looking recomp or zero new>30 in the fringe-only trial as proof
of correct extraction. Do not enlarge arbitrary halos to hide plate defects.
The one measured camera-phase correction is not permission to give every layer
the camera's motion; independent foreground agreement and uncertainty checks are
still needed before changing any physical placement.

### Prior Candidate: Source-Anchored Silhouettes


The owner requested visible missing character pieces be repaired, then liked
`source-anchored-layer-3-state-005-rgba.png`, with a specific remaining complaint:
background included at its lower-right. The bounded temporal correction below
now removes that patch. Keep the native test/ workflow, not another global
motion/retiming rewrite.

IMPORTANT OWNER CLEANUP: during final validation the owner deleted parent-level
result files, including guarded-layers.json and guarded-report.json. Do not
mistake this for producer corruption. Completed controls authenticated those
inputs before deletion; their historical bindings are no longer replayable.
Current aligned/ and diagnostics/ exports remain intact. The owner permits
regenerating needed inputs in a subfolder, not the parent. Do not restore all
historical clutter. The source-refinement/context producers still need their
guarded ancestry rebuilt and input routing adjusted before a fresh rerun.

New original-shot video: `test/out/layers-market-pan/original/original.mp4`.
It is a viewing H.264 encode of all117 original16-bit PNGs,1920x1080,24fps,
4.875seconds, no interpolation or comparison panels, no audio. The earlier flat
copy remains where it was. New routing is exactly the three subfolders above;
result_paths.py prevents core review/export helpers writing into the parent or
creating additional run folders. Historical parent-level data is input-only.

Root cause of disconnected sleeve confirmed by exact raw-split replay:
F63(1725,600), flat source region6005,418pixels,0 outside-envelope anchors,
91.866% trusted-plate agreement. The archived "background" contains the actual
character, differing by2.8codes, so the splitter labels its visible sleeve
scenery. All original/repaired raw/cleaned masks omit418/418; final guarded
pooling restores only1. This is NOT a resampling or pooling error. Evidence is
in historical guarded-fragments-*.png/JSON and the newer diagnostic controls.

`test/source_silhouette.py` now performs a source-only GrabCut hypothesis from
an existing alpha core. HardFG=5x5-eroded current alpha; missing alpha stays
probabilistic. Original16-bit RGB is untouched; analysis alone uses8bit/sigma.6.
Unanchored GrabCut is REJECTED: it restores sleeve but floods nearby gray wall.
The useful variant adds hardBG source-flat regions with>=300 exterior pixels
and>=25% beyond the current state box, excluding regions with any hardFG core.
No plate, semantic model, inpainting, manually drawn box, or RGB synthesis.
This restores the hooded character's clothing and preserves the actual opening
beside its raised staff, but does not solve walking-group wagon contamination.

`test/refine_source_states.py` streamed all77 states and all281 placements.
Input remains parent/guarded-layers.json+guarded-report.json; output is
`aligned/source-layers.json`, `source-report.json`, `source-plate.png` and flat
source-state PNGs. Same selected original, same physical translation, same
state count. Only crop-origin offsets change stored placement coordinates.
The producer records source-identity errors but never uses them for selection.
Raw source candidate:646713 state pixels added,66882 removed; direct per-layer
>30 identity counts7365->8719, including1944 in added pixel/frame occurrences.
Only18 added>30 occurrences are in layer3; most risk is in layers1/2.

`diagnostics/comparison.mp4` and comparison-report.json are the UNPROMOTED raw
source candidate, full117 at24fps with native panels. Versus guarded:145551
common-known>30 healed,50759 new;353571>10 healed,112299 new;58707 newlyobserved
(161>30),48754 newlyunknown; total unknown132928->122975. Net error improvement
is NOT an acceptance. Differentiate true FG loss from exposing a contaminated
plate when removing spurious FG. Do not re-add false alpha merely to game the
recomposition score. The saved focused source-composite-regression.png/JSON
traces F99 regressions to layer1/state43 alpha removals: the snowy area beside
the coat and the awning behind the head expose contaminated plate pixels;
the hanging gray object's thin boundary is a genuine foreground loss. All
three were probable-foreground fringes, with unchanged sourceRGB/placements.
Separate plate repair from boundary refinement; do not repaint scenery into
the foreground mask to conceal a bad plate. The diagnostic verified all input
bindings before owner cleanup and records that ancestry is now missing.

`test/source_ownership_controls.py` is evaluation ONLY, never inference seeds.
Pinned F56/F63 originals and flat-region producer verify actual positive and
negative regions. Current aligned source candidate recovers909/909 positive
pixels (F63 sleeve418+ink1; F56 sleeve428+collar62), with0/3508 foreground pixels
in the checked F56 real BG gap. The owner-flagged F53region6861 is a new
counterexample: bbox[1909,671,1920,691],112 wall pixels below/right of the staff.
Old alpha0, source alpha112, all were probable BG rather than hardFG seeds.
The region touches the cropped right image border and has no exterior anchor.
Later F56/F63 show it fully and keep all112 transparent; source RGB max gaps
4.40/5.81codes under(-60,0)/(-190,0) mappings. Exact hypothesis replay matches.
Receipts: diagnostics/source-ownership-controls.json and
diagnostics/source-hooded-border-diagnosis.json/native.png.

Completed bounded control: `test/source_border_context.py` tests border-
touching whole source-flat regions newly admitted by source segmentation.
It uses same-layer, same-art registered larger-context originals to veto a new
background region, not a blanket rule marking clipped borders as background.
Two distinct donor homes, exact observed support with margin8, low source-art
error, and <=10code region agreement required. It tested83 proposals across77
states and removed114 pixels in just layer3/state5: wall region6861(112) and
adjacent region7252(2). Originals55/56/57/63 support both decisions; genuine
clipped sleeve/hand proposals are refused because donor masks retain them.
No hand coordinates, recomposition score, RGB synthesis or plate used to choose
the veto. Donor masks remain hypotheses, not ground-truth ownership.

Current manifest: aligned/layers.json. Corrected transparent sprite:
aligned/context-layer-3-state-005.png. Before/after over checkerboard:
diagnostics/source-border-context.png. Independent validation confirms909/909
positive pixels retained,0/3508 wrong gap pixels, and flagged wall112->0 wrong.
All77 sourceRGB crops exactly match their original; other76 state files, all
placements and plate unchanged. Receipts: source-border-context.json and
source-border-independent-validation.json under diagnostics/. The latter notes
the subsequent owner cleanup. Full native suite:273 tests pass with resource
warnings treated as errors. Alpha-aware state sheets are in aligned/sheets-*.
The current full117 comparison is regenerated in aligned/ against source-layers
(the immediate pre-context candidate), not the now-deleted guarded baseline.
Completed at24fps,3840x1112 with verified117-frame presentation clock:114
composite pixels change,0 new>10 or>30 errors,10 newly unknown pixels where the
old plate lacks support. Those remain transparent, not invented. Original/current
video and decoded frame53 reviewed; full render session completed/reaped.

Other measured controls, not promoted:
- source_region_completion.py: local color prototypes/competing BG mean colors.
  F63 sleeve abstains because similar-color carriage fabric is also present;
  color alone cannot settle ownership. Reports under diagnostics/source-regions*.
- source_seed_conflicts.py: withdraw conflicting hardFG certainty, do not force
  old alpha to BG. Six controls preserve coat repair but remove only165 pixels
  in hoodstate10 and18 in groupstate23, leaving major wagon/ground contamination.
  Zero-conflict controls are byte-identical. Reports source-conflicts*.

### Fitted Mask Coordinates And Source Validation

Latest review: `test/out/layers-market-pan/comparison.mp4`, ORIGINAL /
EXPERIMENTAL MASK REPAIR, full117frames at source24fps, native1920px panels.
Current experimental manifest: `guarded-layers.json`; production receipt:
`guarded-report.json`; actual full-frame comparison: `comparison-report.json`.
`sheets-layer-001.png` through `sheets-layer-004.png` show every saved state
over checkerboard; `sheets-report.json` binds them to the guarded manifest.
`CURRENT.md` inside that folder is the owner-facing index. This is NOT60fps
retiming and NOT a pixel-perfect or correctly-owned-layer result.

Final guarded run keeps77states and all existing foreground alpha/RGB/source
placements. It proposes3740 unique new state pixels and rejects9 connected
regions containing169pixels;100 of those form the inconsistent boot edge.
3571pixels remain. Full117 comparison vs previous combined candidate:
1447 common-known >30-code errors healed, ZERO newly>30;
4269 >10 healed,301 newly>10;4603 newlyobserved,mean4.23111codes,
max29.61868,none>30;0 newlyunknown; total unknown137531->132928.
Those are pixel/frame occurrences, not distinct background pixels. Background
line ownership remains wrong despite the improved score, so do not promote the
candidate as clean decomposition. Original accepted `layers.json` is unchanged.
Full native suite216 tests passes with ResourceWarning treated as error.
Final independent `guarded-audit.json` verifies all281 placements/77states:
11943283 inherited foreground pixel/frame occurrences preserve alpha and RGB
exactly; all17250 new occurrences are subsets of the aligned proposal; the
1006 accepted/9 rejected whole components exactly match their bound validation
receipts. Original frames were not reread by this last structural audit; the
separate full117 comparison did decode them. Plate byteidentical. Final render
and native test sessions completed/reaped; no owned workers remain running.

All new files from this session are directly inside `test/out/layers-market-pan/`.
Existing directories and the original `layers.json`/drawing files were not
changed. Named flat manifests let experiments share that one directory. Historical
public sibling aliases and private result directories below are provenance/input
only, NOT the current review location.

Important correction: the old frame14/16 state boundary was a missing frame15
detection, not a demonstrated redraw. Actual source comparisons14->15/16 have
zero changed pixels under the existing judge. Layer4 is a small detached raised
arm/equipment fragment, not a whole person. Rounded camera coordinates move it
51px from14 to16 while its fitted drawing moves50px. Hard historical cuts restore
old missing alpha and are NOT a valid general fix. See
`drawing-boundary-diagnostic.png` in the current output folder.

New driver `test/refine_layer_states.py` authenticates the existing corrected-mask
cache and every original, retests raw held runs, and exports named flat files.
`test/fixed_state_geometry.py` reproduces legacy source selection and translation,
then pools raw masks in those actual fitted coordinates. The additive option
preserves all inherited foreground alpha/RGB exactly. No refitting, averaging,
inpainting, dilation, or per-pixel recomposition-score fallback is involved.
Retained-alpha mode now aborts a refused run rather than bisecting it and quietly
changing the source. The joint refitting implementation in `state_geometry.py`
is a rejected control, not a promoted replacement.

Completed controls, all117 originals, all using the same conservative2015-pixel
background plate (never a new plate estimate):

- `holds-layers.json`: hard old boundaries,79states; vs previous combined77,
 20 new/1 healed common>30 errors,16 newlyunknown. Rejected.
- `geometry-layers.json`: jointly refit masks/source,80states; vs holds,
 17444 new/6367 healed>30,5787 newlyunknown. Rejected; source reselection moved
 actual leg detail. See `geometry-evaluation.json`/`geometry-worst.png`.
- `fixed-layers.json`: frozen source/translation but replace alpha,79states;
 vs holds1900 new/2233 healed>30,4065 newlyunknown. Rejected; missing new raw
 detections must not erase existing positive support.
- `aligned-layers.json`: frozen source/translation, retain prior alpha, no hard
 old cuts,77states; vs previous combined140 new/2220 healed>30,0 newlyunknown,
 9011 newlyobserved(156>30), unknown137531->128520. Not accepted: source audit
 finds background-line pixels inside added foreground alpha.

The independent aligned audit verifies zero removed old foreground pixels,
zero changed inherited foreground RGB, zero source-cut mismatches, unchanged
plate, and no new cross-layer overlap. But of3740 unique added pixels,3357 have
only one raw mask witness. Frame40 background horizontal lines at x1251..1290,
y641..643 and x1306..1353,y616..617 pass <=30 source agreement throughout the
run and lie within1px of inherited alpha. Thus neither low reconstruction error
nor narrow rim adjacency proves ownership. Requiring two mask witnesses would
reject those examples but is NOT established as an ownership solution; that
diagnostic was not promoted into the algorithm. See `aligned-audit-*.png`,
`aligned-audit-preservation.json`, and `aligned-component-census.json`.

The next control, `--validate-added-components`, checks complete8-connected
added-alpha regions against every original in the held run at the frozen
placement. One >30-code contradiction or offscreen pixel rejects the entire
addition, preserving old alpha. This closes the inherited1200-pixel whole-state
budget loophole for tiny proposals, but still is source identity validation,
NOT foreground/background ownership. Do not call its accepted pixels correctly
decomposed just because the final comparison improves.

Next bounded work should address competing foreground/background evidence for
mask membership, using the frame40 background lines as a negative control and
real missing wrist/coat pixels as positives. Do not tune a color/count threshold
until these examples disappear and call it general ownership: many motions are
indistinguishable within a short held run. Preserve ambiguity/unknown support,
separate held-art identity from layer identity, and test actual other shots
before adopting a broader extraction change. No new output directories.
The layer3 sheets also show inherited offscreen-entry singletons with clipped
drawings; this preservation control does not yet replace them with a later full
drawing and clipped placement. That remains a separate required retiming case.

Reproduce this specific current experiment (no new folders):
```
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py test/refine_layer_states.py --name guarded --fixed-geometry --no-boundary-cuts --retain-prior-alpha --validate-added-components
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py test/compare_layers.py --shot work/shots/market-pan --before test/out/.market-combined-layers --after test/out/layers-market-pan --after-manifest guarded-layers.json --allow-artwork-changes --hide-baseline --panel-width 1920 --after-label 'EXPERIMENTAL MASK REPAIR'
./py test/sheets.py test/out/layers-market-pan/guarded-layers.json
```

### Earlier Native Recovery Work


The owner returned during autonomous work and was given fresh full117-frame
videos at `test/out/market-pan-comparison.mp4` and
`test/out/market-pan-background.mp4`, plus
`test/out/market-pan-background-detail.png` and the actual BGRA plate
`test/out/market-pan-background.png`. The comparison alias now shows the
**combined 2,015-pixel background recovery plus corrected foreground masks**,
ORIGINAL / CURRENT LAYER RECOVERY only,3840x1112 with native1920x1080 panels.
The background-only video still isolates the conservative2015-pixel recovery.
All videos are source24fps extraction checks, NOT60fps interpolation.
Accepted `layers-market-pan/` data remains unchanged. These are provisional
review results, not a no-regression promotion. Do not change that directory
during a bound run, including review files: some producers snapshot all files.

CURRENT private combined root: `test/out/.market-combined-layers`; review
`test/out/.market-combined-review`. Public report alias
`test/out/market-pan-review-report.json`. States/manifest copied exactly from
`.market-foreground-masks-v1/layers`, plate copied exactly from
`.market-coherent-recovery/layers`. Full117 comparison heals17347 common-known
>30-code occurrences and introduces1;55801 occurrences become observed,164 of
those still>30,7 become unknown. Total unknown193325->137531. One inherited
hold-boundary regression means the strict no-regression gate is NOT satisfied.
135 native tests pass. Completed render sessions exited/reaped; no owned jobs
remain running at close-out. No commit/push was requested or performed.

Private current candidate: `test/out/.market-coherent-recovery/layers`.
It retains Claude's manifest and all78 drawings byte-for-byte, changes only
2,015 previously transparent plate pixels, and selects actual registered source
samples. There is no inpainting. Eligibility uses automatic contested-component
ISNet crops as a foreground VETO, exterior-connected appearance support across
ink lines, and at least10 distinct originals after per-channel median/MAD
outlier rejection. Model absence is not background proof; failed/unprocessed
components refuse. The model runs natively on one CPU thread. No browser or
real-time performance claim has been tested here.

Full117 comparison: common-known RGB is EXACTLY unchanged;53,633 frame-pixel
occurrences become fully observed, mean max-channel error5.01894 codes,248>30.
All248 have saved foreground alpha0. Independent donor review shows correct
wagon canvas/rails/wheels/ground, while bad recompositions expose missing
foreground artwork. Every2015 recovered RGB pixel exactly matches its declared
registered source original. This is partial background recovery, NOT a clean
full extraction. Large inherited character fragments and unknown areas remain.
Reports: `.market-coherent-comparison/report.json`,
`.market-coherent-background-review/report.json`,
`.market-coherent-inspection/report.json`.

Concrete foreground bug: frame22(1868,748) and witnesses in frames27/28 are
inside the saved sprite bbox but alpha0 before holds/grouping. A flat region with matching
exterior background gets one global scenery vote, overriding contradictory
interior foreground color. Frame22's region has92.74% exterior agreement but
only193/1148 interior matches; witness difference134.674 exceeds allowance87.573.
State17 RGB is exactly original22; state19 RGB exactly original27. This is an
upstream silhouette error, not missing donor color or a transform problem.
See `.market-foreground-alpha-diagnostic/report.json` for authoritative witness
coordinates. Any enlarged silhouette must rerun hold/state checks, not silently
reuse holds validated on the old smaller support.

The all117-frame semantic cache completed: `.market-scene-foreground`,21 masks
reused and96 inferred on CPU1. Its8786-pixel recovery is REJECTED: it places
foreground clothing/hands in the background. Example plate(3199,600) has14
inlier originals55..70 and MAD3.6-4.3codes but is foreground. Incomplete semantic
masks plus consistent held art defeat counts/MAD; do not tighten a noise
threshold and call that ownership. Main conservative2015 candidate kept.

Foreground correction completed using local attached contradictions, existing
cleanup, and retested holds:4layers77states,281placements, original plate exact.
Its one >30 regression is frame16(1770,686),0->38.575codes. Newly detected frame15
joins prior separate14/16 drawing runs; existing hold logic chooses original14
for16 with a1px placement difference. This also causes all7 newlyunknown pixels.
See `.market-foreground-alpha-diagnostic/trial-review.json`.

Next bounded implementation: preserve established drawing boundaries as hard
upper bounds while allowing retested splits and assignment of newly visible
frames. Also fix mask pooling geometry: original48(1232,743) IS present in raw
and cleaned foreground, but pooling on camera coordinates and fitting the
saved drawing1px left moves alpha off it. Pool evidence in fitted state-local
coordinates, then retest drawing identity. Do not blindly dilate masks. Other
wrist cases47/49/50 are untrusted ink accepted by generous edge tolerance, a
different issue. Receipt: `.market-foreground-alpha-diagnostic/wrist-followup.json`.

### Earlier Checkpoints And Source Correction

IMPORTANT correction from actual source-frame inspection: the old claim that
the market group never moves off the wagon is false. Camera-registered originals
36/48/60/72/84/96/108/116 visibly reveal cloth, rails and wheels where the exported
plate has holes. See `test/out/layers-market-pan/review/wagon-source-evidence.png`
and its JSON, plus `wagon-source-motion.json`. The red figure moves approximately
75 pixels left relative to the backdrop; the wagon and building share the same
small residual camera drift. Zero `clear_seen` means no sample survived the
inferred foreground mask, NOT that no source frame reveals the background.
Examples: plate (2403,760) and (2434,818) have zero accepted views but visible
background in originals 84 and 116. The old no-differential-motion explanation
below and in the extraction module's historical prose must not guide new work.

Current autonomous work is source-only background recovery, preserving Claude's
78 drawings and placement manifest. The first narrow local-match correction
(`test/recover_background.py`, `extract.local_background_clear`) reproduces all
original clear counts exactly but restores only 8 low-confidence opaque pixels
and ZERO transparent pixels. This trial is ineffective and is NOT published to
the stable results folder. No inpainting or guessed RGB. Private trial root is
`test/out/.market-pan-recovery`; retained recovery unit exited 0. Next experiments
inspect the exact rejection mechanism and use source-to-source evidence rather
than require agreement with a potentially contaminated median plate. Do not
mistake the unmodified stable plate/review below for an improved extraction.

Owner result-path preference: use ONE stable folder per real clip, for example
`test/out/layers-market-pan/`. Refresh review media under its `review/` directory
in place and always link those stable paths to the owner. Do not make the owner
find numbered v1/v2/v3 run directories. Current review video is
`test/out/layers-market-pan/review/comparison-24fps.mp4`; current plate detail is
`test/out/layers-market-pan/review/plate-unknown-detail.png`. Current review is
Claude's baseline versus that same baseline with unknown-background alpha, NOT
the rejected fill. Historical experiment paths below are
provenance, not the user-facing review location. Any necessary temporary staging
or archived evidence must stay out of the owner's normal results workflow.

Current owner request: missing background data must be transparent in the actual
layer output. `test/out/layers-market-pan/layer-0-plate.png` is now 16-bit BGRA:
52,992 pixels have alpha 0, all 3,927,250 remaining RGB pixels match Claude's
plate exactly. All 78 drawing PNGs and layers.json remain byte-identical.
`layer-0-preview.png` is the checkerboard viewing aid; `plate-support.json` names
the evidence rule and counts. No invented background is used. Alpha represents
observed-data support, not a claim of correct segmentation or physical opacity.
Zero clear-view counts are transparent; unmeasured contested pixels are also
transparent but counted separately. The 33,347 contested pixels with 1-9 clear
views remain distinct low-confidence data, not guaranteed clean background.

`test/plate_alpha.py` provides export, premultiplied sampling and alpha-over.
Future extract.py runs always export evidence and this alpha. Previews, sheets,
score.py and support_diagnostic.py honor missing data, never score it as perfect
black, and count it explicitly. Sampling beyond the plate has zero RGB/alpha,
not repeated edge coverage. All 58 native controls pass. Actual full117 review
completed exit0; common-known 242,417,875 pixel occurrences have IDENTICAL RGB
errors before/after. 179,885 occurrences become unknown; 13,440 additional
geometric border occurrences were unknown in both arms. This is honest support
reporting, not a better extraction score. Review report SHA256
`df134a700c271677d4836d1a2e4af1b01878d7f3329539b4fe94a714c2a0a705`;
286 bound files independently rehashed unchanged. The legacy opaque score was
moved to review/opaque-baseline-scores.json; full heuristic-reference scoring was
not rerun, and it must not be mistaken for the current alpha-aware result.
No jobs remain running. The owner explicitly prefers Claude's baseline over the
failed fill, so retain his art/placements and do not revive or build on that fill.

The owner clarified again: continue CLAUDE'S EXTRACTION WORK, not merely use
his clips for another diagnostic track. Current implementation is his explicit
next market-pan experiment: fill the plate pixels no frame shows clear, after
freezing the extraction, without feeding guessed colors back into segmentation.
`test/extract.py` now has opt-in `--plate-evidence` and a fresh `--out` path;
its numerical extraction is unchanged (three focused controls pass).
`test/repair_plate.py` fills only `contested & (clear_seen == 0)` using native
OpenCV NS inpainting, preserving all other pixels and drawing/placement files.
Seven controls pass. Filled pixels remain explicitly unknown hypotheses.
Unmeasured counts are -1, not zero; 1-9 clear views are not labeled recovered.
The full 117-original market run completed exit 0 in 3:48.83 (RSS 4530180 KiB)
under retained unit
`cadence-claude-market-plate-v1.service`, invocation
`704a14d1bda74b899ce5075b12938435`, root `test/out/claude-market-plate-v1`.
All 80 plate/state/manifest files match Claude's saved market baseline byte for
byte, and 52,992 zero-clear-view pixels exactly reproduce his handoff.
The candidate fills those 52,992 pixels only, preserving drawings/placements.
The trial is REJECTED: plate detail remains visibly fragmented, and full-frame
recomposition adds 17,441 new >30-code errors while healing only 6,797, across
117 originals. Baseline/candidate >30 counts are 927,572/938,216 out of
242,611,200 pixel occurrences; 179,885 composited pixel occurrences change.
There are also 33,347 contested pixels with 1-9 accepted clear views that were
not relearned. Zero-only inpainting leaves contaminated context around the hole.
Do not claim hidden background recovered or promote this filled plate.

`review/comparison-24fps.mp4` is the actual original/baseline/guess video,
H.264 1920x392, all 117 frames, 4.875s, exact24fps presentation timestamps.
`review/plate-unknown-detail.png` clearly shows the failed plate completion;
`review/worst-new-damage.png` contains full-resolution panels at original7.
Three evidence-export, seven fill and ten comparator controls pass. No owned
jobs remain running. Current reports under that root:
- `baseline-report.json`: e105fb9133f45f373311b32c9a440dee833be9c8d3839993f7f827d7e5d254e3.
- `filled/repair-report.json`: 6a06e55edb8f02ea90e70f4a2230003be82e2d8d31f1fb19a08ec9fd2d80430c.
- `review/report.json`: 29ec9d05410145aa77a721096a9dbd126bbb1c439c9559c86c527ceeb9083950.
Next continuation must improve foreground/background separation and identify
usable background context before another fill; do not blindly enlarge the hole,
treat 1-9 views as confirmed background, or feed guesses back into segmentation.
The s1 observation-gate diagnosis below remains recorded, but is not the current
implementation priority. No browser work or new synthetic benchmark is planned.

Owner correction after the browser/gallery detour: continue native work using
Claude's `test/extract.py`, `test/reconstruct.py`, `test/score.py` and actual
`work/shots` clips. Browser compatibility is a constraint, not the current test
platform. Stop expanding browser checks and synthetic-fixture experiments as
the main track. Existing diagnostic artifacts are retained, not promoted.
The saved `test/out/layers-market-pan` matches Claude's 78-state/four-layer
handoff and has actual anime contact sheets under `sheets/`. `s1-day-pan` output
was explicitly stale and has now been regenerated into a fresh private test/out
directory with unchanged native scripts. Do not overwrite legacy results.

Read `RESEARCH_SOURCE_DECOMPOSITION.md` and Claude's 17:15 UTC handoff in
`coms.md` first. The historical September 12 notes below are preserved, but their
running-reviewer statements are superseded: both old reviewers completed.
Paired mean V3 has no new measured regressions, not an artifact-free result;
233,856 unknown occurrences and 2,083 inherited supported errors remain. GLS
has five grain-scene regressions and stays rejected.

Native `cadence-native-s1-resume-v1.service` completed exit 0, invocation
`e88436aa512744a485052285ba4f13d9`, elapsed 6:04.20, RSS 3664596 KiB, output
`test/out/native-resume-20260920-s1-day-pan-v1`. All 43 real originals were used;
16 inferred layers/87 states, with fresh private legacy-reference scoring.
Report SHA256 `9859dbf566216d6192651542ad74590a715109f3362befa1a27eacfa69c26b3b`.
Inputs and the three original native scripts were unchanged before/after.
The result is BAD: sheets show bands/fragments, not complete character layers;
legacy heuristic score has 11.454% interior pixels over 30 codes despite median
1.786 codes. This score is not truth and excludes a border/partly clipped states.

Native alpha-aware sheets are under `test/out/native-sheets-20260920-v1/`,
with `market-pan/` from Claude's saved result and `s1-day-pan/` from this rerun.
`test/sheets.py` and its seven passing tests only visualize saved states.
Observation-count geometry is the next lead: many s1 layer births at frame 23
match a >=20-view plate band entering the frame. Adjacent originals show no
scene cut. This is not yet a causal extraction-error attribution. The small
native `test/support_diagnostic.py` passed nine tests and evaluated all 43
originals against saved plate/layers, with no threshold or extraction edits.
Run `test/out/native-resume-20260920-s1-day-pan-support-v1` completed exit 0
in 14.07s, RSS 491212 KiB. Retained unit `cadence-native-s1-support-v1.service`,
invocation `f674534cd1e0423c8c7bafd1a187cc29`; no owned native jobs remain running.
Report SHA256 `57fb29388af02bc53b644eb47a367b1d7f2ec414d32a9cbd6e537a76dca3713e`.
All 139 bound input/output files rehashed unchanged. Of 89,164,800 full-frame
pixel occurrences, 10,774,186 exceed 30 codes after recomposition (12.083%).
91.757% of these errors are unpainted and below the 20-view eligibility rule;
99.946% are unpainted overall. The low-support/unpainted group occupies 71.477%
of the image population and has 15.512% over30, versus 5.473% in high-support/
unpainted. All frames have full geometric plate-remap support, not black holes.
This localizes failures but is not a causal ablation or noise/artifact verdict.
Next: examine/replace the fixed eligibility assumption in the native extractor
without treating low evidence as confirmed background; compare on Claude's
other real clips. Do not blindly lower WITNESSES or expand every mask.

All older
capture/pooling/stage/census jobs completed exit0 and remain retained. Check
authoritative unit state before launches. Limit remains two heavy workers, one
numerical thread each, fresh directories; never rewrite frozen producers.
The source-decomposition baseline, independent evaluator and preview exporter
all completed exit 0. Their retained units are active/exited, not running.
All12 outcomes: four extractions (coast/courtyard clean/grain), eight refusals.
All196 extracted original frames were evaluated, with zero input-preservation
failures. The extraction quality is BAD: 27-45% of visible foreground is absent
from saved foreground masks, with carried scenery and substantial RGB errors.
Do not promote this as a pixel-perfect extraction or improved interpolation.

Final roots under `work/decomposition-bench`, all `report.json`:

- `runs/source-baseline-v1`: `aed5a791480517844eb7bc7e49778163ef0b9aeae14bc2f13f9eece848c50ef0`.
- `evaluations/source-baseline-v1`: `94553f935339fe9eb5ff2654bf54c52704a27c7b4a1c1afb390206234c092ab2`.
- `reviews/source-baseline-v1`: `773436f7a29f41d69924c357d8fd3ab2d7591e5e4d1ca60359b054f34d1b0ec3`.

Four diagnostic videos are under the review root's `cases/<key>/` directories.
They show ORIGINAL24 vs RECOMPOSED ORIGINALS24, not60fps. Root inspected worst
frame48 of coast/courtyard grain; character/sign disappearances are visible.
No full-motion human inspection claim. Frozen producers remain unchanged.

The user clarified that candidate methods must run in a pure browser. NVOF and
native-only helpers are excluded; native code is only the offline harness.
The new isolated experiment registers unpooled held drawings with bounded
masked SSD, then pools masks in drawing coordinates. Sixteen controls pass;
camera union581pixels becomes exactly the authored203pixel mask in its fixed
three-frame control. Supplied masks/holds/reference, no native repair claim.
Combined83 controls/26 producer pairs are frozen in
`work/regression/source-diagnostics/held-pooling-review-readiness-v1/report.json`,
SHA256 `57f661b8459fd96f0c72ec28b9a6287159f2383d9ae71601edc6c634f95d95c3`.
Observation-only capture completed with four byte-identical extraction replays
and eight retained refusals:58 inferred layers/542 runs. It saves final split
masks before grouping and unpooled masks/inferred holds. Root
`captures/source-baseline-v1/report.json` under work/decomposition-bench, SHA256
`8272db0bac3a700f4e4f0224a120036c1c4dde76b2775f151653381fa6cb1387`.
Combined97 controls/29 producer pairs are frozen in
`work/regression/source-diagnostics/source-hold-capture-readiness-v1/report.json`,
SHA256 `acdb3b4ea58a5a1147dcd3f049b58c38611a5e6a5f4bdee69d09eac574c7e291`.
Read-only review found no blocker; fresh preflight26694 exit0/reaped. The first
launch unit v1 failed input validation due to a mistyped SHA before creating any
output. Its failed unit/log are retained; v2 uses the verified correct SHA.
Actual Chromium/OpenCV.js primitive check passed4 controls/240 SSD cells,
receipt `work/browser-tests/masked-ssd-v1/report.json`, SHA256
`ddeef3b8095d67617c0deaf19fd5671389172acf4f68a621f20f930c83139356`.
This does not port the full module or prove real-time speed.
Five more actual browser kernel tests pass: connected components/statistics,
labeled distance transform, morphology, fractional remap. Receipt
`work/browser-tests/extractor-kernels-v1/report.json`, SHA256
`ab3692c0eed889e5398c0073dfb1a51f55b21ee36e186dc53afd11e55ee2b34b`.

Newest combined readiness:117 tests21.372s,33 unchanged producer pairs,
`work/regression/source-diagnostics/captured-pooling-stage-readiness-v1/report.json`,
SHA256 `7a17bccd8f9797fd77ecdf6731b903e8d5e52db7eb366e405526520e8ec5989f`.
Native completed roots under work/decomposition-bench:
- `pooling/source-baseline-v1/report.json`: `35d333536ae73c589a89102df6990cda9d45b313a51400d8eda33217f8497b7a`.
  All542 runs:167 proposals (coast only),293 singletons unchanged,82 refused.
  No RGB render or native proposal-accuracy score. Smaller masks != better masks.
- `stage-coverage/source-baseline-v1/report.json`: `2a6fa31bed13a741e47d9ca81ef9b3fd55e50538216bbbd8395956d5962be080`.
  All196 extracted originals evaluated; eight refusals/392 unavailable slots kept.
  Dominant missing coverage already occurs BEFORE grouping/pooling. Grain frame48:
  coast12749 target pixels and courtyard20993 absent at all three captured stages.
  Independent metadata join matches all196 saved-alpha counts to prior evaluator.

Next priority: locate upstream omission inside exact envelope/observability,
region verdict and cleanup stages. Current capture only records their final mask;
envelope boxes are NOT exact envelope masks. Do not merely grow masks or relax
refusal thresholds: that can carry scenery. New source-only evidence must be
frozen before truth scoring and all12 outcomes retained. Separately score new
pooling proposals against truth before any RGB use; none have quality acceptance.
Handle clipped/entering drawings with supported overlap, not silent zero motion.
No new repaired60fps video this turn; diagnostic baseline videos remain failures.

The fresh V26 supported census also completed exit0, elapsed30:58.58/RSS1383160KiB;
root `work/regression/source-diagnostics/supported-context-population-v26-v1/report.json`,
SHA256 `925f84d84cf63e0559a4463c947c4e73020ef23e3f5610a7dd441036659255bc`.
Its unit is retained active/exited. No actual recipe freeze or calibration yet.
Nine older supported-null replay drafts are preserved, not jointly validated;
their interrupted integration run is not counted as passing.

## Start Here

Latest 2026-09-12 19:43 UTC: new supported-mean compact recipe preparation is
ready, not a native repair. Readiness
`work/regression/source-diagnostics/supported-mean-recipe-readiness-v1/report.json`,
SHA `76ae70a43b5d99bd59720c1f272e7a06ba197241acb3f5f386c74155f30bc0f8`.
95 controls passed29.791s,54 producer snapshots/all108 live+copy files unchanged;
session2615exit0/reaped, GNUtime31.50s/maxRSS241504KiB. Complete tiny all12
default-interface integration and separate40x200 nonempty-anchor equivalence
both pass. These are synthetic-provenance controls, not an actual native census.

See RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md and supported_mean_pack_protocol.md.
The NEW source-first contract freezes complete geometry recipes, not expanded
anchors: fullkeys/counts/contracts, all49 translations/null certification and
pure selector/code/runtime fix every later anchor without residual feedback.
No group omitted, no measured-anchor statistics claimed yet. This avoids
persisting potentially100GB+ of expanded geometry for the old census's5.68m
groups. Still need FRESH V26 census, actualall12 recipe freeze, original-null
replay, supported calibration and a separate native RGB replacement evaluator.
Do not edit the newly frozen code/tests or start a third heavy job.

New remaining-gap metadata receipt paired-mean-remaining-triage-v1/report.json,
SHA00d0e7e9108d1ac157823f8cb62ebe308f59124b19b9dae64f735f5b0510b6e4:
all233,856 unknown occurrences =165,234 grain query-context missing +64,488
grain above frozen threshold +4,134 unchanged clean. Finer missing-context and
clean causes are not recorded. All12/all121/1506JSON-source bindings checked;
no numerical/media review claimed. See RESEARCH_PAIRED_MEAN_TRIAL.md top.

V27 paired-mean V3 completed all 24 case-policies
at 19:20:32 UTC, exit 0, old PIDs 3590707/3590708 absent. Final native root
`work/regression/runs/v27-paired-means-v3/report.json` SHA256
`d46eb52c2f86ba16b096e0707f3a28f0aaf6c02a68ef4e93d30644ea48937338`.
Permissive adds 25,071,070 pixel-frame occurrences; full12 unknown falls from
25,304,926 to 233,856. Added errors above four are zero, maximum added error
2.5769805908203125; the 2,083 inherited supported errors remain. Conservative
adds 4,988,246 and leaves 20,316,680 unknown. Both report no regressions, no
anchor additions and unchanged clean controls. This is not independent acceptance.

Current [platform comparison](work/regression/runs/v27-paired-means-v3/permissive/review/platform-grain/comparison-preview.mp4)
SHA256 `1975b606f357f8be1730a93ccf7f2efcf98629facb8acebab70c0821d91f2306`.
Platform adds 21,813,639 and leaves 175,022 unknown. Root's sparse frame54
inspection still sees thin red unresolved regions; not a full-motion review.

Both heavy slots now hold independent reviewers, freshly verified running:
`cadence-paired-mean-review-v3.service`, GNUtime1994108/Python1994109, and
`cadence-original-gls-review-v1.service`, GNUtime1856697/Python1856698.
Their outputs are `source-diagnostics/paired-mean-native-v3-independent-v1`
and `source-diagnostics/original-gls-native-v2-independent-v1`. At 19:43 UTC
GLS has five logged cases through desk-clean; paired has verified coast-clean
under both policies (2/24 case-policies).
Neither final review exists. Preserve both jobs and all retained native units,
logs and outputs; do not launch a third heavy worker. Session journals record
exact CLI/readiness pins. GLS native V2 is complete but rejected on quality:
2,083 -> 54,557 supported errors, five grain-scene regressions, unchanged support.

Region/RGB proposal evaluation preparation is ready, not native-validated:
`work/regression/source-diagnostics/region-motion-evaluation-readiness-v1/report.json`
SHA256 `e09bad9b1bfef44a73749cb75fd3068c2fb1173cb222aee89b7325c71dbaa2b7`.
Combined 142 tests passed in 75.201s, 31 snapshots unchanged; session25570
exited0/reaped (GNUtime1:16.89, RSS289776KiB). Actual all12 source extraction,
identical-image RGB baseline and truth-motion evaluation have not run. The
tiny shape example still has five imperfect matches out of26, maximum1.330722px;
no persistent tracking, layer identity or artifact-free rendering claim.
See RESEARCH_REGION_MOTION.md; wait for a free slot after native review priorities.

Earlier chronological notes follow; their running counts are historical.

Latest 2026-09-12 18:42 UTC: SAME retained native services and Python children
confirmed live. Paired-mean V3 has 18/24 native cases complete: all12
conservative, permissive coast/courtyard-lift/desk clean+grain. GLS V2 has9/12
complete through forest-scout-clean; all four completed grain cases regress.
No full roots or independent suite acceptance yet. Keep the two jobs unchanged;
do not launch a third heavy census/reviewer or edit their frozen producers.

NEW supported-mean measurement preparation is ready, not a native repair:
`work/regression/source-diagnostics/supported-mean-geometry-readiness-v1/report.json`
SHA452ab209ecfdda6b211efa648bdaa86a78dd413bd57cc69adcea763b01d063d4.
Root79 tests passed2.380s (GNUtime4.24s,217152KiB), session1474exit0/reaped.
All5 new files and42 producer snapshots unchanged; read-only code review found
no remaining blocker. `supported_context_v26_frames.py`1828d454 independently
recounts fresh saved groups/current support; `supported_mean_geometry.py`
df9cd84c prepares full49 motion stencils and matched controls. Preserve tested
bytes. No full census, all12 geometry driver, supported calibration, threshold
or renderer has run. See RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md for exact gaps.

Next raw evidence must come from FRESH original replay after all12 supported
geometry is frozen. Old moving-context-mean-validation-v3 null-source archives
are sparse old anchor unions, not full residual maps; entry-grain and
forest-scout-grain contain zero samples. Do not silently zero missing samples
or drop groups. Use iter_needed_null plus the existing restricted source facade
and original-only fingerprint/pose/null certification checks. Previous scores
and unknown-only thresholds do not authorize supported-RGB replacements.

Latest2026-09-12 18:23UTC: fresh V26 source-only census READY for a future
native run, not collected yet. Readiness
`work/regression/source-diagnostics/supported-context-v26-readiness-v1/report.json`
SHA9ca68a27fc39692655187d52de139845f28bf7696970402de58c4acbf6509dfe.
Root62 tests43.813s/GNUtime45.67s/208460KiB,session87811exit0/reaped; all7 new
files unchanged and29 producer snapshots checked. Snapshot helper66190exit0/
reaped. Read-only review found a mutable receipt alias gap; reproduced before
fix63939exit1, same source/case regression control passes after deep-copy fix
23730exit0. Runner96978eab, tests a647ec65. Keep these tested bytes unchanged.

When a heavy-worker slot is free, after prioritizing existing native independent
reviews, run `./py -m probes.collect_supported_context_population_v26 --out
work/regression/source-diagnostics/supported-context-population-v26-v1` under a
NEW retained single-worker unit and fresh cache. All actual accepted-input
authentication and all12 fresh source/context collection remain required; the
tiny controls did not execute them. Source sizing only, no means, calibration,
candidate/admission or native RGB changes. Next need supported-population
contrast calibration and the separate replacement evaluator, not unknown-only
threshold reuse. No root foreground sessions remain.

Both SAME native services confirmed active/running: V3 MainPID3590707 now15/24
native cases (permissive courtyard-clean added, unchanged); GLS V2 MainPID2926758
now6/12. GLS desk grain fails too:39 ->1,475 bad,39 fixed/1,475 newly bad,
max59.329819, unknown1,083,385 unchanged. All three grain ablations so far fail.
Keep both jobs, no third heavy census or native reviewer yet. Conservative V3
is still a completed candidate awaiting independent review, not a promotion.

Latest2026-09-12 18:19UTC: SAME V3 native service has14/24 complete; first
PERMISSIVE coast-grain result is new:2,183,115 additions,0 added bad,
max2.576981, unknown2,227,644 ->44,529, old631 bad unchanged/no regression.
Reportc03c418a, current comparison e1321d8c. Root hash/ffprobe checked and
sampled frame54; thin red strips remain. No full-motion/independent acceptance.
Sparse visual report under paired-mean-coast-permissive-visual-v1; research
trial note updated. Full two-policy root still absent, retain same service.

SAME GLS V2 now5/12 native complete. Courtyard grain regresses too:348 ->4,924
bad,4,822 new/246 resolved/69 amplified,max34.210007. Coast regression remains.
Blanket bypass not promotable; finish fullall12 and pending independent review.

Next-path revision: collect FRESH supported-context V26 census, not V25 query
archive reuse/equivalence adaptation. New input adapter/case leaf/runner and
protocol supported_context_population_v26_protocol.md in progress. Source-only
adapter15 tiny tests pass; root/case integration tests/review underway. Every
current known mask matches support_sha256, all12 original contexts precede
queries, new V26 anchor support remains explicitly disabled. No error-array
selection, means, calibration, renderer or heavy census launch. Current two
native services retain both worker slots. Finish readiness before launching
the future census; independent native reviews remain higher priority.

Latest 2026-09-12 18:05 UTC: both SAME services remain live. Pairedmean V3/
MainPID3590707 has ALL12 conservative native cases complete (12/24 total),
policy review report59fd34c9; no completed two-policy root or independent review.
Actual total4,988,246 additions, zero added bad, max2.248993, no new regression
failures. Existing2,083 bad and20,316,680 full12 unknown occurrences remain.
New platform-grain preview72b7f6a9 is available:4,798,378 additions,0 added bad,
max2.248993, old31 bad/17,190,283 unknown remain. Root checked hash/ffprobe and
sampled frame54; large red areas remain. See RESEARCH_PAIRED_MEAN_TRIAL.md top.

GLS V2/MainPID2926758 has3/12 native cases complete: coast clean/grain and
courtyard-lift-clean. Coast grain REGRESSES:631 ->4,426 supported bad,425 fixed,
4,220 newly bad,58 amplified; unchanged support/2,227,644 unknown. Current
comparison57110a73 is exported, not an accepted improvement. It fixes the
predeclared frame16 witness50.494 ->1.487 but creates83 other >4 failures in
that same frame. Tiny saved-map diagnostic057eecbc and sparse image evidence
are in source-diagnostics/native-first-grain-frame16-v1 and the two *visual-v1
directories. Keep the full unchanged all12 GLS run; do not abort on quality
failure or promote a witness-only repair. Both independent reviewers/reels remain
ready, but require complete respective trial roots and a free heavy-worker slot.

Next source-only path is the ALREADY documented supported-context paired mean
proposal. Raw all49 original tables support it, but existing population is V25;
explicit V26 current-mask equivalence, supported-population stencil calibration
and a NEW supported-RGB evaluator are still needed. Unknown-only thresholds and
guards cannot simply be reused. Read RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md top.
No new numerical producer changed this turn. Last RSS about2.7/2.5GB and35.2GB
available; V3's24.5GB cgroup memory included cache, not that much Python RSS.
No root foreground sessions remain; all tiny checks/extractions exited0/reaped.

Latest 2026-09-12 17:50 UTC: SAME GLS V2/MainPID2926758 has its first native
case complete, coast-clean: 193,692,612 applied occurrences, ZERO changed RGB,
no regressions, unchanged 1,524 unknowns, 25 coincident originals verified.
This is a native case report, not the pending independent suite review, and
not a newly improved visual result. All12 source preflights completed; global
source marker3448f9ee and audit marker42b78de2 exist.
SAME paired-mean V3/MainPID3590707 has 11/24 native cases complete, through
conservative platform-clean (unchanged, 2,510 unknowns). Both
services remain active/running; no restart, no third heavy worker. Session
journals refreshed. No full native GLS result/review or actual full reels yet.

NEW current-only GLS reel exporter READY: probes/original_gls_reels.py5584b526,
tests cfb98fc5, protocol969b5616, unchanged Fable helper a2a0cf6a. Root73 tests
passed103.912s, GNUtime104.45s/80868KiB, session66742exit0/reaped. All6 files
unchanged before/after and bit-exact snapshots retained with readiness report
`source-diagnostics/original-gls-reels-readiness-v1/report.json`413b3007. Tests use real
tiny comparison videos and explicitly synthetic numerical proof bodies, not
actual native evidence. Keep these tested files unchanged. After BOTH native
and independent GLS review complete, run in a fresh one-worker retained job:
`./py -m probes.original_gls_reels --trial <complete-V28-directory>
--trial-sha256 <actual-native-root-SHA> --review <complete-independent-directory>
--review-sha256 <actual-independent-root-SHA> --out <fresh-reel-directory>`.
It trusts the pinned completed numerical review, joins current-only clean/grain
726-frame reels, verifies pixels/clocks/EOF and final scoped-file hashes, and
exports ordinary quality failures. It is not a third full numerical audit.

Current triage at 2026-09-12 17:42 UTC: keep both SAME native services running.
GLS V2 has 11/12 source preflights complete; paired-mean V3 has 9/24 native
cases complete, through conservative forest-scout-clean. No new GLS video yet.
Read RESEARCH_PAIRED_MEAN_TRIAL.md's new Remaining Coverage Triage first:
V3's frozen permissive source selection already covers 25,071,070 of 25,300,792
V26 grain unknown occurrences (99.09%), NOT verified native gains. The conditional
remainder is 165,234 missing exact query contexts + 64,488 threshold rejections,
plus 4,134 unchanged clean unknowns. Missing context is not necessarily unseen
artwork. Finish both policies and full review before another threshold search.
New original_gls_reels exporter is being prepared in NEW files, reusing the
unchanged Fable media helpers and requiring a complete independent GLS review;
no third heavy worker or numerical edits. No commits/pushes this turn.

Latest17:34UTC: SAME GLSv2/MainPID2926758 live,CPU623s, first2/12 source
preflights complete (coast-clean/grain), no native frames yet. SAME pairedmeanV3/
MainPID3590707 live,CPU7302s; last observed7/24 native cases complete. No root
foreground test/check sessions remain; all are reaped. Keep both native units.

At17:30:46UTC originalGLS V2's full accepted loader and actual producer freeze
have PASSED: suite-designb02cb8d7, all12 original models,16001 input bindings/
574 producers. Same service/MainPID2926758 now in source preflight; no native
result yet. Pairedmean V3 remains SAME live service/MainPID3590707, all24 source
memberships and7/24 native cases complete (conservative coast/courtyard/desk
clean+grain, plusentry-clean). Keep both units; maximum two heavy numerical jobs.
The independent GLS reviewer is ready below, but no full native review has run.

CURRENT original-GLS job is V2, not V1: retained
`cadence-original-gls-native-v2.service`, started17:22:25UTC, invocation
f86d0fdc199b462da30430e2f121adfd, GNUtime2926758/Python2926759, ownsession2926758.
Output `work/regression/runs/v28-original-gls-ablation-v2`; log/journal/cache
`source-diagnostics/original-gls-native-v2*`. Full accepted loader underway;
no native result yet. Same runner2a344533 and unchanged numerical code. Only
previously missing declared opaque_trial_inputs_protocol.md was added, truthful
new documentation bf93826e. Root71 tests6.506s/84751exit0/reaped, including real
all19 producer-file existence and snapshots. Manifest readiness509b945d.

OriginalGLS V1 FAILED before source preflight at17:16:24UTC: missing that doc
during freeze_producers. Full input loader returned, but no suite design/frame
was published. Retained failed/failed unit MainPID0/Status1; old2714477/2714483
absent, GNUtime415.82s/1484264KiBRSS/exit1. Preserve failed output's partial
producer copies/log/journal. Do not resume it or mistake that completed process
for a completed native experiment. V2 uses a new output and reruns all gates.

Independent GLS review now READY for a complete trial: new runner90d2ee1b,
binding adapter22f0e1d6, arithmetic9021f3d8, protocolb0404f9d. Root46 tests12.269s,
7319exit0/reaped; tiny actual121-frame/six-video case plus explicit all12 toy
orchestration, not native evidence. All7 new files unchanged; actual11-file
reviewer manifest/snapshots and23 bindings verified,26231exit0/reaped. Readiness
`source-diagnostics/original-gls-review-readiness-v1/report.json`de2e0039. Keep
tested reviewer bytes unchanged. After the full native report exists, run
`./py -m probes.review_original_gls_ablation --trial <complete-V28-directory>
--trial-sha256 <actual-root-report-SHA> --out <fresh-review-directory>` under a
retained, single-worker service with fresh cache. No third heavy job while
pairedmeanV3 and GLSv2 are both live. This verifies1452frames/maps/72media, not
an automatic artifact-free or general-anime acceptance claim.

LIVE 2026-09-12 17:09:28UTC: original-GLS native experiment now running under
NEW `cadence-original-gls-native-v1.service`, invocation0b55f3733a2046c4bcd9919c3911994c.
GNUtime2714477/Python2714483, ownsession2714477. Output
`work/regression/runs/v28-original-gls-ablation-v1`, sibling source-diagnostics/
original-gls-native-v1 log/session journal/cache. Full accepted loader in progress,
no source/preflight/native completion claim yet. Tested runner2a344533 unchanged.
All69 bounded controls and all12 archive role checks remain distinct from the
mandatory full loader/preflight/native/independent review. No native result yet.

SCHEDULING REVISION: two numerical jobs maximum, one worker each. The earlier
serial-only plan below is superseded based on measured37.37GB available memory,
16CPUs/2.49TB available disk, old Python~3.2GiB RSS, new plannedpeak6.77GB.
New job enforced MemoryHigh12GiB/MemoryMax16GiB/MemorySwapMax0, Nice10/CPUWeight25/
IOWeight10, no runtime timeout. Existing pairedmeanV3 untouched. Do NOT launch a
third heavy renderer/reviewer; only tiny controls alongside. Monitor both actual
units; capture terminalstatus/childabsence/GNUtimefooter before collecting either.
The earlier instruction to wait for V3 before launching this ablation is now
obsolete. New independent ablation review math and binding adapters are in NEW
files only, in progress; neither running numerical producer may change.

Latest native poll17:05UTC: SAME service/MainPID3590707 running,CPU5553s,
3/24 native cases complete: conservative coast-clean,coast-grain,courtyard-lift-clean.
Allthree preview hashes equal V2, no genuinely new visual content yet. All24
source memberships were already complete. Session journal refreshed; do not restart.

At 2026-09-12 17:05 UTC new original-GLS ablation bounded readiness is recorded:
`source-diagnostics/original-gls-ablation-readiness-v1/report.json`8cc1f15e.
All69 controls7.120s/49505exit0/reaped; all10 new files unchanged before/after
and receipt hashes rechecked. Includes actual tiny all6video decode on an ordinary
quality failure, exact lossless source/result/comparison pixels and24/60 clocks.
Runner2a344533/audit87867273/core1ca0227d/protocol7a52e3fc. Keep these tested bytes
unchanged for the first native experiment; the full accepted input loader and
all12 original preflights still run inside the new runner, not waived by the
archive compatibility check. No native ablation output exists yet.

Next: finish SAME paired-mean V3 job and prepared independent review/export
(detailed commands below), then run `./py -m probes.run_original_gls_ablation
--out work/regression/runs/v28-original-gls-ablation-v1` in a NEW retained
user-systemd unit, fresh cache, one numerical worker. Use Nix GNUtime and verify
no other heavy job is live before launching. All12 source-first/1452frames/
72videos even on ordinary quality failures. Native ablation needs a separate
independent arithmetic/media review; the two-policy paired-mean reviewer/reel
assembler does NOT automatically apply to this new single-policy schema.
Do not substitute the bounded archive check for full V26 acceptance or claim
the candidate completes unknown regions. No commits/pushes this turn.

At 2026-09-12 17:01 UTC SAME native V3 service/MainPID3590707 is running,
all24 source memberships complete, conservative coast-clean/coast-grain native
complete. Both previews are byte-identical to V2, not new visual content.
Current session journal records the phase; keep this sole heavy worker live.

Separate NEW original-GLS supported-region ablation is implemented, NOT rendered.
Root68 focused controls pass6.188s, session44619exit0/reaped:13input+15core+
19audit+21runner. Fixed late source-registry mutation, complete report accounting,
policy mutation and publishing completion before checking earlier output bytes.
Tiny real-codec control remains in progress, no full native ablation launch.
Actual all12/24 original-stage archive compatibility passed, report7bb1a332 at
source-diagnostics/original-gls-archive-check-v1/report.json.97 bindings unchanged,
24.226s check/25.82s GNUtime,965944KiB peak RSS,27859exit0/reaped. This uses V3's
frozen design input binding and is NOT the full accepted loader or source replay.
See original_gls_ablation_protocol.md and RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md.
Frozen V3/census/exporter producers unchanged; no commit/push or additional
heavy numerical worker. Do not launch another native while V3 remains running.

At 2026-09-12 16:43 UTC SAME native V3 service/MainPID3590707 is still running,
23/24 source memberships complete, no new native target/video yet. Keep it live.
Reel exporter V5 a2a0cf6a/test0c0b63e0/protocol644a64c1 is now READY for completed
trials: independent reportd470f1d2,60+8 controls pass/reaped, all bytes unchanged.
Detailed numerical membership validation belongs to the native reviewer, not
another exporter rewrite. No actual full reels yet.

New separate original-pair census COMPLETE ab5ecb23 under source-diagnostics/
source-pair-population-v1: all12/576maps,1,194,393,600 full-screen occurrences,
98,280,564 structural eligible,380,600 distinct case folds. These are NOT native
support/quality counts. Exactly33 focused controls6.301s/52965exit0/
reaped, readinessda723714, seven new producer/test/protocol files unchanged.
See RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md top for exact scope/results/limits.
Census retainedservice cadence-source-pair-population-v1 is active/exited,
ExecMainCode1/Status0, MainPID0; old2509909/2509910absent,113.20s/664144KiBRSS.
Root session JSON records terminal state; do not restart/rewrite it. Separate
bounded independent map/count/catalog review COMPLETE847aeb2e under
source-pair-population-review-v1: all576/2880 arrayhashes/380600catalog rows,
282 scalar source samples (not complete re-extraction),626 inputs unchanged.
GNUtime52.21s/431000KiBRSS/exit0, retained review-v1-run2 active/exited MainPID0.
First review-v1unit failed127 before Python due /usr/bin/time absence, preserved;
run2 changed only launch to /run/current-system/sw/bin/time. No source edits.
No fresh all-case fold fitting, native support ledger or new supported-pixel
candidate has run. New census producers are now frozen, no live edits.

At 2026-09-12 16:15 UTC SAME native V3 service/MainPID3590707 remains running,
CPU2552s,14/24 source membership jobs complete; no native targets/new videos.
Separate new source_pair_folds.py8f80a2f6 groups BOTH original endpoints' OWN
exactB contexts; tests7707eeeb + integration9cb6efaa. Root58 focused tests pass
5.872s/46304exit0/reaped, including all6 actual toy integrations. Frozen V19/V27
producers untouched. See RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md new coverage
section: original49-frame pair study and V26 all121 native ledger are DISTINCT
denominators. V26 all1152 nonanchor support hashes match incomingV25 metadata;
all5,686,274 additions areanchors. Possible futureV25contextreuse needsactual
mask-equivalence proof/newV26binding andanchoraccounting, not report relabeling.
No new Opus reel bundle after rejectedV4 yet; livefix permission remains released.

At 2026-09-12 16:05 UTC native V3 is STILL the SAME running detached service,
MainPID3590707, CPU1994s,10 of24 source membership jobs complete; no native
targets/new videos yet. Do not restart. Opus has the released live-reel fix task
from coms15:51; no new preserved submission since rejected V4.

Separate NEW diagnostic primitives now exist in `probes/source_fold_view.py`,
`source_fold_prefix.py`, `source_fold_scoring.py`, `probe_source_fold_controls.py`.
They do not alter frozen native producers. Root40 focused controls pass2.211s,
75191exit0/reaped; all8 source/test hashes unchanged. Fixed toy all6 results
source-diagnostics/source-fold-controls-v1/report.json712a40cf independently
replayed by source-fold-controls-independent-review-v1/report.json b70f5dda,
2.018s/72278exit0/reaped. Weak-B grain: occupancy changes alpha.879937/.639591
to1/1, worsening raw held quadratic.142801 ->.216681; conditioning leaves those
endpoints unchanged. Constant-B endpoint art disappears under complete-context
holdout, correctly unavailable. Full details/caveats in
RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md. This is NOT a native candidate or all12
supported-error study; full cohort binding, group freezing and controls remain.

At 2026-09-12 15:51 UTC the SAME detached native V3 service/PID3590707 is
running: four of 24 source membership jobs complete, no native targets yet.
Latest watchable changed clips remain preliminary V2 coast/desk grain, not a
new completed suite. Opus preserved reel V4 review is complete NOT READY,
receipt07f1809b: nonempty-reference policy shadow, incomplete membership-body
join, premature final-rehash flag. All52+7 tests reaped, reviewed bytes unchanged.
Root released only LIVE reel paths for those fixes and bounded additional
controls in coms15:51; preserved V4 bundle and numerical native files stay frozen.

At 2026-09-12 15:42 UTC the SAME detached native v3 service remains running:
actual input gate passed, designfaf79e39 exists,17958 bindings/611 producers,
all12 cases and unchanged0.48/1.02. Source-membership stage started; no targets.
Latest Opus d9abf2c4 reel submission changed before independent snapshot; no
tests/readiness were published for it. Static remaining graph/receipt/recheck
issues are in coms15:35. Root requested a versioned preserved revision.
Read-only follow-up notes now map V18/V19 predecessors and the fresh-fold
requirements; no new supported-error experiment or policy was implemented.

LIVE at 2026-09-12 15:31:10 UTC: fresh native v3 OUTPUT is running under
`cadence-paired-mean-native-v3.service`, invocation64c0c98e21d54f40b64da7b82eb269c8.
GNUtime3590707/Python3590708, own session/process group3590707, parent user
manager2425. Same frozen V2 launcher4103518f and pins ef257959, no numerics or
threshold changes. One worker, unique v3 cache, no reuse/rewrite of partial V2.
Log/journal `source-diagnostics/paired-mean-native-v3*`. Starter exited0/reaped;
the NATIVE CHILD is still running. Unit has RuntimeMax=infinity and retains
exit state. Poll `systemctl --user show cadence-paired-mean-native-v3.service`
and its log; do not wait on old20177 or restart because no tool session exists.
On completion record ExecMainCode/Status, PID absence and GNUtime footer BEFORE
stopping/collecting the unit. A running unit's Result=success is not completion.
Use the same detached supervision for the prepared long independent review.

INTERRUPTED at 2026-09-12 15:26 UTC: native V2 root20177 returned143/reaped;
GNUtime/Python P1074141/1074142 are absent. No traceback or GNUtime footer;
signal sender is NOT established. Six conservative cases complete plus entry
partial; all24 source memberships preserved. No final native suite report.
The documented foreground timeout/143 failure mode was missed at launch.
Do not resume/stitch/rewrite V2 outputs or call its whole trial complete.

Root is preparing a fresh v3 OUTPUT using the UNCHANGED V2 numerical launcher,
same seven pins and0.48/1.02 policies, fresh cache, one worker. Run it under a
retained user-systemd service with no runtime limit, not another foreground
tool session. Two real success/failure launcher controls retained the actual
child status; receipt `source-diagnostics/paired-mean-native-supervision-v1.json`.
Native exit status and full independent result verification remain separate.

At 2026-09-12 15:25 UTC the same native V2 root20177/P1074142 has completed
six conservative cases: coast, courtyard-lift and desk, clean+grain. No new
regression gate failures. Desk-grain adds39556 occurrences, all nonzero error,
max1.7310791015625, zero added >4; old39 bad unchanged, unknown1083385 ->1043829.
Report444bc3d4 / preview25673d82, under current conservative/review/desk-grain.
User received this current clip; root verified its hash/121frames/60fps and
viewed frame54, which still has prominent red unresolved regions. Permissive
native suite and independent review remain pending; same live job, no restart.

New read-only future-work note: `RESEARCH_SUPPORTED_ERROR_FOLLOWUP.md` traces
the inherited2083 grain failures. Coast witness alpha.015625 was fitted opaque
already by V15; error50.494 is not simply grain. All V16-V26 counts unchanged.
Source-only all-case transfer falsification is proposed with an explicit
untestable/identifiability caveat; no new policy or numerical change was made.
The note also records two future replay-reuse optimizations, not implemented.

At 2026-09-12 14:56 UTC native V2 root20177/P1074142 is still running.
Conservative coast-clean and coast-grain are complete; the latter is the first
changed native result: 150312 added pixel occurrences, all nonzero error,
maximum added error1.385986328125, zero added >4-code failures. Existing631 bad
occurrences remain; unknown2227644 ->2077332. No regression by current gates,
NOT exact or artifact-free. Case report fa6aa41e and current comparison preview
33c80f84 under `v27-paired-means-v2/conservative/review/coast-grain/`; user was
given that new preview plus the unchanged clean control. Both are121frames,
60fps3840x1128 YUV420 compatibility copies. Root inspected frame54; red unresolved
strips remain conspicuous around the character. Whole-suite independent review
is still pending. Same job must complete all24 cases, no restart.

Latest Opus reel0dd041fe is REJECTED by independent review38c590ae: full output
graph/media roles/source-body joins remain incomplete, and disappearing outputs
can bypass partial reporting. Exact findings in coms.md; Opus owns fixes.

At 2026-09-12 14:45 UTC native V2 root session20177/P1074142 remains live.
All 24 case/policy source memberships are complete; the global freeze marker
exists. Conservative coast-clean is the first native render, with three RGB8
video files still being written. No completed new preview was offered to the
user. Finish/reap this same job, then use the ready corrected independent
review adapter below. Do not restart or edit its frozen producers. Latest
Opus reel0dd041fe/test803dca33/protocol644a64c1 is undergoing independent
review; preliminary output-graph completeness gaps remain, not accepted yet.

At14:10 UTC nativeV2 root20177/P1074142 remains live: six cases/twelve policy
memberships complete (coast/courtyard-lift/desk clean+grain), entry underway.
Both policies still have zero original-anchor additions. No target render yet.
At13:39 UTC this process PASSED the actual input loader.
`v27-paired-means-v2/suite-design.json` b442e32b exists: all12/two thresholds,
17958 input bindings/611 producer snapshots. No source/calibration/threshold
change; do not restart this live job.

LIVE2026-09-12 13:30 UTC: native attemptV2 root20177/P1074142 is running,
fresh `work/regression/runs/v27-paired-means-v2`, log/session sibling
`source-diagnostics/paired-mean-native-v2*`, unique bytecode cache/one worker.
New launch4103518f injects input loaderV2b6d67dfa into unchanged old launcher;
explicit input readiness6538acba, launch reviewe53dd4c5. Same seven pins
ef257959 and unchanged0.48/1.02 thresholds/numerics. V2 fixes ONLY false
checkpoint-payload requirement: independently replayed numerical graph retains
all1108 inputs/548 frozen/612 final files, while2440 temporary checkpoints are
intentionally separate (registry remains pinned).23 inputcontrols+7 wrapper
controls+3 independent real-old-launch controls pass, allreaped. Original
c2747746/ea3fe405 frozen files and failedV1 remain intact. No new native result
yet. Complete native reviewer5a703054 has20+8 passingcontrols but defaultCLI
still usesoldloader; a new review adapter is being built. Opus reel25ca693f is
in re-review, with preliminary nested-policy/output-rehash gaps, not accepted.

At13:38 UTC this same V2 process is still in input hash validation (443GB
logical reads observed), not stalled or restarted; no native output yet.
Corrected full native review launch is now ready:
`probes/review_paired_mean_trial_launch_v2.py` f607a093, independent readiness
6f234f5a (16controls/1.122s,64bindings); root9actual/synthetic readiness tests
also pass.414s,7227exit0/reaped. Use that new adapter after complete native
trial, NOT core defaultCLI. It requires same input readiness6538acba and pins,
plus explicit finaltrialSHA and raworacle489fe2e4 SHA. Core output goes under
reviewdir/core; outer adapter retains completed core graph without changing
the exact native input-loader graph. No actual independent native run yet.

STOPPED2026-09-12 13:24 UTC: native attempt11561 exited1/reaped/P828515 absent,
416.15s wall/310680KiB RSS, BEFORE output creation or new membership/target.
Failure: `paired_mean_trial_inputs.py:274` requires V3 execution checkpoint
files in the independent contrast replay graph; actual graph has a distinct
scope. Investigating false-refusal versus missing provenance. Preserve frozen
c2747746 input loader/ea3fe405 launcher and failed v1 pins/log/journal. Root
will make a reviewed NEW loader/launch revision; never silently alter completed
source/calibration receipts or numerical producers. No new native video exists.

LIVE2026-09-12 13:16 UTC: root native two-policy trial11561/P828515 is running
through reviewed `probes.paired_mean_trial_launch` ea3fe405. Output is fresh
`work/regression/runs/v27-paired-means-v1`; sibling log/pins/session journal are
`work/regression/source-diagnostics/paired-mean-native-v1*`. Seven-role pins
ef257959, thresholds0.48/1.02 unchanged, one worker/fresh unique bytecode cache.
Original archive independent review is COMPLETE51187e7e: all588 originals,
all24 artwork archives,16659 bindings exact;528.029s review/529.58s wall,
1135744KiB peak,36741exit0/reaped/P613515+613516 absent. Both policy all12
memberships are frozen globally before any target; both native suites/144
videos must finish despite ordinary quality failures. No new native result yet.
Raw oracle independent reviewb940b64f passes5 adverse+20existing tinycontrols.
The full independent native reviewer is still under development and the
first Opus reel assembler remains rejected pending corrected schema/bindings.
Do not edit any frozen numerical producer or mutate the live working tree.

LIVE2026-09-12 13:13 UTC: root independent original archive review36741/P613516
is running on COMPLETED sourceoriginalsv2 report895a3064. The latter exited0,
1261.56s wall/1236.125s collector,2089328KiB peak; old980050 is absent and
the unavailable oldtool handle was NOT used as a restart reason. All12 source
cases/277outputs complete. The actual independent calibration arithmetic replay
is also COMPLETE aec8a088, all2341bindings rechecked after reaping,52.7315s,
832320KiB peak; both.48/1.02 thresholds and all12 metrics reproduced exactly.
Launchadapterea3fe405 binds this proof and all helper readiness into the native
trial. Review4248cf39 passes14syntheticcontrols. Rootfullsuite2760/161.386s is
complete/reaped (61179), notlive. Native trial still UNLAUNCHED pending the
original archive replay. A full independent native reviewer and current-only
reel assembler are being prepared; initial Opus assembler reviewe6b2b1e5 has
five launch-blocking/integrity findings and is not usable yet.

Update12:52 UTC: paired-mean trial modules are implemented/reviewed, not yet
run natively. See the current section in RESEARCH_PAIRED_MEAN_TRIAL.md for exact
pins/readiness and resolved defects. Opus source calibrationc8c1fa8f is complete,
both thresholds0.48/1.02 fixed; input-freezee09a3d57,2307 bindings,66.6s driver,
68.25s wall,1263684KiB peak, owned processes absent. Independent arithmetic
replay is being prepared. Sourceoriginalsv2 still runs42387/P980050; rootfull
suite61179 is also live. Both use fresh isolated caches. Do not confuse these
running jobs with the deliberately invalidated and reaped originalsv1 below.

LIVE at2026-09-12 12:39 UTC: root original source collection is now **v2**,
session42387/PID980050, fresh isolated PYTHONPYCACHEPREFIX, same reviewed
collectoreeda63f8. Opus reported transient mutation of a frozen overlay producer
and a shared stale-bytecode hazard. Root deliberately terminated/reaped old
87285/P957695(exit143,560.66s,807256KiB), confirmed PID absent and retained its
two coast cases without accepting them. No numerical corruption was found, but
restored bytes are not uninterrupted runtime proof. No live-producer mutation
is allowed; use isolated copied trees for mutation tests. Both journals persist.
Current source report will be `source-diagnostics/paired-mean-originals-v2`.
No native target or calibration run yet. Root stage helper adds persisted exact
pixel-mask/context binding;15 synthetic stage/decision tests pass8.049s. Full
population private snapshot fixes transient score-generator key reassociation.

LIVE at2026-09-12 12:29 UTC: root launched the reviewed original-only mean pack
collector in87285/PID957695, one worker, output
`source-diagnostics/paired-mean-originals-v1` with sibling log/session JSON.
Current stage is complete V26 accepted archive validation before source access.
Collector eeda63f8/readinessff36c0b9, source helperd59d73d4/review2d124b85.
All53 current focused controls pass4.009s;24 direct overlay tests pass. Producer
and test bytes are frozen for this live run. No target/query/calibration or
native candidate. Root owns polling/reaping; full resource/scope details are
in its session journal. Agent overlay_review prepares its independent original
archive reviewer but must wait for the final complete report pin.

Latest checkpoint2026-09-12 12:27 UTC: supported-context source census and full
independent source/membership replay are COMPLETE. Root29966 exit0/reaped,
2068.954s; report5bab0ff5. Agent71301 exit0/reaped,292.998s; review8035f835,
all588 originals/all1452 maps/4757 bindings exact. All former processes absent.
No scoring, native change or reliability guarantee. V25-supported occurrence
cohort1095478885 includes997731016 both-exterior and97747869 other occurrences.

New grain trial preparation is in RESEARCH_PAIRED_MEAN_TRIAL.md. Source helper
review2d124b85 and evaluator review4e0bbcd9 pass; duplicate NPZ-member and
transient shared-table-mutation findings are fixed. A serial all12 reusable
mean-source collector is prepared, not launched, in independent readiness
review. It will require about5.812GiB planned peak/7.959GiB disk on real geometry.
Root29 focused controls pass3.832s. Full2679 tests pass125.876s (37516 reaped),
but imported before the latest source-pack receipt guards and subsequent
per-frame decision helper. The latter has5 focused passing controls and needs
independent review. Native runner and admission/source membership closure remain
unfinished. Opus is fixing full2298-leaf calibration bindings and two overlay
test gaps; no actual calibration or new native render. Root has no live jobs.
Agents: opaque_reviewer builds full membership join; grain_recovery reviews
collector/Opus fixes; overlay_review prepares independent actual mean-source
archive reviewer, no launch without root complete report pin. V26 stays current.

At2026-09-12 12:15 UTC, read `RESEARCH_PAIRED_MEAN_TRIAL.md` for current native
preparation. V26 loader readiness and independent review are complete; new
source-table/evaluator controls20/3.259s pass, both in independent review. Opus
is fixing calibration-driver launch blockers (964a7f0a); no actual calibration
or new native candidate. Root's only live job remains supported-context census
29966/PID803361, now11 cases complete/current platform-grain. Its independent
reviewer is prepared and root-read, but needs final complete census pin before
launch. Agent opaque_reviewer is preparing the full pixel-membership join;
grain_recovery reviews source tables/Opus corrections; overlay_review reviews
the new evaluator and will own eventual supported-census independent replay.

Current checkpoint, 2026-09-12 12:04 UTC: V26 remains the accepted native reference.
The V3 independent archive replay is COMPLETE, root50967 exit0/reaped, former
parent/last worker absent. All12/2298 unchanged bindings and byte-exact contrasts;
receipt `source-diagnostics/moving-context-mean-validation-v3-independent-v1/report.json`
SHA256 `f64e5fb8f1f75ce21ac7ba1448f20fe9e519d290fc08239671b79457c195b631`.
This is archive reproduction, not full source/context authentication or a risk
guarantee. Root's only live large job is the V25-supported census29966/PID803361,
now seven cases complete. Its independent reviewer awaits the final report pin.
Source-color evidence independent review is also COMPLETE:972fc22c, agent43316
exit0/reaped, all588 originals replayed,11492974 exact source occurrences and
24352 exact saved duals checked. Conditional local-color mixture math reviews
6b74d639/2c8f4dae pass, but do not establish the spatial prior. No native gain.
New V26 adapter is reviewed; its all12 loader is in independent review. Agent
opaque_reviewer owns fresh guarded metadata preflight-v2 session74759. It permits
only precisely allowlisted inherited accepted NPZ paths/members, not new V26
arrays, source/query generation or codecs. Initial failed guard attempt is
preserved. Opus owns the pure grain overlay and retrospective calibration driver;
the latter is written but not approved to run. Root owns actual native launches.

The following 11:50 runtime status is historical.

At 2026-09-12 11:50 UTC, V26 remains accepted (details below). Root owns live
V3 independent replay50967/PID494232, final platform-grain worker791885, and
supported-context source census29966/PID803361, now first grain case. The latter
uses explicit V25 support, not V26; output `source-diagnostics/supported-context-population-v1`,
sibling journal/log. All12 source archives are frozen before contexts. It records
all supported pixels and full B/source membership, including both-exterior
candidates, but computes no RGB, means, errors, thresholds or reliability.
Readiness fca914ac independently passes; producer23afcb62 is now frozen.
Agent grain_recovery owns actual source-color evidence/proof review43316,
PID833076, fresh `source-diagnostics/source-color-seeds-independent-v1`, launched
11:49:17. It replays one complete49-original pass per case and exact saved LP
certificates, not the producer's three passes. Root must not duplicate these jobs.

New V26 replay adapter passes independent miniature actual clean/grain chains;
receipt ddabdf7d under `source-diagnostics/accepted-identity-stream-independent-review-v1`.
Root full2560 tests passed127.374s,69605 exit0/reaped BEFORE that adapter and the
new conditional local-color mixture primitive. The latter's71 focused controls
plus3 root independent controls (120 scalar paint histories,48 exact dual bounds)
pass; further independent read-only review is ongoing. It remains an unverified
spatial prior, not source-only pixel recovery; thin absent-color counterexample
is retained. Source-color actual evidence approval remains pending.
Opus fixed its16 v2 calibration counterexamples; root reran all16 in0.013s, pass.
Its249s key-reconciliation v1 is exploratory (d4ccb116), with incomplete binding
and duplicate-registry findings. Corrected driver work must use fresh frozen
preparation, not relabel that result. Equal5686274 aggregate anchor/algebraic
counts are not yet a pixel-membership join. See append-only coms.md.

Latest checkpoint, 2026-09-12 11:39 UTC: **V26 is the accepted native reference**.
Native all12 and independent full RGB/map/original/video review pass; both root
sessions20003 and66134 exited0 and were reaped, with former processes absent.
Independent receipt `work/regression/v26-diagnostics/independent-v1/report.json`
has SHA256 `9253b63e6615aec6df8bb4165770efa3da9ce8c962e328ac3453bdc3141386cb`.
All1452 full float32 RGB hashes equal V25. Its5686274 additions are grain
original-anchor support corrections ONLY, with zero intermediate additions.
Unknown occurrences:4134 clean,25300792 grain;2083 existing supported grain
errors remain unchanged. Current six-scene clean/grain reels are under
`work/regression/runs/v26-composite-identity-v1/reels/`; both726 frames/60fps,
all72 exports independently decoded. Clean reel is byte-identical to V25.
No visual interpolation improvement or automatic decomposition claim.

Root V3 archive reviewer50967/PID494232 remains live, now on its last case,
platform-grain worker791885. Do not duplicate or treat timeout as termination.
Root source-color seed census31645 completed and was reaped, exit0; former
PIDs754713/754712 absent. All12 source/LP census report SHA256
`37b1e7c98014c43b8d8aabc08f56bb31fae65440dd631030ebd833301e9a1729` under
`source-diagnostics/source-color-seeds-v1`. Independent actual-evidence review
is still required. No native query or local-material completeness proof.
Supported-context collector is V25-labeled and still in readiness review;
missing held-self and truncated source-table guards must pass before launch.

The real-source inventory is complete, agent job87896 exit0/reaped:
`work/regression/real-source-inventory-v1/report.json`, SHA256
`c35f9529a01bb348ced55913caf5b9c57b9839f153c1d42c46d0b65da9b2252d`.
Ten folders resolve to six distinct sequences/590 uint16 BGR originals;
all491 aliases byte-compared. FPS and original-container provenance are not
verified. This inventory neither replaces the fixed synthetic pack nor proves
real-anime rendering. External Opus owns `fable_*` calibration preparation;
root owns native launches. Its v1 inference claims were rejected and preserved;
v2 is explicitly heuristic retrospective calibration, currently under review.

The following 11:20 notes are historical and superseded by this checkpoint.

The owner resumed on 2026-09-12 at about 06:19 UTC. External Claude returned as
Opus around11:06 UTC; its earlier Fable census is preserved. See
OPUS_HANDOFF_2026-09-12.md and append-only coms.md for ownership. Opus owns an
exploratory grain-threshold analysis only; root retains native launches. Its
first threshold reuses calibration data and has no safety guarantee or
native admission. An independent read-only code review is in progress.
[PAUSE_2026-09-12.md](PAUSE_2026-09-12.md) preserves the overnight checkpoint.
The research goal remains unfinished. Coordinate via append-only `coms.md` before
claiming files or launching a new experiment. Preserve Fable's separate `fable_*`
prototype and census unchanged. Preserve all frozen
producers, dirty work and other agents' processes.

Latest runtime at11:20 UTC on2026-09-12: grain V3 completed all12 collection and
scoring in5319.240s, root38006 exit0/reaped; parent193834, workers280092/280095
and tracker194228 absent. Report SHA256
`1249a80310b87edd5e80502c5c8fff2f583812d14d6e1a72df68081c9566f30b`.
Root now owns its independent archive replay, session50967/PID494232, launched
10:55:50 with one disposable case worker after isolated all12 preflight.
Output `source-diagnostics/moving-context-mean-validation-v3-independent-v1`;
sibling log/session journal. Unchanged original reviewer;13 root launcher and
8 old controls pass. Platform worker budget33.162GiB+8GiB reserve fits the
prelaunch43.4GiB available; two workers refused. No native mean candidate.
Native V26 identity trial20003 completed4534.486s, exit0/reaped; parent302996,
worker347870/tracker313707 absent. All12 native cases pass, zero regressions and
zero nonexact additions. All5686274 grain additions are original-anchor support
only; zero intermediate additions. Native report SHA256
`57058ebe3ec49824b1db55f9850e2b6384a421c26bba45efbc383351f5b928dd`.
Root now owns unchanged prospective V26 independent reviewer66134/PID645738,
launched11:20:29, output `work/regression/v26-diagnostics/independent-v1`.
Its1452 RGB/maps/source checks, all72 decodes and current reels are pending.
The separate independent V3 replay has completed ten cases; platform-clean
worker632571 and later platform-grain remain. Logs/journals:
`source-diagnostics/moving-context-mean-validation-v3*` and
`work/regression/v26-diagnostics/native-*`. Preserve both live owner handles.
V26 readiness full2,389 tests passed84.944s, session5492 exit0/reaped. V25 remains
accepted; V26 has no intermediate gains or promotion yet. See RESEARCH_V26.md.

The all12 clean query-demand freeze completed29.865s, root55188 exit0/reaped:
`work/regression/source-diagnostics/clean-display-demands-v1/report.json`, SHA256
`284137dc23167cf6562bc45dde3c3021512dc09a13847d122057002667eb1159`.
It records3,391 requests for4,082 clean intermediate unknown occurrences; the
remaining52 are24 canonical-supported and28 source-unseen courtyard pixels.
Independent source/query-context
replay completed71.316s, agent54799 exit0/reaped; all3912 bindings,588 originals,
1452 masks and all9 occurrence arrays verified. Report SHA256
`d37cb4735f6c312b30982e3b75b050e028df25cb6e7d93f1165e0b48544d2a65` under
`source-diagnostics/clean-display-demands-context-review-v1`. All3391 request
scores then completed20.435s, root80783 exit0/reaped: only30 requests/32 intermediate
occurrences are conditional RGB8 singletons (coast19/platform13),4050 occurrences
remain ambiguous. No failures or empty families; no native gain. Score report
SHA256 `fc4d5342be5bcd93d94c45caca779a00ce8d1cfe01717d8c4fdc73c8917802f4` under
`source-diagnostics/clean-display-demand-scores-v1`. Independent all12 exact
certificate proof completed4.407s, agent51885 exit0/reaped; SHA256
`acb1db9ec297fbeb88bf7edaa34c8d72cf91a51753e5224e954551113f0e6b1a`.
The new rounded paint-depth helper and source-code applicability review passed,
including a uniformN128 bound and independently checked widened P box. Receipt
SHA256 `7ea2331593877f41fa2d2bdc87670b63d077a784d4fc9d4f39ab4b95c5740f1e`
under `source-diagnostics/painted-display-envelope-independent-review-v1`.
A separate all3391-request rescore driver passed independent63 controls13.665s,
session16315 exit0/reaped. Actual rescore completed22.780s, root95061 exit0/reaped;
`source-diagnostics/painted-display-demand-scores-v1` report SHA256
`9e17d7362e47a3bbb020209208708a6d3434ab7852f96db32c1dd0a566f8d875`.
It adds no singletons: the same32 occurrences remain;538 intervals narrow.
Independent new-score proof passed all3391 requests/20346 dual objectives in
5.106s, agent3797 exit0/reaped,5229 bindings unchanged (root rehashed). Report
`56513cc714314216cc21241d1526df0723c85c1eb56018e635398dd1e890205a`, input freeze
`9cdc6dfde2e038d2f45a29fb9b410e2014d3171e02863b9e7fe6eaa939306522` under
`source-diagnostics/painted-display-demand-scores-independent-v1`.
No native candidate. The exact paint-witness collection and independent proof
are now complete:7200 families,3089629 actual paints and3391 requests. Every
one of the3361 nonsingleton requests (4050 intermediate occurrences) has two
actual separately-rounded paints reproducing all raw source equations but
giving different query RGB8 values. The remaining30/32 coincide with the
outer singleton certificates. This resolves the declared per-texel model's
classification, not whole-image impossibility. Further recovery needs extra
spatial/material evidence. Report SHA256
`64f477253f5dd5cd0c76e889c09edfe6bf742a941b2e1948bfa8cfdf28d0a780`;
independent proof `c6564a855307ad84caa632149271fec9a1c648f83d251138b1a50c5223a28e01`.
Root81748 completed9.712s/exit0/reaped; independent agent54062 completed3.723s,
exit0/reaped. Latest full suite2453 tests passed109.487s, root44209 reaped.
New source-effective-color helper/math review passed58 permanent plus4
independent controls. Implementation receipt
`source-diagnostics/local-color-basis-independent-review-v1/helper-review.json`,
SHA256 `58e3cbc24c411076813214cec8998b3e9c9582fd22345748782bde387b0d8efe`.
Overlay is preparing a source-only all12 fixed-four-neighbor seed census, not
query scoring or native recovery. Local color-basis completeness remains an
additional prior, not source proof. Grain_recovery is separately inventorying
all existing real-source shots, verifying aliases and uint16 frames; no real
renderer changes. External Opus's first threshold remains exploratory and has
blocking independent findings under `source-diagnostics/opus-admission-review-v1`.
The V26 independent reviewer
is already frozen before native query
access and requires unchanged full RGB hashes plus actual video pixel checks.
RESEARCH_V25.md now explains the24 supported-query/unsupported-held-screen gaps;
the other28 source-unseen bottom-edge occurrences remain unaddressed.

The active goal is not complete. Accepted V25 retains 2,083 grain error
occurrences, 30,987,066 grain unknowns and 4,134 clean unknowns. Its full native,
independent map/reel and all-72-video decode reviews pass. V25 adds26,403 exactly
correct clean occurrences over V24, all intermediate and none source-anchor:
coast4,940, desk4, platform21,459. Prior supported output, all grain, source
anchors and canonical arrays remain unchanged. The accepted reference is
`work/regression/runs/v25-clean-opaque-prior-v1/review`. Its independent review is
`work/regression/v25-diagnostics/independent-v1/report.json`; full video review is
`work/regression/v25-diagnostics/independent-v1/all-exports/report.json`.
Current-only six-scene reels are linked in [REGRESSION.md](REGRESSION.md).
[RESEARCH_V23.md](RESEARCH_V23.md) documents the conditional shape assumption and
camouflage failure. The prior accepted V24 exact singleton-context extension is in
[RESEARCH_V24.md](RESEARCH_V24.md), frozen at
`work/regression/runs/v24-singleton-context-v1` after accepted-input validation.
Its source-only preflight passed all twelve cases: 588 originals replayed seven
times each, 8,598 bindings rechecked, 373.018 seconds, exit zero and reaped.
The full native audit completed in 981.816 seconds; independent map/reel review
took 188.726 seconds and all-72 export verification 53.954 seconds. All sessions
exited zero and were reaped. V25 launch suite: 2,204 tests in 77.612 seconds,
exit zero and reaped (session78266). Latest expanded suite:2,269 tests in77.799
seconds, exit zero/reaped (session83091), including the checkpointed grain
collector and unadmitted observed-mean/clean-display primitives. Their additions
do not alter frozen V25 producers.

The clean opaque-component source collection completed and independently
verified75,085 canonical proposals, not output gains. V25 native completed in
1781.104 seconds, root58700 exit0/reaped. Independent review completed219.556
seconds, agent49382 exit0/reaped:13,140 bindings,1452 maps,144 canonical arrays,
300 original-anchor hashes,726 grain RGB hashes,72 videos/6984 decoded frames,
and two726-frame current-only reels all verified. Native SHA256
`95d313ff6057851d011a236b3d77ef320ee0a006c08779145c183d90adfbcbc6`;
independent SHA256
`740ea071c053a12077882643a22ce52e6d09422bdd2aed9c41a246cce2a06eb2`.
See [RESEARCH_V25.md](RESEARCH_V25.md). Preserve all frozen producers and results.

The grain source/context diagnostic v1 was interrupted with no complete report;
its parent/worker PIDs were verified absent at08:50 UTC and only entry clean/grain
populations exist. Preserve the partial output and original producers. A new
exact-equivalent optimized collector launched08:59:03 UTC after49 focused tests:
agent-owned session88022/PID4115650, workers4115862/4115865, output
`work/regression/source-diagnostics/moving-context-mean-validation-v2`.
It has full old-versus-new geometry tests and per-case checkpoints. All12 populations and
whole-footprint spatial splits must freeze before residual scoring. No native
candidate or threshold exists yet. See [RESEARCH_MOVING_CONTEXT.md](RESEARCH_MOVING_CONTEXT.md).

Grain v2 exited143 and was reaped at09:16:16; its parent and
workers are absent. Termination cause is unknown, and no all12 population freeze
or score exists. Only entry populations completed. Separately frozen v3 launched
09:26:09 UTC, ROOT session38006/PID193834, two workers. Output:
`work/regression/source-diagnostics/moving-context-mean-validation-v3`; sibling
log/session journal records ownership. Complete source/context tables and
500-group anchor chunks are now durable. All60 combined and46 independent
focused tests pass. Root owns polling/reaping; do not duplicate a live job.

At09:52 UTC that same grain V3 parent is live. Entry/platform/desk source
populations are complete; coast anchor chunks are progressing. No all12 global
population freeze or scoring receipt yet. A separately reviewed <=500-group
scoring primitive has no launcher and has not replaced any running V3 code.

The clean display source-family census completed all12 cases in186.481 seconds,
root session6148 exit0/reaped. Its report is
`work/regression/source-diagnostics/clean-display-families-v1/report.json`, SHA256
`4e197345e9b11581ebf778dd3bb0cbb8f35ee8bd2cd7c91c74bc8b400502b7ef`.
There are7,200 exact source equation sets for492,636 observed canonical candidate
texels. All three original passes, per-texel archive equation comparison and
canonical bytes pass; no query, envelope or native coverage evaluated yet.
Query-demand design is next. A separate exact held-composite identity helper,
guarded V25 replay wrapper and evaluator are unadmitted/reviewing. They preserve
original bits and separate source-anchor coverage from intermediate gains;
never weaken the frozen V25 grain-unchanged guard to admit them.

The separate clean RGB8 envelope primitive passed17 controls and independent
review after fixing tiny contradictory source families with exact rational
feasibility checks. It has no material-color prior, grain handling, source
collector or native integration. See `probes/clean_display_envelope_protocol.md`.
The supported-grain replacement proposal is separately documented in
`probes/supported_context_mean_next_protocol.md`; current unknown-population
calibration does not automatically validate already-supported replacements.

Completed V22 history is in [RESEARCH_V22.md](RESEARCH_V22.md): a restricted joint screen-time
grain fit, inheriting accepted V21 clean rendering exactly. All twelve source
fits must freeze before any output scoring. Compare against V21, V16 and the
permanent baseline; never promote an aggregate improvement with a failed scene.
The first V22 native run at `work/regression/runs/v22-joint-segments-v1` failed
before fitting because its extractor rejected the existing fixture observation
wrapper. The matching `SceneStream` normalization is now applied before hashing;
55 focused controls pass. Preserve the failed design/producers and use fresh
`v22-joint-segments-v2` completed all twelve source fits, then was intentionally
stopped before rendering when a second raw-wrapper path was found in the
accepted-bucket verifier. Its source fits/producers are preserved, with no native
score or video. The corrected auditor and all 1,932 unit tests pass. An actual
all-twelve source-stage preflight passed at
`work/regression/v22-diagnostics/source-adapter-preflight-v2` (588 originals).
Fresh v3 fitting passed and all source/numerical/candidate artifacts match v2
byte-for-byte, independently checked with 1,796 bindings. The full twelve-case
native audit and all 72 video exports completed at
`work/regression/runs/v22-joint-segments-v3/review` in 1,525.982 seconds. The
expected regression exit 1 was reaped after full closure verification. Grain
errors fall from 2,083 to 1,815, but 431 newly bad and 12 amplified occurrences
reject promotion in coast, courtyard, entry and platform. Complete independent
map/video review confirms these counts across 1,452 maps; fresh original/current
reels and adverse/improvement crops are linked in RESEARCH_V22. Desk improves without regressions, but does not
justify a scene-specific switch. V21 stays accepted.
The complete suite passed 1,921 tests in 142.338 seconds before launch, and the
independent final runner/auditor review found no launch blockers.

Previous accepted work is [RESEARCH_V23.md](RESEARCH_V23.md), an explicit conditional
clean transparency-component prior. The complete source collection proposes
358,067 canonical texels, not output support occurrences. Native integration
is frozen separately at `work/regression/runs/v23-clean-null-prior-v1`, with no
grain changes and no prior supported pixel changes. All 2,028 unit tests pass.
The reviewed all-twelve source replay passed at
`work/regression/v23-diagnostics/source-stage-preflight-v1` (588 originals,
6,472 bindings). The full native audit and 72 videos completed under
`work/regression/runs/v23-clean-null-prior-v1/review` in 804.785 seconds, exit zero.
All ordinary gates pass and all 113,468 added clean support occurrences have
exactly zero error; clean unknowns fall from 144,126 to 30,658. All grain remains
unchanged. Independent full-map/reel verification passed at
`work/regression/v23-diagnostics/independent-v2` in 174.606 seconds, with 8,053
bound files, 1,452 maps and 144 canonical arrays checked. V23 was accepted before V24.
Independent-v1 received unexplained SIGTERM/exit 143 after eight cases;
the partial artifacts and interruption note remain preserved. A separate V24
singleton exact-context extension subsequently passed native and independent
evaluation and is now accepted, as documented above.
The opaque-camouflage counterexample remains
an admitted limitation; this prior is not proven transparency.

The initial `v21-context-buckets-v1` attempt failed before fitting because the
archived verifier prepended an old import path inherited by spawned workers.
Its design and producer snapshots remain intact. The new runner restores
`sys.path` in `finally`; positive and failure controls cover that isolation.
Before this fix all 1,804 tests passed in 135.308 seconds; afterward the 30
bucket/integration controls passed. Do not overwrite either trial directory.

Parallel V21 work added a native IEEE arithmetic enclosure and a bounded joint
fixed-screen GLS kernel. The latter preserves cross-time covariance between
different artwork texels instead of discarding it after nuisance conditioning.
Its restricted scalar form is the V22 candidate; the general physical solver
is not a native candidate. Separate source-only studies and outstanding
assumptions are linked in RESEARCH_V21 and V22. Preserve older numerical producers.

### Completed V20 Diagnostic

Owner resumed research on 2026-09-12 after the pushed pause checkpoint
`9435591`. [PAUSE_2026-09-07.md](PAUSE_2026-09-07.md) preserves that historical
checkpoint. [RESEARCH_V20.md](RESEARCH_V20.md) records small
source-constrained physical contrast families with explicitly supplied nuisance
bounds. All 18 analytic records pass. A separate standard-library replay checks
372 compiled rows, 96 exact support certificates, 16 witnesses and all 13
proposal decisions, with 13 file bindings. It does not prove optimality or real
noise bounds. No native candidate, source/support changes or new videos exist.
**V16 remains accepted.**

The useful positive control retains common-mode cancellation that separate
endpoint intervals lose. The important negative control shows that an incorrect
but consistent noise bound can approve an actually harmful change. Native
`query+(source-donor)` also differs from reassociated `source+(query-donor)`;
float32 composite formation needs its own enclosure. Address native arithmetic
and justified source-only nuisance families before proposing any new render.

Saved study: `work/regression/v20-diagnostics/analytic-v1`; independent replay:
`work/regression/v20-diagnostics/independent-v1`. All eleven producer/protocol/test
snapshots were copied after completion and match the before-run hashes. Keep
those bytes and old V18/V19 evidence intact. Exact reproduction commands and
the final verification record are in RESEARCH_V20. All **1,765 unit tests pass**
in 89.474 seconds. The study, independent replay and full suite exited 0;
all required sessions are finished.

### Completed V19 Diagnostic

[RESEARCH_V19.md](RESEARCH_V19.md) records paired original-source prediction, restricted
grain conditioning, and joint transported null controls. All twelve cases and
59,904 source witnesses completed in `work/regression/v19-diagnostics/paired-sources-v1`.
Independent source/pair and grain replays both pass, with bounded independent
control-coefficient checking explicitly documented. No rendering, support or
accepted videos changed. V16 remains accepted. The study finds 10,522 clean
pairs where an improved donor endpoint worsens OF recomposition; residual grain
still generates misleading joint-score improvements. Do not promote a gate
from these diagnostic scores.

Two older helper imports were missing from v1's initial producer manifest.
Their late provenance disclosure is preserved; it does not retroactively close
the freeze. After both audits passed, only the live driver's producer list was
corrected, with a regression test. The old driver/test snapshots remain intact;
the numerical procedure is unchanged. The final revision and evidence record is
`work/regression/v19-diagnostics/completion-v1.json`. All 1,701 unit tests pass;
the native study, both independent audits and preservation check are complete,
with no required jobs left running. The prospective next contrast
protocol is `work/regression/v19-diagnostics/paired-contrast-next-protocol.md`;
it is not an implemented native candidate.

### Rejected V18 History

[RESEARCH_V18.md](RESEARCH_V18.md) records source-context prediction controls and an
opt-in filter of V17 recoveries. **V18 is not promoted; V16 remains accepted.**
All twelve case reports and 72 videos are complete: grain errors change from
2,083 to 2,012, but there are 67 newly bad occurrences and two amplified ones.
Entry, coast and courtyard grain fail. Support is unchanged, including the large
platform unknown region. The full unit suite passes 1,650 tests. Native
cross-file verification and the independent all-pixel audit are complete; the
native process returned the intended regression failure after all exports.
The filter retained 670 profiles, not the mistakenly summed early prose total
of 770. All 4,703 rejected profiles restore V16 exactly. The independent audit
recounted 3,010,867,200 pixel occurrences with 7,081 bound files unchanged.
Both full six-scene original/current reels and all visual-diagnostic exports
are complete and linked in RESEARCH_V18. Each reel has 726 verified frames at
60 fps. Native, independent audit and packaging sessions are all finished.
The complete trial is `work/regression/runs/v18-context-filter-v1`; its native
report SHA256 is
`020ee3aa115b9fc70de95c6e8847bdb49df89141f10a6e3aced66f491ee718c7`.
The prospective paired-source followup and its limits are linked in RESEARCH_V18.

### Rejected V17 History

Previous experiment: [RESEARCH_V17.md](RESEARCH_V17.md), an opt-in one-way recovery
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
