# v8 Autonomous Recovery Experiments

This work continues the native supplied-layer controls. The v7 results and all
earlier producers remain archived. No experimental prior here has been promoted
to the real-anime renderer or claimed to produce artifact-free decomposition.

## Current Review

- [Latest grain-restored source/result video](cross-art-budget1-observed-residual/entry/comparison-preview.mp4)
- [Latest grain-restored standalone](cross-art-budget1-observed-residual/entry/result-preview.mp4)
- [Same cross-art candidate without residual restoration](cross-art-alias-native/grain/budget-1/comparison-preview.mp4)
- [Magnified current result vs exact fixture reference](current-artifact-detail/detail-preview.mp4)

These are full 121-frame, 60fps HD entrance-fixture exports, not real-anime
decomposition. Background, visibility, drawing identity and geometry remain
supplied. Each comparison shows original source on the left and only its named
candidate on the right. Preview MP4s are the playback copies; RGB8 masters are
preserved for exact verification. The noisy candidates still have visible defects.

The magnified review is different from a source comparison: its left panel is
the exact intermediate fixture render plus the declared oracle source-grain
hold. A fixed 480x360 native-pixel viewport crop is enlarged 2x with nearest
sampling. The crop is selected only after rendering, around the largest
eight-connected region whose error exceeds four code levels. No crop selection
feeds back into fitting. At output 54, that region contains 70 pixels within a
10x23 box and has maximum error 123.673, visibly breaking a tree tip. The audit
reproduces all 24,916 original floating-point violations before exporting the
121-frame close-up. Small connected area does not make the defect acceptable.

## Failure Audit

`failure-audit/report.json` binds the frozen v7 entry-grain fits and regenerates
only their training observations for source statistics. Truth is used only to
classify errors after fitting. The saved crops and canonical maps expose both
false opaque background and falsely transparent foreground, not just edge noise.

Across supported canonical pixels with alpha error above 0.1, approximately
99.6-99.9% have background RMS variation below three code levels and essentially
no chromatic background variation. At the worst output frame (73/60 seconds),
above-four-code errors include 655 true-transparent and 256 opaque pixels;
fractional pixels have maximum error 2.108 there.

One failing opaque clothing pixel has 42 nearby pixels with compatible observed
colors and much stronger background variation. Their median fitted foreground
is approximately (117.67,123.67,115.67), while the failed pixel explains similar
observations with alpha 0.056 and a very different foreground. This motivates
testing selective shared-color hypotheses. It does not make those hypotheses
new measured opacity or justify copying an entire neighboring matte.

## Foreground-Color TV

`cadence/foreground_prior_integer_drawing.py` tests a spatial prior on straight
foreground color F, not on alpha. It profiles alpha exactly for each F and uses
two fixed training-derived starts for a bounded nonconvex solve. Original source
pixels and data-only support/rank remain unchanged. Zero-noise cases bypass the
prior and preserve the original arrays and numerical certificate.

An independent review found a singular-profile activation issue. At F=B with
constant B, alpha is nonunique, and choosing alpha zero can return a false zero
descent signal. The v2 implementation checks both endpoint branches after the
foreground prior is included. It reports first-order branch stationarity, not
unique differentiability or global convergence. The original v1 archive remains.

The fixed six-case `foreground-prior-v2/` suite reproduces the v1 fitted output
on the noisy shared-color case, so the corner fix is not a claimed quality gain.
Novel-background maximum / pixel instances over four code levels:

| Control | Foreground TV |
| --- | ---: |
| Varying background, shared grain | 116.259 / 1169 |
| Varying background, independent grain | 116.057 / 1153 |
| Weak background, shared grain | 116.721 / 8094 |

The shared/varying run reaches its 5000-iteration limit and remains unaccepted.
More importantly, an independent full-rank one-pixel control demonstrates that
the declared TV objective itself can prefer wrong color/opacity even with exact
source evidence. This is a model-bias result, not an optimizer claim. Blanket
foreground TV is not considered a thin-detail-safe solution. Nineteen focused
tests and the derivations are in `foreground-prior-notes.md` and
`eval/test_foreground_prior_integer_drawing.py`.

## Grain Transport Component

- [Held screen-space grain](grain-transport/entry/screen-comparison-preview.mp4)
- [Layer-transported grain](grain-transport/entry/layer-comparison-preview.mp4)

These are prominently labeled ORACLE CLEAN CONTROL. They subtract supplied clean
source composites to isolate realized residual samples; they do not demonstrate
clean extraction from the fitted layers. Both policies reproduce all 49 original
source anchors exactly. All eight exports are independently decoded and verified
at 121 frames with exact 60fps timestamps; source hashes match v7 entry grain.

Screen holding changes zero donor residual samples and clips zero pixels. Moving
the grain separately with layers changes 171,454,338 output pixel instances and
mixes 362,745 fractional-coverage instances. Fractional-edge residual RMS falls
from 1.69816 to 1.49839, even while whole-frame RMS stays approximately 1.70.
Thus preserving global grain strength alone can hide boundary attenuation.

A separate one-pixel clean-reference error leaves up to 181 code levels of
artwork in the supposed grain residual, compared with oracle residual magnitude
10.39. Screen-space holding is useful only when extraction quality is checked;
the component result cannot justify blindly adding an arbitrary fit residual.

## Foreground-Color Cohorts

`foreground-cohort-fast/report.json` is the completed six-case experiment.
The original slow run failed while serializing a NumPy boolean; its partial
directory remains. A compiled clustering helper preserves ordered memberships
and color bytes across 121 equivalence controls. This changes runtime, not the
prior. The complete suite takes 5.04 seconds, with 32 focused tests passing.

The quality result is mixed and is not promoted. Independent-grain novel-context
violations fall from 893 to 805; shared-grain violations rise from 480 to 484.
Maximum errors remain about 116 code levels. Weak-background grain has no eligible
donors and remains byte-identical to baseline. Three genuine foreground pixels
are newly erased despite passing the declared source-cost allowance. Unique
high-contrast thin features are unchanged, which does not excuse the erased
low-contrast material. Source hashes, measured support and settings are unchanged.

## Actual Fitted Residual

[Experimental fitted-residual video](observed-residual/entry/comparison-preview.mp4)
uses the frozen v7 fitted layers, not oracle clean artwork, to subtract residuals
from all 49 actual source frames. Its candidate hashes freeze before oracle
evaluation. The residual contains artwork contamination up to 130.434 code levels;
readdition produces 72,518 pixel instances above four codes against the declared
oracle source-grain-hold reference. All source anchors are exact by construction,
not by heldout prediction. There are 614 clipped output pixel instances.

All four videos independently decode to 121 frames with exact 60fps timestamps.
This negative result is not a grain-extraction solution and is not promoted.

### Reusing The Completed All-Input Fits

`probes/probe_v8_current_fit_residual.py` is a new strict import adapter. It uses
the unchanged residual extraction/rendering component with completed all-input
GLS and cross-art budget-1 fits. It does not refit, filter source pixels, or use
oracle clean artwork when producing candidate frames. Imported fits and all 49
source fingerprints are bound before separate oracle scoring.

| Imported fit | Residual artwork contamination max / RMS | Restored query max / pixels over 4 |
| --- | ---: | ---: |
| Historical 37-input GLS | 130.434 / 0.32203 | 130.779 / 72,518 |
| All 49 inputs, independent GLS | 4.28350 / 0.13519 | 130.464 / 42,409 |
| All 49 inputs, cross-art budget 1 | 4.24016 / 0.09799 | 123.673 / 24,916 |

Units are code levels on a 0..255 scale. Residual contamination compares the
actual fitted source residual with oracle source grain after rendering freezes.
The query comparison uses the declared oracle source-grain-hold reference, not
an assertion about unknown real 60fps noise. The much smaller residual error
does not fix uncertainty when artwork is placed over a different background.

Both new variants have zero clipping and zero unknown output. All 49 source
anchors reproduce the originals algebraically; all 25 shared 24/60fps anchors
in the RGB8 standalone files are independently checked pixel-exact. All eight
exports have exact 60fps timestamps and 121 decoded frames. Their 15-file
producer snapshots and imported fit hashes verify. Evidence is in
`full-input-observed-residual/` and `cross-art-budget1-observed-residual/`.

## Context-Conditioned RGB Transfer

`contextual-color-transfer-v2/report.json` tests a different rendering component.
It picks same-drawing source pairs by supplied background color alone, mixes their
registered RGB with nonnegative weights, then corrects the remaining background
difference with the frozen GLS alpha. It does not claim a context-independent
RGBA drawing. A deterministic alpha-only error bound is reported separately from
noise, numeric rounding, and context/geometry error. Always-unseen pixels remain
unavailable. The finite pair pool is not the entire background convex hull.

The first archive compared only against clean truth, although the candidate
intentionally transports original grain. The v2 candidate pixels are unchanged;
an additional post-freeze oracle reference transports exactly the same donor
noise to distinguish art error from grain. No oracle residual reaches rendering.
Heldout art-error maxima are 0.1250 codes for varying/shared grain, 1.2254 for
varying/independent grain, and 0.00589 for weak/shared grain. Novel backgrounds
still fail badly (up to approximately 115 codes). Constant-background clean
queries can be exact while alpha remains unidentifiable; this is contextual
prediction availability, not increased matte support.

The fixed native subset `contextual-native-subset/` evaluates outputs 30, 60, 73,
84 and 120, with clean and grain cases. The clean maximum is 0.0000153 codes.
The grain same-donor-noise comparison still has maximum 128 and 907 signal
violations. At the worst pixel, the alpha-only bound is 128 and is attained:
available same-art observations see only sky, while the query reveals a tree.
This is not a missing-grain scoring artifact. A full 20-minute video export was
not launched after this failure. Original donor grain exists only within the
transferred canonical canvas; supplied outer/background/front context stays clean.

All 98 original source fingerprints, four evidence archives and ten output
archives verify. `post-run-audit.json` explicitly identifies additional
transitive dependency hashes as post-run, not retroactively frozen. The corrected
short-label crop is `grain/post-run-review-crop.png`; the original crop remains.

## Full-Input Refit

The historical covariance audit deliberately fits 37 of 49 source frames. A
separate final-shot information ablation now fits all 49 original inputs with
unchanged GLS settings. The heldout partition is explicitly not applicable in
that experiment; all source scores are in-sample. Independent 60fps fixture
references are evaluated only after fitted files freeze. The old 37/12 audit is
unchanged. This tests additional available input, not a same-input solver gain.

- [Clean full-input comparison](full-input-covariance/clean/comparison-preview.mp4)
- [Grain full-input comparison](full-input-covariance/grain/comparison-preview.mp4)
- [Grain standalone result](full-input-covariance/grain/result-preview.mp4)

The clean maximum output error is 0.000213623 code levels with zero unknowns or
violations. With grain, output violations fall from 58,449 to 42,608, and
foreground violations from 16,861 to 13,336. The maximum output error remains
130.2851; foreground maximum is 92.4125. Output 73 still has 542 violations, so
including its adjacent source 29 does not solve the failure. The new worst is
output 84 at screen pixel (251,240). Both drawings' GLS fits converge; all 28 thin
appendage texels per drawing remain supported. No unknown output is concealed.
All eight exports independently decode to 121 frames with exact 60fps timestamps;
19 producer snapshots, all fitted hashes and historical source hashes are verified.

## Cross-Redraw Information

`pixel-identifiability/report.json` freezes fixed-alpha physical GLS candidates
for two failing native pixels before checking truth. Alpha 0, 0.25, 0.5, 0.75
and 1 all fit below the calibrated noise-energy scale, but predict query RGB
values differing by approximately 130 codes. This is a deterministic ambiguity
demonstration, not a probability/confidence statement. Independent SciPy box
projection agrees within 1.71e-13 codes.

Importantly, another drawing ID observes a dark background at those same
canonical pixels and estimates alpha approximately 0.0025. Thus strict per-art
partitioning discards some useful shot evidence. Borrowing it still requires an
unchanged-art assumption; matching canonical coordinates alone does not prove it.

`cadence/cross_art_integer_drawing.py` now tests that hypothesis explicitly:
independent per-art GLS remains the baseline, and one shared P/alpha candidate
uses both drawings' source equations. A pixel is shared only if each drawing's
cost increase separately satisfies its fixed noise-energy budget. Both 0.25 and
1.0 budgets use identical fitted candidates; neither is selected by target truth.
Measured support/count/rank metadata remain unchanged, and zero-noise bypass
preserves original arrays and solver certificates exactly.

Independent controls reject strong color/alpha redraws and one-pixel staff
toggles. A camouflaged redraw deliberately passes both budgets while producing
an approximately 180-code novel-context error. Source-cost acceptance therefore
does not certify unchanged artwork.

### Native Cross-Art Results

`cross-art-alias-native/` completes both predeclared budgets on the same clean
and grain inputs. All candidates, source fingerprints and settings freeze before
target scoring. Both budgets reuse exactly the same independent and shared fits.
No winner is selected by fixture truth.

| Grain treatment | Maximum error | Pixels over 4 | Newly over 4 | Resolved baseline violations |
| --- | ---: | ---: | ---: | ---: |
| Independent all-input GLS | 130.2851 | 42,608 | 0 | 0 |
| Cross-art budget 0.25 | 130.2851 | 26,278 | 6,271 | 22,601 |
| Cross-art budget 1 | 124.0850 | 25,078 | 6,525 | 24,055 |

The denominator is 250,905,600 output pixel instances per variant, with no
unknowns. These scores are before grain restoration. Both clean variants bypass
sharing and are byte-identical to the independent fitted output, with maximum
error 0.000213623 and zero violations. Independent real-input integration tests
also verify byte-identical baseline arrays and calibration against the earlier
all-input producer.

The noisy improvement is not monotonic: previously correct pixels can become
wrong. Independent inspection still finds a bright tree-tip defect and damaged
wall edges. Fixed-pixel improvement is not a whole-frame quality certificate.
The shared-candidate assumption remains experimental and is not promoted.

`cross-art-alias-spotcheck/export-verification.json` verifies all 16 exports,
exact 60fps timestamps, decoded hashes, all 98 source fingerprints and 21 producer
bindings. Sampled RGB masters and both comparison panels also match a separate
integer compositor. Remaining defects are model errors, not export corruption.

## Motion Identity

`../decomposition-v9/material-identity-battle/` contains the new identity graph
audit on the frozen real battle input. All 79 geometrically failing cycles have
a zero-identity join, as do two numerically passing cycles. All 79 already-frozen
feature-continuous alternatives retain end-to-end witnesses (minimum 13, median
124, maximum 262). Conflicting witnesses remain visible and are not silently
merged. This is material-correspondence evidence, not a solved layer renderer.
