# V19: Paired Original-Source Diagnosis

## Contract Before Evaluation

Continue from rejected V18. V16 remains the accepted output. This experiment
does not update native coefficients, rendering, support, or regression gates.
The prospective basis is
`work/regression/v18-diagnostics/paired-source-next-protocol.md`.

Use all twelve standing clean/grain cases. For every adjacent same-art source
pair with nonzero integer movement, select up to 128 row-major evenly spaced
screen pixels in the intersection of both visible finite canvases. Freeze all
twelve witness lists and original-source fingerprints before fitting any local
hypothesis. Source artwork, estimated opacity and output error maps do not
choose coordinates. This is a bounded diagnostic sample, not a full defect census.

Each witness compares the query canonical texel at target time with a different
donor canonical texel at source time, both at the same screen coordinate. Remove
the union of the two texels' exact target-background context source IDs from
both local fits. Missing donor visibility at target time or lost background
excitation is unavailable evidence. Fit physical P/alpha and opaque P locally,
then report OO, FO, OF and FF paired losses without selecting a winning update.
The observed source image remains the renderer anchor; it is not hidden data.

## Grain And Matched Controls

Two diagnostics remain separate: uncorrected noisy source prediction, and
prediction with newly calibrated, fold-restricted nuisance means. Neither is
an unbiased validation of the complete spatial reconstruction pipeline.

Before reading diagnostic outcomes, refine the nuisance partition as follows.
Find the dominant source-translation axis by its coordinate range, choosing x
on ties. Split the perpendicular screen axis into three contiguous guarded
bands: covariance training, conditional-model validation, matched controls.
Use certified complete outside-canvas null trajectories for calibration and
the existing source-count, ridge and validation-gain settings. This geometry-only
partition avoids requiring a long moving footprint to stay in one alternating
checkerboard class. It can still provide no usable calibration or controls.

The fixed BGR precision is reconstructed exactly from the earlier empirical
full-frame calibration. That calibration selects tiles using coarse residuals;
it is not exclusively the new certified-null bands and is not refitted per
context. The new temporal mean/covariance are band-calibrated, while all
comparisons remain conditional on this old metric.

At each required trajectory location remove held source IDs and the recipient
time from null donor values, recompute the conditional operator, and validate
that donor pattern. Unavailable predictions stay explicitly unavailable; a
zero-filled mean is not evidence of successful correction. The clean path uses
the independently confirmed zero-noise contract.

Search at most 512 evenly spaced integer spatial offsets for each two-path
footprint, retaining at most 16 geometry-valid controls. All required control
locations must be in the independent control band. Both original trajectories,
their relative offsets, visibility, context exclusion and restricted donor
patterns travel together. Extra null donors at a control are masked out. An
empty bounded search does not prove that no control exists elsewhere.
Control fitting is skipped when the recipient background design already has
unavailable local fits; it is never skipped because a hypothesis loses.

Matched fit controls retain the recipient's ORIGINAL background design. Their
clean composites use fixed opaque BGR 128, or fixed alpha 0.5 and premultiplied
BGR 64, plus the jointly transported null residuals. Do not refit against the
spatially shifted background, use fitted artwork to choose control colors,
shuffle time, or claim transported noise is independent. Matching depends on
spatial stationarity and does not remove background-correlated ambiguity.

## Interpretation

Arithmetic allowances measure numerical uncertainty, not noise confidence.
Source anchors cancel arbitrary fitting error and are not validation samples.
Adjacent source motion differs from most 60 fps midpoint motion; redraw
transitions and excluded entrance/disocclusion pixels are not validated here.

The source study below passed its analytic positives, correlated-noise negatives,
exclusion-mutation controls and integration review. It is not a renderer change.
All native outputs and the V18 archives remain untouched.

## Completed Source Study

`work/regression/v19-diagnostics/paired-sources-v1` completed all twelve cases
in 1,631.400 seconds, exit 0. It fixed 59,904 witnesses before any local fitting,
verified all 588 original source hashes during both planning and extraction,
and rechecked 3,580 declared file bindings. Six clean/grain geometry registries
are array-identical. Two older transitive helper imports were absent from that
initial binding set; see the explicit provenance limitation below.

| Scene | Witnesses per condition | Raw available per condition | Grain-conditioned available | Matched controls per condition |
| --- | ---: | ---: | ---: | ---: |
| Entry | 4,992 | 4,851 | 4,851 | 77,616 |
| Platform | 5,120 | 403 | 403 | 6,448 |
| Desk | 4,096 | 2,994 | 0 | 47,904 |
| Coast | 5,376 | 1,377 | 1,377 | 22,032 |
| Forest scout | 5,376 | 4,620 | 4,620 | 73,920 |
| Courtyard lift | 4,992 | 4,844 | 4,844 | 77,504 |

Each condition has 19,089 raw available pairs. Clean conditioning preserves all
19,089; grain conditioning retains 16,095. Desk's independent grain cannot pass
the conditional-prediction check, so its corrected comparisons are unavailable,
not zero-noise results. Rank loss, emptied training context and absent donor
target visibility remain separate reasons. There are 610,848 transported control
packets across the pack, each tested under two fixed artwork hypotheses and two
conditioning modes. These are dependent observations, not independent trials.

### What The Scores Show

In the clean sources, 10,522 of 19,089 available pairs have an improved donor
endpoint fit but a worse OF recomposed difference beyond the arithmetic allowance.
This is present in every scene: 2,426 entry, 319 platform, 2,263 desk, 696 coast,
2,159 forest and 2,659 courtyard. It demonstrates why isolated coefficient-fit
improvement is the wrong acceptance test. These are local diagnostic hypothesis
comparisons, not counts of V16 defects or visibly damaged video pixels.

Joint FF has lower clean paired loss than OO in 14,143 cases, higher in zero,
and unresolved in 4,946. Both local profiles can recover the clean paired
appearance where changing just one side disrupts cancellation.

This does not extend to a general grain rule. Of 16,095 conditioned grain pairs,
FF is lower than OO in 11,409, higher in 2,411, and unresolved in 2,275. An improved
donor endpoint still accompanies a worse OF pair in 7,900 cases.

The fixed opaque grain controls are a warning against interpreting a lower
paired score as transparency evidence: FF beats OO in 53,859 of 257,520 available
conditioned opaque controls, even though their clean artwork was supplied as
opaque. Clean opaque controls show zero such lower-FF comparisons. Residual
grain can favor flexible fits without establishing the underlying artwork.
These rates are not artifact probabilities or calibrated false-positive rates.

The full per-case score distributions, fixed hypothesis comparisons and alpha
errors for the transported controls are in
`work/regression/v19-diagnostics/paired-summary-v1/report.json`.
No loss-based winner, threshold, coefficient update or native candidate was
selected from these scores. V16 remains accepted and no new video was rendered.

## Verification And Provenance

Before the manifest-only revision, the full suite passed 1,700 tests in 61.798
seconds, including four post-freeze
analytic controls in `eval/test_paired_source_identifiability.py`. The latter
demonstrate midpoint parity ambiguity, absolute versus vacuous source anchors,
and why unclipped improvement can worsen clipped output. They did not change
the running source study or select its witnesses.
After the revision and its new regression test, all 1,701 tests pass in 60.603
seconds (`work/regression/v19-diagnostics/tests-manifest-fix-v1.log`).

Both independent replays completed successfully, exit 0. Their scopes are
deliberately different:

- Pair replay checks all 588 original sources, every raw/conditioned local
  source-pair fit and loss, and every control's geometry, null residuals,
  conditional means and correction availability. Independent control-color
  fitting and paired-loss replay sample 16 evenly spaced packets per chunk.
  Control numerical allowances are checked for finite/nonnegative values only.
- Grain replay checks all original B/I, visibility, joint H and donor masks,
  recomputes complete-null calibration, and numerically replays 32 evenly spaced
  witnesses per case plus four controls from every chunk. It does not call the
  producer's high-level grain-prediction or control-selection methods.

Pair replay finished in 471.477 seconds with 3,582 bindings checked. It reproduced
all 38,178 raw and 35,184 conditioned available source-pair fits/losses and checked
285,977 nuisance operators. All 610,848 control packets' geometry, null values,
means and availability were checked; 19,200 fixed-sample control packets supplied
295,168 independent control paired-loss comparisons.

Grain replay finished in 108.278 seconds with 1,880 bindings checked. It verified
2,653,856 visible original equations and 5,870,592 donor-mask slots, then replayed
384 sampled witnesses and 4,800 sampled controls. Its recorded maximum absolute
numerical replay difference is zero. Neither audit reads midpoint truth or error
maps, and neither establishes an artifact-free rendering policy.

The v1 producer declaration omitted `probes/regression_profile_stage.py`
(JSON/SHA utilities used by the probe) and `tools/layered.py` (import-only module
initialization in the representative trace). Their late snapshots, startup
import census and historical matches are preserved in
`work/regression/v19-diagnostics/supplemental-provenance-v1/report.json` and
`ASSESSMENT.md`. The profile helper matches the immutable V18 producer copy;
the layered helper matches its prior committed bytes. This supplement was
created AFTER fitting began and does not repair the original prospective freeze.
Accurately scoped independent replay can establish artifact consistency, not
retroactive manifest completeness or exhaustive independent control fitting.
After both audits finished, the live driver declaration was corrected to include
these helpers, with a regression test. Only its `PRODUCERS` constant changed;
the v1 driver and tests remain in the frozen producer copies. The new declaration
does not turn v1 into a prospectively complete run, and no v2 numerical trial is
claimed. Directly checking v1's live-file bindings after this intentional revision
will differ for the driver and its test; use the archived producer versions for
exact v1 provenance. The final revision/evidence record is
`work/regression/v19-diagnostics/completion-v1.json`.

Current bindings:

- Native report: `a10140fe6d17bab37f3b60189e03b2b7e580cc15bd444080ea0484c60e0c1d88`.
- Input freeze: `1ce62d13614e708f27f2ec7dcb9bd7f4c6f61f5baae6b9faa619e80adc839d80`.
- Witness freeze: `7ac6edcbd413ff21f2438feb9da50c155ab663067afefe5c67602c1106c053e3`.
- Summary: `ca6164d175b12207d728b0296c77ada108a22229d067749bd8e50c61642834fd`.
- Late provenance report: `a0bd882b1790c364b8ac1e414a5493d507bec911df9df410c0070afd4ae245a8`.
- Independent pair audit: `2618e5c6fda4b03226ca380d64e56c7f20d6f2faa57fafe097e1e628d9b43f6c`.
- Independent grain audit: `d45a76d39dcf839f838e209d902324105a0b730f8b692680a9ac6a10f059bf6c`.

## Reproduction And Next Step

Always use a fresh output directory. This command diagnoses source pairs only;
it does not run or replace the native renderer:

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_paired_sources.py \
  --run work/regression/runs/v16-context-v2-gates \
  --out work/regression/v19-diagnostics/NEXT-UNIQUE-NAME
```

The next proposed experiment is recorded in
`work/regression/v19-diagnostics/paired-contrast-next-protocol.md`.
Constrain the joint query-minus-donor rendered color over a source-consistent
physical/nuisance family, including actual intermediate displacements, then
compare proposed changes in the renderer's clipped, float32 output space.
Do not mistake numerical optimization bounds for grain-confidence bounds.
Analytic controls must precede a native policy; this next method is not yet
implemented. No-evidence initially means no update, not proof that V16 is correct.
Growing unknown regions would be a separate experiment that fails the present
support-preservation promotion contract.

The native study, both independent audits, summary, preservation check and test
processes have all finished. No required jobs remain running.
