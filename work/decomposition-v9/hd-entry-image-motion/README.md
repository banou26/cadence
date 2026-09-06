# Image-only motion proposals on the HD entry fixture

This is a source-evidence experiment, not a rendered interpolation or automatic
layer decomposition. Both cases use all 49 native 1920x1080 float32 composite
RGB frames. The clean case uses zero grain; the grain case retains the previous
HD fixture's fixed 1.7 noise treatment. Neither noise parameter enters matching.

The extractor receives chronological RGB arrays only. No clean background,
target opacity, target transform, drawing ID or occlusion mask is passed to
analysis or registration. Both cases' hypotheses and material-identity graphs
were archived and hashed before fixture truth was used for evaluation. Source
generation necessarily renders the fixture internally; its context fields are
discarded at the image-only extraction boundary.

Analysis uses the existing spatial analysis path at 640x360 and unchanged
registration defaults with baselines 1, 2, 4 and 8. Source-derived scene analysis
keeps one 49-frame candidate scene in each case, so all 181 configured links are
attempted. All rejected hypotheses remain in registration and identity JSON.

## Candidate support counts

The fixed diagnostic requires at least eight correspondences whose centers are
in the evaluated layer at both endpoints. Both the hypothesis's predicted
positions and those measured feature positions must agree with the fixture's
layer motion to p90 <= 3 native pixels. This is a candidate diagnostic threshold,
not pixel-perfect recovery or whole-descriptor ownership evidence.

| Layer | Clean retained / validated | Grain retained / validated |
| --- | ---: | ---: |
| Background, all 181 links | 181 / 181 | 178 / 178 |
| Target, all 181 links | 117 / 112 | 116 / 113 |
| Occluder, all 181 links | 181 / 175 | 181 / 174 |
| Target, 48 adjacent links | 35 / 34 | 36 / 35 |
| Target, 93 links crossing a redraw | 58 / 53 | 55 / 52 |

The target is genuinely offscreen at source frames 0, 1 and 2. Twelve of the
181 attempted links start there. Missing target evidence on those links is not
a false-negative claim. Source3 has only 21 visible target pixels; more target
pixels subsequently enter, but that does not guarantee enough usable features.

The three grain background rows that fail the combined diagnostic are not
missing background transforms. At 2->3, 15->16 and 39->40, retained validated
background model errors are respectively 0.406, 0.208 and 0.249 native pixels.
The corresponding measured feature p90 errors are 3.122, 3.378 and 3.110 pixels,
just beyond the separately declared three-pixel witness threshold. These
distinctions remain visible in every hypothesis's numeric evaluation record.

## Failure diagnosis

- Early entry is primarily a feature-coverage failure. On adjacent sources3..6
  both cases have zero raw matched feature centers inside the opaque target at
  both endpoints. Sources7..8 have only one or two. This does not establish that
  the visible pixels contain no usable dense motion evidence.
- Correct but weak target proposals already exist at 9->10 and 10->11. Clean
  translations are [21.99,-0.04] and [21.95,-0.09], versus [22,0] truth, but
  their support is too weak or inconsistent for the fixed gates. They remain
  rejected alternatives, not replaced by the background motion.
- The 11->12 redraw is different: most matched target centers do not obey the
  placement transform. Only two are within three native pixels in either case.
  The retained local similarity differs from the target placement by p90
  23.394 pixels clean and 22.016 pixels with grain. Its sampled target-centered
  native structure patch MAE is 19.709 and 17.618 code levels. Recognizable
  changing artwork is not automatically a rigid placement measurement.
- At clean 12->13, nine target-center matches themselves follow the true motion
  to p90 0.401 pixels, but the retained validated similarity has p90 model error
  3.742 pixels on those centers. The grain case retains a better translation.
  This is a proposal/model-selection problem, not absence of correct raw matches.
- At 41->42, correct target translations are retained but rejected. Clean has
  11 target witnesses with model error0.115 and witness error1.013 pixels; its
  original validation tests three unrelated/non-supporting points and has no
  held-out supporting extent. Grain has 14 witnesses and a translation error
  0.170 pixels, but near-equivalent candidates leave only one or two distinct
  training inliers under the old distinctness rule. No rejection was overridden.

## Actual feature continuity

Three-observation adjacent paths carry the original correspondence identities;
lost witnesses are not replenished. Fixture labels filter their start and final
centers only after the hypotheses are frozen. These are availability diagnostics,
not paths selected by the image-only extractor.

| Layer | Clean supported paths /47 | Grain supported paths /47 |
| --- | ---: | ---: |
| Background | 47 | 41 |
| Target | 31 | 32 |
| Occluder | 47 | 47 |

Target paths pass on nine of fifteen three-observation intervals crossing a
redraw in each case. They generally become available at source13, and weaken
around the later occlusion/redraw at 41->42. A full-shot identity assignment is
not produced. Surviving features across a redraw do not assert that all artwork
between them remained unchanged.

Native patch scores also separate local unchanged material from redrawn areas:
at clean17->18 the target-centered patch median is0.145 code levels but p90 is
8.720; at clean23->24 the median is2.095 and p90 is16.527. Correct placement can
coexist with substantial local drawing change. Center labels do not guarantee
that the entire 25x25 patch excludes other layers.

## Next bounded decision

Do not solve these failures by choosing the fixture's expected translation or
relaxing all gates. The evidence distinguishes three next problems: sparse
offscreen-entry features, mixed/biased proposals despite usable raw matches,
and near-duplicate hypotheses invalidating each other's distinctness. A later
source-only treatment can address those separately while retaining ambiguity.
No semantic masks, prior velocities, hidden artwork or new rendered frames were
introduced here.

The original source archives and producer copies are bound by `report.json`.
`all-extraction-frozen.json` records both extraction fingerprints before scoring.
Per-case `evaluation.json` retains every numeric hypothesis, path and sampled
native patch result. The older inverse-matte holdouts are included as source
frames in this experiment and are not held-out motion tests.

Reproduce in a new directory:

```bash
./py -m unittest eval.test_hd_entry_motion_probe eval.test_material_identity_graph -q
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py --out NEW_DIRECTORY
```
