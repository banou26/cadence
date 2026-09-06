# Fixed native analysis-bandwidth control

This control retains all49 original native RGB inputs in each clean/grain case.
No alpha, transform, clean background, drawing ID, occlusion mask or grain truth
enters extraction. Both cases' hypotheses and material-identity graphs were
frozen before any truth scoring. No images were rendered or smoothed for output.

## Fixed Treatment

The640-width baseline first averages each3x3 native pixel block, then applies
analysis Gaussian sigma1 and registration-luma Gaussian sigma0.8 in640-pixel
coordinates. Its approximate pre-SIFT native variance is:

```
9 * (1**2 + 0.8**2) + (3**2 - 1) / 12 = 15.426666666666666
```

The new control keeps native1920x1080 analysis, registration sigma0.8, all
geometry thresholds, feature budgets and discovery settings unchanged. Only
the analysis spatial Gaussian is changed to:

```
sqrt(15.426666666666666 - 0.8**2) = 3.845343504378597
```

This matches the approximate pre-SIFT second-moment bandwidth, not complete
filter kernels, SIFT scale-space, quantization, descriptor footprints or spatial
validation bins. The value is derived from fixed pipeline filters, not selected
using fixture motion or outcome scores. Original RGB arrays remain byte-exact.

## Results

Validated availability counts preserve every attempted link in the denominator.

| Diagnostic | Clean native | Clean bandwidth | Grain native | Grain bandwidth |
| --- | ---: | ---: | ---: | ---: |
| Background,181 links |181|180|181|181|
| Target,181 links |144|116|144|113|
| Target,48 adjacent links |41|35|41|35|
| Target,93 cross-redraw links |67|52|67|53|
| Occluder,181 links |63|104|179|152|
| Target,47 three-source paths |39|32|38|32|
| Background,47 three-source paths |47|45|47|47|
| Occluder,47 three-source paths |37|47|47|45|

The bandwidth control retains119 clean/118 grain target candidates before
validation, and115 clean/168 grain stationary-occluder candidates. Rejected
alternatives stay rejected and remain archived. Both treatments retain all181
correct background candidates; one clean background candidate fails validation.

Median cached feature counts change1085->538 clean and2511->547 grain. The
early-entry target gains mostly disappear: both bandwidth cases lack validated
adjacent target motion through11->12 and at41->42. As before, source0..2 truly
has no visible target. All evaluation geometry gates remain three native pixels
and eight layer-center witnesses.

## Grain Sensitivity

The most important improvement is the source-only global selector:

| Accepted global candidate | Clean native | Clean bandwidth | Grain native | Grain bandwidth |
| --- | ---: | ---: | ---: | ---: |
| Background-compatible |181|180|42|155|
| Stationary/occluder-compatible |0|1|97|1|
| Ambiguous links, not accepted |0|0|42|25|

Labels here are applied only after extraction. The fixture's grain includes a
strongly correlated screen-coordinate component, so identity correspondences
are not automatically stationary artwork. Among validated models compatible
with the occluder, background-center witnesses that disagree with the true
background motion total6462 in native grain and2929 after the bandwidth change.
These are repeated witness incidences over links/candidates, not independent
samples. Corresponding clean counts change829->2119. Thus this statistic does
not isolate pure grain: descriptor footprints, repeated structures and aperture
ambiguity also contribute. It must not become a semantic mask or a probability.

The controlled outcome establishes strong analysis-bandwidth sensitivity in
the current proposal/ranking pipeline. It does not establish that all stationary
features were grain, or that blur alone solves layer identity. Correct target
availability worsens while the noisy global selection improves; neither native
treatment is promoted as a complete motion solution.

## Isolated Validation Failure

At clean15->16, two background-compatible alternatives both fail the original
distinctness test:

- Translation:141 background-center witnesses, model error0.0225px, measured
  witness p90error0.7307px; training distinct fraction0.3768.
- Similarity:142 witnesses, model error0.6678px, measured witness error0.7397px;
  training distinct fraction0.0435.

The selector consequently accepts stationary motion. This is a concrete
near-duplicate rival-accounting problem, separate from native clean occluder
links where no correct correspondence evidence exists. No flag was overridden.
A future alias treatment needs training-only family formation, untouched
validation witnesses and close-two-real-motion negatives. Shared support alone
does not prove two proposals are one physical material.

## Verification

`comparison-native.json` and `comparison-640.json` verify all source file/pixel
hashes against both earlier runs, all extraction/graph bindings, and all producer
archives. The only producer revisions are the probe and its focused test,
exposing `--analysis-spatial-sigma` with unchanged default1. All core producers
are identical. The comparison explicitly rejects unapproved producer changes,
registration gate changes and other analysis parameter changes.

Both comparisons archive their own producer and test files. The26 focused
motion/identity/comparison tests pass. All extraction and verification jobs
have exited. Previous frozen source/proposal artifacts remain unchanged.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 1920 --analysis-spatial-sigma 3.845343504378597 \
  --out NEW_DIRECTORY
./py probes/compare_hd_entry_motion.py \
  --baseline work/decomposition-v9/hd-entry-image-motion-native \
  --candidate NEW_DIRECTORY --allow-analysis-bandwidth-change \
  --out NEW_COMPARISON_JSON
```
