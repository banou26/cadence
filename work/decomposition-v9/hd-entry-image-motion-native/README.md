# Native-resolution motion ablation

Same 98 original float32 RGB image hashes as the 640-width experiment, same
14 producer hashes, same feature/discovery parameters, same 181 links per case.
Both cases' hypotheses and identity graphs were frozen before truth scoring.
All source file/pixel, producer archive, extraction and graph hashes passed the
comparison audit. No renderer or oracle-selected motion was introduced.

This is not a resolution-invariant comparison. Analysis is now 1920x1080 instead
of 640x360, while the Gaussian sigmas, 1.5-pixel RANSAC gate, 24-pixel validation
cells and other geometry parameters stay fixed in analysis-pixel units. The
evaluation gate stays at three native pixels and eight layer-center witnesses.

## Availability

Counts below are validated candidate availability, not selected semantic layers.

| Diagnostic | Clean640 | Clean1920 | Grain640 | Grain1920 |
| --- | ---: | ---: | ---: | ---: |
| Background,181 links |181|181|178|181|
| Target,181 links |112|144|113|144|
| Target,48 adjacent links |34|41|35|41|
| Target,93 cross-redraw links |53|67|52|67|
| Occluder,181 links |175|63|174|179|
| Target,47 three-source paths |31|39|32|38|
| Background,47 three-source paths |47|47|41|47|
| Occluder,47 three-source paths |47|37|47|47|

Retained target availability before original validation is144 clean and145
grain; the extra grain candidate remains rejected. Three-source target paths
crossing a redraw improve from9/15 to11/15 in both cases. Full-shot trajectories
are not inferred from these short paths.

At native resolution the missing adjacent target links are0->1 through5->6,
plus11->12, in both cases. Sources0..2 truly have no visible target. Correct
native target translations appear at6->7, earlier than the640 analysis:
18 clean target witnesses with model error0.003px and witness p90error0.144px;
14 grain witnesses with model error0.080px and witness error0.374px.

The clean12->13 model improves from a biased validated similarity (3.742px
prediction error on nine target-center matches) to a validated translation
(0.00082px model error,56 witnesses,0.185px witness error). At41->42 the correct
target proposal now validates in both cases. The11->12 redraw still has no
supported target placement candidate; native analysis does not solve that
pose-versus-placement ambiguity.

All sufficiently witnessed candidates, including wrong and rejected ones, are
retained in comparison.json. Better correct candidates do not make every native
proposal correct: the clean native retained target-center model-error maximum
is16.99px, versus4.62px at640. Those distributions are not oracle-ranked winners.

## Stationary Evidence Regression and Grain Confound

The clean stationary-occluder regression is primarily missing correspondence
coverage, not near-duplicate candidates rejecting each other. For source0->2,
native has only seven raw occluder-center matches obeying identity within3px
(640 has49). At0->4 it has one (640 has34); at0->8 it has zero (640 has25).
Only the background candidate is emitted on these native links. At14->15 an
identity proposal exists but its original holdout has only four supporters and
rejects it; that is a distinct validation-coverage failure.

The grain case must not be read as better stationary-art recovery. The unchanged
fixture explicitly includes a strongly temporally correlated, screen-coordinate
grain component. Native grain yields many stationary correspondences whose
centers are in the moving background too. Center labels do not establish which
part of a descriptor caused its match; grain, aperture ambiguity and mixed
footprints are not distinguished by this audit.

The source-only global candidate selector changes substantially:

| Accepted global candidate | Clean640 | Clean1920 | Grain640 | Grain1920 |
| --- | ---: | ---: | ---: | ---: |
| Background-compatible |163|181|151|42|
| Stationary/occluder-compatible |3|0|1|97|
| Ambiguous links, not accepted |15|0|29|42|

These labels are assigned only after freezing. This is a failed global camera
selection result for native grain, despite correct background alternatives on
all181 links. Global geometric dominance must not be treated as layer identity.
No original choice or validation flag was replaced.

## Reproduction and Next Control

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 1920 --out NEW_DIRECTORY
./py probes/compare_hd_entry_motion.py \
  --baseline work/decomposition-v9/hd-entry-image-motion \
  --candidate NEW_DIRECTORY --out NEW_COMPARISON_JSON
```

The comparison tool verifies all archived inputs and graph bindings. Its two
focused tests plus the existing22 motion/identity tests pass. Extraction and
comparison jobs have exited. Old producer archives and outputs remain unchanged.

Next is a fixed native analysis-bandwidth control, not rendered-image smoothing.
It must address the compound analysis Gaussian plus registration luma Gaussian,
not assume the previous640 pipeline used only a single one-pixel blur. This
control will not turn screen-fixed features into an artwork identity claim.
