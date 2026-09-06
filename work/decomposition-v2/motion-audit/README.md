# Battle Registration Cycle Audit

This is a read-only diagnosis of `work/decomposition-v1/street-busy-v2/registration-000.json`, not replacement registration or a rendered result. The producer and numeric evidence are in `producer.py` and `report.json`. All inspected original PNG hashes match the previous run's source manifest. No old masks, manual anchors, inferred velocities, or retimed coordinates were used.

## Main Finding: The Graph Switches Material Identity

The input graph attempted 385 links, accepted 353, and retained 254 non-tree cycle checks. There are 79 failed cycles. Every failed cycle has at least one neighboring-link join with **zero shared observed feature identities**. The large regions on either side of these joins can overlap spatially without referring to the same artwork.

On screen-held drawings, a near-identity cohort spanning several characters wins the per-pair area/count score. On redraws, those matches disappear or change, and a panning tree/painting cohort wins. Composing these locally valid but differently owned measurements produces missing pan increments, not a coherent layer transform.

The failed cycle errors cluster around multiples of the roughly 3.84 analysis-pixel pan increment. Their p90-error distribution is: minimum 3.794, median 3.865, p90 8.343, maximum 15.407 analysis pixels. The analysis is 640x360; native pixels are three times larger.

## Retained Alternatives Already Explain All 79 Failures

For each failed cycle, an audit-only dynamic program keeps its direct edge fixed and selects among the tree links' **retained validated hypotheses**. The selection objective is summed shared feature support at neighboring joins. Cycle closure error is measured afterward and is not part of selection.

All 79 counterfactual cycles then fall below the existing 3-pixel tolerance. Their errors are: median 0.020, p90 0.039, maximum 0.828 analysis pixels. The minimum shared-feature overlap on each selected cycle rises from zero to 0.601 or more, with a median of 0.739.

These are independent per-cycle counterfactuals, not a globally consistent assignment of every link to persistent layers. In particular, near-identity features from several characters do not establish one composited layer.

| Direct Link | Original Error | Identity-Continuous Alternative | Changed Tree Links |
| --- | ---: | ---: | --- |
| 21->29 | 3.794 | 0.008 | 23->24, 25->26, 29->30 |
| 20->28 | 3.804 | 0.037 | 23->24, 25->26, 29->30 |
| 38->46 | 3.865 | 0.004 | 47->48, 46->48 |
| 39->40 | 10.761 | 0.828 | 38->39, 38->40 |
| 33->34 | 15.407 | 0.011 | 31->33, 34->36 |

Two originally passing cycles, 24->28 and 48->50, also contain zero-shared-feature joins. Their numerical errors are only 0.029 and 0.015 pixels: cancellation can pass the geometric check despite changing material identity. Both identity continuity and geometric closure matter.

## Native Patches Distinguish Real Cohorts From Grain

The audit checks 24 representative links, 22 source PNGs, and 3,876 observed hypothesis/patch combinations. It uses actual native RGB16 samples converted to 0..255 float, with raw RGB residuals retained alongside a separate sigma-1.2 spatially filtered diagnostic. Matrices are conjugated through the resize pixel-center map, including its one-native-pixel center offset. Patches are selected from existing held-out feature support on a fixed spatial grid, without a local shift search or brightness fit.

For source31->33:

| Fixed Source Cohort | Median MAE Under Identity | Median MAE Under Pan | Native Patches |
| --- | ---: | ---: | ---: |
| Character artwork | 0.344 | 22.372 | 57 |
| Trees/painting | 17.450 | 0.763 | 36 |

These are structure RGB code-value MAEs, not probabilities. The selected graph hypothesis is identity. Its score is 14.563 versus the retained pan hypothesis's 9.173. Visual support inspection shows identity circles on multiple characters and pan circles on trees. Both local measurements are real; combining one with another layer's preceding or following transform is the error.

The same separation occurs on 34->36: stationary-cohort MAE is 0.506 at its own transform versus 22.308 under pan; painting-cohort MAE is 0.729 under pan versus 11.755 under the near-identity transform. Noise cannot explain these tens-of-level wrong-transform residuals alongside sub-level own-transform agreement.

See `pair-125-031-033-supports.jpg` and `pair-137-034-036-supports.jpg`. Colored circles are sparse feature evidence, not segmentation or alpha.

## A Separate Candidate-Validation Problem Appears At 39->40

The selected hypothesis is a local foreground-archer similarity with 19 inliers and a 3.6% training hull. A broad pan hypothesis has 301 inliers and a 46.1% hull but is rejected as not sufficiently distinct from a near-duplicate trained model. Its held-out distinct fraction is 0.4698, just below the 0.5 gate. The competing similarity differs from the pan by a median 0.424 and p90 0.750 analysis pixels on the pan support; it itself fails distinctness and has only 4 distinct training inliers.

Recomputing the stored held-out comparisons identifies the cause precisely: of 180 eligible test coordinates, 149 fit the pan; the near-duplicate H3 alone denies distinctness to 79 of those 149, leaving 70/149 = 0.4698. The identity and foreground hypotheses deny none of those pan inliers.

Native evaluation of the pan's held-out cohort finds median structure MAE 0.707, median NCC 0.9948, and 28/28 patches below MAE 2. The near-duplicate model gives MAE 2.773; the selected foreground similarity gives 13.440 on those same painting patches. On its own four sampled native patches, the local selected similarity gives MAE 5.353 and NCC 0.8066. It can be a useful approximate feature motion across a redraw without being a source-faithful rigid artwork transform.

See `pair-156-039-040-supports.jpg`. Its green support is on trees; its selected blue support is on the foreground archer. This is not evidence that the original painting changes geometry at that source frame.

## Next Engineering Decision

1. Retain multiple hypothesis states at each frame pair and connect them through shared feature identity before selecting a common reference graph. Preserve branches when different materials share a transform, and terminate or mark unknown when redraw/occlusion breaks identity. Do not fix this by adjusting a whole-frame dominant score or smoothing its mixed path.
2. Group near-equivalent candidate models and audit weak aliases before allowing them to reject otherwise broad support. Keep rejection evidence; do not simply force the visually expected pan candidate through the gate.
3. Validate candidate material with native patch reconstruction as well as feature geometry before using a transform to move held artwork. A redraw can preserve a handful of recognizable feature locations while changing the intervening drawing.

This audit does not solve layer identity across redraws, complete masks, hidden artwork, alpha, depth order, or timing. It isolates why the current single-candidate graph is unsuitable as a whole-shot layer transform.

## Reproduce

```bash
./py -m unittest -v eval.test_registration_cycle_audit
./py probes/audit_registration_cycles.py \
  work/decomposition-v1/street-busy-v2/registration-000.json \
  work/shots/street-busy NEW_OUTPUT_DIRECTORY
```

All 5 audit controls pass, including reversed path composition, pixel-center conversion, wrong-transform discrimination, missing native patch support, and identity continuity without a cycle-error objective.
