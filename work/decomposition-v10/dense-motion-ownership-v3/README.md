# Frozen Dense Motion Ownership Control

Status: completed experimental diagnostic, not a promoted ownership algorithm or
an interpolated anime result. No new priors were tuned after these native scores.

## Review Files

- [Grain ownership overlay](grain/ownership-preview.mp4)
- [Clean ownership overlay](clean/ownership-preview.mp4)
- [Grain exact RGB8 overlay](grain/ownership-rgb8.mp4)
- [Clean exact RGB8 overlay](clean/ownership-rgb8.mp4)
- [Frozen source-only measurements](ownership-frozen.json)
- [Post-freeze oracle evaluation](report.json)
- [Independent verification summary](audit-summary.json)

Each video contains six separate source-pair diagnostic states at 2fps, not a
60fps interpolation. Left is original source RGB; right is an ownership overlay.
Strong tint marks source-discriminating patch seeds, pale tint marks explicit
spatial-prior assignments, and untinted pixels remain unknown. F0/F1 labels are
per-pair candidate families, not persistent or semantic object identities.

## Fixed Protocol

Native 1920x1080 clean and grain archived RGB, with source pairs 1->2, 3->4,
8->9, 16->17, 28->29 and 40->41. All candidates come from the frozen v9
multiscale study; no truth-selected camera, background, target or occlusion
candidate is supplied. All 12 label maps and both overlay exports were frozen
before fixture truth entered evaluation. Original RGB arrays were not modified.

Near-identical candidate transforms are grouped by complete-link agreement of
at most 1px at four image corners and the center. The representative is a
geometry-only medoid, not a lowest-residual or truth-selected transform. Every
input candidate remains recorded as a family member.

Three separate cues use identical source locations and candidate mappings:
unfiltered BGR, unfiltered neutral-axis chroma, and Gaussian sigma-4 structure.
The residual is channel-mean absolute difference averaged in a 5x5 patch.
Chroma removes additive equal-channel perturbations only under that algebraic
model; colored noise, clipping and achromatic-detail loss remain limitations.
All cues require the full 16px filter halo, interpolation footprint and patch
inside both images. This deliberately loses newly entering/border evidence.

Only chroma/structure can create seeds. Required source RMS is at least 1 code
unit, winning cue MAE at most 2, winning raw MAE at most 12, and runner-up gap
greater than max(0.25, 0.1 * best MAE). All competitors must be valid. Conflicting
discriminating cue winners are not seeded. A patch seed is conditional motion
evidence, not proof that every pixel in its footprint belongs to that motion.

An unseeded candidate is eligible only within Euclidean distance 64px of a seed
of its own family, with valid footprint, raw MAE at most 12, and either chroma
or structure MAE at most 4. A family without seeds cannot fill pixels.
The unary is (0.25 * raw + chroma + structure) / 2.25, unknown costs 2, and
uniform four-neighbor Potts disagreement costs 0.8. Seeds and pixels without
any eligible candidate are pinned. PyMaxflow 1.3.2 alpha-expansion runs at most
six cycles and stops on unchanged labeling. These settings were fixed before
oracle evaluation; the cues are correlated, not independent likelihoods.

The distance restriction is encoded before optimization. There are no postcut
label changes, so the reported energy describes the returned labeling.
Euclidean proximity does not guarantee a seed-connected path: assigned
same-label components without a same-label seed contain 8,382 clean and 56,080
grain pixels. This is a retained limitation, not silently repaired output.

[PyMaxflow algorithm documentation](https://pmneila.github.io/PyMaxflow/maxflow.html)
describes the metric alpha-expansion grid solver. Stable labeling and decreasing
energy do not certify a global optimum or correct scene ownership.

## Native Results

Counts below are pixel instances across six pairs, including unknown pixels in
the all-pixel denominator. The three disjoint oracle regions are background,
visible target and stationary foreground. Thin detail is a subset, not an
additional contribution to totals. Correct means assigned transform predicts
the oracle region displacement within 3px at that source pixel.

| Quantity | Clean | Grain |
| --- | ---: | ---: |
| All pixel instances | 12,441,600 | 12,441,600 |
| Source-discriminating seeds | 2,275,929 | 2,367,601 |
| Explicit prior-filled | 7,823,432 | 7,977,787 |
| Unknown | 2,342,239 | 2,096,212 |
| Wrong seed geometry | 248,879 | 313,190 |
| Wrong prior geometry | 1,192,528 / 7,823,432 | 4,028,749 / 7,977,787 |
| All wrong assigned geometry | 1,441,407 / 12,441,600 | 4,341,939 / 12,441,600 |

Grain target coverage is substantially better than its background ownership:
250,541 of 280,938 target pixels receive correct geometry, 6,950 receive wrong
geometry, and 23,447 remain unknown. Of its 73,153 prior-filled target pixels,
68,483 are correct. But 4,307,749 of 10,562,190 grain-background pixels receive
wrong geometry, versus 1,047,433 for clean. A dense-looking map is not success.

The fixed raw cue retains stationary-grain confounding. The larger stationary
assignment problem is an observed research concern, not a causal attribution
to that cue: no cue-removal or prior-strength ablation was performed. These
are geometry disagreements, not counts of visibly wrong rendered pixels;
textureless backgrounds can be intrinsically motion-ambiguous.

Among target pixels with both chroma and structure RMS below 1:

| Quantity | Clean | Grain |
| --- | ---: | ---: |
| Low-contrast target pixels | 71,050 | 70,947 |
| Prior-filled | 68,014 | 67,849 |
| Correct prior geometry | 65,456 | 64,394 |
| Wrong prior geometry | 2,558 | 3,455 |
| Unknown | 3,036 | 3,098 |

None of this subset is seeded. Spatial coherence can fill many weak interiors,
but the wrong assignments show why the fill cannot be relabeled as measurement.
In both clean and grain, the 133 visible 1px-appendage pixels include 93 correct
seeds, 2 wrong seeds and 38 unknown, with no prior fill. All 21 target pixels in
the earliest nonempty entry pair remain unknown under the strict border rule.

Occlusions are not inferred as a separate mask. Photometric failure or invalid
footprints may leave unknowns, but an occluded patch can also accidentally pass.
Mixed-layer patches and aperture ambiguity remain unresolved. No semantic
segmentation, clean-layer recovery or artifact-free interpolation is claimed.

## Verification and Provenance

Independent read-only verification passed 39 source/proposal input bindings,
9 matching live and archived producer hashes, 12 saved-array hashes, all seed
pins, unknown/prior identities, and assigned-candidate validity/eligibility.
An independent sum of stored unary and pairwise terms matches the final Potts
energies within 1.46e-11. All 12 runs reached unchanged labeling.

All four videos were independently decoded: 6 frames, 2fps, 3840x1128, exact
timestamps 0, 0.5, ..., 2.5 seconds. Decoded hashes match frozen reports. Both
lossless RGB8 videos also match their supplied encoder-input pixel hashes.
Compatibility previews are lossy YUV420 and are not pixel-identical archives.
Ten focused module/export tests pass. Core SHA256:

`ab052620a4e703bd6441ceb17c69ce157f78e53f852d52545e25a0a3dcd8f84a`

Probe SHA256:

`6dfcf71b1e53ba2875857d3f4f9ce98a30589d28b7d96df8a33a011a5ee27786`

Two incomplete output directories remain untouched. The first run encountered
negative floating-point box-filter roundoff in a mathematically nonnegative
MAE; a zero clamp and regression fixed it. The second completed clean labels
but failed float32 video text annotation under OpenCV 5; presentation-only
uint8 conversion and an exporter regression fixed it. Neither failure prompted
quality-threshold changes. This v3 run completed all clean/grain measurements,
exports and post-freeze evaluation. No rendering or fitting process remains.
