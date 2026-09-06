# Image-Only Layer Motion

This branch of the experiment addresses stage 3 of whole-shot decomposition:
motion and persistent evidence from source RGB. It does not consume the clean
backgrounds, masks, drawing IDs or transforms supplied to the inverse-artwork
controls. It does not yet produce recovered layer assets or a new anime render.
The earlier real-anime renderer and all frozen experiments remain unchanged.

## Completed Evidence

| Experiment | Inputs | Main result |
| --- | --- | --- |
| `material-identity-battle/` | Frozen real-battle feature correspondences | All 79 originally failing geometric loops switch feature identity; numerical closure alone is insufficient. |
| `hd-entry-image-motion/` | All 49 native RGB composites per clean/grain case; 640-wide analysis | Target motion has validated evidence on 112/181 clean and 113/181 grain links. Early entry and redraws remain difficult. |
| `hd-entry-image-motion-native/` | Identical original RGB; native analysis | Target availability improves to 144/181 in both cases, but stationary screen-space grain corrupts global selection. |
| `hd-entry-image-motion-native-bandwidth/` | Identical original RGB; native analysis with fixed broader spatial filtering | Grain background-compatible global choices rise from 42 to 155; target availability falls from 144 to 113. |
| `alias-family-validation-v2/` | Frozen training/test correspondences, unchanged transform proposals | Two formerly rejected representatives gain held-out geometric support inside explicitly unresolved parameter families. |
| `full-pool-replay-v2/` | Exact original bounded generator replay, including omitted candidates | All 1,086 original discoveries reproduce; 88 missing records are restored without inventing their historical validation flags. |
| `multiscale-native-witnesses/` | Six predeclared source pairs; fixed fine-feature witnesses | Broader patches weaken some stationary confounds but do not safely distinguish every noise track from thin authored detail. |
| `chroma-native-witnesses/` | Exact same frozen witnesses and competitors; no spatial blur | Removing the equal-channel color direction adds useful fine-color evidence, but loses achromatic motion information. |

Every configured link stays in the denominator. Source frames 0..2 contain no
visible target, so not every unavailable target link is a missed visible object.
Detailed reports distinguish missing correspondences, wrong proposals and
validation rejection. Rejected candidates are retained, not silently replaced
by a foreground or camera trajectory.

## Interpretation

`cadence/material_identity_graph.py` follows exact cached feature identities
across compatible observations. It does not replenish a lost path using other
points that happen to fit the same transform. Conflicting witnesses and model
aliases remain explicit. Equal motion does not establish one physical layer.

Persistent feature identity is also not proof of authored material: the native
grain fixture yields repeatable screen-coordinate noise features. The analysis
bandwidth ablation exposes this directly. Blurring output or smoothing the
mixed trajectory would not solve the mistaken association.

The clean control has a different issue: two almost equivalent background
models can veto each other's distinctness. At bandwidth-clean 15->16, a correct
translation and weak similarity are both rejected, leaving stationary motion
selected. A separate training-only parameter-family overlay recovers geometric
support for that translation and the target at 640-clean 14->18. The frozen
registration producer and original flags are not modified. All 2,777 tested
complete-pool singletons reproduce the old validation outcome exactly. Missing
unserialized competitors block the overlay rather than being silently removed.

`cadence/alias_family_validation.py` builds complete-link families using only
training correspondences and chooses a representative by training fit and
parameter count. Validation uses the unchanged spatial holdout against other
families. Equal-motion hypotheses with disjoint evidence do not alias;
incompatible ends of a transitive chain do not become one family. A supported
representative is still not certified as unique physical motion or layer identity.
The battle 39->40 example remains unresolved under the fixed tolerance.

The guarded `cadence/proposal_pool_replay.py` follow-up regenerates the original
pre-output-truncation pool using the same training rows, seed, thresholds and
peeling budget. It binds both the original motion producer and its camera-fitting
dependency. Training pools freeze before full original-discovery reproduction;
expanded validation overlays freeze before fixture scoring. Every original
discovery and all 3,201 retained-candidate geometry diagnostics reproduce exactly.
The 88 recovered records come from 86 previously incomplete pools, and their
unknown historical validation flags remain `None`.

This removes incomplete-pool exclusions without changing the result: no newly
exposed candidate becomes a newly supported representative. The only gains
remain the same two parameter families. It is the full pool of the original
bounded generator, not exhaustive motion discovery or a larger search budget.
The first replay archive remains preserved with its later dependency audit;
the guarded v2 requires that dependency binding before running.

The separate multiscale witness test retains native fine-feature proposals,
then compares their transforms at identical patch locations across Gaussian
scales 0, 1 and 4. No re-detection or oracle transform is used. Among 69 grain
witnesses with near-stationary native proposals and background-labeled centers,
single-family stationary preferences fall from 66 to 43. Twenty-one become
ambiguous, three prefer another family, and two have incomplete border support.
These are not 69 proven pure-grain patches: nearby fixed occluder content can
contribute even when the center lies on background. A five-by-one-pixel moving
ink control becomes low-contrast at the broader scale. The experiment therefore
does not justify discarding every candidate that lacks coarse evidence.

## Color Evidence Without Blur

`probes/probe_v9_chroma_motion_witnesses.py` compares the original unblurred BGR
metric with the fixed projection `P = I - 11^T/3`. The latter subtracts each
pixel's channel mean in analysis only. Additive equal-channel perturbations
cancel before unequal clipping or nonlinear processing; colored noise remains.
Negative projected values are valid analysis coordinates, not rendered pixels.

All raw BGR scores and states reproduce the earlier unblurred arm exactly.
Settings, training witnesses, candidate transforms and pair selection are fixed
before fixture labels are read. For the same 69 grain/background-center
near-stationary witnesses, single-family stationary preferences are 66 in raw
BGR, 43 after sigma-4 filtering and 27 in unblurred chroma. Chroma leaves 24
low-contrast, 17 competing-family ambiguous and one preferring another family.
These counts are not pure-grain classifications or recovered semantic masks.

All 70 geometrically agreeing grain target-center witnesses retain competitive
target proposals in chroma, with 69 single-family preferences and one
low-contrast result. However, genuine front-occluder-center witnesses also lose
discrimination: 125 raw single-family preferences become 58 in chroma. It is
therefore an extra evidence channel, not an automatic veto or global replacement.

An independent five-by-one-pixel ink control demonstrates the intended benefit:
screen-fixed equal-channel grain makes unblurred BGR prefer stationary motion,
sigma-4 filtering makes the patch low-contrast, and unblurred chroma uniquely
prefers the correct four-pixel translation. Its grayscale counterpart stays
unresolved in chroma. Matrix algebra, single-pixel spatial support, colored-noise
residuals and clipping counterexamples are covered by seven independent tests,
in addition to six producer tests. No output artwork is filtered or recolored.

## Relation To Rendering

The latest actual fixture review is in
[`../decomposition-v8/README.md`](../decomposition-v8/README.md). Its geometry is
still supplied, not taken from these motion candidates. This distinction is
important: good-looking conditional interpolation does not imply that the same
layers and placements can yet be recovered from arbitrary anime.

The remaining integration requires persistent layer ownership, drawing-change
boundaries and source-consistent transforms. Sparse feature centers are not
complete masks, and a patch centered on a character can contain other layers.
Ambiguous cases must remain visible during that integration.

## Reproduction

Use new output directories; the probes refuse to overwrite completed evidence.

```bash
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 640 --out NEW_DIRECTORY

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 1920 --out NEW_DIRECTORY

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_entry_motion.py \
  --analysis-width 1920 --analysis-spatial-sigma 3.845343504378597 \
  --out NEW_DIRECTORY

OPENBLAS_NUM_THREADS=1 ./py probes/probe_proposal_pool_replay.py \
  --out NEW_DIRECTORY

OPENBLAS_NUM_THREADS=1 ./py probes/probe_v9_chroma_motion_witnesses.py \
  --out NEW_DIRECTORY
```

These are fixed-setting development studies. Source hashes, producer snapshots,
pre-evaluation freezes and post-freeze fixture scoring are recorded separately.
No oracle label is used to choose a motion candidate or retune a gate.

The final complete repository run passes 1,215 unit tests. That includes
intentional failure/ambiguity controls; passing them does not mean the noisy
fixture or general-anime decomposition meets the artifact-free requirement.
