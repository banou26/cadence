# Native-HD Offscreen Entrance

The character now starts fully offscreen left and enters at its existing speed.
The original HD fixture, previous experiments and their artifacts are retained.

## Review Videos

- Full two-second source versus RGB-recovered result:
  [comparison-preview.mp4](entry-recovery/clean/comparison-preview.mp4)
- Full native 1920x1080, 60fps result:
  [result-preview.mp4](entry-recovery/clean/result-preview.mp4)
- Separate one-second forced crop-fallback component comparison:
  [comparison-preview.mp4](entry-crop-policy-v2/comparison-preview.mp4)

The paired comparisons preserve native pixel dimensions side by side, so their
canvas is 3840x1128. Inspect the standalone result at native size when checking
sharpness. The H.264/YUV420 previews are lossy playback copies; sibling
`*-rgb8.mp4` exports decode exactly to their supplied RGB8 input frames. Pixel
metrics below are evaluated before video quantization. No old technique appears
in these comparisons.

## Full RGB Recovery

`entry-recovery/` uses `probes/probe_hd_entry_recovery.py` and the existing
unregularized integer inverse solver. Inputs are 37 training RGB observations,
with supplied clean backgrounds, visibility, drawing IDs and source transforms.
The 12 held-out source observations are not fit inputs. No supplied layer RGBA
crop enters this solve. Later observations of the same artwork complete the
entrance, so no early drawing change is needed in this video.

- 121 output frames, 60fps, closed sample interval 0..2 seconds.
- All 250,905,600 output pixel instances supported and scored.
- Maximum output error: 0.000362396 on a 0..255 scale.
- Zero output pixels over the declared 0.01 tolerance.
- All 49 original-source reconstructions pass that tolerance, including holdouts.
- Both fits converge; 21,320 canonical texels per drawing remain unsupported
  behind the permanent foreground rail. They are not filled or discarded.
- All 14 producer hashes match their archived files and current producers.

Detailed evidence: [run report](entry-recovery/report.json) and
[per-frame report](entry-recovery/clean/report.json).

## Forced Crop Fallback

`entry-crop-policy-v2/` deliberately supplies separate, incomplete source-layer
RGBA crops to exercise the requested rendering policy. These are clean renderer
controls, NOT layers recovered from RGB. Inside the canonical canvas, missing
offscreen and occluded texels stay unsupported and zero-filled; transparent
pixels are only known where RGBA was actually supplied. Outside that finite
canvas, transparency is an explicit supplied prior (`outside_known=True`). Both
candidates use the same canonical coordinate frame.

As interpolation uncovers an unsupported viewport strip, the next crop replaces
the entire drawing if it covers every currently visible output pixel. There is
no partial-pose stitching. If later data is already available for the held art,
the selector does not need to advance it. Original source anchors never switch.
The chosen crop remains latched within that source interval to prevent reversal.

- 61 output frames, 60fps, closed sample interval 0..1 second.
- All 126,489,600 output pixel instances supported and scored.
- Zero float pixel error against the independent declared-policy reference.
- All 25 original source anchors reconstruct exactly.
- 48 output frames use the next source crop; 40 preserve the same artwork ID.
- Eight frames advance artwork: indices 13, 14, 28, 29, 43, 44, 58 and 59.
  The largest advance is 1/30 second. This is the intentional timing exception.
- Against strict previous-art holding, 161,078 pixel instances differ. These
  differences are reported honestly rather than included in the zero-error claim.
- All 15 producer hashes and all six movie files were verified.

This window stops before the moving character reaches a pillar. Longer crop-only
rendering exposes a different problem: content previously hidden by a foreground
occluder. Tests retain those unknowns instead of misclassifying them as viewport
clipping. The full RGB recovery video above includes that later section.

Detailed evidence: [report](entry-crop-policy-v2/report.json). The original
`entry-crop-policy/` attempt is retained but is not a completed result: all frames
rendered, then JSON serialization rejected a NumPy boolean. The v2 rerun fixes
serialization and includes a report-level regression test.

## Scope And Tests

The complete `eval/test_*.py` suite passes: 919 tests. Both runs have verified
lossless RGB8 exports and compatible playback copies on exact rational time grids.

Exact integer translation only. No scaling, rotation, fractional movement,
automatic layer discovery, grain suppression or grain restoration claim. Missing
content in both candidates remains unknown. Source support is a geometric input,
not a numerical confidence certificate or proof of faithful layer recovery.

Focused suites cover clean crop provenance, never-observed support, source
anchors, whole-art replacement, same-art future completion, unresolved cases,
opaque/partial occluders, per-interval latch resets and native report serialization:

```sh
./py -m unittest eval.test_hd_entry_fixture eval.test_entry_visibility_fixture \
  eval.test_viewport_exposure eval.test_hd_entry_exposure \
  eval.test_hd_entry_exposure_probe -q
```
