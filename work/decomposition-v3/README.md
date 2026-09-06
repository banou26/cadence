# Native-HD Whole-Pixel Fixture

## Videos

| Control | Original / Result Comparison | Standalone 1080p Result | Original 1080p Source |
| --- | --- | --- | --- |
| Clean | [Comparison](hd-integer-review/clean/comparison-preview.mp4) | [Result](hd-integer-review/clean/result-preview.mp4) | [Source](hd-integer-review/clean/source-preview.mp4) |
| Grain, failing recovery | [Comparison](hd-integer-review/grain/comparison-preview.mp4) | [Result](hd-integer-review/grain/result-preview.mp4) | [Source](hd-integer-review/grain/source-preview.mp4) |

The scene is genuinely **1920x1080**, with fresh **520x680** canonical artwork.
It is not an enlarged version of the previous 88x80 drawing. Hair, facial lines,
clothing folds and staff details are rasterized directly at the new resolution.
The comparison is 3840x1128: two native-resolution views plus labels. A player
fitting that wide comparison to a smaller window necessarily reduces its display
size; the standalone result retains a normal 1920x1080 frame.

All linked previews are high-quality H.264/YUV420 compatibility copies. The
corresponding `*-rgb8.mp4` files are decoded-pixel-exact RGB8 archives. Quantitative
checks use floating-point arrays before quantization or codec conversion.

## Current Scope

At the user's request, fractional movement and blurry/rotating transforms are
deferred. This fixture uses whole-pixel translations at every source and output
time. Output placement is linear interpolation of supplied source anchors,
rounded to the nearest native pixel. It moves 8 or 9 pixels per 60fps interval
in this control, versus 22 pixels per 24fps source interval. Drawing identity
is held discretely and changes every six source frames, with no crossfade.

Source pixels are not snapped or resampled to fit this model. The specialized
fitter rejects every nonexact integer source translation. Existing subpixel,
rotation and ambiguous-background controls and their tests remain unchanged
in the earlier suite, but are not current acceptance requirements.

Grain, native thin details and complementary occlusion are still tested. The
foreground pillars reveal different parts of the same drawing across time. A
horizontal railing permanently hides a body strip: that canonical content stays
unsupported, and the railing covers it at every output timestamp. It is not
filled or quietly treated as transparent.

## Recovery And Evidence

`cadence/integer_drawing.py` solves the same constrained joint premultiplied-color
and opacity least-squares problem as the general inverse model. Integer shifts
make the texels independent, permitting streaming sufficient statistics and
bounded scalar solves rather than a large sparse sampling matrix. There is no
spatial smoothing, denoising filter, sharpening, inpainting or residual-based
pixel removal. The fitter retains no source images.

Source registration, drawing IDs, clean background plates and visibility are
supplied controls. Query background and front-occluder context are also supplied
by the independent scene renderer; they have not been recovered from anime.
Target artwork is excluded from fitting and candidate rendering. All 49 source
frames are reconstructed and scored, including 12 predeclared held-out IDs
(`source_id % 4 == 1`). All 121 output queries are scored separately.

The grain control has correlated spatial and temporal noise at nominal sigma
1.7 code levels. Original noisy source arrays are archived, but **grain
restoration is not implemented**. The candidate is a fitted signal estimate,
not a final grain-preserving output. Held-out source grain is correlated with
training grain; the holdout is not an independent noise realization.

## Results

Errors below are maximum absolute BGR channel errors on the 0..255 scale.
Both cases cover all 250,905,600 output pixel instances with no unsupported output.

| Control | Maximum Output Error | Foreground Mean Error | Output Pixels Above Tolerance | Conditional Acceptance |
| --- | ---: | ---: | ---: | --- |
| Clean | 0.000267 | 0.000000172 | 0 at 0.01 | Pass |
| Grain | 131.667831 | 0.436629 | 60,266 at 4.0 | Fail |

The clean case also passes every training and held-out source frame. Held-out
maximum error is 0.000168. This is successful supplied-layer recovery under the
declared whole-pixel control, not proof of general anime decomposition.

The grain case remains a real failure despite sharp-looking average frames.
Held-out clean-reference error reaches 124.598358; even foreground-only output
error reaches 57.156433. The low whole-frame mean (0.059210) is not acceptance
evidence because most pixels are supplied context. Both numerical solves converge
and their observed-variable systems are full rank, which does not establish
adequate opacity/color information relative to grain. No threshold was increased
or disagreeing pixel excluded to turn this failure into a pass.

The [read-only grain audit](hd-noise-audit/AUDIT.md) localizes the worst failure:
ten training views show nearly the same sky color, so grain lets a truly
transparent texel fit as opaque sky. At an intermediate position it covers a
dark tree with a pale pixel. This is weak opacity evidence, not fractional
sampling or a whole-pixel placement error. The audit preserves the failed
result and its original denominators without refitting or changing support.

## Verification

- All 828 unit tests pass, including the preserved fractional-motion tests.
- Streaming integer fits match independent constrained objectives and block spectra.
- Each source export has 49 frames at 24fps; each result/comparison has 121 at 60fps.
- The closed source and output sample intervals both end at PTS 2.0s. Container
  durations differ because their final frame intervals differ; no unobserved tail
  was extrapolated to force equal duration.
- All six RGB8 archives decode to the exact producer pixels and rational timestamps.
- Compatibility copies preserve frame count, dimensions and timing without
  claiming pixel equality after YUV420 conversion.
- All 12 bound producer hashes match both frozen copies and current source.
- `git diff --check` is clean. Earlier implementations, outputs and checkpoints
  remain untouched.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_drawing.py --out NEW_OUTPUT_DIRECTORY
./py -m unittest discover -s eval -p 'test_*.py' -q
```

Each case has a complete report, immutable input-byte fingerprints, source
observation NPZs, fitted drawing NPZs, source-derived output placement records,
sampled floating-point predictions/references, and diagnostic PNGs. The run's
producer copies and manifest are in `hd-integer-review/`.
