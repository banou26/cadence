# Joint Drawing Recovery And Native Motion Diagnosis

## Review Video

[Current controlled 60fps review](inverse-review/comparison-preview.mp4)

This is a synthetic recovery experiment, **not a new interpolated anime clip**.
The 10.083-second H.264 compatibility video contains five two-second cases:
integer placement, rotation/subpixel placement, grain, rotation plus grain, and
an intentionally ambiguous constant-background case. The four views show source
observations at 24fps, recovered signal at 60fps, independent clean truth, and
absolute signal error amplified eight times. Red marks unsupported output.
The colored rectangles are supplied foreground occluders in the test scene.

**Resolution:** the actual synthetic scene is only 176x128 pixels, with an
88x80 canonical drawing canvas. Each view is enlarged 2x with nearest-neighbor
display sampling; the 704x624 video includes four views and labels, not a scene
at that resolution. Fractional bilinear transforms soften the one-pixel strokes
even in the independent clean reference. The compatibility codec adds loss and
4:2:0 chroma subsampling. This is not a native-resolution anime sharpness test;
simply upscaling the preview cannot supply the missing detail.

Only the new inverse technique is rendered. The preserved old native output is
not part of this comparison. `inverse-review/comparison-rgb8.mp4` is the exact
RGB8 diagnostic archive, not a lossless archive of floating-point calculations.
Its 605 decoded frames match the producer pixel hash, with exact 1/60s timestamps.
The compatibility video is lossy; quantitative metrics are measured before
quantization or video encoding.

## What Changed

The old donor primitive re-sampled already-composited source pixels. This stage
instead jointly solves canonical premultiplied color and opacity against the
forward sampling/compositing equations for all training observations of each
drawing. It renders that recovered drawing once at a supplied new transform.
Drawing identity changes discretely; no art morphing or crossfade is applied.

The background plates, drawing identities, visibility and exact query transforms
are supplied controls. No held-out frame, target artwork, or target alpha enters
fitting. Alpha labels are omitted. Of 49 source frames, 37 train the two drawings
and 12 are held out using a predeclared source-ID rule. Source grain is temporally
correlated across this split; this is not an independent-noise holdout.

## Measured Results

Every row covers 121 output frames, or 2,725,888 output pixel instances.
Errors are maximum channel errors on the 0..255 color scale at supported pixels.

| Case | Maximum Output Error | Unknown Output Pixels | Pixels Over Declared Tolerance |
| --- | ---: | ---: | ---: |
| Integer, clean | 0.000031 | 1,964 | 0 at 0.01 |
| Rotation, clean | 0.003471 | 2,919 | 0 at 0.01 |
| Integer, grain | 6.742828 | 1,964 | 48 at 4.0 |
| Rotation, grain | 24.444237 | 2,919 | 175 at 4.0 |
| Constant-background ambiguity | 0 on known context only | 486,149 | 0 at 0.01 |

Both clean drawings recover all 52/52 and 57/57 thin-appendage pixels and all
81 translucent pixels per drawing. Always-hidden foreground is never declared
supported. The rotated clean held-out maximum is 0.000427 at supported pixels;
297 held-out output pixels remain unknown.

**No case is accepted as a complete full-frame recovery.** Even the clean cases
retain holes at newly exposed boundaries. The noisy cases also fail their
declared clean-signal tolerance. In the rotated noisy second drawing, supported
canonical opacity error reaches 0.471 and premultiplied color error reaches
55.90, despite numerical convergence and a full-rank observed-variable system.
Small full-frame mean errors are not convincing here: much of the image is
supplied background or occluder context. Worst-case and latent-art errors remain
reported rather than hidden behind that mean.

The [read-only noise audit](inverse-noise-audit/report.json) separates those
regions: rotated noisy mean error is 0.742 on visible supported foreground,
versus 0.099 on the whole supported frame. It archives exact worst-frame images
and inspects the original training weights without refitting or changing masks.

The constant-background case deliberately admits different physical artwork
and opacity with the same composite. It is diagnosed as rank-deficient and no
canonical texels are supported. Zero error on the supplied context is not a
successful drawing reconstruction.

## Noise And Remaining Scope

Original noisy observations, clean control backgrounds, visibility, transforms,
IDs and times are archived in each case's `observations.npz`. The recovered
output is a signal estimate. **Grain restoration is not implemented**, and no
fitting residual is assumed to be pure noise. The displayed reconstruction must
not be represented as a grain-preserving final result.

The numerical rank check assesses the supplied undamped equation system. It is
not a guarantee of small noise amplification, correct native assumptions, or
unique original artwork. Global aliases, unfinished solves, unsupported pixels,
and reconstruction violations separately veto conditional acceptance. Neither
fitted residual nor evaluation error is used to remove disagreeing pixels.

The current forward model is ordinary alpha-over with affine geometry. Native
background recovery, persistent layer identity, drawing-exposure discovery,
matting, depth order, other blending modes and grain transport remain open.

## Native Battle Finding

[Motion audit](motion-audit/README.md): all 79 failed registration loops change
material identity between links. On held drawings, stationary character features
win the pairwise selection; on redraws, panning painting features win instead.
Native patch checks confirm both motions. Independent identity-continuous
alternatives reduce median loop closure error from 3.865 to 0.020 analysis
pixels, but this is not yet a globally recovered set of layer tracks.

The audit also isolates a weak near-duplicate candidate incorrectly suppressing
a broad pan. These findings identify concrete work for persistent material
tracking; they do not establish that the battle jitter has been fixed.

## Reproduce

```sh
./py probes/probe_inverse_drawing.py --out NEW_OUTPUT_DIRECTORY
./py -m unittest discover -s eval -p 'test_*.py' -q
```

All ten producer-file hashes match the frozen copies and current source at the
end of the benchmark. Numeric reports are in `inverse-review/report.json` and
each case's `report.json`. Existing implementation/checkpoint files and earlier
videos were not replaced.

Verification: all 790 unit tests pass, including independent held-out and
fractional-query checks, exact-nullspace diagnostics, crop-exterior regression,
and acceptance-gate controls. `git diff --check` is clean. Passing software
tests does not override the failed noisy reconstruction results above.
