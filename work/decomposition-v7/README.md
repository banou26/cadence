# v7 Review Videos And Noise-Scatter Prior

## Offscreen-Entrance Review

The approved offscreen-entrance scene now has full clean and grainy covariance
fit videos, using the current native fitter, not either experimental color-line
ridge below:

- [Grain: original vs result](entry-covariance-review/grain/comparison-preview.mp4)
- [Grain: standalone 1080p result](entry-covariance-review/grain/result-preview.mp4)
- [Clean: original vs result](entry-covariance-review/clean/comparison-preview.mp4)
- [Clean: standalone 1080p result](entry-covariance-review/clean/result-preview.mp4)

Corresponding `comparison-rgb8.mp4` and `result-rgb8.mp4` files in each directory
are exact RGB8 exports. All eight exports were independently decoded and checked:
121 frames at exact 60fps timestamps, with matching pixel/file hashes. All 18
current/archived producer hashes and four fitted NPZ hashes were verified.
The presentation names the entrance fixture correctly and does not compare
scores against the differently placed original-scene archives.

The clean run preserves all 49 v5 source hashes, both fitted NPZ files, output
metrics and the entire standalone decoded RGB8 output exactly. Maximum error
is 0.0003624 code values with zero unknown output pixels. This is preservation
of the earlier clean success, not an additional quality improvement.

The new grainy entrance run fails: maximum output error 130.734726, with 58,449
pixel instances over 4 code values; foreground maximum is 103.822716. Both
fits converge and output support is complete, but those facts do not make the
recovered art correct. The worst output at 73/60 seconds visibly has speckles
at tree tips and faint vertical marks near the character. Grain restoration is
still unimplemented. These are controlled synthetic scenes with supplied layer
context, not automatic anime decomposition.

Same-art future observations complete the entering drawing in these RGB fits.
The separate supplied-RGBA whole-next-art fallback selector is not used or
modified by this experiment; its v5 component result remains archived.

## Original-Scene Review

The full two-second native-HD controlled fixture is now exported for review:

- [Original vs latest covariance fit](covariance-review/grain/comparison-preview.mp4)
- [Standalone 1080p result](covariance-review/grain/result-preview.mp4)
- [Exact RGB8 comparison](covariance-review/grain/comparison-rgb8.mp4)
- [Exact RGB8 result](covariance-review/grain/result-rgb8.mp4)

These are newly exported copies of the latest v6 covariance result, not a new
quality improvement or a comparison against the older renderer. All 49 source
hashes, fitted array/file hashes and evaluation metrics reproduce v6 exactly.
The original main HD fixture is used, not the separate offscreen-entry fixture
or real anime. Backgrounds, layer registration, drawing identity and occluders
are supplied controls, not automatically recovered scene decomposition.

All four videos decode to 121 frames with exact 60fps timestamps from 0 to 2s.
The RGB8 exports exactly preserve the pixels supplied to the encoder. Preview
copies are lossy H.264 YUV420 for normal playback, not lossless comparisons.
The result has smooth layer placement and held drawing exposures, but grain
restoration is not implemented and the noisy recovery still fails quality:
maximum output error 131.667831 code values; 54,768 pixel instances exceed 4.
There are no unknown visible output pixels, which does not imply correct art.
The selected worst output visibly has speckles near the tree tip by the staff.

## Small Noise-Scatter Experiment

`cadence/local_noise_scatter.py` replays the exact training frames and complete
background-null tiles selected by the existing noise calibration. It measures
`E_window.T H E_window`, with `E=(I-B)/255` and `H=I-11.T/n`, using each actual
window rather than an independent-pixel covariance formula. Tile window means
are aggregated by componentwise median and explicitly projected to PSD.
All tile selections, window counts and projection magnitudes are reported.
Counts are not independent sample counts or statistical confidence bounds.

`cadence/noise_ridge_integer_drawing.py` tests the explicit color-line ridge
`R = epsilon*I3 + measured_scatter`, with multiplier one. The transformed guide
`I @ (sqrt(epsilon) * inverse_sqrt(R))` allows the existing PyMatting window
implementation to compute the same local quadratic. Independent direct-window
tests verify this equivalence. Only analysis guide coordinates change; original
pixels, data LS, physical color bounds, support, rank and window eligibility
stay intact. Guides are not clipped. Zero scatter uses the exact original path.

This is an additional robustness prior, not unbiased noise removal or new alpha
evidence. Authored detail in calibration tiles can contaminate the statistic.
Source grain is neither extracted nor restored. This remains a bounded small
canonical-canvas prototype, not a native-HD or browser treatment.

The fixed six-case suite is archived in `color-line-noise-ridge/`, with all input
observations, training-only calibration, fit arrays, producer snapshots, source
hashes, and separate heldout/canonical/novel-background scoring. No fixture truth,
noise parameters or heldout samples enter fitting. Lambda, radius, physical data
metric and projected Newton settings match the earlier color-line Newton suite.

Novel-background maximum error / pixel instances over 4 code values:

| Control | v6 covariance GLS | v6 color-line Newton | v7 noise ridge |
| --- | ---: | ---: | ---: |
| Varying, shared BGR grain | 116.260 / 480 | 111.397 / 1214 | 113.845 / 1175 |
| Varying, independent BGR grain | 116.055 / 893 | 96.379 / 1290 | 101.443 / 1295 |
| Weak variation, shared BGR grain | 22.851 / 3041 | 115.462 / 7978 | 115.422 / 8128 |

All noisy fits converge and their source-context heldouts remain within the
4-code threshold (maximum 2.60), but none recovers correct transferable artwork.
Thus source-context acceptance is not an overall recovery pass. All methods
retain 36 unknown novel-background pixel instances from nine never-visible
canonical pixels; these are not silently excluded or filled. The constant-
background control keeps all 10,240 novel-background pixel instances unknown.
Clean known-pixel source/novel reconstruction is unchanged and exact.

The three noisy Newton solves terminate in 7/7/23 iterations with original-
coordinate projected gradients 1.36e-10/6.99e-9/1.51e-11 (tolerance 1e-7).
All 72 archived source observations match the earlier controls, as do all 54
training fingerprints and calibrations. All 15 clean fit arrays are byte-equal
to v6 Newton. Support/count/information arrays, data-only solver/rank, lambda
and optimizer settings remain unchanged across all six cases.

Thin-detail checks are still failures, not hidden by aggregate scores. Under
weak background variation the thin partial line has 0.5 maximum alpha error
and 57.290 maximum novel-background error, unchanged from v6 Newton. The isolated
partial feature improves from 0.14101 to 0.12230 alpha error, but still has four
above-threshold transfer pixels. The similar-color region regresses from
0.89283 to 0.90586 alpha error. No supported positive foreground is erased to
exact zero, which is much weaker than faithful opacity/color reconstruction.

The new ridge does not consistently improve latent recovery and is not promoted
to the native renderer. The passing clean offscreen-entry and whole-next-art
fallback results in v5 are unchanged. This does not establish artifact-free
decomposition of noisy anime.

## Correlation-Preserving Aggregation Control

An audit using only archived training tile scatters found a concrete aggregation
problem: 81/92 shared-grain-case tiles had nearly rank-one shared-channel scatter,
but componentwise medians introduced secondary eigenvalues 6.42e-6 and 9.96e-6.
They arose despite the majority measured structure, not from new noise evidence.

The explicit `aggregation='correlation'` alternate separately medians diagonal
scatter and defined channel correlations before PSD projection. Zero-variance
tiles do not vote for zero correlation. This keeps the measured majority color
relationship without assuming channels are shared, changing selected tiles, or
substituting a theoretical covariance formula. Original componentwise results
and producer snapshots are preserved.

The distinct `noise_ridge_correlation` treatment is archived in
`color-line-noise-ridge-correlation/`. Its novel-background maximum / >4 counts
are 112.422 / 1201 (varying/shared), 101.442 / 1295 (varying/independent), and
115.422 / 8119 (weak/shared). Correcting the aggregation does not fix latent
artwork recovery. The extra ridge remains experimental and is not used in any
native video in this folder.

## Verification And Reproduction

994 unittest tests pass, including eight new wrapper/algebra tests, fifteen local
scatter tests, four adapter/provenance tests and four entry-routing tests.
Numerical and API correctness does not turn the failed visual model into a
quality pass.

Run with fresh output directories:

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_covariance_recovery.py \
  --case grain --video --out work/decomposition-v7/new-covariance-review

OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_covariance_recovery.py \
  --fixture entry --video --out work/decomposition-v7/new-entry-covariance-review

OPENBLAS_NUM_THREADS=1 ./py probes/probe_color_line_recovery.py \
  --method noise_ridge --out work/decomposition-v7/new-color-line-noise-ridge

OPENBLAS_NUM_THREADS=1 ./py probes/probe_color_line_recovery.py \
  --method noise_ridge_correlation --out work/decomposition-v7/new-color-line-noise-ridge-correlation

OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```
