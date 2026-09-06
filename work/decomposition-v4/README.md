# HD Grain Recovery Experiments

The v3 fixture, training/holdout split, source geometry and error limits are
unchanged. This is still supplied-layer recovery, not automatic anime
decomposition. Motion uses whole native pixels and artwork changes discretely.
Original grain is preserved in the v3 observation archive but is not yet restored
to the recovered signal shown in these experiments.

## Latest Videos

- [Noisy source versus latest 60fps result](preconditioned-review/grain/comparison-preview.mp4)
- [Latest standalone 1080p result](preconditioned-review/grain/result-preview.mp4)
- [Clean source versus unchanged 60fps result](preconditioned-review/clean/comparison-preview.mp4)

These are full two-second fixture clips, not native anime results. The latest
noisy result remains a failed experiment, with visible residual speckles and
incorrect edge opacity. The comparison keeps both images at native resolution;
use the standalone result to avoid fitting a double-width panel into one screen.

## Completed First Comparisons

All numbers are maximum absolute BGR error in 0..255 units, before quantization
or codec conversion. Each method scores all 250,905,600 output pixel instances;
none drops unknown or disagreeing pixels to improve the score. Foreground-only
scores cover 11,326,349 visible target pixel instances separately.

| Grain Treatment | Output Maximum | Output Pixels Over 4 | Foreground Maximum | Foreground Pixels Over 4 |
| --- | ---: | ---: | ---: | ---: |
| v3 data-only baseline | 131.667831 | 60,266 | 57.156433 | 17,581 |
| Exterior support proposal only | 96.771637 | 19,831 | 57.156433 | 17,581 |
| Alpha spatial prior, unfinished 250-iteration solve | 90.699966 | 41,708 | 57.156425 | 12,131 |
| Same alpha prior, scaled unfinished 3,000-iteration solve | 87.497223 | 39,844 | 57.156433 | 11,326 |

**Every grain treatment fails the unchanged reconstruction checks.** The
250-iteration spatial solve also fails numerical convergence: projected-gradient
maxima are 0.025833 and 0.021049 against the required 1e-7. Its result is not an
adequate test of the converged prior model.

The scaled solver lowers those maxima to 3.31627e-5 and 1.89595e-5, but both
drawings still reach their iteration limit and remain explicitly unconverged.
Its heldout maximum error is 75.005554, with 6,882 heldout pixels above 4 levels.
The unchanged foreground maximum comes from an antialiased hair boundary. No
one-pixel cord texel was zeroed, but the first drawing's thin-detail alpha error
slightly worsens (about 0.0661 to 0.0673). This is not uniform improvement or
artifact-free recovery, and it does not outperform the support-only proposal on
every metric.

The clean HD control remains accepted, with maximum error 0.000267029 and no
output pixel over the unchanged 0.01 limit. When measured noise variance is zero,
the spatial treatment returns the original data-only arrays byte-for-byte.

The support-only proposal changes no true foreground texel in this HD control,
including both 28-pixel one-pixel cord masks. Existing edge/color errors remain:
the new worst output is a false-opacity patch just above the hair boundary, and
the worst heldout foreground error is an antialiased hair pixel. A separate weak
disconnected-art control is deliberately misclassified by the proposal; low
residual and exterior connectivity are assumptions, not proof of transparency.

## Numerical And Model Limits

The separate preconditioned optimizer keeps the same physical color/alpha
equations, Huber-TV weight and boundary settings. It changes only variable
scaling and the iteration budget (3,000 instead of 250). Convergence is checked
again in original alpha coordinates, not inferred from a scaled solver message.
The previous unfinished solve remains archived.

`eval/test_alpha_prior_limits.py` independently demonstrates why convergence alone
cannot solve every noisy edge. With two opaque and two transparent neighbors,
center alpha from 0.1 through 0.9 has identical Huber-TV cost. A zero-mean shared
RGB residual bounded by only 0.75 intensity levels makes wrong alpha 0.8 fit
better than true alpha 0.3 against weakly varying backgrounds. Both colors satisfy
the physical bounds. The clean control reverses that preference. This is a model
ambiguity, not a reason to loosen reconstruction thresholds or claim artifact-free
output from a converged solver.

## Training And Provenance

Training-only grain calibration measures sigma 1.69418634 from the noisy inputs,
without receiving the fixture's nominal 1.7 parameter. The BGR covariance is
effectively rank one: the grain is shared across channels. Tile correlations are
reported at their actual spatial and source-frame lags, not treated as independent
samples. The clean archive measures exactly zero centered variance. Mean residual
bias is reported separately from centered variance.

Each run contains frozen producer copies, a source fingerprint manifest, fitted
arrays, solver reports, heldout/full-output checks, and worst-frame evidence.
Original v3 producer files and archives remain unchanged. Later v4 runner options
can change the current script hash; the original code used for each completed
run remains bound by that run's archived producer copies.

`spatial-review/` is an explicitly failed interrupted run, stopped to fix the
zero-prior numerical-certificate regression. `harness-smoke/` is a small software
integration control, not evidence for native-HD image quality.

The MP4 compatibility copies are lossy H.264/YUV420. Their `*-rgb8.mp4` counterparts
are decoded and compared exactly to the producer's RGB8 pixels. Every result has
121 frames at exact 60fps timestamps from 0 through 2 seconds. The comparison
contains the current candidate and held source exposure, not an old result.

These are development comparisons, not untouched final validation. The methods
and model weights were fixed before evaluation; reporting which experiment
improves this known fixture does not establish general anime recovery.

All 869 software tests pass, including the preserved fractional-transform tests,
training isolation, exact zero-prior behavior and explicit negative controls.
Software-test success does not override the failed noisy reconstruction or
unfinished numerical solves. The next modeling issue is joint edge/color
evidence: alpha-only smoothness cannot disambiguate the demonstrated edge case.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_noise_recovery.py \
  --out NEW_DIRECTORY --method support --no-video
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_noise_recovery.py \
  --out NEW_DIRECTORY --method spatial
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_noise_recovery.py \
  --out NEW_DIRECTORY --method preconditioned
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```
