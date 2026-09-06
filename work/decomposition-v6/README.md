# Grain-Aware Color And Alpha Experiments

These are separate native/offline development experiments. They do not replace
the passing v5 clean entrance, alter the original HD fixture, discover layers
from anime, or restore grain to the rendered signal. The noisy HD result still
fails reconstruction checks, so no new playback video was generated or promoted.

## Implemented

- `cadence/covariance_integer_drawing.py`: joint physical P/alpha least squares
  weighted by training-calibrated BGR covariance. Effective covariance is
  `C + 0.25^2 I` in code-value-squared units; inverse weights are normalized to
  trace three. The positive floor is an explicit model-error allowance, not a
  measured independent component. Twenty-seven lower/free/upper color patterns
  solve the coupled constraints. Off-diagonal weighting cannot be implemented by
  clipping each unconstrained color independently. The reported convex gap bounds
  suboptimality of half the weighted equation SSE before float32 storage.
- `cadence/color_line_integer_drawing.py`: small-canvas alpha prior using
  PyMatting closed-form Laplacians of fully observed, unoccluded source windows.
  No window crosses missing data. Radius 1, epsilon 1e-7, and strength
  `0.25 * median(observed counts) * (training sigma / 255)^2` are fixed treatments.
  The data metric remains unweighted here; this is not combined with GLS.
- `cadence/profiled_box_newton.py`: opt-in projected Newton-CG for the same
  profiled color-line objective. Exact piecewise curvature, diagonal CG
  preconditioning, projected Armijo search and descent fallback introduce no
  Hessian ridge or new fit regularization. Convergence is checked in original
  alpha coordinates, not inferred from a reduced objective.
- `probes/probe_color_line_recovery.py`: standalone training-only adapters plus
  separate source, latent-art and novel-background evaluation. Generic PASS
  labels are avoided: source-context reconstruction can succeed while latent
  transfer fails badly.

All treatments retain the baseline support, observation counts and information
ratios. The GLS report explicitly retains the original unweighted block spectrum,
not a new weighted conditioning certificate. Zero-noise/isotropic controls reuse
the exact baseline arrays. No temporal/spatial independent-sample claim is made.

## Native-HD Covariance Result

[Full report](hd-covariance/report.json),
[grain details](hd-covariance/grain/report.json),
[clean details](hd-covariance/clean/report.json).

This is the original two-second 1920x1080 fixture for direct comparison with v3
and v4. Each treatment scores all 121 outputs and 250,905,600 pixel instances,
with no unknown output or change to denominators. Calibration/fitting use 37
training sources; the 12 held-out frames never enter either stage. The supplied
clean backgrounds, drawing IDs, visibility and whole-pixel geometry are unchanged.

| Treatment | Max Output Error | Output Pixels Over 4 | Mean Output Error |
| --- | ---: | ---: | ---: |
| v3 unweighted physical fit | 131.667831 | 60,266 | 0.059210 |
| v6 channel-weighted physical fit | 131.667831 | 54,768 | 0.046937 |

The new fit is only a partial improvement. Its foreground maximum remains
57.156433, with 16,321 foreground pixel instances over 4 levels; held-out maximum
is 124.598358 with 9,149 violations. The earlier support proposal and TV treatments
are better on some full-output metrics, so this is not a universal winner.

Fine detail benefits: both native 28-pixel one-pixel cord masks remain fully
supported, with maximum alpha errors 0.006053 / 0.001802 and premultiplied-color
errors 1.27290 / 0.85235. No canonical missing support is filled: 21,320 texels per
drawing remain unsupported behind the permanent rail.

Both weighted fits converge, with normalized convex gaps below 4e-16. Their
correct numerical minimization does not fix the flat-sky model ambiguity:
background brightness and grain can vary in the same BGR direction. The clean
case passes unchanged, with maximum output error 0.000267029 and zero violations
of its 0.01 tolerance. All 49 source hashes match the archived v3/v4 comparisons;
17 producer snapshots and the four fitted-array file hashes were verified.

## Small Latent-Transfer Controls

All six fixed cases from `eval/color_line_fixture.py` are retained. Calibration
uses only training composites and supplied context, with a geometry-appropriate
12-pixel tile and coarse sigma 1; other calibration defaults are unchanged.
Measured grain sigma is about 1.46..1.49, not the fixture's nominal parameter.
No target-alpha labels, material colors, truth masks or held-out pixels reach a fit.

The three noisy cases reconstruct their original held-out backgrounds within
2.60 code levels, even when latent opacity/color is badly wrong. Evaluation-only
dark, light, green and checker backgrounds expose that failure. These contexts
are fixed, not selected to help a treatment, and never influence calibration,
fitting, model choice inside the fitter, or support.

| Noisy Control | Baseline Novel Max / Violations | GLS Novel Max / Violations | Converged Color-Line Novel Max / Violations |
| --- | ---: | ---: | ---: |
| Varying background, shared BGR grain | 116.260 / 955 | 116.260 / 480 | 111.397 / 1,214 |
| Varying background, independent BGR grain | 116.055 / 896 | 116.055 / 893 | 96.379 / 1,290 |
| Weak background, shared BGR grain | 116.724 / 6,308 | 22.851 / 3,041 | 115.462 / 7,978 |

Errors are maximum absolute BGR differences on the 0..255 scale; violations use
the unchanged 4-level threshold. Each row retains 36 unknown pixel instances
(nine permanently hidden canonical pixels over four backgrounds). Known errors
and unknown coverage are reported separately. The constant-background negative
control keeps all 10,240 novel pixel instances unknown instead of claiming a
prior resolves unobserved alpha/color. Even the clean transfer controls retain
their nine hidden texels as unknown, while all known pixels match exactly.

GLS has specific latent gains in the shared/varying case: maximum alpha error
falls from 0.067757 to 0.000933 on flat antialiased boundaries, and from 0.018880
to 0.000205 on the isolated partial pixel. The deliberately similar-color region
still fails. No support change or truth-selected hybrid is used to obtain gains.

The original L-BFGS color-line treatment stopped at 500 iterations on every
noisy case. Its unscaled projected gradients were about 1.42e-4, 4.51e-4 and
9.36e-4 against a 1e-7 requirement. The new solver reaches that same objective's
stationarity in 6, 6 and 30 iterations, with gradients below 7.4e-9. Its initial
objective, prior strength, observations and support match the archived L-BFGS
treatment, and its final objectives are lower. Yet latent transfer still fails
and error counts grow. This is now a demonstrated model failure, not an
unfinished optimization run.

No supported positive-alpha feature is erased to exactly zero, but that alone
does not establish faithful detail. In the weak/shared converged color-line case,
thin-line alpha error still reaches 0.5 and foreground-color error 47.29. F is
scored only at true positive alpha; zero estimated alpha is explicitly marked
undefined, not assigned a favorable zero color error.

## Archives And Next Check

- `color-line-controls-baseline/`: original source/latent benchmark, before novel
  background evaluation; retained as historical producer evidence.
- `color-line-controls-novel-baseline/` and
  `color-line-controls-novel-covariance/`: independent comparable treatments.
- `color-line-controls-novel-color-line/`: fixed-500 L-BFGS treatment, including
  all nonconvergence certificates.
- `color-line-controls-novel-newton/`: converged same-objective comparison.

Every run retains producer snapshots, input fingerprints, training calibration,
fitted arrays and per-region reports. Small runs archive all 12 input observations
and the fixed novel contexts. Earlier producer hashes can differ from current
files after adding the new adapter; each archived producer still matches its own
bound hash. The latest Newton and HD producer snapshots also match current files.

The next candidate is a noise-aware local color-sensitivity prior, evaluated
against the same thin/isolated and novel-background failures. Increasing a
color-line ridge would be an extra robustness assumption, not noise removal,
new alpha evidence or a solution to intrinsically ambiguous similar colors.
No such new ridge treatment is included in these results. Grain restoration,
automatic scene/layer discovery, fractional motion and real-anime validation
remain unfinished.

## Reproduce

The full software suite passes: 963 tests. This includes independent constrained
QP checks, weighted-equation replay, Laplacian missing-window exclusion, exact
Hessian checks, Newton convergence/failure controls and the preserved offscreen
entrance tests. All ten clean native fitted arrays match the archived v3 baseline
exactly. Test success does not override the noisy reconstruction failures above.

```sh
OPENBLAS_NUM_THREADS=1 ./py probes/probe_color_line_recovery.py \
  --out NEW_DIRECTORY --method covariance
OPENBLAS_NUM_THREADS=1 ./py probes/probe_color_line_recovery.py \
  --out NEW_DIRECTORY --method color_line_newton
OPENBLAS_NUM_THREADS=1 ./py probes/probe_hd_covariance_recovery.py \
  --out NEW_DIRECTORY
OPENBLAS_NUM_THREADS=1 ./py -m unittest discover -s eval -p 'test_*.py' -q
```
