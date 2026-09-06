# Screen Grain Conditioning: Independent Controls

Read-only review of the frozen supplied-context experiment. Five independent
tests plus the six original tests pass. No conditioning producer, source image,
fitted drawing or native output was modified by this review.

The model learns full time-by-BGR covariance on geometrically certified
outside-canvas pixels. Spatially disjoint complete null trajectories validate
predictions for missing-time patterns. This is conditional nuisance prediction,
not extraction of realized true grain, automatic background identification or
proof that covered-region nuisance follows the same process.

## Controls

- Independent temporal noise: zero accepted or predicted queries in the fixed
  control. Disjoint validation rejects prediction from unrelated other times.
- Cross-time/channel behavior: a source-time color permutation is predicted
  within 0.001 code on its covered patch. This requires cross-channel covariance,
  not three independent same-channel temporal models.
- Invisible outside-canvas donor values do not affect predictions. Invisible
  query pixels receive no correction. Query coordinates cannot be their own
  conditioning inputs.
- The reported residual covariance matches an independently assembled complete
  linear error transform, including ridge regularization in the predictor.
- Covered-only stationarity failure: negate the realized nuisance only inside
  each source's covered canvas. Refit produces exactly the same learned mean,
  covariance, predictions and null-validation reports. It still predicts 720
  query pixels, but the selected covered-patch residual MSE rises from 1.14369
  to 4.31148, a 3.77x increase. Null-area validation cannot detect this change.

The last control is deliberately not asserted to succeed. Its fixed original
and modified observations have identical eligible null evidence but different
covered nuisance. The failure illustrates the explicit stationarity assumption;
it is not evidence that native stationarity necessarily fails.

Run the persistent reproducer:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m unittest \
  eval.test_screen_grain_adversarial \
  eval.test_screen_grain_conditioning
```

The exact sign-flip operation and invariance/error assertions are in
`eval/test_screen_grain_adversarial.py`, test
`test_only_covered_grain_changes_leave_prediction_unchanged_but_can_reverse_its_benefit`.

## Helper Validation Limits

These are internal experimental helpers used with validated empirical
covariances and ordinary integer indices in the current native run. They are
not hardened public APIs. Do not claim that all possible helper inputs have
been validated. Review found these reproducible limits without modifying them:

```python
from dataclasses import asdict
import json
import numpy as np
from cadence.screen_grain_conditioning import (
    ScreenGrainConfig, conditional_operator,
)

# Indefinite covariance is accepted and yields negative error variance.
conditional_operator(np.array([[1., 2.], [2., 1.]]), [0], [1], .1)
# Result: operator ~[[1.980198]], residual covariance ~[[-2.999608]].

# Fractional coordinate .9 is silently cast to integer zero.
conditional_operator(np.eye(2), [.9], [1], .1)

# A valid NumPy-integer config field is retained rather than normalized.
json.dumps(asdict(ScreenGrainConfig(minimum_training_paths=np.int64(256))))
# TypeError: Object of type int64 is not JSON serializable.
```

The covariance helper also does not explicitly reject nonsymmetric covariance.
Current native covariance is formed as centered training data times its
transpose, and native indices/config fields use ordinary integers. Thus these
validation gaps do not invalidate those bound native inputs or justify changing
the frozen run. Any later API hardening needs new tests and producer binding.

## Reviewed Bytes

Conditioning producer SHA256:
`213c2521b1affad3cfe57c0b6c72ec223dcb710578507dcdd471f0c6f81c9cea`

Independent tests SHA256:
`59065a1ba236d525908ab20b94057642780f4b7728a1eedbe9169b0cfe3bf9f9`
