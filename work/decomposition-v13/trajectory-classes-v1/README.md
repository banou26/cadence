# Exact Trajectory-Class Census

Source-only feasibility diagnostic. No fitting, control extraction, null-domain
change, candidate update, or target/screenshot selection was performed.

## Fixed Scope

The input candidate is the frozen v12 endpoint-preserving result. Costs come
from the original frozen v11 conditioned equations and complexity diagnostics.
The sample requires original support, current alpha strictly greater than zero,
at least 12 observed views, and null-versus-continuous profile gain <= 2E, where
E is the archived summed marginal nuisance energy. The 2E limit is an explicit
heuristic feasibility sample, not an opacity test or full-canvas coverage claim.

The old transparent cap is the archived endpoint allowance plus 4E/n from the
fixed k=2 complexity prior. Archived arithmetic slack is retained separately.
Both admitted and forbidden null endpoints are counted; no new near-failure
threshold is introduced.

Each class preserves the drawing ID, exact chronological visible source IDs,
complete original donor IDs for every query, per-query conditioning availability,
and integer screen path relative to the first visible query. A constant spatial
offset can be removed, but differing visibility, donor sets, availability or
relative motion cannot be pooled. All selected donor patterns were independently
reconstructed from the 49 original source geometries and visibility masks.

## Results

| Drawing | Texels | Exact classes | Old cap admitted | Old cap forbidden | Largest class | Maximum policy-cap excess |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a | 1,380 | 60 | 132 | 1,248 | 110 | 0.4130121354 |
| b | 934 | 64 | 101 | 833 | 96 | 0.8468355517 |
| Total | 2,314 | 124 | 233 | 2,081 | 110 | 0.8468355517 |

Median class size is 10 texels. All 124 classes contain at least one forbidden
null endpoint; 30 contain both admitted and forbidden endpoints. Complete class
sizes, exact keys and maxima are in `classes.json`. The two assignment NPZs bind
every selected canonical coordinate to a class and retain its source gain, cap,
energy, arithmetic slack, raw/policy margin and admission status.

This establishes potential geometry/conditioning reuse only. Classes do not
share background colors, observed RGB, physical artwork or endpoint-gain
envelopes. Any subsequent endpoint diagnostic must replay each query's own
background design. Class size is not the number of independent calibration
paths. This census does not establish enough available null paths, spatial
stationarity, finite-sample tail coverage, or a safe transparency decision.

## Reproduction and Bindings

```bash
OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_v13_trajectory_classes
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v13_trajectory_classes.py --out NEW_DIRECTORY
```

Six tests passed. The native process completed successfully. Independent
post-run verification rehashed 284 input bindings, 58 producer originals and
copies, both assignment NPZs, the class records and design marker. It reproduced
all assignment counts, admission splits and per-class policy maxima.

Probe SHA256: `70b8a34f006cc990309ac02a1a9a099bc49a0c93cf0b81baf35c471fdeab3463`

Test SHA256: `7265adb3ab3c8902e29e4c897a65cce010adcafb38692f09638ff40196b8fe20`

Completed report SHA256: `83241c7c22fb019b885776e5f38db97c0a5bf8c664a65f1cc57e85421ed046d3`

`design-frozen.json` records the fixed settings, source/model bindings and
producer hashes before source extraction. The completed report binds the
assignment files and class records. This README is post-run documentation,
not a pre-run producer.
