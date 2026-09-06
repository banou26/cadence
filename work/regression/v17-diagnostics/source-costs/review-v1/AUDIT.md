# Independent V17 Source-Cost Audit

Completed after the twelve-case `all-fits-frozen.json` marker. No query target,
alpha truth, query rendering, fitting, or parameter selection was used.

All 294 original noisy source observations reproduced their frozen hashes.
All 2,417 bound input/producer files were checked before and after the audit.
The original image minus the archived conditional grain prediction was used
directly, without clipping, with each drawing's bound GLS precision.

| Grain Case | Selected Texels | Cap Violations |
| --- | ---: | ---: |
| entry | 2,078 | 0 |
| platform | 271 | 0 |
| desk | 1,056 | 0 |
| coast | 977 | 0 |
| forest-scout | 62 | 0 |
| courtyard-lift | 929 | 0 |

Every selected texel was checked, totaling 5,373 texels and 108,417 visible
source-pixel observations. Direct stored-coefficient SSE remained below the
archived pre-storage SSE plus its conservative storage and arithmetic bounds.
Actual penalized source-plus-boundary energy decreased for both drawings in
every scene and was no greater than the conservative declared change.

Selected alpha/P bytes equal the archived independent profile. Every unselected
field, all support/count/information fields, and all protected states remained
exact. Original per-texel source visibility counts reproduced exactly.

These checks validate the numerical implementation of this conditioned source
model. They do not validate the grain predictor against actual grain, prove
latent opacity, or establish improvement in unseen backgrounds. The separate
twelve-case visual/regression audit determines promotion.

Reproduce into a fresh directory:

```sh
./py work/regression/v17-diagnostics/source-costs/audit_source_costs.py \
  --run work/regression/runs/v17-profile-v1 \
  --out work/regression/v17-diagnostics/source-costs/review-v2
```

Detailed per-drawing costs, worst cap coordinates, source hashes, and complete
input bindings are in `report.json`. The owned process exited successfully.
