# Courtyard Lift: Opaque Endpoint on Weak Background Evidence

This is an error-selected diagnosis of frozen `v16-context-v1`, not an independent
success estimate or a scene-specific repair. No fit, threshold, source pixel,
candidate array, or Python producer was changed.

## Location and Stage

The frozen review's maximum error is `14.64581298828125` at output 99, time 1.65 s,
screen `(1249,497)`, drawing b, canonical `(169,360)`. The held source is 39.
Canonical array indexing below is `[360,169]` (y,x).

| Archived stage | Alpha | Corrected original-source GLS SSE |
| --- | ---: | ---: |
| Original independent GLS | 0.7353841066360474 | 42.42391079486116 |
| Conditioned independent GLS | 0.7398953437805176 | 30.434839775250587 |
| Conditioned occupancy | 1 | 36.66887911052816 |
| Complexity, metric/color and final null stage | 1 | 36.66887911052816 |

The first opaque assignment is therefore **conditioned occupancy**, not the new
contextual renderer. Its archived opaque source-SSE excess is
`6.234039333934248`, below the original allowance `10.507175248314123`, which is
0.25 times conditional noise energy `42.02870099325649`. The later complexity
bonus is not needed to admit opacity. These are deterministic source costs,
not probabilities or confidence bounds.

## Source-Only Evidence

The texel is supported with 18 eligible drawing-b observations and information
ratio `0.01516665247892176`. Eligible source IDs are
`15,16,17,18,19,25,26,27,28,29,35,36,38,39,45,46,47,48`.
Sources 5 through 9 are offscreen; source 37 is front-occluded.

Seventeen of the 18 eligible backgrounds are exactly BGR `[190,198,205]`.
Only source 15 differs: `[179,190,200]`. Its contribution is **94.44%** of the
centered background excitation; total `sum((B-mean(B))' W (B-mean(B)))` is
`92.145328154227`. Eighteen views therefore do not provide eighteen distinct
background constraints. This concentration is a deterministic property of the
source design, not an effective independent sample count.

All 18 conditioning predictions are available; prediction RMS across their BGR
components is `1.7286316250628613`. Direct corrected-RGB source costs reproduce
the archived costs above. The initial alpha bias also predates conditioning
(`0.7354` before versus `0.7399` after).

The color stage abstains with reason 4, `no_local_palette`: its 7x7 neighborhood
contains zero qualified palette donors. The endpoint-preserving wrapper makes
no update here. The null stage does not select this texel; this is not a claim
that no possible null control paths exist. Contextual updates are disabled for
this grain case.

## Oracle-Only Query Check

After all 12 fits were globally frozen, the supplied evaluation-only query
context was inspected. Translation is `(1080,137)`, front-occluder alpha is zero,
and query background is **RGB `[184,172,159]`**, or BGR `[159,172,184]`.
It lies below every observed background in all channels. Evaluation-only alpha
is `0.5600000023841858`, with premultiplied BGR
`[111.44000244140625,76.16000366210938,45.92000198364258]`.
None of these query artwork values was supplied to the estimator.

The general failure is that source-admissible opacity under a weak background
design does not establish material opacity at a new background. The count of
views alone hides the concentration of informative background contrast.

## Exact Bindings

Run: `work/regression/runs/v16-context-v1`.
Cache: `work/regression/fit-cache/0a299c269cdebf6bc6169390cb44364868a8cddd546ed24fe8046cbf3f758c89`.
The read-only check verified all 76 cache bindings. All 24 original drawing-b
source fingerprints were regenerated through `source_observation`; 18 are
eligible at this texel. The source manifest below binds all 49 inputs, including
image, background, visibility, placement, drawing identity and time.

| Artifact, relative to Run or Cache | SHA256 |
| --- | --- |
| Run/all-fits-frozen.json | `11747b4fbe499507f0e20b725ae0d62b685fb49aba1553394e90a6d5f0b1fa3b` |
| Run/cases/courtyard-lift-grain/fit-frozen.json | `6de315b2aae565bb6ddec5073ddda92ea21c7059a3299b9c98e0a797556bb976` |
| Run/review/courtyard-lift-grain/report.json | `9686a5883a39e10edd1f0a194b9d9ac009d0dc966d737bb61bb23b1d9d95512a` |
| Cache/fit-frozen.json | `1bebac55704c4c4d3fc7cb3865e9c748e795dc900b9dbd2f47aa132e762db62b` |
| Cache/pipeline/source-frozen.json | `3f45a9a48f6e429413770c8abb1da41cc528e44a60ca7d569fd5c7d324861096` |
| Cache/pipeline/calibration.json | `1a1577c0cc4b992310325759da99d20e6bd5d36cb8434399f671d981f5374846` |
| Cache/pipeline/grain-model.npz | `a48693026dc756b84d62123ee3622f04a4a702e03a0a2c9d44fe10a92225f92c` |
| Cache/pipeline/grain-model-report.json | `0e9e3bc18e124ae1bcd591ce67964a9886f961f95b270f9d1d381b86ef7e9d42` |

Original source 15 fingerprint:
`6f65a0a83eb39630815b2cae800b34904d28b7444c92d28c7918c2264fb646eb`.
Original source 39 fingerprint:
`4b23f8440a16a848b315a21d6022a0f4da727ec90cb2aa37d8a2573f73121300`.
The fixture producer was also checked against the global freeze:
`eval/regression_fixture.py`, SHA256
`b4097ffff3eeda89838795e6ebdd1037b7aa5fe27ff8bb5c0bc35f60483307d0`.

## Reproduction Outline

1. Verify the global/case/cache manifests and bound files. Read `[360,169]` from
   the listed pipeline stage NPZs and `complexity-diagnostics-b.npz`.
2. Recreate only original source observations with the frozen case kwargs,
   verify `observation_hash`, and sample canonical `(169,360)` through each
   supplied integer source transform, excluding offscreen and occluded samples.
   Subtract that exact screen query's frozen prediction without clipping.
3. Read W from `pipeline/original-report-b.json` at
   `covariance_metric.precision`. Evaluate each archived P/alpha using
   `r_i=P+(1-alpha)*B_i-(I_i-prediction_i)` and `sum(r_i' W r_i)`.
   Read the model availability/energy fields and color donor mask separately.
4. Only for the explicitly oracle-labelled query section, after checking the
   global freeze, inspect `case.truth.layers_at(99/60)` at screen `[497,1249]`.
   Do not feed this query context or its alpha back into fitting or selection.
