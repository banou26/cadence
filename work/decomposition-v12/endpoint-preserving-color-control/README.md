# Endpoint-Compatible Color Abstention

This source-only postprocessor was defined and frozen before this agent read
any metric-color native target scores. It does not fit or inspect source RGB,
target alpha, geometry, donor neighborhoods, or rendering outputs.

`cadence.endpoint_preserving_color.constrain_color_updates` consumes original
incoming drawing arrays/state and a frozen accepted-only tiled color proposal.
It preserves an incoming pixel if and only if:

1. The color proposal was originally accepted.
2. Incoming alpha is exactly 0 or exactly 1.
3. That alpha belongs to the closed archived full-union alpha interval.

There is no epsilon, near-endpoint threshold or interval expansion. An upper
bound equal to the immediately preceding float64 value below 1 excludes 1.
Incoming continuous alpha is not protected, even if inside the interval.

Preservation restores incoming premultiplied color, alpha and state together,
including their original bytes. It does not combine new color with old alpha.
All original support/count/information arrays and source evidence remain
unchanged. The surviving accepted proposals are an unchanged subset of the
original proposals, with unchanged source caps. Restored incoming endpoints
retain their own prior scope and are not newly certified against proposal caps.

Returned reason code 12 is `endpoint_compatible_abstention`. The filtered
accepted mask, accepted records, counts, changed mask and state are coherent.
`color_segment_originally_accepted` and `color_segment_endpoint_preserved`
record the selection. Original intervals, costs and donor-radius maps remain
unchanged proposal evidence, not recomputed statistics of restored pixels.

This is explicit preservation of an existing prior under unresolved endpoint
compatibility, not proof that the endpoint is true. It can retain an erroneous
incoming endpoint when the source-derived interval cannot exclude it. No
universal artifact-free or fractional-edge recovery claim follows.

Eight focused tests cover both endpoints and closed boundaries, partial-alpha
proposals excluding endpoints, unprotected incoming continuous alpha, the
next-float no-epsilon control, joint color/alpha/state restoration, reason and
record consistency, unchanged metadata, malformed intervals and caps, original
support, source-state consistency, and exact zero-color bypass.

`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_endpoint_preserving_color -v`

Frozen SHA256:

- Helper: 86a7901a70215f156c413c073124d5cfb1d455701b9df424d62792fc7931199b
- Tests: 14a978e17a2eb7a4626a1d3bef706d890ce5455b0246fedd45c9611bd127612a

Only the new helper, tests and this note were written. Existing fitters, native
source files, frozen proposals and rendering code were not edited.
