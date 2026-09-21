# Clean Display Query Demand Collection

Status: unadmitted diagnostic collection only. No envelope/LP scoring module is
imported or invoked. No native candidate, pixels, or quality claim are produced.
The root agent owns review and launch; implementation tests do not launch the
actual population. Frozen source census producers remain unchanged.

## Input Boundary

The complete all-12 source census must be authenticated before any query context:

- Source report SHA256 `4e197345e9b11581ebf778dd3bb0cbb8f35ee8bd2cd7c91c74bc8b400502b7ef`.
- Source design SHA256 `560bf1532b241a1104b004f4d1e967a0806dc98281b31da3ec082c5e706f639c`.

Verify its complete output/producer closure and original source contracts against
the unchanged accepted V25 receipts through the source census's metadata loader.
This authenticates previous source work; it does not rerender accepted native
pixels. The independent source artifact recount is also required and bound:
report SHA256 `409acd59191c844cd299f17eeb712d637e89d079c0a2a63751ae166ab7299f51`,
input freeze `d04728899fcf8414f57101f6d3e22365b9574eec8de2a331d5944428a619ae62`.
Its input closure must contain all census/source dependencies and match its own
freeze exactly. This recount checked every retained source assignment and exact
V21 pixel-equation relation; it did not freshly replay original visibility.

For every fixed case and output index0..120, bind the expected V25
`maps/NNNNN.npz` through both pinned native and independent review manifests.
The containers also contain errors: hashing complete bytes authenticates the
container, but the only decoded member is `known`. Do not load `error`, native
output RGB, layer truth, or native per-frame error summaries. The authenticated
top-level native JSON incidentally contains existing quality/worst-location
fields; the demand collector never inspects or uses them. Accepted support
eligibility is not error-location selection.

Publish the all-12 `suite-design.json` before constructing any query provider.
Recover source/art geometry from the census's complete source IDs,24fps times,
and integer translations, then reuse unchanged `audit_v15_scenes.geometry` for
all121 outputs. Do not ask target artwork which art or position to use.

The restricted fixture adapter exposes supplied `background_at(index/60)` and
Boolean unoccluded visibility only. Foreground coverage must be finite in[0,1];
only exactly zero coverage is unoccluded, so fractional coverage is excluded
without rejecting the whole scene. No render, target RGB, target layer P/alpha,
grain sampling, or accepted-context renderer is available to the demand loop.
The fixture internally owns its data; this remains a supplied-context experiment,
not automatic real-anime decomposition.

## Complete Demand

For each clean frame enumerate every pixel where accepted `known` is false.
Partition all of them into requested, occluded, outside canonical canvas,
canonical noncandidate, or unseen source-family reasons. Retain all their screen
indices, canonical indices (or-1 outside), reason codes and request IDs (or-1
when unavailable). Missing source families never become zero-valued equations.
The full frame/art/source/position record and original-anchor flag are retained.

Only visible, in-canvas, source-observed family texels request query B. Exact keys
are `(case, art, family ID, three uint32 float32-background words)`. Per-art files
provide case/art namespaces; structured integer row equality sorts/deduplicates
the remaining key. Signed zero and every other bit difference stay distinct;
no hash-only grouping, color rounding, mean, or tolerance is used. Multiplicity
and source-anchor occurrence mass are recorded separately. Original source
membership remains recoverable through canonical index and the bound census.

Zero-unknown clean frames record explicit zero demand without constructing B or
visibility. Other clean frames only generate B if an observed-family request
survives visibility. The six grain cases still verify all121 support masks and
record unknown counts, but have disabled request tables and no context or LP
calls. This is not evidence that their unknown pixels are resolved.

## Closure and Resources

Per-art NPZs store121-frame pointers, every clean unknown occurrence, the exact
unique request table, occurrence counts and anchor counts. Per-case receipts
bind support containers, source-family evidence, query-context hashes actually
used, frame provenance and array hashes. Round-trip verification checks exact
array bytes. Output verification rechecks support-selected screen/canonical
indices against known-only masks and the source geometry; it never reads errors.
It also checks every requested family's same-art canonical association and the
per-frame reason/count histograms. Independently regenerating query B/visibility
is a separate reviewer obligation, not something this output loader claims.

All12 cases must finish before a global `report.json` with status
`all_twelve_demands_frozen_before_any_envelope` is published. Recheck all inputs,
producer snapshots, design and output receipts first. Partial failures preserve
their files and cannot produce that global completion. Fresh directories only;
no automatic resume or overwrite.

One worker is the default. Keep only one query background/mask at a time, source
family lookup arrays, and bounded occurrence records. A clean case exceeding
2,000,000 unknown occurrences refuses rather than sampling or truncating. The
accepted fixed pack was previously reported to have4,134 clean unknown
occurrences; that number is not used as an eligibility gate. File-size inspection
only found1,452 support containers totaling224,253,829 bytes; no masks/errors were
decoded for that sizing. Grain verification does not retain all unknown indices.

After review, the root agent may run:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./py -m probes.collect_clean_display_demands --out work/regression/source-diagnostics/clean-display-demands-v1 --workers 1
```

## Later Scoring

A separate future module must require the complete global demand receipt before
importing/using unchanged `CleanDisplayFamily`. It may construct one family per
demanded source equation set and query each frozen request once. Unique solver
rows are not the complete original observation count; retain both scopes.
Zero-request, empty-outer-family, solver-failure and nonsingleton outcomes remain
explicit. Report both unique requests and occurrence-weighted outcomes, including
source anchors separately. Do not select thresholds using target errors.

RGB8 display singleton diagnostics do not establish float32 equality or native
admission. A native trial would still need a separate protocol, preserved accepted
pixels/source anchors, all12 cases and72 exports, and independent review.
