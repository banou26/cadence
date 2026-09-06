# Class-Shared Null Controls

Completed source-only extraction from the frozen v13 trajectory census and the
unchanged v12 endpoint-preserving candidate. No profile, opacity decision,
source-cost threshold, drawing update, oracle score, or video was produced here.
All 124 classes and 2,314 members are retained, including insufficient classes.

## Scope and Fixed Design

The original census selects supported, currently nonzero-alpha texels with at
least 12 source observations and source null-profile gain <= 2E. This is an
explicit feasibility sample, not all pixels or a transparency certificate.

Each class uses one shared control set. Every member independently reproduces
the exact chronological visible source IDs, complete per-query original donor
IDs, conditioning availability, and normalized integer screen path. Original
donor masks are reconstructed from all 49 source geometries and visibility
masks. Drawing IDs remain separate. These are supplied finite canvases,
backgrounds, visibility and geometry, not RGB-inferred semantic segmentation.

The frozen v12 `prepare_probe`, null-geometry helpers and extraction routine are
reused unchanged: 8-pixel anchor grid, radius-3 footprints disjoint across all
query times, greedy row-major selection, at most 512 paths, alternating groups.
Every control query and applied donor must be visible and outside its supplied
finite canvas at its own source time. The original full-time BGR conditioning
operator is evaluated on these actual translated null samples; fixed-screen
covariance is not substituted for moving-path covariance.

The new profile-only design requires at least 128 paths in EACH group. Group 0
is reserved for future profile construction and group 1 for future validation.
The older covariance requirement of 256 paths per group is unchanged and has a
separate flag. Insufficient classes abstain from profiles but keep their data.

## Availability

| Drawing | All classes | All members | Profile-eligible classes | Profile-eligible members |
| --- | ---: | ---: | ---: | ---: |
| a | 60 | 1,380 | 34 | 1,084 |
| b | 64 | 934 | 43 | 744 |
| Total | 124 | 2,314 | 77 | 1,828 |

The remaining 47 classes / 486 members are insufficient under the profile
design. Of eligible members, 1,595 fail the archived complexity null cap and
233 already pass it. All 486 insufficient members fail that cap. Only 15
classes / 724 members meet the unchanged 256-per-group covariance criterion.

## Bundle Contract

`report.json` indexes classes and NPZ files by decimal class ID. The settings,
source/model hashes, exact candidate/census bindings, class records and producer
copies were frozen in `design-frozen.json` before source collection. The
completed NPZs and class availability are bound by `sequences-frozen.json`.

Each `class-NNN.npz` contains:

- `class_id`, `source_ids[T]`, and `precision[3,3]`.
- Shared `screen_paths_xy[K,T,2]`, `groups[K]`, `raw[K,T,3]` and `corrected[K,T,3]`.
- `member_canonical_xy[M,2]`, `member_census_indices[M]`, `member_screen_xy[M,T,2]`, `member_pattern_ids[M,T]` and `member_source_seen[M,T]`.
- Separate `member_backgrounds`, `member_original_images`, `member_corrected_images` and `member_nuisance_predictions`, each `[M,T,3]` in BGR code units.
- `member_current_{premultiplied,alpha,supported,observation_count,information_ratio}`, copied from the exact census-bound current candidate.
- `member_archived_{gain,cap,energy,arithmetic,raw_margin,policy_margin,admitted}`, copied from the original source diagnostic at each census index.

Original query RGB is never treated as a known noise residual. Its corrected
analysis value is original RGB minus the already-frozen conditioning prediction;
that difference is not clipped or claimed to be a clean drawing. The original
RGB and prediction are separately retained. The shared control residuals come
only from the supplied exterior null region.

## Required Limitations

Members share control geometry, not background colors or physical artwork.
Any future endpoint profile must be recomputed for EACH member's own background
sequence; a representative's envelope cannot be copied to the class. This
extractor deliberately computes no such profiles or opacity updates.

Disjoint footprints and alternating groups do not establish independent noise
samples. Controls may also overlap between different classes. Exterior nuisance
transport to covered material is an assumption, and the conditioner was fitted
using the original full-source preprocessing, not cross-fitted in this study.
The fixed greedy sample is not a maximum packing proof or finite-tail bound.

## Verification

Five new tests and 13 reused tests pass. A separate post-run replay verified
349 input bindings, 68 producer originals/copies, all 124 NPZ hashes and both
freeze markers. It checked all 34,404 archived member B/I/prediction equations
and 672,207 raw null query samples against all 49 original source frames exactly.
All group counts, coverage flags, immutable support counts and query-correction
identities reproduced. No processes remain running.

```bash
OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_v14_class_null_controls eval.test_v13_trajectory_classes eval.test_v13_selected_null_transport eval.test_v12_native_null_transport
OPENBLAS_NUM_THREADS=1 ./py probes/probe_v14_class_null_controls.py --out NEW_DIRECTORY
```

Probe SHA256: `f9af19a0e6e4b1489bb16448d1e7edc8a715ea46e90fa3c0bee540b541f90570`

Test SHA256: `6a80c98e30c828aea33184a62900b644ec3575c413be290b3a945217eea418d4`

Completed report SHA256: `9b15fb899df8ca0aecde55a185ebaa9e9bc61f01a926c095c597358240180570`

This README is post-run documentation, not a pre-run producer or model input.
