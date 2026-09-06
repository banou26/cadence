# Error-Driven Tree Null Paths

This diagnostic uses four locations selected from the user's two-hole tree
screenshot by actual RGB registration, not target alpha or fitted-alpha labels.
It is error-driven inspection, NOT independent success evaluation. Only the
convincing frame84 screenshot match was used; provisional other matches were
excluded. No fitting, opacity decision, source-cap change or rendering occurred.

`source-rgb-selection.json` preserves the exact points, selection explanation,
screenshot and matched-native-crop SHA256 values. The screenshot/crop files
were rehashed before extraction and after completion. The selection was bound
before original source replay. Output84 query translation is (219,200), held
source33 translation (206,200), drawing b. Upper/lower screen points are
(249,242)/(249,248), selected native BGR (200,202,179).

## Frozen Sampling

The wrapper reuses the frozen v12 moving-path geometry, greedy radius-3
spatial-footprint selection and whole-sequence summaries without changing
settings. Every control query and conditioning donor must be visible and outside
the supplied finite canvas at its own source time. Frozen conditional operators
are evaluated on translated original null observations, never on covered
residuals. Complete original query RGB and corrected query RGB are archived
separately, not included in control covariance.

| Probe | Canonical XY | Views | Disjoint Groups | Background Span BGR |
| --- | --- | ---: | --- | --- |
| upper-query | (30,42) | 13 | 250 + 250 | (2,2,2) |
| lower-query | (30,48) | 13 | 250 + 250 | (2,2,2) |
| upper-held | (43,42) | 14 | 256 + 256 | (121,81,97) |
| lower-held | (43,48) | 14 | 256 + 256 | (129,81,97) |

Query locations FAIL the unchanged 256-per-group criterion. The 500 paths
are preserved, but are not rounded up and the threshold was not relaxed.
Held locations meet the declared count criterion. Counts describe this fixed
sampling design, not an optimal packing or statistical independence guarantee.

Upper/lower query controls are identical, as are upper/lower held controls:
their temporal paths and conditioning donor patterns coincide, so the same
absolute null screen trajectories are selected. These are reused evidence,
NOT additional samples that can be pooled to double counts. Their observed
query RGB sequences remain separate.

## Measurements

For either query point, weighted source background excitation is0.164065.
Corrected control full-path mean-fit gains are0.02730 and0.02552 in groups0/1;
the zero-cross-time-second-moment surrogates are0.02746 and0.02790. Summed
marginal energies are0.35695/0.36267, versus the frozen model sum0.35000.
Thus average temporal mean-fit corrections are small in this sampled control,
even at these weak-background locations. No Gaussian bound or opacity decision
follows from that observation.

Held locations have strong background excitation3704/4271. Their corrected
mean-fit gains are0.02537/0.02971 versus diagonal surrogates0.02624/0.02653.
These source contexts must not be conflated with the weak query contexts.

The original conditioner remains frozen full-source preprocessing, not
cross-fitted here. Exterior-to-covered nuisance transport remains an assumption;
persistent material-specific residuals can evade these controls, as the small
v12 negative demonstrated. Disjoint spatial footprints do not establish
independent trajectories, nor make an empirical maximum a confidence limit.

## Artifacts

Each `*-sequences.npz` retains the unchanged schema:
`screen_paths_xy`, `groups`, `source_ids`, `raw`, `corrected`,
`target_backgrounds`, `query_screen_xy`, `query_original_images`,
`query_corrected_images`, `query_nuisance_predictions`.

`report.json` binds all four NPZ hashes, exact producer/test copies, original
source/context dependencies and both freeze markers. All49 source hashes
reproduce. Query corrected RGB equals original RGB minus the separately
archived frozen prediction exactly.

- Selection SHA256: 078a00337e508a788a64db33b9ea413b6ec4ee34c653dd3f08271e686838f60a
- Design SHA256: 38e26b673ce50151afa04efb2764d0225b90beb7eba416a2aa624c3f47d7a4a6
- Sequences SHA256: 26a162a08d36436b6893b4301d095f3489d0fc4751bd3f02f13b8e79144e87dc
- Wrapper SHA256: fb5544b7f258d1ec67258bac7c59c0225876a298170b9552a3234086f3abe524
- Wrapper tests: d6d04374edfeccde78407b7e67eba8d51aa273430b201463e228fca705b97888

Thirteen related tests pass. Reproduction requires a fresh output directory:

`OPENBLAS_NUM_THREADS=1 ./py probes/probe_v13_selected_null_transport.py --selection work/decomposition-v13/tree-null-selection.json --out <fresh-directory>`

## Explicit Metadata Compatibility

This frozen selected-wrapper report omitted the regular-probe field
`observed_query_residuals_used_for_null_covariance`. It was NOT patched after
the run. Consumers needing that field can use
`probes.v13_selected_bundle_compat.validated_metadata(directory)`, which returns
copied compatible metadata plus verified original/adapter bindings.

The adapter accepts only the explicitly reviewed extractor/test/native-helper
hashes, verifies210 bindings including screenshot/crop evidence, and adds the
justified false value with an explicit `schema_compatibility` record. The
extraction loop checks `null_valid` before every control query/donor sample;
covered query RGB is stored only in separate `query_*` arrays and never passed
to control `sequence_summary`. Missing fields in unknown schemas are rejected,
not silently interpreted as false. Original report and NPZ bytes stay intact.

The copied metadata binds original report SHA256
`f9ab41a4114a327c49a9f4ff299b6bf887afb1d2dbd36fc5a2f8022b90bad61f`.
Adapter SHA256 is
`31a67c4217037f52f9c1d3d68714f418f8aa053d2feebd6b7f264fe9f148ffe9`;
its tests are
`f2150768696ee59b3d45039fcfb4fb059c56bec052ec9e8d0c0e3f48b5d9b648`.
Consumers must retain and recheck the returned bindings in their own new
output. The adapter itself performs no fitting or filesystem writes.
