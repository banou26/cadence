# Observed Context Means

This is an unadmitted source-only primitive, not a native candidate, grain fix,
denoiser, opacity estimator, or reliability gate. Existing renders are unchanged.

`collect_observed_context_means` requires normalized `CompositeObservation`
originals, one supplied drawing identity, the complete independently bound
chronological source-ID/fingerprint roster, a local canvas shape, and an explicit
independent exterior declaration. Source IDs fit the calibration uint64 bitset
(0 through 63). Fingerprints use the existing full normalized-observation format;
any positive opacity label is refused, not used as estimation evidence. Exact integer source
translations, source clocks, original image/background, and visibility are bound.
The helper privately copies visible original I/B into canonical coordinates;
all exposed arrays use immutable bytes-backed storage. Hidden placeholders never
become observations. No fitted RGBA, canonical support, residual quality score,
target artwork, or truth renderer is read.

For a supplied query B/translation/visibility, each same-art canonical texel
collects every visible original with the exact same three float32 B bit patterns,
including the distinction between positive and negative zero. Source bits and
counts include all matching observations, including censored ones. If any
matching original channel equals 0 or 255, the entire context is unavailable;
uncensored subsets are never selected. Available interior means sum original RGB
in source-ID/clock order using float64, then divide once by the complete count.
No independent effective sample count is claimed. An absent inside context is
unavailable, never a zero mean. Only visible outside-canvas pixels with the
explicit independent exterior contract use supplied B directly as an exact mean.

`compose_pair` validates its held original against the bound table, constructs Q
and H with the same rules, and computes `Q + (float64(I_s) - H)` in that order,
clips once to [0,255], and casts once to float32 where both contexts are available.
An unavailable output is an invalid zero placeholder with a false availability
mask, never admitted support or a valid background. No source residual is added
a second time. Original float32 bits are copied for genuinely identical paired
terms: same source identity/bitset and canonical coordinate, or identical bitwise
independently exact exterior backgrounds. Merely equal numerical means at
different coordinates or from different observations do not trigger that path.
Query/held means, counts, source-ID bitsets, censoring, exterior flags, positions,
held-source identity and immutable table translations remain available for the
separate moving-contrast calibration. Translation rows follow `table.source_ids`,
which can be sparse; they are not a source-ID-indexed global translation array.
Calibration callers must join by source ID when assembling their full roster.
The returned availability says nothing
about estimation error, stationarity, reliable support, or visual artifact bounds.

Required controls cover complete same-art replay and immutable inputs, float32
bit equality, clipped/censored contexts, absent and declared exterior states,
offscreen emergence, integer-only geometry, chronological arithmetic, paired
source-coordinate metadata, exact original anchors, clipping and invalid outputs.
