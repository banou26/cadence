# Frozen Per-Frame Grain Decisions

Pure prospective registry builder, with no file loading or execution entrypoint.
The caller must authenticate the actual calibration receipt, chosen threshold,
population and score files before supplying normalized records. The threshold
must be one of that completed source-only run's frozen choices, never a value
selected from native errors. This helper does not establish that provenance.
The complete population is privately copied before advancing the score iterable;
a score generator cannot transiently swap keys and restore them after selection.

All121 frames and every ordered source group/mass must be retained. Only paired
empirically scored groups whose maximum training RMS is at or below the frozen
threshold are selected. No realized error, control-mode error or native pixel
is read to decide the mask. All clean frames and original anchors remain empty;
algebraic identity groups are left to accepted V26. Insufficient and rejected
groups retain explicit counts. Reported occurrence masses remain source
population counts, not promised new support: an independent full background,
source/artwork/operator and V26 unknown-mask pixel join remains mandatory.
