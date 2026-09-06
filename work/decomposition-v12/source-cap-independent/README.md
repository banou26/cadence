# Independent Source-Cap Controls

Read-only review found no blocking equation, integer-coordinate, visibility,
signed-correction or source-budget bug in the frozen native cap auditor.

`eval/test_v12_color_caps_independent.py` adds three tests without editing the
auditor or its existing tests:

- Reproduce the cap directly using original 0.3-energy packets, without replacing
  replayed energy with a value derived from fitter diagnostics. Changing only
  packet energy to 0.4 rejects the old cap.
- Compare complete off-diagonal SPD weighted residual SSE, including signed
  corrected colors, with an independent scalar channel-pair sum.
- Reject a true cap violation even when its archived cost matches replay.

The original five tests plus these three pass. Reproduce with:

`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_v12_color_caps_audit eval.test_v12_color_caps_independent -v`

The private `check_caps` helper checks archived costs/caps for finiteness but
does not independently validate the finiteness of replayed costs or energy.
NaN can evade its numerical comparisons. Current native inputs are validated,
bound original observations and finite model predictions; final report JSON
uses `allow_nan=False`, so nonfinite report values cannot yield a completed
native audit. This is a private-helper validation limitation, not a demonstrated
failure of the current finite native run. No helper hardening was applied to
the frozen auditor. Physical bounds and general input-schema validation are
also supplied by the bound producer; this audit is a source-cost replay, not
a new universal drawing validator or novel-background accuracy certificate.

Frozen hashes:

- Auditor: 16432adfd3070b0c245205b0a7ddc4fde7e72074231ad741d927ef85b902e957
- New tests: 7313e23a390c27ce2ec662a2c2a1b8085a0cc3a9d0558f6c8b87320f9e95f5b3
