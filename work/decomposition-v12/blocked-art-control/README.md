# Blocked Art Prediction Control

This is a small source-only diagnostic, NOT a native treatment, opacity
certificate, independent-fold experiment, or permission to change drawings.
No native inputs, oracle arrays, scene-specific coordinates or rendering are
used by the diagnostic. Synthetic truth is used only to assess its decisions.

## Fixed Contract

`validate_blocked_profiles(packet_factory, conditioned_result, config=None)`
in `probes/probe_v12_blocked_art_control.py` returns diagnostics and a report,
never a replacement drawing. The source means, precision and marginal energies
are frozen supplied preprocessing. They may have been estimated using ALL source
times: this validates the art fit, not the whole conditioning pipeline.

The chronological source-ID list is divided into three contiguous blocks using
`numpy.array_split`, before examining visibility, RGB or energies. Every fold
needs at least four training and two holdout observations, original support,
nonzero training background excitation and a converged physical solver. Counts
are not effective independent sample counts. There is no per-pixel resplitting.
Resource limits are 63 sources and 4096 screen/canonical pixels.

Each training partition independently fits physical opaque and continuous
premultiplied-color/alpha profiles with the original full SPD channel metric.
The null is exactly P=0, alpha=0. Heldout residual SSE is evaluated in original
corrected source equations, without clipping. The fixed comparison margin is
0.05 times summed held-block marginal energy plus float64 roundoff. This is a
declared diagnostic scale, not confidence. All three must prefer null or the
art family to receive that overall label; mixed signs remain disagreement.

The art-family score is the better of the opaque and continuous scores ON each
holdout block. It is therefore an optimistic union of two hypotheses, not
validation of a single preselected model; separate model votes are retained.
Full-input source-cap eligibility is separately recorded against the stored
independent baseline, original endpoint allowance and arithmetic allowance.
No CV result overrides those caps or changes support, original images or art.

## Results

Eight tests pass. Direct heldout scores agree with independently accumulated
original corrected RGB equations. Changing a heldout block does not change
that fold's training parameters. Strong opaque art, an isolated one-pixel ink
sample and alpha=0.35 retain all-fold art evidence; clean transparent samples
tie and remain inconclusive. Missing visibility or training excitation abstains.

The fixed seed 20260907, 64 transparent pixels, 12 sources, 1.7-code independent
common-channel perturbation and three-code background span yield:

| Classification | Pixels |
| --- | ---: |
| Null better in all folds | 6 |
| Art family better in all folds | 4 |
| Fold disagreement | 30 |
| Inconclusive | 24 |
| Insufficient evidence | 0 |

Thus even the independent-noise control does not reliably veto false artwork.
No seed, fold, threshold or prior strength was tuned to improve those counts.

An explicit persistent-nuisance counterexample has background
[100,140,80] + 1.5*t and constant observed RGB [110,150,90]. Every fold's fitted
opaque/continuous profile has zero heldout SSE; null SSE is 1477.2149, 1201.1157
and 953.5785. The same RGB can be transparent artwork with persistent residual
or opaque artwork with zero residual. All folds favor art, but their novel
background predictions differ by 120 codes. The original null source cap also
rejects null here. Temporal blocking does not resolve that physical ambiguity.

A second weak, unrepresented partial-palette interpretation differs by less
than two source codes from its transparent interpretation, but by more than
15 codes in a new background context. Fold votes are [art, null, null], so the
control explicitly disagrees; its folds do not represent the new background.

## Assessment

At least six eligible observations distributed across all three global blocks
are necessary under the defaults, and training background variation is also
necessary. Native entrance/occlusion windows with 12-23 observations can still
fail this coverage requirement. More importantly, useful temporal nuisance
decorrelation and representative heldout background contexts are substantive
assumptions, not established by counts or contiguous partitions.

Do not promote this as a native null selector. It is useful as a disagreement
diagnostic, but the persistent-nuisance and unseen-context counterexamples
survive. Native local-color/metric trials remain separate and unchanged.

## Reproduce

`OPENBLAS_NUM_THREADS=1 ./py -m unittest eval.test_v12_blocked_art_control -v`

Frozen new-file SHA256 values:

- Probe: f2ef2410df8ac7d452b5e278a56907557c7c24120a0a195cd2f89aa47bd7634d
- Tests: c988e695036afa005b5d581230fa6f48d8f376aec30f06054ef564591d026ebc

Existing conditioned, covariance and occupancy producers were read/reused but
not edited. No native outputs or older experiments were modified.
