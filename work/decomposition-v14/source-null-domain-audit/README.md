# Source-Only Null-Domain Audit

No blocking implementation or orchestration issue found in the frozen v14
empirical-null trial. This review did not read target alpha, target RGB, video
quality results or oracle classifications. No producer or candidate was edited.

## Verified Results

- All 124 classes / 2,314 members remain accounted for. The 47 insufficient
  classes have no profiles and no changed pixels.
- All 77 eligible classes / 1,828 member profiles were independently replayed
  one member at a time, using that member's own B. Maximum group-0 cap discrepancy:
  `1.6431300764452317e-14` in original W-weighted code SSE.
- Group-1 maxima differed by at most `9.71445146547012e-15`; all exceedance
  counts matched. Group 1 did not tune caps: 710 of 1,828 members have validation
  maxima above their retained training cap, by as much as `0.1745613110`.
- All 1,051 emitted null changes were checked: 663 in drawing a and 388 in b.
  Every direct source-cost gain respects its own effective cap plus the original
  arithmetic allowance. Minimum slack: `0.00018794319058251796`.
- Original source gain replay discrepancy was at most `1.2878587085651816e-14`.
  Reported null-source cost sums agree with direct B/I evaluation. The reported
  archived previous-cost sum differs from evaluating emitted float32 incoming
  P/alpha by only `9.27e-8` for a and `1.35e-8` for b, consistent with its stated
  archived-cost scope.
- Changed masks equal actual P/alpha changes. Both arrays become zero together.
  State 3, original transparency, unsupported pixels and insufficient members
  are preserved. Support, source counts and information arrays are unchanged.
  Clean arrays and all pre-existing clean diagnostics are unchanged.
- 721 original input, producer, profile and candidate bindings were verified
  before/after the audit. No process remains running.

## Code Review

`cadence/null_profile_envelope.py:66` explicitly indexes each member/background
and control path separately, then evaluates the physical source residual
directly. Lines 103-108 select group-0 maxima and only describe group 1.

`probes/probe_v14_null_domain.py:71` supplies each member's separate B to the
profile fitter; query I only replays already-archived source costs. Lines
187-191 pass caps, availability and census membership to the graph; validation
statistics are attached afterward, not fed to the graph. Both cases are frozen
before the optional export at lines 234-236.

`cadence/null_domain_graph.py` retains the old raw cap as a minimum, protects
the declared states, compares controlled original/expanded cuts, and emits only
attributable null changes that pass the source-cost cap. The partial emitted
update is not misrepresented as the optimum of the complete graph.

## Limits

This is a source-orchestration/cost audit, not evidence that erased pixels are
truly background. Weak or camouflaged art can be nuisance-compatible. Group-1
exceedances demonstrate that the observed maximum is not a general tail bound.
The controls still assume exterior-to-covered nuisance transport and use supplied
B, geometry and visibility. The current candidate is an inherited conditional
input, not a new automatic decomposition.

The independent member-at-a-time wrapper and direct RGB checks share the
pre-existing exact block solver with the producer. This is not a second optimizer
proof or a new numerical-method claim.

## Reproducer

```bash
OPENBLAS_NUM_THREADS=1 ./py work/decomposition-v14/source-null-domain-audit/audit.py
```

`audit.py` writes only this separate audit's report. `report.json` preserves
all checked bindings and numerical findings. This README is post-run review
documentation, not a candidate-selection input.
