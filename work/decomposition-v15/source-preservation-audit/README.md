# V15 Source-Only Preservation Audit

This audit reads the frozen per-case artifacts in
`../unchanged-policy-suite-v1`. It does not construct a fixture, read target
artwork, score output quality, change a drawing, or select a policy from results.
The audit design and script hash are bound in `design-frozen.json`; per-case
results are under `cases/<case>/report.json`. The top `report.json` is complete:
all six cases passed, with 456 distinct per-case artifact bindings checked before
and after their audits. The original and archived suite producers also match.

## Results

| Case | Changed texels | Replayed changed source caps | Exact member keys | Corrected source equations |
| --- | ---: | ---: | ---: | ---: |
| platform-clean | 0 | 0 | 0 | 0 |
| platform-grain | 8 | 8 | 168 | 3745 |
| desk-clean | 0 | 0 | 0 | 0 |
| desk-grain | 0 | 0 | 21 | 484 |
| coast-clean | 0 | 0 | 0 | 0 |
| coast-grain | 0 | 0 | 8 | 192 |

The eight platform changes are five in drawing a and three in drawing b. All
eight pass the original effective source cap. The smallest slack is
`0.0005302988479397586`; maximum cap replay discrepancy is
`1.0325074129013956e-14`, and maximum source-gain replay discrepancy is
`9.103828801926284e-15`. There are no source-cap failures. All protected arrays
and states pass the checks below. These counts describe the null-stage update
relative to each scene's incoming policy result, not recovery quality.

Final report SHA256:
`2602089284ad89f01d9fc14647d57552820cecaa30b7e41327f09335d2fdf926`.
Audit producer SHA256:
`7226263c98a78e2880f841a5c3f391f46763bf4cbca6c76a5ac3330fb13378c4`.

## Checks

- Every case uses the same frozen pipeline settings and, where applicable, null
  settings. All 49 source fingerprints agree across its pipeline, source,
  candidate, and null-stage manifests. Imported artifacts must belong to that
  case, and the pipeline must declare no previous-scene imports.
- Premultiplied color and alpha changes are measured from actual array bytes.
  Supported flags, observation counts, and information ratios remain byte-exact.
  Incoming state 3, exact alpha zero, and unsupported pixels cannot change;
  their state bytes are also preserved. Clean bypasses preserve all five arrays
  and all incoming diagnostic arrays.
- Every archived class member reproduces its full source-ID, donor,
  availability, and normalized integer-path key from original-fit sampling logs
  and the frozen conditioning model. Its corrected source sequence must equal
  its original sequence minus its own model prediction exactly.
- Every changed member has at least 128 control paths in each alternating group.
  Its cap is independently replayed with that member's own background sequence
  and group 0 only. Group 1 is not used to choose or increase the cap. Its actual
  corrected source gain is checked against the unchanged effective source cap.
- Nonempty updates replay the existing graph-preservation audit, including
  original domains, unaries, pair scales, and direct graph energies. Bound
  artifacts are hashed before and after each case; original and archived suite
  producer hashes are checked at final completion.

## Separate Source Provenance Check

For platform, desk, and coast, all 49 grain-case source hashes were also compared
with the earlier, independently exported source-inspection manifest at
`../scene-source-inspection/report.json`. All matched. This check uses only
existing fingerprints, not regenerated pixels or oracle artwork. Its exact
bindings are recorded separately in `source-inspection-binding.json`.

## Limits

An unchanged/no-update branch does not replay graph energies. Diagnostic profile
replay uses the established physical block solver, not a second independent
optimizer. Original visibility is not regenerated; original-fit sampling logs,
class membership, and model/source bindings are checked instead. The phrase
`no_new_fit_or_drawing_update` in case reports means no new candidate fitting or
policy update: diagnostic physical-profile solves are deliberately performed.

Passing this audit establishes source-policy and byte-preservation consistency,
not artifact-free recovery. An empirical source-cost allowance remains a prior;
it can still admit incorrect transparency for weak or camouflaged artwork.

The first live watcher read the desk-grain marker while the producer was still
writing its 215 MB JSON, raising a JSON decode error. That failed attempt and
the stable-marker check are preserved in `watcher-race.json`. After the root
suite exited successfully and closed all files, the byte-unchanged checker ran
again and passed all six cases (session 77328, exit 0). No fitting or policy
files were altered. A future producer should publish manifests atomically;
marker existence alone does not prove publication is complete.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 ./py work/decomposition-v15/source-preservation-audit/audit.py
```

Run after the suite process has closed its files. Do not modify the bound script
or suite producers during a run. The script maps
stored NPZ model arrays read-only to avoid loading the full prediction tensor.
