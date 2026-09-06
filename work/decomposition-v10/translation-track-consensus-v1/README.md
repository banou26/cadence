# First observed translation-cohort run

This is a source-only geometric experiment on all49 native clean/grain HD
observations. It consumes frozen registration correspondences, their audited
cached feature identities, and unchanged full-pool replay/alias validation.
No source images, alpha masks, drawing IDs, target transforms, camera anchors
or fixture truth enter track construction or fitting. Both cases were frozen
before post-hoc fixture evaluation.

Only supported identity/translation representatives are eligible. Similarities
remain recorded, not approximated. Actual correspondence maps form atomic
descriptor tracks; a component containing multiple cached feature IDs in one
observation is excluded as conflicted. Temporal co-motion requires at least two
shared times, compatibility over every shared time, and complete-link grouping.
Connected hypothesis components alone never become semantic layers.

The fit jointly estimates canonical feature positions and observed frame
translations, with one explicit coordinate gauge per connected cohort. Each
cached observation is counted once irrespective of repeated baseline links.
No velocity prior or missing-frame interpolation is applied. Stationary tracks
are not labeled artwork or grain; authorship remains unknown.

| Source-only result | Clean | Grain |
| --- | ---: | ---: |
| Atomic descriptor tracks |2444|7771|
| Conflicted tracks excluded |2|53|
| Temporally eligible tracks |1883|3364|
| Examined co-motion relations |405537|487060|
| Complete-link cohorts |149|591|
| Cohorts eligible for fitting |43|117|
| Certified observed anchors |21|9|

The small final count exposes a numerical stopping issue, not simply missing
motion evidence. The largest clean326-track cohort contains all49 frames with
maximum fit residual0.684 analysis/native pixels. However sparse least_squares
stops on cost tolerance at gradient5.8e-5, above the declared1e-6 certification
gate. Its anchors correctly remain unsupported. Solver success alone is not
used as a geometry certificate.

A new revision tightens only the same-objective sparse inner solve and disables
cost/step stopping in favor of the original gradient criterion. This artifact,
its producer copies, witnesses, relations and original failed numerical claims
remain unchanged. It is not a rendered result or pixel-perfect acceptance.
