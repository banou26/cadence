# V24: Singleton Exact Clean Contexts

This follow-up is implemented after V23's native and independent all-map/reel
reviews passed. Its actual-input metadata loader, fit-only freeze and complete
original-source preflight passed. After an overnight pause, the owner resumed
on 2026-09-12. The full native audit passed all twelve cases and 72 exports in
981.816 seconds. Root session 85230 exited zero and was reaped, recorded in
`work/regression/v24-diagnostics/native-session.json`. Independent map/reel and
complete all-72 export reviews also passed. V24 was accepted and is now
superseded by the reviewed V25 extension; see `RESEARCH_V25.md`.
No V23 bound producers or archived results are modified.

## Rule

The unchanged V21 source bucket tables retain exact float32 background/image
contexts even when only one original observed them. With separately supplied
clean provenance, drawing identity, integer pixel footprint and visibility, an
identical background determines the same observed composite without determining
opacity. A second identical observation is not needed for that deterministic
copy, although neither one nor two observations prove those supplied assumptions.

`cadence/singleton_context_overlay.py` opts into every consistent bucket with at
least one original. It preserves the archived two-view policy and all evidence.
It copies source float32 bits directly after accepted restoration, only where
the output is still unsupported. No residual is added, no color is averaged,
and no opacity or transparency is inferred. Different/novel backgrounds,
inconsistent repeated samples and grain/unconfirmed input remain unavailable.

The original source-only census found 62 singleton canonical texels, not 62
guaranteed output gains. V23 may already cover some corresponding output. No
coordinate or scene is selected using that census or a native error map.

## Native Contract

The prospective protocol is
[singleton_context_trial_protocol.md](probes/singleton_context_trial_protocol.md).
The runner binds accepted V23 source, native and independent review closures,
then freezes all twelve unchanged source-table references and the uniform query
policy. There is no source refit or replacement of canonical coefficient files.

The new auditor explicitly reproduces V16 drawing/context restoration, V21
bucket fills and V23 null-prior fills. V21 and V23 full-frame RGB/support,
source/art/geometry hashes and error maps are checked before the respective
extra stage. The final context copy must preserve every old supported pixel,
all other output, every source anchor, canonical arrays and all grain output.

All twelve native cases and 72 exports must finish even on regression. Keep
the permanent-baseline and accepted-V23 gates unchanged. Additionally, any
nonzero error in newly filled clean pixels fails the separate context exactness
check, even below the ordinary four-code threshold. An independent full-map
review must agree before promotion.

## Controls And Limits

The helper has 17 focused controls. The nine native-adapter, 14 new runner and
14 inherited audit controls also pass: 54 tests in 0.699 seconds. Independent
read-only runner/auditor review found no launch blocker. The full unit suite
passed 2,068 tests in 75.817 seconds before the trial. The resumed full suite
passes 2,158 tests in 79.891 seconds. Source, native and independent results are
reported separately below; unit tests alone do not establish native quality.

Incorrect clean, artwork, visibility or arithmetic assumptions can make even a
bit-exact source-context lookup wrong. Tests retain those counterexamples.
Inherited V23 camouflage risk remains. This cannot fix the existing grain
artifacts or novel-background ambiguity, and is not automatic anime decomposition.

## Actual Input Preflight And Freeze

The guarded metadata-only check completed in 159.527 seconds, exit zero, at
`work/regression/v24-diagnostics/accepted-metadata-preflight-v1`. It validates
all twelve accepted cases and candidate metadata, six clean declarations and
every complete 49-source roster, with 6,471 source-suite bindings and 8,055
accepted native/independent bindings rechecked. No source image, candidate or
native output was generated. Report SHA256:
`94019b33f1415adb19bdb66da7a33b9ec7881538be64ddb8a85ec01e9f1a224c`.

The reviewed fit-only freeze completed in 156.848 seconds, exit zero, with
520 bound producers and all twelve candidate metadata records. Command:

```sh
OPENBLAS_NUM_THREADS=1 ./py -m probes.run_singleton_context_regression \
  --out work/regression/runs/v24-singleton-context-v1 --workers 3 --fit-only
```

All-fits marker SHA256:
`1defd07a69bdd6830d9a7810b7c3b403d1980ed6563958f5b855d7247f840adb`.
Design SHA256:
`eadc58d2a178e215d22ca41be8740c4b8aed3a9597573272faa08a99a33f06e2`.

The separately reviewed work-only source preflight at
`work/regression/v24-diagnostics/preflight_source_stages.py` completed all twelve
cases in 373.018 seconds, exit zero and reaped. It replayed 588 originals seven
times each (4,116 calls) through the three inherited source stages, forbidding
composition, restoration and context queries. All 8,598 bindings were rechecked.
Its SHA256 is
`13cbd5568a0b387e4e139354954805660118d9788bc9cb569bee3e3bb0ddf0e2`.
Output is `work/regression/v24-diagnostics/source-stage-preflight-v1`. Its
command, tool handle and PID are saved in the sibling
`source-stage-preflight-v1-session.json`; no preflight job remains active.
Report SHA256:
`8553ce96d342c2cae5c2427a30c807129abbd2a01bbdbe55a806eaecc3cf4112`.
The pre-worker marker was recorded before outcomes and remained unchanged:
`1c8feab1d3fe81b70b52b1f1d92c015e170aeedbc7c3f2d642055df862ab4803`.
There are 62 stored singleton canonical rows, not guaranteed new output support.
Native rendering completed from this unchanged freeze. Commands are in
[PAUSE_2026-09-12.md](PAUSE_2026-09-12.md).

The new `probes/review_singleton_context_pack.py` is ready for post-native
independent review. Its nine tests pass; root reviewed it and reran them.
It additionally separates source-anchor support gains from intermediate-frame
gains, rather than describing all added support as a motion improvement.

## Complete Native Result

Output: `work/regression/runs/v24-singleton-context-v1/review`.
All ordinary gates and the strict exact-zero addition gate pass. Report SHA256:
`3ec53e7967c552c37d1be93fce7c5134e6c956561977b8797f8c3d1337de6c14`.

| Scene | Added Clean Occurrences | At Original Anchors | Intermediate | Clean Unknowns |
| --- | ---: | ---: | ---: | ---: |
| Coast | 0 | 0 | 0 | 6,464 |
| Courtyard lift | 119 | 20 | 99 | 97 |
| Desk | 0 | 0 | 0 | 7 |
| Entry | 0 | 0 | 0 | 0 |
| Forest scout | 0 | 0 | 0 | 0 |
| Platform | 2 | 2 | 0 | 23,969 |
| Total | 121 | 22 | 99 | 30,537 |

Every added occurrence has exactly zero error. All existing supported output,
canonical arrays and source anchors remain unchanged. Grain is unchanged at
2,083 bad occurrences and 30,987,066 unknowns. Neither these remaining issues
nor the conditional V23 prior are fixed by this small contextual extension.

The separate prospective all-72 export checker is frozen at
`work/regression/v24-diagnostics/export-verifier-policy-v1`. It independently
enumerates and decodes every role and timestamp, complementing map review;
it does not recompute float32 RGB or prove perceptual quality.

Independent review completed in 188.726 seconds, session 28961 exit zero and
reaped: 10,176 bindings, 1,452 maps, 144 canonical arrays and both current reels.
It independently confirms all 121 zero-error additions and their 22/99
anchor/intermediate split. Report:
`work/regression/v24-diagnostics/independent-v1/report.json`.
SHA256: `5d4b841528d914455ab208f95767d907c012ba77bad1144296c68114bd7910c4`.

The separate export checker decoded all 72 videos and 6,984 frames, verifying
every role, dimension and exact rational presentation timestamp. It completed
in 53.954 seconds, session 59221 exit zero and reaped. Report:
`work/regression/v24-diagnostics/all-exports-v1/report.json`.
SHA256: `f0f0b7595bb8b3deb59e4301629b244a1322ffc6eebf1300f58f7d39444cc56b`.

Current-only clean and grain reels are under this run's `reels/`, each 726
frames at 60 Hz, 12.1 seconds. Their report SHA256 is
`206bc33a60fe49b03f4b5f9b0e22d5e5d4d423cc7a584d1d6f20ccda85174de6`.
Both were checked against the current individual preview frames. Preview YUV420
encoding remains lossy; source preservation checks operate before that encode.

## Separate Constant-Paint Study

`cadence/clean_opaque_components.py` and its 21 passing controls explore a
different, unintegrated clean material-continuity prior. Constant original RGB
can propagate through repeatedly jointly visible equal-color neighbors only
from accepted exact-alpha-one seeds with matching premultiplied color. Other
supported states, different paint, unseen pixels and unseeded components block
it. The complete source collection now exists; no native trial or quality
outcome exists for this separate method yet.

This does not prove opacity: adjacent transparent or fractional same-color
artwork can satisfy all original equalities and be falsely painted at a new
background. Explicit controls preserve 64-code and 32-code failures. It changes
no V24 input or behavior. The separate full source collector and its 12 controls
passed independent review; all 33 helper/collector controls pass. Its guarded
metadata-only preflight checked twelve cases, 588 source entries, six clean
declarations and 6,471 bindings, without generating observations. The subsequent
all-twelve collection completed in 378.059 seconds and passed independent
closure checks: 75,085 canonical proposals (coast 5,313, desk 2, platform 69,770;
all other cases zero). These are not output gains. The separate overlay helper
and prospective protocol preserve accepted V24 output; no new native trial has
launched. This is not a license to alter the frozen V24 trial.
