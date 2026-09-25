# Cadence rewrite

The owner reset this repository for a fresh TypeScript implementation on
2026-09-22. Work in `src/`. Keep the starter small and let the owner define the
new pipeline. Do not restore the old Python application or research framework
unless asked.

`test/reference/layer-extraction/` contains historical source for reading. It is
excluded from typechecking and is not a runnable test suite. The root README
documents recovery of the complete old implementation.

Use the published `@banou/opencv-wasm` package and named imports. Run
`npm run typecheck` after changing active TypeScript. Add tests for new behavior
when there is behavior to test; the empty starter has no test suite.

## Existing result files

The owner wants a small number of reusable, purpose-based subdirectories under
`test/out/layers-market-pan/`. Latest instruction supersedes the former flat
output rule. Do not write new result files directly into that parent directory.

- `original/`: source-shot videos.
- `aligned/`: current candidate layers, manifests, comparison videos and sheets.
- `diagnostics/`: experimental images, controls, and diagnostic reports.

- Leave existing output directories and results where they are. Do not move,
  archive, delete, or consolidate them unless explicitly asked.
- Reuse these three directories. Do not add run, version, timestamp, hidden, or
  per-experiment directories. Different experiments use different filenames
  inside `diagnostics/`, not more folders.
- Keep unrelated files when rerunning a producer. Never reset the whole output
  directory just to refresh its generated files.
- Link current files in these stable subdirectories.
- Older flat-output and fresh-run-directory notes are superseded by this rule.

Temporary directories used by isolated unit tests are not published results.
The old native `test/` workflow has been retired. Preserve `work/`, `test/out/`
and `probes/out/` as local assets; do not interpret the source reset as a request
to delete footage or existing results.
