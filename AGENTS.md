# Result Files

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
Continue the native `test/` workflow with actual `work/shots` footage.
