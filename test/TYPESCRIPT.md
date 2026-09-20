# Cadence experiments with OpenCV WASM

The core `test/` extraction and review workflow now runs in TypeScript on Node,
using `@banou/opencv` and its OpenCV 5 CPU WebAssembly engine. It has been run on
real 16-bit footage and compared with the original Python implementation.

This is a migration of the core workflow, not the whole Cadence repository.
At the 2026-09-21 checkpoint, 14 of the 73 original implementation scripts in
`test/` have TypeScript equivalents. The directory also contains 57 original
Python test modules. The remaining research pipelines, `cadence/`, `tools/`,
`eval/`, and model-based Python experiments have not been converted.

## Setup

Use Node 22 or newer. This checkout uses the sibling development build at
`../opencv-js`, whose private repository is `banou26/opencv-wasm`. Build that
package first, including the native binary on a clean checkout:

```sh
cd ../opencv-js
npm ci
npm run build
cd ../cadence
npm ci
npm test
```

When the native build already exists, `npm run build:js` is sufficient for changes
to its TypeScript helpers. Cadence currently uses a `file:../opencv-js`
dependency. For a standalone checkout, install a tarball produced with `npm pack`
in the library repository and update that dependency deliberately.

FFmpeg and ffprobe must be on PATH for comparison videos and their integration
test. Python, NumPy and SciPy are only needed for the optional reference commands
below. The normal TypeScript workflow and `npm test` do not invoke Python.

## Run the workflow

Run these commands from the Cadence root. They use existing source footage under
`work/shots` and the three stable output folders specified in `AGENTS.md`.

```sh
# Five real frame triples from the playground experiment.
npm run play

# Complete 117-frame market-pan extraction.
npm run extract -- work/shots/market-pan --out test/out/layers-market-pan/aligned

# Alpha-aware recomposition without rebuilding an independent reference.
npm run score -- test/out/layers-market-pan/aligned/wasm-layers.json --recomposition-only --out test/out/layers-market-pan/diagnostics

# Complete reference-based scorer, including four settling passes on a cache miss.
npm run score -- test/out/layers-market-pan/aligned/wasm-layers.json --out test/out/layers-market-pan/diagnostics

npm run sheets -- test/out/layers-market-pan/aligned/wasm-layers.json --out test/out/layers-market-pan/diagnostics

npm run support -- --shot work/shots/market-pan --layers test/out/layers-market-pan/aligned/wasm-layers.json --out test/out/layers-market-pan/diagnostics

# Compare the existing candidate with the freshly extracted WASM candidate.
npm run compare -- --shot work/shots/market-pan --before test/out/layers-market-pan/aligned/layers.json --after test/out/layers-market-pan/aligned/wasm-layers.json --allow-artwork-changes --out test/out/layers-market-pan/diagnostics

# A short real-footage check of the experimental two-plane solver.
npm run planes -- work/shots/cart-parallax --max-frames 4

# Rerun extraction in an owned temporary directory and check every saved result.
npm run benchmark:wasm
```

WASM outputs use a `wasm-` prefix. Existing candidate files are preserved. The
benchmark checks decoded image bytes, the manifest and numeric evidence arrays;
it removes its own temporary directory when finished. The scorer's cache identity
includes decoded source pixels, frame order, dimensions, element types, shot and
algorithm revision, so changing pixels without changing image dimensions causes
a rebuild.

## Modules available in TypeScript

| Module | Working scope |
| --- | --- |
| [playground.ts](playground.ts) | Translation matching and reconstruction of frame triples |
| [reconstruct.ts](reconstruct.ts) | Camera paths, temporal plate construction, refinement, coverage and region helpers |
| [extract.ts](extract.ts) | Full background/foreground extraction and held-drawing manifests |
| [plate_alpha.ts](plate_alpha.ts) | Observed-data alpha, premultiplied sampling and state compositing |
| [score.ts](score.ts) | Recomposition, unknown-pixel counts and independent reference controls |
| [compare_layers.ts](compare_layers.ts) | Comparison metrics, display images, H.264 video and frame-clock verification |
| [support_diagnostic.ts](support_diagnostic.ts) | Geometry/support/error populations and selected numeric snapshots |
| [sheets.ts](sheets.ts) | Alpha-correct background and drawing contact sheets |
| [planes.ts](planes.ts) | Experimental two-plane motion, assignment and reconstruction |
| [source_phase_render.ts](source_phase_render.ts) | Source-phase resampling with the original ten regression cases |
| [hold_boundaries.ts](hold_boundaries.ts) | Conservative baseline identity and held-drawing boundaries |
| [state_geometry.ts](state_geometry.ts) | Integer fitting, single-source silhouette pooling and explicit geometry refusals |
| [layer_files.ts](layer_files.ts) | Typed manifests and validated state paths |
| [result_paths.ts](result_paths.ts) | Stable result-folder routing |

[wasm.ts](wasm.ts) supplies typed raster operations, [numpy.ts](numpy.ts) reads and
writes numeric NPY/NPZ files, and [io.ts](io.ts) binds review inputs and outputs to
their exact file hashes. These are supporting TypeScript modules without direct
Python peers. The comparison port covers the workflow above; it does not expose
every diagnostic option in the larger Python comparison script.

The scripts currently use Node filesystem APIs. Although OpenCV itself also runs
in a browser, this is not a browser application or a browser-compatible packaging
of the entire Cadence pipeline. Video encoding still uses external FFmpeg.

## Measured results

The full extraction used all **117 frames at 1920 × 1080**, retaining 16-bit image
data. Both native Python and WASM produced **four layers and 78 held drawings**,
with per-layer state counts **48, 2, 25, 3** and a **3682 × 1081** plate.

| Measurement | Result |
| --- | ---: |
| Largest difference in raw camera translations | 0.0006154 px |
| Largest difference after rounding manifest translations | 0.01 px |
| Foreground RGB mismatches in shared opaque support | 0 of 4,397,049 pixels |
| Foreground alpha disagreement across stored drawings | 5,264 pixels |
| Native extraction median recomposition error | 1.623783 codes |
| WASM extraction median recomposition error | 1.624603 codes |
| Native / WASM worst frame median error | 1.914055 / 1.914108 codes |
| Native / WASM unobserved frame pixels | 193,325 / 193,308 |

RGB error uses the maximum channel error in the 0..255 code range, only where
opacity equals one. The median excludes a 40-pixel frame border. Unknown pixels
are reported independently and are never assigned an artificial zero error.
Foreground comparison aligns drawing crop origins before comparing their support;
three states have different crop bounds, shifting nine placements by one pixel.

This is close numeric agreement, not identical output or an artifact-free
reconstruction. Subpixel floating-point differences cross mask thresholds. The
native and WASM plates and some masks differ. Shared foreground colours remain
identical, but that alone does not establish semantic segmentation quality.

On the same saved WASM candidate, Python and TypeScript scorers differed by at
most **0.00000763 codes** in per-frame medians. Four strict `error > 10` counts
differed by one pixel; other recorded populations matched. This separates scorer
roundoff from differences introduced during extraction.

The full scorer also completed all four independent reference-settling passes.
Its candidate results include leak 0.0869, blind share 0.01897 and missed share
0.0215. These are the existing experimental judge's diagnostics, not a new claim
that the candidate is free of visual defects. Passing the same saved reference to
the unchanged Python scorer produced identical summary metrics and all three
control summaries.

The five playground triples ran without interior holes. A separate four-frame
`cart-parallax` experiment ran all three two-plane passes: WASM median error
0.824568 codes versus Python 0.824250. The two-plane method remains experimental.

## Performance

| Complete market-pan extraction | Wall-clock seconds |
| --- | ---: |
| First TypeScript/WASM run | 1,210.1 |
| Optimized TypeScript/WASM rerun | 372.7 |
| Native Python reference rerun | 215.6 |

The optimized run was about 3.25 times faster than the first WASM run, with
**identical decoded PNGs, manifest and NPZ evidence arrays**. It was still about
1.73 times the native extraction time. These are individual measurements on this
machine with other validation jobs running concurrently, not a controlled CPU
benchmark. Source decoding and large JavaScript arrays also consume memory beyond
the native WASM heap.

Changes included typed-array bulk upload, direct pixel copies instead of identity
callbacks, and median selection without sorting every temporal sample set. The
library's isolated 1080p float32 upload measurement improved by about 24 times;
that is an upload measurement, not a whole-pipeline speed claim.

The migration also fixed strided-matrix copying, empty-matrix handling, support
population aggregation, and borrowed WASM views being detached during matrix
allocation. Regression checks cover these failures.

## Verification and artifacts

- `npm test`: strict TypeScript checking and **50 passing runtime tests**, including
  frozen Python numeric fixtures, phase rendering, hold boundaries, alpha
  semantics, fitted geometry, path handling, and a real FFmpeg/ffprobe integration.
- The unchanged original Python suite passed **502 tests**. These have not all
  been translated into the 50 TypeScript checks.
- The OpenCV package passed type checking, **14 Node tests and 9 Chromium tests**.
- Full footage runs exercised extraction, scoring, support diagnostics, video,
  contact sheets, playground and the short two-plane experiment.

Useful output files:

- [WASM manifest](out/layers-market-pan/aligned/wasm-layers.json)
- [Comparison video](out/layers-market-pan/diagnostics/wasm-comparison.mp4)
- [Full score](out/layers-market-pan/diagnostics/wasm-scores.json)
- [Independent Python comparison](out/layers-market-pan/diagnostics/wasm-python-parity.json)
- [Python full scorer on the same reference](out/layers-market-pan/diagnostics/python-full-score-reference.json)
- [Extraction timing and exact rerun checks](out/layers-market-pan/diagnostics/wasm-extraction-benchmark.json)
- [Detailed mask, plate and evidence differences](out/layers-market-pan/diagnostics/wasm-extraction-parity.json)
- [Contact-sheet report](out/layers-market-pan/diagnostics/wasm-sheets-report.json)
- [Support report for the pre-existing candidate](out/layers-market-pan/diagnostics/wasm-support-report.json)

To regenerate Python evidence explicitly:

```sh
npm run fixtures:python
npm run test:python-native
OPENBLAS_NUM_THREADS=1 ./py test/extraction_reference.py
npm run verify:python
OPENBLAS_NUM_THREADS=1 ./py test/verify_extraction.py --full-score
```

`verify:python` consumes the saved native and WASM extractions and
`wasm-extraction-recomposition-scores.json`, the retained recomposition report from
this checkpoint. If regenerating that report, copy the new `wasm-scores.json` to
that filename after the recomposition-only command. `--full-score` passes the same
saved reference to the unchanged Python scorer, isolating scorer behavior from
reference-construction differences. Python artifacts are optional migration
oracles, not runtime dependencies of the TypeScript implementation.

## Remaining migration

The 59 remaining implementation scripts include the `source_*` and `review_*`
research families, background recovery and guarding, state geometry, mask repair,
and model-based foreground experiments. Their original Python implementations and
tests remain available. Some use PyTorch or separate model packages; exposing
OpenCV DNN alone does not replace those model runtimes or guarantee that their
weights can be converted successfully.

The next migration work should retain their established source-evidence and
ownership checks and add independent numeric fixtures before changing the
default execution path. The core workflow above is ready for further real-footage
testing; whole-repository TypeScript parity is still unfinished.
