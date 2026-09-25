# Layer extraction references

These 14 files are unchanged copies from Cadence commit
`42f7e37bcd35bfa1651e6f3401ae0ef1fe1c9986`. Their original paths were
`test/<filename>`. They preserve the core experiment for reading and selective
reuse while the new implementation is written in `src/`.

## Reading order

| Files in `python/` and `typescript/` | What to look for |
| --- | --- |
| `reconstruct.py` / `reconstruct.ts` | Estimate a translating camera path, align observations onto a common plate, measure agreement and coverage |
| `extract.py` / `extract.ts` | Find contested plate regions, gather foreground evidence, group held drawings and write layer manifests |
| `plate_alpha.py` / `plate_alpha.ts` | Keep unobserved plate pixels distinct from background and composite with premultiplied alpha |
| `layer_files.py` / `layer_files.ts` | Locate drawing RGB/alpha files and describe the stored layers |
| `playground.py` / `playground.ts` | Smaller motion-matching and reconstruction experiments; also supplies helpers used by the TypeScript port |
| `result_paths.py` / `result_paths.ts` | Historical output placement rules |

The TypeScript folder also includes `wasm.ts` (OpenCV and raster adapters) and
`numpy.ts` (numeric NPY/NPZ interchange). The Python and TypeScript versions have
different supporting implementations; they are not byte-identical algorithms.

## Scope and limitations

The experiment assumes that a substantial part of a shot can be explained by a
translating background plate. It refuses some shots rather than explaining them
with arbitrarily large foreground layers. It is not a general segmentation
solution: foreground masks can carry scenery, outlines can acquire halos, and
some pixels are never observed without an occluder.

A low reconstruction error does not prove that a pixel belongs to the correct
layer. Check actual images and scene ownership, keep unknown coverage explicit,
and distinguish camera motion from changes to held drawings when reusing ideas.

These snapshots are excluded from the active TypeScript project. They retain
their original paths, commands and imports, including the old `@banou/opencv`
package name and Python dependencies. Moving them here changes their relative
data paths. Do not treat them as runnable commands in the reset checkout or as
code that has been validated with the current dependencies.

For runnable historical source, recover the complete old tree as described in
the [root README](../../../README.md#previous-implementation). The archive also
contains the omitted comparison tools, scoring scripts, tests, Python lockfile
and detailed notes in `test/TYPESCRIPT.md`. Those notes describe past runs, not
validation of the new rewrite.
