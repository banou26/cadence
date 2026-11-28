# cadence web

The browser engine of cadence (24 fps anime to 60 fps) in WebGPU and WebCodecs, held to the Python reference in `../src` by golden cases the reference writes. `../DESIGN.md` is the contract.

`npm ci --ignore-scripts`, then `npm test` (node only) and `npm run check`.

`npm run test:gpu` runs the GPU tests in real Chrome inside a nested headless compositor (`rig/run.sh`): no window, no sound. It needs `CADENCE_OUT` (results, profiles, logs), and reads `CADENCE_GOLDEN` (the golden arrays) and `CADENCE_HOLD` (files whose presence forbids a run, `:` between). Chrome runs as a viewer's, without WebGPU developer features, unless `CADENCE_DEVELOPER=1`.

Golden arrays are not in git: `tools/golden.py` (the scout's) and `tools/record.py` (the render's records and moved shots) write them from the reference into `$CADENCE_GOLDEN`; the node tests that need them are skipped without it. `NOTES.md` holds what was measured.
