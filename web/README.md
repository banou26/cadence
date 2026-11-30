# cadence web

The browser engine of cadence (24 fps anime to 60 fps) in WebGPU and WebCodecs, held to the Python reference in `../src` by golden cases the reference writes. `../DESIGN.md` is the contract.

`npm ci --ignore-scripts`, then `npm test` (node only) and `npm run check`.

`npm run test:gpu` runs the GPU tests in real Chrome inside a nested headless compositor (`rig/run.sh`): no window, no sound. It needs `CADENCE_OUT` (results, profiles, logs), and reads `CADENCE_GOLDEN` (the golden arrays) and `CADENCE_HOLD` (files whose presence forbids a run, `:` between). Chrome runs as a viewer's, without WebGPU developer features, unless `CADENCE_DEVELOPER=1`.

Golden arrays are not in git: `tools/golden.py` (the scout's) and `tools/record.py` (the render's records and moved shots) write them from the reference into `$CADENCE_GOLDEN`; the node tests that need them are skipped without it. `NOTES.md` holds what was measured.

## The player: an episode played in your own Chrome

1. `cd web && npm ci --ignore-scripts` once, then `npm run dev` (the dev server on 127.0.0.1:4560).
2. Open http://127.0.0.1:4560/play/ in Chrome (`?power=low-power` plays on the integrated GPU).
3. Choose the episode's .mkv with the picker, or drop it on the page: its record is found by the file's name among `tests/golden/record-*.json` (or drop its record .json together with it).
   With no record dropped and an oracle of the file in `tests/golden/oracle-*.json` (the reference episode's), the tab makes the record itself: the analyst starts when the file is opened and reads ahead of the play head, also while paused; a shot it has not finished in time plays at source timing, whole (a record dropped with the file is played as it is, and nothing is analysed).
   What it analysed is kept in this browser (IndexedDB) for this file: a seek back, or the page opened again, converts it at once.
   The player tells the analyst itself when to hold (its start, a seek, too little made ahead, or a loop over 25 ms a frame): the analysis never makes the picture late, and goes on where it stopped.
4. Play and Pause (or Space), and the bar to seek to any time.
   The sound plays after the click on Play (the browser's rule); Mute and the slider set its volume.
   The picture follows the sound's clock; a sound this Chrome cannot decode is named in the line, and the episode plays silent.
5. The line below counts the outputs due since the last seek or start: those on the screen (and of them, those due between two refreshes whose picture was on the screen anyway: a source frame lasts two or three outputs), those the display passed (made in time, replaced before it refreshed: only a display slower than 60 Hz passes any), those late (the latest, ms), the shots converted and those fallen back (and why), and the loop's ms of each 41.7 ms source frame; after a lost GPU the player starts again at its time by itself, and the line says so.
   Before the sound: the analysis, its lead on the play head in seconds and the share of the file analysed, or `analysis: off, this GPU is too slow` where it ended itself.
   It ends with the sound's codec, its lead on the picture in ms (median and 99%) and its underruns.
