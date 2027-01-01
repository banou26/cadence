# Cadence in @banou/media-player

This local React example takes a video file and starts playback normally. Cadence uses the fragments already
going to the player. You can switch between the original and checked video during playback. No analysis file,
server-side video processing or lookup by filename is involved.

## Run the player

From this directory, install the published Cadence and media-player packages and start Vite.

```sh
npm install --ignore-scripts
npm run dev
```

If you already have a built trial kit, run `node start.mjs` in its directory instead.
The local server serves only the built player. Press Ctrl+C to stop it.

Open the loopback address Vite prints, choose a file and press Play. Try a 23.976 or 24 fps
H.264 MKV with a slow camera pan. SD, HD, UHD and portrait video all use the same controls.
The video stays on this computer. The browser needs WebGPU, and the player
must be able to play the original file. To test the production build, use `npm run build` and `npm run preview`.

To try the experimental WebGPU tracker, use `npm run dev -- --mode fast`.
If your installed version lacks `fast-worker.js`, [install the local build](#try-a-local-build) first.
For a built copy, run `npm run build -- --mode fast` and then `npm run preview`.
Run `npm run build` again to return to the regular worker. Each build includes
only the selected Cadence worker. `npm run test:workers` checks both choices
against the installed package.

A green segment on the strip marks a shot selected by the current settings. Grey marks one that stays original.
The white bar is the current playback time. A checked shot can still start with the original if the generated
pictures arrive late. Shots checked and frames shown are cumulative. The other two counts describe the
current buffer. **Replay shot** and **Next shot** jump to just before a selected shot if the player still
has that part of the video buffered. Press Play if you were paused.

Open **Advanced** and adjust **Playback buffer** to change how far ahead the worker sends
finished pictures. The slider runs from 100 to 1000 ms in 50 ms steps. **Reset** restores
300 ms. A larger buffer uses more memory and can cover longer worker stalls. The estimate
assumes 60 pictures per second at 1080p and normal playback speed. At high speeds or
when rejoining a pan, Cadence can need more pictures than a small target allows.
The setting applies across display modes and files. The site remembers it when browser
storage is available.

With a Cadence build that supports long shots, **Analyze shots longer than
15 seconds** is on by default. Each section of a
long shot gets its own decision on the strip. Turn it off in **Advanced** to
compare with the original. Turning it back on can restore checked sections
that are still buffered.

Open **Playback details** to see the current decision, how far the worker has checked and how many
pictures arrived or expired. The decision and the strip follow your current checks. **Cadence on screen**
means the overlay is visible right now. It can show an unchanged source drawing between
interpolated pictures. The player shows the original video during a pause or when the
overlay is late. The source drop count comes from the video element itself.
On a short clip, letting the initial frames buffer while
paused can give Cadence enough time to check a pan.

- **Auto** keeps the original drawing on flagged frames. Within a pan, Cadence draws these
  pictures on the same canvas as the interpolated ones to avoid flashes.
- **Strict** also leaves the entire shot original when any of its frames fails.
- **Keep** allows independent motion and ignores frame and shot error limits. A verified camera
  move can carry a drawing that should stay still. Incomplete or unverified shots stay original.
- **Original** shows the source and keeps analysing so you can switch back immediately.
- **Custom** lets you choose the original frame, the original shot or continued interpolation for each of
  six checks. Keeping interpolation despite a warning can show artifacts. By default the edge check
  holds a picture when missing or mismatched detail reaches 16 pixels into the frame.
  Reset restores the Auto choices.

Changing modes keeps the same media element, audio and buffered video. A new file starts a fresh analysis.
Long stills, complicated motion and the first incomplete shot after a seek can all play entirely as the original.

## Tune Custom

Enter percentages from 0 to 100, including decimals. A value exactly at the limit passes that check.
Clear an input to return to its default. **Reset to Auto defaults** clears all overrides.

| Control | Effect |
| --- | --- |
| Frame error | Replaces the local patch test for **Invented detail** with the percentage of unsupported pixels on one frame. A small visible defect can pass. |
| Shot error | Caps the average unsupported share across all in-between pictures, even skipped ones. Defaults to 1%. |
| Independent motion | Allows a camera move to be checked when part of the picture holds still or moves separately. Auto requires below 3%. For a video of up to 960 pixels wide or 540 high that is 0.5%. Raising this can move a drawing that should stay still. |
| Reversed motion | Caps the share of measured motions that reverse at the next source frame. Defaults to 10%. With **Original frame**, you can check each change even if the shot average passes. |
| Skipped frames | Keeps the shot original when more than this share of in-between pictures fail. Defaults to 50%. The checkbox turns this fallback off. |

For example, enter **3** for both frame and shot error to allow up to 3% unsupported pixels.
A pixel is unsupported if neither source frame accounts for its colour under the measured motion.
Other checks still apply. To try a whole-picture move where 4.5% of the picture holds still,
set **Independent motion** to 5. The worker can finish the checks on a previously declined camera move
if its video is still buffered. Pause to give those checks more time.

## Try a local build

Use Node.js 26 for local development. After installing the build tools in Cadence's
`web/` directory with `npm ci --ignore-scripts`, run these commands in this directory.

```sh
npm run pack:local
npm run build
node start.mjs
```

The first command builds the checked-out Cadence library and installs its archive in
the example without changing the pinned dependencies. To test a local media-player
build too, first run `npm run build-lib` in that checkout, then pass its directory
with `npm run pack:local -- /path/to/media-player`. The script verifies the installed
entry points and workers against the files it packed. It leaves the archives in
`packages/`. A fresh install from the manifest uses the published versions.

The example copies the local libav worker and both WebAssembly builds into `public/`.
The player package also provides Cadence's optional decoder. It supplies original
planes for HEVC and for browsers that return H.264 as RGB. Player 0.10.85 and
earlier include a decoder limited to 1080p. For other sizes with those versions,
[build the matching decoder](../../web/decoder/README.md) and put
`cadence-video.wasm` in `packages/` before starting Vite or building the
example. The video element must still support the original file.
