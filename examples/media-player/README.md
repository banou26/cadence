# Cadence in @banou/media-player

This local React example takes a video file and starts playback normally. Cadence uses the fragments already
going to the player. You can switch between the original and checked video during playback. No analysis file,
server-side video processing or lookup by filename is involved.

## Run the trial

The trial kit includes a built player. In the example directory, run `node start.mjs` with Node.js 22.12
or newer. No package installation is needed. Open the address it prints and press Ctrl+C to stop the
local server. It serves only the built player. Your video stays in the browser.

To edit the example, run these commands with the two package archives in `packages/`. The kit includes them.

```sh
npm install --ignore-scripts
npm run dev
```

Open the loopback address Vite prints, choose a file and press Play. Try a 1920 by 1080, 23.976 or 24 fps
H.264 MKV with a slow camera pan. The video stays on this computer. The browser needs WebGPU, and the player
must be able to play the original file. To test the production build, use `npm run build` and `npm run preview`.

A green segment on the strip marks a shot selected by the current settings. Grey marks one that stays original.
The white bar is the current playback time. A checked shot can still start with the original if the generated
pictures arrive late. Shots checked and frames shown are cumulative. The other two counts describe the
current buffer. **Replay shot** and **Next shot** jump to just before a selected shot if the player still
has that part of the video buffered. Press Play if you were paused.

Open **Playback details** to see the current decision, how far the worker has checked and how many
pictures arrived or expired. The decision and the strip follow your current checks. **Cadence on screen**
means the overlay is visible right now. A selected shot still shows the original during pause,
on a held frame or when the overlay is late. The source drop
count comes from the video element itself. On a short clip, letting the initial frames buffer while
paused can give Cadence enough time to check a pan.

- **Auto** shows only checked pictures, leaving the source visible for an individual frame that fails.
- **Strict** also leaves the entire shot original when any of its frames fails.
- **Original** shows the source and keeps analysing so you can switch back immediately.
- **Custom** lets you choose the original frame, the original shot or continued interpolation for each of
  six checks. Keeping interpolation despite a warning can show artifacts. Edge depth defaults to 8 pixels.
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
| Independent motion | Allows a camera move to be checked when part of the picture holds still or moves separately. Auto requires below 0.3%. Raising this can move a drawing that should stay still. |
| Reversed motion | Caps the share of measured motions that reverse at the next source frame. Defaults to 10%. With **Original frame**, you can check each change even if the shot average passes. |
| Skipped frames | Keeps the shot original when more than this share of in-between pictures fail. Defaults to 50%. The checkbox turns this fallback off. |

For example, enter **3** for both frame and shot error to allow up to 3% unsupported pixels.
A pixel is unsupported if neither source frame accounts for its colour under the measured motion.
Other checks still apply. To try a whole-picture move where 2.18% of the picture holds still,
set **Independent motion** to 3 before the shot is scanned.
If it was already excluded, seek outside the buffered range and return a few seconds before its opening
cut to trigger fresh analysis. Changing the limit alone cannot restore skipped checks.

## Build the example from the checkouts

The example uses a private test build of the player with the optional `videoLayer` prop. Its version is
`0.10.73-cadence.0`. For this exact build, use the companion changes on the 0.10.73 source.
For a player that already calls `startPlayback`, releases 0.10.73 through 0.10.75 expose the
`onOutput` callback in `@banou/media-player/engine`. See **Use the existing player engine** in the
Cadence package README or in the kit's `INTEGRATION.md`. In a remote setup use this callback in
the frame running the local engine. The controller can stay on its own player version.

With the two source repositories side by side, install the build dependencies using `npm ci --ignore-scripts`
in Cadence's `web/` and in the player checkout. Then run the following from `examples/media-player/`.

```sh
npm run pack:local
npm install --ignore-scripts
npm run build
node start.mjs
```

If the checkouts are elsewhere, pass the companion path with `npm run pack:local -- /path/to/media-player`.
The script builds the player in a temporary directory and writes two private archives into `packages/`.
It leaves the player checkout's package version and build directory unchanged. To enable the optional
decoder, place `cadence-video.wasm` alongside the archives before the example build.

You can also supply these files directly before installing.

| File | How to obtain it |
| --- | --- |
| `banou-cadence-0.1.0-alpha.5.tgz` | Run `npm run pack:lib` in Cadence's `web/` directory. |
| `banou-media-player-0.10.73-cadence.0.tgz` | Use the companion player build from the trial kit. |
| `cadence-video.wasm` | Optional. Build with `web/decoder/build.sh` or use the kit's module. |

When replacing a local archive at the same version, reinstall from a clean example directory so a previous
lockfile or installation cannot supply an older build. The example copies the player’s local libav worker
and both of its WebAssembly builds into `public/` before starting Vite. The Cadence decoder runs only when
needed. It provides the original planes for HEVC and for browsers that otherwise supply H.264 as RGB.
Its presence does not add codec support to the player.
