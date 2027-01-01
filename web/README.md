# Cadence in the browser

Cadence plays 24 fps anime at 60 fps with WebGPU and WebCodecs. It moves the picture between drawings while keeping the drawings on their original timing. Automatic conversion is limited to shots that move as one image. [DESIGN.md](../DESIGN.md) describes the converter and its checks.

## Build the live npm library

`@banou/cadence` checks the fragments arriving from `@banou/media-player` during ordinary playback. It
starts fresh on every remuxer run and loads no saved measurements. The host owns the video, sound,
subtitles and controls. The worker draws checked pictures on a separate canvas.
The build bundles the WebGPU waits from `@banou/ponyfill/webgpu` and their license in
`worker.js`. The player can still serve that file alone.

From `web/`, build the private archive with

```sh
npm ci --ignore-scripts
npm run pack:lib
```

The [package README](./library/README.md) covers React, the existing engine callback, worker hosting,
display modes and limits. The [Vite example](../examples/media-player/README.md) accepts local files.
The [optional decoder](./decoder/README.md) supplies native planes for HEVC and for browsers that otherwise
give the analyser only RGB. Cadence also prefers it for H.264 pictures above 2,073,600 pixels
to keep large reads off the browser's playback path. It is distributed separately.

## Build the experimental worker

`npm run build:lib` packages both `@banou/cadence/worker.js` (default)
and `@banou/cadence/fast-worker.js` (experimental) in `library/dist/`.
The build requires identical host code and two distinct standalone workers.
For local comparisons, `npm run build:fast` builds the experimental pair
as `index.js` and `worker.js` in `library/fast-dist/`. Each command leaves
the other directory untouched. The fast worker measures motion from tracked
corners and uses shorter overlapping sections. Its decisions, frame holds
and device coverage can differ from the default.

The experimental HEVC texture path is limited to Apple adapters.
Other adapters use the optional decoder for HEVC. A worker's ready
message identifies the available plane reader. The experimental
analysis can also use textures from WebCodecs. For H.264 the fast worker
keeps portable decoding whenever the native probe fails. On NVIDIA it
keeps the verified plane reader even if the probe passes.

## Publish an alpha

Keep the source package private. After the local checks, bump the alpha version in the library,
example and their installation instructions. Run **Publish Cadence** on `main` from GitHub
Actions with the exact version in `web/library/package.json`.

The check job uses `npm run stage:alpha` to pack the public client, workers, types and README,
then installs and tests that archive. Only the publish job has an OIDC identity. The trusted
publisher on npm must name `banou26/cadence` and `publish-lib.yml` with publish and dist-tag
permissions. The job checks the archive before and after publishing. If npm delays the download,
rerunning the same revision can finish the tags without publishing a second version. The
`latest` tag follows the alpha series only while it already points at that series.

## Verification

Run the following from `web/` on the development machines. The GPU tests use real Chrome in a separate headless compositor on Linux with the audio output disabled.

```sh
cap=~/dev/agent/rigs/capped-run/capped.sh
"$cap" -m 12 cadence-unit npm test -- --no-file-parallelism
"$cap" -m 12 cadence-check npm run check
"$cap" -m 12 cadence-gpu npm run test:gpu -- --no-file-parallelism
"$cap" -m 12 cadence-gpu-local env CADENCE_OUT="$out" npm run test:gpu-local
```

The last command checks the analysis stages, planar input, display pixels, arithmetic and kernel results in Playwright's headless Chromium.
Use `CADENCE_ENGINE=webkit` for the local WebKit checks, and `CADENCE_ENGINE=firefox` with `tests/kernels.gpu.test.ts`
after a change to a shader: `measure.wgsl` rests on what each browser's compiler makes of it. For the generated clip, WebKit needs access to the
player's WebAssembly decoder. Install the example player or set `CADENCE_DECODER` to the local decoder file.
Set `CADENCE_TAP=1` on a GPU run to log each submission
for motion votes, alignment and colour evidence to
`results/submits/`, and read it with `node tools/stages-submits.ts`. The stage tools `tools/stages-shots.ts`,
`tools/stages-compare.ts` and `tools/stages-jobs.ts` decide listed shots paused against a build, compare two runs
stage by stage, and pick the shots. Use `CADENCE_ENGINE=webkit` to repeat a local comparison
on the other engine. Give each combination of build, engine, adapter and stage setting a
separate label. A worker that stops before judging a shot leaves a failed record for retry.
[NOTES.md](NOTES.md) gives their commands.

Set `CADENCE_OUT` to a fresh results directory for the GPU run. Set `CADENCE_GOLDEN` to the reference arrays and `CADENCE_POLICY_GOLDEN` to the policy cases. Tests that need missing fixtures can be skipped. `CADENCE_HOLD` lists files that prevent a run, separated by `:`. The rig uses Chrome's normal WebGPU features unless `CADENCE_DEVELOPER=1` is set.

To verify the actual installed packages, build the [example](../examples/media-player/README.md) and run
the following from `web/`. Use the file path printed by the first command as `$clip`. On Linux run the
last command through `rig/run.sh` inside the memory cap.

```sh
"$cap" -m 12 cadence-clip ../run tests/stream/clip.py
"$cap" -m 12 cadence-installed npm run test:player -- ../examples/media-player "$clip"
```

On a Mac with WebGPU, append `webkit` after `"$clip"` to exercise the same flow in WebKit.
The check opens the built app, supplies only the generated file, seeks beyond the initial buffer and back,
checks the pictures, mode switches and playback buffer, revisits the buffered ending, and plays again without WebGPU.
It rejects any request for video or analysis data. Only the checker knows when the synthetic pans start.

To run just this player check, use `npm run test:player -- --player ../examples/media-player "$clip"`
under the same cap. This exits after the live and fallback checks. Run the sizes and saved scenes
separately with `test:sizes` and `test:scenes` when distributing them across machines.

The installed check also generates short versions of the synthetic pan from 176 by 144
through UHD, including both 480-line and 576-line anamorphic video. It verifies the
output dimensions, aspect ratio, all 150 delivered pictures and one continuous visible
interval. It measures the pan distance in the pixels of the first in-between after a
known drawing and again 40 drawings later. Temporary
files are removed after the run. To run just these cases use
`npm run test:sizes -- ../examples/media-player "$clip" chromium` under the same cap.
Append one or more of `qcif qvga 240p sd360 sd dvd pal unaligned hd portrait wide uhd` to select clear pans.
The `qcif` and `sd360` cases catch moving edges that look stationary after enlargement.
The 426 by 240 pan checks that enlarging a frame for analysis does not introduce false reversals.
The `stripes`, `faint` and `fine` controls add fixed lines that must keep the shot
original. In the first two, each camera step equals the spacing of the lines.
For extra coverage, request `vcd palwide anamorphic-hd 360p 540p square portrait360 cinema qhd`.
The first three exercise non-square pixels on 352 by 240, 720 by 576 and 1440 by 1080 sources.

For a real-time check, append `dvd-clock hd-clock uhd-clock remux-clock`. Each case starts
playing as soon as the video is ready, with the silent AAC track driving the clock.
The first three inputs are anamorphic 720 by 480, 1280 by 720 and 3840 by 2160.
`remux-clock` is 1920 by 1080 at a constant 40 Mb/s, the top rate of a Blu-ray video.
Run that one with `webkit`. Chrome refuses to hold more than about 150 MB of a video.
The example player then restarts its stream, so in Chromium the first two pans stay original.
Each case requires the overlay at the correct display size on all three pans,
all 150, 180 and 120 pictures respectively, and less than one second of
drift over the 58.56-second video. The checks can miss deadlines on a busy
or slower GPU. The short pan tests above wait for analysis before playing.

The tests require FFmpeg with libx264 and libx265 and a current [decoder](decoder/README.md).
Request `8k` explicitly on a machine that plays 7680 by 4320 AVC. This case
checks the GPU size limit and requires extra memory.

[tools/golden.py](tools/golden.py) and [tools/record.py](tools/record.py) generate the reference data outside git. Use `record --readings` with a default run and its per-shot policy files to include the readings of each attempt. The `case` command takes `--fill own` for the thin edge strips and defaults to `neighbour` for older comparisons. [NOTES.md](NOTES.md) records the measurements.

### Compare the built worker with a private set of clips

From `web/`, run the following with a local reference directory and the
decoder that matches the build. This optional check runs one clip at a
time in a fresh worker on a visible pause, with Auto and long shots on.
It compares all shot events and the final decisions and plans, including
the output positions held after a closer search. Keep clips and reference
data outside Git. The reference machine and browser should match the
test machine and browser for exact numerical comparisons.

```sh
"$cap" -m 12 corpus node tests/stream/corpus.ts "$CORPUS" library/dist/worker.js "$CADENCE_DECODER"
```

Use one `<id>.mp4` per case. Join the remuxer's initialization segment and
its nonempty video fragments byte for byte, in order. The accompanying
`manifest.json` contains `version` 2 and a nonempty `cases` list. Each case
records the file stem `id`, its `sha256`, the initialization length
`initBytes`, ordered fragment lengths `sizes`, timestamp offset `pts`,
selected `decoder`, raw `shots` and the settled `final` selection.
Use the complete `revision`, `decisions` and `plans` from an independently
checked worker's response to `{ type: 'end', confirm: true }`. The final
response has `settled: true`. Earlier selections can change. The check
rejects missing, extra or changed input and incomplete output.

### Replay reported scenes

Keep private clips outside the checkout. The [case list](tests/stream/scenes.ts) records
the original shot edges in milliseconds, video fingerprints, settings and expected decisions.
The installed player gets only the short MKV. The test pauses playback for analysis, verifies
both cuts and the planned output and hold counts, then watches for gaps on the playing surface.
A missing or changed clip, a missed analysis deadline or a disabled worker fails the check.
Where the test specifies the held output numbers, count the half second allowed for
entry from the first eligible output. Only consecutive holds from zero delay that clock.

To find a release again, run `"$cap" -m 2 clips npm run check:scenes` from
`web/`. This verifies the archive against the case list and prints the exact
original filenames, source intervals and frame counts without starting a
browser. It reports missing files, duplicate case IDs and any MKV that
has no test. Append `-- nia-camera` to check only that case.

When `~/.local/share/cadence/regressions` exists, `test:player` runs these clips automatically
after the synthetic checks. A full replay checks the inventory first so a newly saved
clip without a test fails the run. An explicit list of case IDs needs only those clips.
Export `CADENCE_CLIPS` to use another directory. To run only the scenes, build the
example with the code under test. From `web/` with the memory cap above, run

```sh
CADENCE_CLIPS="${CADENCE_CLIPS:-$HOME/.local/share/cadence/regressions}"
(cd ../examples/media-player && "$cap" -m 12 scenes-install npm run pack:local && "$cap" -m 12 scenes-build npm run build)
"$cap" -m 12 scenes npm run test:scenes -- ../examples/media-player "$CADENCE_CLIPS" chromium
```

On Linux put `rig/run.sh` immediately before `npm run test:scenes`. On Mac replace `chromium` with
`webkit` to check the other decoder. Append case IDs to run a subset.

On a machine full of other work these checks miss their deadlines. `CADENCE_SPEED=0.25` plays the scenes and the
sizes at a quarter of the speed. Every deadline then has four times as long, and the same pictures still have to
come at the same times of the film.

| Case | Source time | What must hold |
| --- | --- | --- |
| `megami-stop` | 3:14.778 | A tilt moves up 1.48 px on pair 40, then rests. Check the final steps. All 263 outputs stay approved. |
| `rezero-return` | 7:06.927 | The second search follows the turn at pairs 102 to 108. Check the direction and all 295 outputs. |
| `rezero-fade` | 13:31.270 | The first three steps follow the painting while it brightens. All 40 outputs stay approved. |
| `megami-turn` | 3:21.785 | Follow the change of direction on pairs 2 and 7. Check all 43 held outputs, including the opening run. |
| `wistoria-rest` | 4:06.872 | Keep the opening rest through pair 23. Start moving on pair 24. All 105 outputs stay approved. |
| `note-rest` | 8:15.537 | Keep the last drawing in place on pair 106 as the camera slows to a stop. All 270 outputs stay approved. |
| `youjo-turn` | 8:50.322 | The camera turns down at pair 15 between two upward steps. Check all three against the film and deliver all 120 outputs. |
| `wistoria-turn` | 4:22.012 | Follow two changes of direction, including the smaller steps on either side. Check six steps and all 338 outputs. |
| `slime-turn` | 3:24.037 | Keep the quick change of direction at pair 5 between two different upward moves. All 35 outputs stay approved. |
| `megami-tilt` | 6:26.261 | The camera must match the film within one pixel at the centre on four steps between holds. All 210 outputs stay approved. |
| `mushoku-step` | 21:13.732 | A change of pose must leave outputs 111 and 112 on the source drawing. Check every hold in the 225 outputs. |
| `tongari-start` | 10:05.397 | The first two outputs keep their drawings before the camera picks up speed. Check every hold in the 165 outputs. |
| `youjo-end` | 8:03.817 | Only the last two outputs of the 123 stay on their drawings. |
| `note-still` | 8:30.885 | The opening drawing repeats before a zoom. Only outputs 0, 1 and 2 of 510 stay on their drawings. |
| `note-zoom` | 6:45.614 | All 590 outputs stay approved. The camera steps at five changes of drawing must match the film within one pixel at the centre. |
| `nia-camera` | 1:20 | The worker sends no generated pictures and the overlay stays hidden, including when switching to Keep. Repeat the switch on a temporary anamorphic 720 by 480 encode of the same clip. |
| `mushoku-cut` | 3:45.183 | The second pan starts within half a second of the cut on the original timeline. All 297 outputs stay approved. |
| `log-handoff` | 3:41.096 | The second pan starts within half a second of the cut and stays on the canvas. Every hold keeps its position among the 282 outputs, most of them where a large bird flies against the camera. |
| `refine-repeat` | 17:22.708 | Both refinement passes reproduce their fingerprints. Follow the turn on pairs 7 and 8 and keep eight of 83 outputs on the source drawing. |
| `zoom-repeat` | 21:19.238 | Both zoom estimates reproduce their fingerprints, including the pair 108 and 112 in the second pass. All 330 outputs stay approved. |
| `long-credits` | 0:00 | All three sections are planned without a held picture. The last two deliver their 655 pictures in order and play continuously across their join after toggling long shots off and on. The credits keep their place. |
| `yanineko-pan` | 4:21.553 | Auto accepts the same pan as the offline reference and keeps all 165 outputs. |
| `youjo-detail` | 22:49.411 | Auto converts the pan past a small still part: 192 outputs, none held. |
| `tongari-detail` | 16:26.486 | Auto converts the pan with a small part on a track of its own: 255 outputs, none held. |
| `rezero-speck` | 14:21.403 | Auto converts a slow pan behind a figure that moves a little faster: 132 outputs, none held. |
| `rezero-pan` | 15:08.867 | A fast pan produces 70 outputs. The test checks the exact positions that retain the source drawing. |
| `slime-ease` | 5:01.635 | A pan that eases out and then rests converts on the second search: 375 outputs, none held. |
| `rezero-sway` | 6:17.794 | The second search follows the sway through pairs 68 to 71. All 298 outputs stay approved. |
| `over-credits` | 1:16.827 | Auto converts a slow zoom under still credits. The test checks the exact positions that retain the source drawing, all of them in its first half second. |
| `over-short` | 5:36 | Auto declines the short pan for independent motion. Keep converts it, including when switching from Auto. |
| `over-brief` | 5:55 | A short jump unsupported by the picture stays original in Keep and after switching from Auto. |
| `over-buffer` | 9:19 | Keep stays on the canvas with a 500 ms queue. |
| `over-long` | 16:27 | The long pan reaches its last drawing. |
| `over-pan` | 16:43 | Auto converts the pan, which the reference also converts: 357 outputs, none skipped. |
| `over-resume` | 18:58 | Auto stays on the canvas through a long shot. |
| `over-holds` | 20:15 | Auto flags 98 pictures to stay at their source positions within the pan. |
| `over-late` | 21:24 | The later pan still plays in Keep. |

### Save a new report

Run the capture on the machine with the original release, using its exact filename. Supply
the complete shot boundaries in milliseconds, with the end exclusive. For example,

```sh
"$cap" -m 12 save-scene node tools/scene.ts "$CADENCE_CLIPS" some-pan "$source" 78583 88375
ffprobe -v error -show_entries format_tags -of json "$CADENCE_CLIPS/some-pan.mkv"
```

The Matroska title is the full original release filename, including the extension. The other
tags give the case ID and the source interval of the clip, including nearby key frames.
Capture uses FFmpeg's `noise` bitstream filter with the noise amount set to zero. It drops
only packets outside the selected interval. For an open group, the clip excludes pictures
that would need a key frame outside that interval.
For a report in the last group, the clip ends with the last video frame even if audio continues.
The tool copies only the video, checks every packet and timestamp against the source, and refuses
to replace a case, save the entire video or keep over 30 seconds. Add the printed SHA-256 and
the expected result to the case list. Check the failure on the old build and the fix on the
new one. Keep a synthetic test alongside the code so ordinary unit tests need no private media.

When a clip starts on an odd source frame, treating it as frame zero swaps the
two- and three-picture slots. To replay a cut on the original timeline, set
`sourceOriginMs` to the timestamp of the original video's first picture in
milliseconds. The test uses the clip's saved start time to simulate a seek.
For `mushoku-cut`, capture both pans from 223181 to 230147 ms and use an
origin of zero. The saved keyframe begins at 219177 ms, frame 5255.
Without the offset, the second pan has 298 outputs and three holds.
