# Cadence in the browser

Cadence plays 24 fps anime at 60 fps with WebGPU and WebCodecs. It moves the picture between drawings while keeping the drawings on their original timing. Automatic conversion is limited to shots that move as one image. [DESIGN.md](../DESIGN.md) describes the converter and its checks.

## Build the live npm library

`@banou/cadence` checks the fragments arriving from `@banou/media-player` during ordinary playback. It
starts fresh on every remuxer run and loads no saved measurements. The host owns the video, sound,
subtitles and controls. The worker draws checked pictures on a separate canvas.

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

## Publish an alpha

Keep the source package private. After the local checks, bump the alpha version in the library,
example and their installation instructions. Run **Publish Cadence** on `main` from GitHub
Actions with the exact version in `web/library/package.json`.

The check job uses `npm run stage:alpha` to pack the public client, worker, types and README,
then installs and tests that archive. Only the publish job has an OIDC identity. The trusted
publisher on npm must name `banou26/cadence` and `publish-lib.yml` with publish and dist-tag
permissions. The job checks the archive before and after publishing. If npm delays the download,
rerunning the same revision can finish the tags without publishing a second version. The
`latest` tag follows the alpha series only while it already points at that series.

## Play an episode in the reference player

The development player below still supports saved measurements for comparing the browser engine with
the Python reference. Its file and record selection are separate from the npm library.

1. In `web/`, run `npm ci --ignore-scripts` once and `npm run dev` to start the local player.
2. Open [the player](http://127.0.0.1:4560/play/) in Chrome. Add `?power=low-power` to request the integrated GPU.
3. Choose an `.mkv` file or drop it on the page. You can select its Cadence `.json` record at the same time. The name inside the record must match the video filename.
4. Click **Play**. Drag the bar to seek. **Mute** and the volume slider control sound. Space toggles playback over the video or either slider. At the end, **Play** starts again. Use **Open another video** to switch files.

The picture follows the audio clock. If Chrome cannot decode the audio, the video plays silently and the status names the codec. After losing the GPU the player tries to restart at the current time.

The development player reads the dimensions and display aspect of each Matroska
track. A locally measured record keeps the file's sample dimensions even when
the motion is measured on the common grid. Reopening a record restores the
same coordinates and projects the motion onto the output picture.

## Choose how to handle wrong frames

The **Wrong frames** menu appears when the player has a record. With a record that includes measurements you can change the setting during playback or while paused. Cadence rebuilds the plan at the current time. It remembers the setting in this browser when local storage is available.

| Setting | What plays |
| --- | --- |
| Skip wrong frames (recommended) | A flagged frame uses the nearest source picture. The other frames of the shot can still be converted. If over half of the in-between frames would be skipped, the shot plays at its original timing. |
| Whole shot original if a frame is wrong | The entire shot stays original if any of its frames would be skipped. |
| Converted wherever it can be, wrong frames shown | Flagged frames stay converted and can show artifacts. Shots with too much missing picture or no useful movement still play at the original timing. |
| No conversion | The entire video plays at the original timing. |
| Each check | Choose **Skip**, **Show** or **Whole shot original** separately for each of six checks. Set the edge depth from 1 to 32 px (default 8) and turn the limit on skipped frames on or off. |

The **Carried drawing** check under **Each check** needs two frame pairs to reject a whole shot. The **Whole shot original if a frame is wrong** preset also catches isolated frames that this check would skip.

**The record's own** appears for a record made with a different combination of checks. A record without usable measurements offers only its saved decisions and **No conversion**. The player can still show the original pictures at the frames marked for skipping.

### What the numbers mean

The first counts describe the plan for the available shots. **Frames skipped** counts replacements with source pictures. **Wrong frames shown** counts flagged pictures the chosen checks allow through. **Shots over the skip limit** counts whole shots kept at their original timing because too many frames would have been skipped.

The following counts describe playback since the last setting change. A seek keeps these counts. **Shots the player kept original** lists conversions the player could not deliver in time or could not read. The line also distinguishes pictures the display passed between refreshes from pictures that were late, reports the work per 41.7 ms of source video and ends with audio timing and underruns.

### Where the decisions come from

A matching record selected with the video takes priority. Cadence reads it without running the analyst. With the reference episode alone the analyst reads ahead, finds cuts and uses the reference measurements for shots whose boundaries agree. It saves those entries in IndexedDB on this device for seeks and later viewings. A shot that arrives too late keeps its original timing until the next seek or setting change. The bars above and below the seek control show reference cuts and cuts found by the analyst.

The player can open the seven measured episodes without a separate JSON file. It checks the file size and a SHA-256 digest of the first and last MiB locally, then loads only the matching record and checks its video name. These are sample checks. They cannot detect changes confined to the middle of a file.

The reference episode is Mushoku Tensei S2 episode 1. The other six start with their complete measurements. All seven support the frame settings.

| Episode | Identifier in the filename | Reference run |
| --- | --- | --- |
| Mushoku Tensei S2, 1 | `3F5DD909` | 1908 |
| Log Horizon, 1 | `7FAE9513` | 1909 |
| Youjo Senki S2, 1 | `44FDA1B9` | 1910 |
| Re Zero S3, 4 | `F0A4E05F` | 1911 |
| Yani Neko, 1 | `5ABABDF1` | 1912 |
| Wistoria S2, 1 | `38BA6DEF` | 1913 |
| Tongari Boushi no Atelier, 1 | `D57DEB89` | 1914 |

A file with no matching record or reference analysis plays as the original. The experimental `?shadow=1` mode compares the tab's own analysis with the reference. Its decisions do not change playback.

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
Use `CADENCE_ENGINE=webkit` for the local WebKit checks. For the generated clip, WebKit needs access to the
player's WebAssembly decoder. Install the example player or set `CADENCE_DECODER` to the local decoder file.
Set `CADENCE_TAP=1` on a GPU run to log each submission
for motion votes, alignment and colour evidence to
`results/submits/`, and read it with `node tools/stages-submits.ts`. The stage tools `tools/stages-shots.ts`,
`tools/stages-compare.ts` and `tools/stages-jobs.ts` decide listed shots paused against a build, compare two runs
stage by stage, and pick the shots. Use `CADENCE_ENGINE=webkit` to repeat a local comparison
on the other engine. Give each combination of build, engine, adapter and stage setting a
separate label. A worker that stops before judging a shot leaves a failed record for retry.
[NOTES.md](NOTES.md) gives their commands.

Set `CADENCE_OUT` to a fresh results directory for the GPU run. Set `CADENCE_VIDEO` to the reference video, `CADENCE_GOLDEN` to the reference arrays and `CADENCE_POLICY_GOLDEN` to the policy cases. Tests that need missing fixtures can be skipped. `CADENCE_HOLD` lists files that prevent a run, separated by `:`. The rig uses Chrome's normal WebGPU features unless `CADENCE_DEVELOPER=1` is set.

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
Set `CADENCE_BUFFERED_END=0` only when checking an older host without buffered continuation.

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

[tools/golden.py](tools/golden.py) and [tools/record.py](tools/record.py) generate the reference data outside git. Use `record --readings` with a default run and its per-shot policy files to make a switchable record. The `case` command takes `--fill own` for the thin edge strips and defaults to `neighbour` for older comparisons. [tools/oracle.ts](tools/oracle.ts) adds the stages each shot reached in that run. [NOTES.md](NOTES.md) records the measurements.

### Replay reported scenes

Keep private clips outside the checkout. The [case list](tests/stream/scenes.ts) records
the original shot edges in milliseconds, video fingerprints, settings and expected decisions.
The installed player gets only the short MKV. The test pauses playback for analysis, verifies
both cuts and the planned output and hold counts, then watches for gaps on the playing surface.
A missing or changed clip, a missed analysis deadline or a disabled worker fails the check.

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

| Case | Source time | What must hold |
| --- | --- | --- |
| `nia-camera` | 1:20 | The worker sends no generated pictures and the overlay stays hidden, including when switching to Keep. Repeat the switch on a temporary anamorphic 720 by 480 encode of the same clip. |
| `mushoku-cut` | 3:45.183 | The second pan starts within half a second of the cut on the original timeline. Only outputs 44 and 59 of 297 stay on their source drawings. |
| `log-handoff` | 3:41.096 | The second pan starts within half a second of the cut and stays on the canvas. All 45 holds keep their positions among the 282 outputs. |
| `refine-repeat` | 17:22.708 | Both refinement passes reproduce their fingerprints. Only outputs 20, 23 and 24 of 83 are held. |
| `zoom-repeat` | 21:19.238 | Both zoom estimates reproduce their fingerprints, including the pair 108 and 112 in the second pass. All 330 outputs stay approved. |
| `long-credits` | 0:00 | All three sections deliver their 954 pictures in order and play continuously across the joins after toggling long shots off and on. The credits keep their place, and 41 pictures stay on their source drawings for that. |
| `yanineko-pan` | 4:21.553 | Auto accepts the same pan as the offline reference and keeps all 165 outputs. |
| `youjo-detail` | 22:49.411 | Auto converts the pan past a small still part: 192 outputs, none held. |
| `tongari-detail` | 16:26.486 | Auto converts the pan with a small part on a track of its own: 255 outputs, none held. |
| `rezero-speck` | 14:21.403 | A slow pan past a stationary figure stays original, because the outputs left to it would change too little. |
| `rezero-pan` | 15:08.867 | A fast pan produces 70 outputs. The test checks the exact 22 positions that retain the source drawing. |
| `over-credits` | 1:16.827 | Auto leaves the pan under still credits original. |
| `over-short` | 5:36 | Auto declines the short pan for independent motion. Keep converts it, including when switching from Auto. |
| `over-brief` | 5:55 | A short jump unsupported by the picture stays original in Keep and after switching from Auto. |
| `over-buffer` | 9:19 | Keep stays on the canvas with a 500 ms queue. |
| `over-long` | 16:27 | The long pan reaches its last drawing. |
| `over-pan` | 16:43 | Auto converts the pan, which the reference also converts: 357 outputs, none skipped. |
| `over-resume` | 18:58 | Auto stays on the canvas through a long shot. |
| `over-holds` | 20:15 | Auto flags 124 pictures to stay at their source positions within the pan. |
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
