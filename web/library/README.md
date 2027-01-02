# @banou/cadence

Browser alpha for `@banou/media-player`. Cadence measures motion from the video fragments the player
already receives. On a checked pan, tilt or zoom, it repositions the source drawings at the
[selected picture rate](#picture-rate), 60 pictures per second by default.
The video element supplies every other picture, the playback clock and the sound.

The examples and analysis details below describe the default worker.
An [experimental fast worker](#experimental-fast-worker) is available separately.

There is no analysis file, filename match, media URL, upload or persistent analysis cache. The first run
starts with an empty timeline. Analysis looks ahead in buffered video. It needs the next cut or the end of
the stream to check a complete shot, so playback can reach a shot before it is ready.

Cadence never pauses the video to catch up. Picture checks already running can finish up to two seconds
into a pan if at least half the pan and a second of video remain. Cadence leaves a shot original when the
last shots show that it could not be checked in time. Until the video ends, a pause or a jump back can give
such a shot another chance, if it has at most 360 frames. Where the analysis would stay behind playback, Cadence
skips ahead to where it has time again, and the part it leaves out stays original. The final shot can start its
checks during playback while at least a second remains. On a short clip, pausing can give the worker time to finish.
A camera move that changes its speed or sways can escape the first search. When no other shot waits, Cadence
searches a shot without a camera move once more, from each frame to the next.

When entering a pan already on screen, including after a pause, seek or mode change, the overlay waits
for a whole source picture it can match to the video surface. This also applies when the pan passed
its checks early but the first picture arrived late. If the start is missing, Cadence also waits for
about 83 ms of consecutive pictures at normal speed, or the rest of a shorter shot. This prevents a
brief flash when only one or two pictures are ready. The original video stays visible until the
handoff. If the browser cannot identify the drawing, this can mean waiting for the next shot.

Analysis, WebGPU commands and rendering run in a dedicated worker. The page copies the
player's compressed fragment once and transfers that copy. Inside the worker, the scanner
keeps verified frames by exchanging reusable buffers with the decoder where possible.
The worker transfers finished pictures as image bitmaps. The page follows the video clock
and spaces the pictures evenly through a move, with no motion during a held output or
after a cut. Other programs can still compete for CPU time, GPU time and memory.

## Install Cadence

If your app already uses the optional `useCadence` hook from
`@banou/media-player/cadence`, it includes its own build of Cadence.
Upgrade the player to pick up changes to that build. Use its matching `@banou/media-player/cadence-worker.js` and
`@banou/media-player/cadence-video.wasm` assets. You can pass an optional
`anime` boolean as the hook's second argument and let the viewer override it.

Install this package directly to attach Cadence to your own video layer.
For a release on npm, select the `alpha` tag and pin the resolved version.

```sh
npm install --save-exact @banou/cadence@alpha
```

For a private trial, install the archive supplied in the kit.

```sh
npm install ./banou-cadence-0.1.0-alpha.35.tgz
```

When upgrading, replace both the package and its worker. Use `@banou/media-player`
0.10.78 or later for the React example with buffered replay. If the player bundles
an older WebAssembly decoder, supply a rebuilt decoder for non-1080p HEVC and for
browsers that need it for H.264.

The package contains a browser ESM entry, TypeScript declarations and two standalone module workers. Serve the selected
worker as a real JavaScript file on the page's origin, using HTTPS or localhost. In Vite, import it with
`?no-inline&url`. If your TypeScript setup only declares `?url`, add this to a declaration file.

```ts
declare module '*?no-inline&url' {
  const url: string
  export default url
}
```

Other bundlers can copy `dist/worker.js` from the installed package to a public asset directory and pass
its URL to `attachCadence`. Give the worker a new URL whenever the library changes so the browser loads
both files from the same build. The worker can start additional workers at that URL for portable decoding.

### Experimental fast worker

Keep `@banou/cadence/worker.js` for the default analysis. To try the fast worker,
replace the worker import in either example with this one.

```ts
import workerUrl from '@banou/cadence/fast-worker.js?no-inline&url'
```

Other bundlers can serve `dist/fast-worker.js`. Pass its URL to the same
`attachCadence` function. Use one worker per attachment. Switching engines requires a
fresh attachment and the original input events. The player's built-in hook keeps its own worker.

The fast worker skips motion fitting for sections shorter than five drawings.
It can also stop after checking the first pair and sampling the section for
motion. In those cases it keeps the original drawings and omits the
unmeasured independent motion percentage.

The fast worker tracks corners and checks motion between adjacent drawings. With
`longShots` enabled, it can decide the first 36 drawings once it has seen the shot
continue past 48. Sections overlap by 12 drawings on each side. It can also read
video textures directly on supported devices. Which shots are smoothed and which
pictures stay original can differ from the default. If analysis fails, the original
video continues. Cadence never loads the other worker automatically.

During a rapid pan, the fast worker can start from a large shift measured
while looking for scene cuts. Each corner still needs a measurement in
both directions. If different parts of the picture move against each
other, Auto can keep the affected instants on their original drawings
and resume smoothing when the motion agrees again. A long pause before
a pan stays still even when the measured positions differ slightly.

With the fast worker, Custom keeps every warning on a pair of drawings
unless the relevant check allows it. Use `carried` for stationary detail,
`dragged` for motion against the camera and `blob` for an unsupported patch.
A frame error limit replaces the local patch check. Corner votes detect
direction directly and do not measure the percentage of pixels reversing
between output pictures. A foreground moving against a pan can also
prevent smoothing for the whole section. An explicit `independentPercent`
overrides that section decision. The `dragged` setting still applies to
individual pairs. Only the Keep preset can release warnings for a
camera step over 150 pixels at 1080p or a second motion track. A cut or
redraw without a verified camera step stays original in every mode.

## Use the existing player engine

Versions 0.10.73 through 0.10.75 expose `onOutput` in `@banou/media-player/engine`.
Use that callback on the player that owns the video element. A remote controller cannot supply
the fragments. If a parent page controls an embedded player, install Cadence inside the frame that
runs `startPlayback`. The controller needs no worker or decoder.

Supply a dedicated, initially hidden canvas positioned over the video. Give the two elements the
same rectangle and object fit. Place the canvas below subtitles and controls and set
`pointer-events: none` on it. Keep the player’s software video canvas separate.

```ts
import { startPlayback, type PlaybackOptions } from '@banou/media-player/engine'
import { attachCadence } from '@banou/cadence'
import workerUrl from '@banou/cadence/worker.js?no-inline&url'

export async function play(options: PlaybackOptions, canvas: HTMLCanvasElement) {
  const cadence = attachCadence({ video: options.videoElement, canvas, workerUrl })
  try {
    const player = await startPlayback({
      ...options,
      onOutput(output) {
        cadence.onOutput(output)
        options.onOutput?.(output)
      },
    })
    return {
      player,
      cadence,
      destroy() {
        cadence.destroy()
        player.destroy()
      },
    }
  } catch (error) {
    cadence.destroy()
    throw error
  }
}
```

Call `destroy()` on the returned handle when the source is replaced or the player is removed. Cadence only
copies what it keeps. It never transfers or mutates your buffers. The input order is `init`, then `run`
with the MediaSource timestamp offset and seek position in seconds, followed by complete fragmented MP4
appends and `end`. Each remuxer seek starts a fresh `run`. A plain video URL alone cannot supply these events.
If the first group after a seek starts at an open HEVC keyframe and arrives with pictures missing, Cadence
leaves that group on the original video and starts at the next keyframe (see the scope of this alpha).
Attach before the initial fragments when possible. Cadence remembers the first video timestamp across
seeks to keep the same drawing timing. A new initialization segment clears this information.

## Optional React integration

The optional `videoLayer` prop is available from `@banou/media-player` 0.10.76.
On 0.10.76 and 0.10.77 omit `bufferedEnd` from the return value below.
Keep this function stable across React renders. The player places the overlay below subtitles and controls
and destroys it on unmount. Removing the prop releases Cadence while the video keeps playing.

```tsx
import { MediaPlayer, type MediaPlayerLocalOptions, type VideoLayer } from '@banou/media-player'
import { attachCadence } from '@banou/cadence'
import workerUrl from '@banou/cadence/worker.js?no-inline&url'

const videoLayer: VideoLayer = (surface) => {
  const cadence = attachCadence({
    ...surface,
    workerUrl,
    onEvent(event) {
      if (event.type === 'original') console.info(event.reason)
    },
  })
  return { bufferedEnd: true, onOutput: cadence.onOutput, destroy: cadence.destroy }
}

export function Player(props: MediaPlayerLocalOptions) {
  return <MediaPlayer {...props} videoLayer={videoLayer} />
}
```

Pass your usual `read`, `size` and player assets to `Player`. The player can read from a file or an
asynchronous byte-range source. Cadence receives only the remuxed output and never calls `read`.

A layer attached during playback receives the current initialization and run. Earlier fragments
are available only if the host can replay them.

### Returning to a buffered ending

Cadence 0.1.0-alpha.8 and media-player 0.10.78 added support for returning to a
buffered ending. Earlier versions can play the final range without interpolation
after a backward seek. The player's built-in Cadence layer opts in automatically.

Hosts supporting buffered continuation can opt in with `bufferedEnd: true` on the object
returned by the video layer, or in the playback engine options. Earlier hosts can keep
sending the usual four events.

If a backward seek preserves a final buffered range, include `bufferedEnd: { from, to }`
on the new `run`. Use the exact range endpoints in media seconds. Only when the new
appends join that range and reading stops at the buffered end, send
`{ type: 'buffered-end', from, to }` with those same endpoints in place of `end`.
Start a fresh run before sending any more fragments. Send the ordinary `end` if the
remuxer reads through to the end itself.

The previous worker can give up to 1440 pictures (about 60 seconds) and 16 MiB of original compressed video
to the new run under the same initialization and timestamp offset. The packets count
against the 48 MiB input limit while waiting and expire after a minute without confirmation.
Cadence verifies the join and analyses the pictures again. A gap, mismatch or missing
keyframe leaves the unavailable portion on the original video.

## Picture rate

Pass `pictureRate` to `attachCadence` or call `cadence.setPictureRate(48)` during playback.
The frozen `CADENCE_PICTURE_RATES` array lists 30, 36, 40, 48, 60 and 120. The exported type
`CadencePictureRate` accepts those values. The default is 60. Any other number or a string throws
a `RangeError`. The setting leaves the video's clock, sound and playback speed alone.

Use a rate that divides the display refresh rate for even presentation. For example, both
36 and 48 divide 144 Hz. A higher picture rate costs more drawing time and queue memory.
At 120, allow about twice the queue memory of 60 at the same size and buffer duration.

A change applies to new checks. A future shot already in the buffer can change too if all the
requested pictures were checked. A shot being drawn, an ongoing long shot and queued pictures
keep their timing. A seek that starts another run uses the latest request.

- `cadence.stats().pictureRate` gives the current request. `effectivePictureRate` gives the
  nominal rate of the visible overlay, or `undefined` while showing the original.
- `cadence.plans()` describes each selected shot at its own grid. A shot event reports the
  initial decision. On plans and shot events, an omitted `effectivePictureRate` means 60 for
  a converted shot.
- A request for 120 can use 60, and 40 can use 30, if the higher rate fails the checks or the
  worker lacks time to check or draw it. After a slowdown Cadence tries the higher rate again
  after a minute on a suitable shot. Without enough verified pictures it keeps the original.

## Motion blur

Pass `motionBlur` to `attachCadence` or call `cadence.setMotionBlur('light')` while playing.
The frozen `CADENCE_MOTION_BLURS` array and the `CadenceMotionBlur` type expose the same three values.

| Setting | Exposure at 24000/1001 fps |
| --- | --- |
| `'off'` (default) | Sharp pictures |
| `'light'` | 10.4 ms, evenly weighted |
| `'sphinx30'` | 30.3 ms, weighted toward the centre |

The setting is independent of the picture rate. It applies to newly drawn pictures.
`cadence.stats().motionBlur` reports the request. An invalid value throws a `RangeError`.

Cadence follows the camera path within a single drawing. It keeps stationary graphics sharp.
It can also leave a picture sharp when it needs to match the video, the motion is too small,
or a check could not confirm the path. Enabling blur takes extra GPU time and one extra
picture of memory, about 8 MiB at 1080p or 32 MiB at UHD.

## Playback buffer

Set `bufferMs` in `attachCadence` or call `cadence.setBufferMs(500)` during playback.
Use whole milliseconds from 100 to 1000. The default is 300. The exported
`CADENCE_BUFFER_MS` gives the `min`, `max` and `default` values. Invalid targets
throw a `RangeError`. The target is independent of the display mode.

The worker transfers finished pictures to the page as soon as they enter the
lookahead window. It fills the selected buffer before the shot starts. If playback
reaches the shot before Cadence can join, it limits new work to 300 ms ahead
until the first picture is on screen. Decreasing the target lets pictures
already in flight play out. Increasing it never pauses playback to fill the queue.
During a long pan already on screen, the worker can prepare about two more
drawings in its timing reserve, up to five pictures at 60 fps. It still transfers each picture
only when it reaches the selected buffer window.
`cadence.stats().bufferMs` reports the target and `queued` counts waiting pictures.

At normal speed, 500 ms covers about 30 pictures at 60 fps, roughly 237 MiB
of 1080p RGBA pixels. At slower speeds the worker queues fewer pictures.
At faster speeds a small target can run out between clock updates. Cadence
reserves 80 ms of playback time, capped at 300 ms of video. When joining
or recovering mid-pan it reserves at least 180 ms at normal speed to match a
drawing and avoid flashing the original. The saved target stays unchanged.
A longer queue can cover a short worker stall if the shot is ready. A late approval, a gap
in the video or a busy page can still interrupt interpolation.

## Long shots

Cadence analyses shots longer than 360 source frames by default. At 24 fps
that is 15 seconds. It checks sections of about five seconds with one second
of overlap on each side. Each section has its own decision. A pan can start
or stop looking smooth partway through a shot. If adjacent measurements
disagree by more than a pixel at a corner, Cadence leaves the in-between
pictures at that join original.

Pass `longShots: false` when attaching, or call `cadence.setLongShots(false)`
to leave long shots original. Switching back on can restore sections already
checked in the buffer. It cannot recover pictures discarded while analysis
was off. Seeking into a shot leaves its incomplete opening original.

For long shots the checks below apply to each section including its margins.
Only the section's own pictures enter playback. If a section was declined
for independent motion before its picture checks ran, raising the limit
later cannot recover that section without a new analysis.

## Control the display

Choose `mode` when attaching, or call `cadence.setMode(mode)` while playing.

| Mode | Picture |
| --- | --- |
| `auto` (default) | Keep flagged frames original. Keep the whole shot original if more than half the in-between pictures fail. |
| `strict` | Keep the whole shot original if even one picture is flagged. An edge defect counts once it reaches 8 pixels into the frame here, and 16 in Auto. |
| `original` | Hide all enhancement while continuing to analyse the stream. |
| `keep` | Interpolate verified camera moves despite independent motion, frame errors and shot error. This can move drawings that should stay still or show other artifacts. |

You can also give `mode` or `setMode` an object. Each check accepts `'skip'` (original frame), `'shot'`
(original shot) or `'keep'` (interpolate despite the warning). Omitted checks use `'skip'`. A picture beside a skipped one
is skipped too where the picture would step back between them. For example,
this keeps the original shot if it would tear a drawing and uses a more sensitive edge check.

```ts
import type { Cadence } from '@banou/cadence'

export function chooseChecks(cadence: Cadence) {
  cadence.setMode({ torn: 'shot', edgeDepth: 4 })
}
```

| Option | Meaning |
| --- | --- |
| `edge` | Missing or mismatched detail at the edge of a frame |
| `blob` | A patch with too many invented pixels |
| `stuck` | Moving detail left in place |
| `torn` | A torn outline or moving drawing |
| `carried` | Motion applied to a drawing that should stay still |
| `dragged` | A change in motion that the interpolation reverses. Normally `'skip'` requires a reversal at a neighbouring change too. Across a short hold, most of the motion at the two steps together must reverse. |
| `edgeDepth` | Minimum depth at which an edge defect counts, an integer from 1 to 32 pixels, default 16 |
| `fallback` | Keep the shot original when the skipped share exceeds `heldPercent`, default true |
| `heldPercent` | Maximum share of skipped in-between pictures before fallback, default 50 |
| `frameErrorPercent` | Maximum share of unsupported pixels on an in-between picture. Overrides the `blob` test for a 15 by 15 pixel patch with more than 100 unsupported pixels. Omit to keep that test. |
| `shotErrorPercent` | Maximum mean share of unsupported pixels over all in-between pictures, including skipped ones, default 1 |
| `reversedPercent` | Maximum share of the moving detail that is taken back at a change of source frame, default 10 |
| `dragEverywhere` | With `dragged: 'skip'`, check each change of source frame even when the shot average passes, default true |
| `independentPercent` | Maximum share of the picture that holds still or follows another motion during a camera move. Omit for Auto's test, which requires less than 3%, or 0.5% in a small video. |

All percentages take numbers from 0 to 100, including decimals. A value exactly at a custom limit
passes that check. For example, to allow up to 3% unsupported pixels both on one frame and across the shot,
call `cadence.setMode({ frameErrorPercent: 3, shotErrorPercent: 3 })`. A pixel is unsupported when neither
source frame accounts for its colour at that position under the measured motion. A compact visible defect
can fit within a small percentage. Other checks continue to apply. Setting `blob` to `'keep'` leaves the
shot average in force. Setting it to `'shot'` rejects the whole shot if any frame crosses the frame limit.

With `dragged: 'skip'`, one step that reverses most of the moving detail and exceeds
`reversedPercent` can also cause a skip in three cases.

- During a pan, if that step runs more than a pixel backwards along both neighbouring steps,
  Cadence skips the pictures inside it. Both neighbours must move at least a pixel.
- At the first or last step, a drawing that stays in place can confirm the reversal. If
  `carried: 'skip'` catches it inside the step, Cadence also skips the other in-between
  pictures of the step and its extension to the cut. If some motion continues,
  this requires evidence on every drawing represented inside that step.
- When the camera holds for two to four drawings at a cut, the smooth path passes through that
  position halfway through the hold. Beyond the first or last such position, Cadence skips
  pictures where extending the adjacent step would move a corner by more than half a pixel.

Independent motion is a separate measurement. Auto requires less than 3%, and less than 0.5% in a video of up
to 960 pixels wide or 540 high, where thin lettering is too soft to be found. Credits, a caption, black bars
or another graphic that stands still stays where it is while the picture moves behind it. Such a graphic can hide
ground that no neighbouring picture shows. An in-between picture is skipped where that ground would show more than half
a pixel off, so under a fast camera large text can leave the whole shot original.
On a shot Auto leaves original for its independent motion, Keep and your own limit check
the pictures only when the fastest motion is at least 0.6 pixel a frame and the camera move covers at least
0.6% of the picture.
If all sampled steps favor stationary detail on at least 0.5% of the picture,
the proposed move needs three direct matches between adjacent source pictures.
This check applies when there are at least three distinguishable steps to sample.
If the motion fails this check, the whole shot stays original even in Keep.
The Keep preset allows both independent motion and shot error up to 100%. Choosing `'keep'`
for each individual check in Custom still respects Custom's separate percentage limits.
For example, `cadence.setMode({ independentPercent: 5 })` lets Cadence check a whole-picture move
even where 4.5% of the frame appears to hold still. This can move a drawing that should stay in place.
It never enables the layered renderer. When you raise the limit or choose Keep, the worker can finish
the frame checks for a buffered camera move it previously declined for independent motion. It reuses
the measured tracks, reads the buffered packets again and verifies the pictures. Playback continues
on the original while the checks run. Pausing can give a current shot more time. Lowering or removing
the limit immediately rechecks eligibility. Unverified pictures and incomplete checks stay original.

Invalid options throw before changing the current mode.
`cadence.plans()` returns the selected shots in the current buffer, each with `start` and `end` in seconds,
`outputs` and `heldOutputs`. Read it on your UI refresh. It is empty while a new selection is pending,
in Original mode, after a new remuxer run and after shutdown.

Within a pan, Cadence draws flagged pictures unchanged on the same canvas as the
interpolated ones. This keeps the checked movement between holds without switching
surfaces for every flagged picture. Leading and trailing holds use the video element.
`heldOutputs` lists the original pictures for your current settings. The `shot`
event and `stats().held` report Auto's flags.

`cadence.decisions()` includes both selected and declined shots under the current settings. A part that was
`skipped to keep up` is one entry, whatever shots it holds, and has no `shot` event. Each entry
has `start`, `end`, `converted`, `reason` and, where measured, `independentPercent`. Match the video clock
against `start <= video.currentTime && video.currentTime < end`. Check `cadence.stats().visible` for
whether the overlay is actually shown. A mode change or new run clears decisions until the worker replies.

For a long shot the worker emits a `shot` event per section. Its `piece` gives
the zero-based `index`, the parent `shotStart` in seconds and whether this is
the `final` section. Plans and decisions give the section index as `piece`.
An event reports Auto's flags when the section was checked. Read the current
plan for holds added or released at a join.

`cadence.stats()` returns a snapshot. `longShots` reports the setting and `pieces`
counts section events. `shots` counts each reported parent once, even if the
first section left the buffer before it could be reported. `approved` counts
the parent once if Auto approved any reported section. `held` counts Auto's flagged outputs.
A shot analysed again in a new run counts again. A shot left for lack of time can still convert after a pause
or a jump back, and one without a camera move after a second search. Only `plans()` and `decisions()` show that:
its event and these counters stay as they were.
`received` counts active pictures delivered to the page, `shown`
counts transfers to the visible canvas including unmodified source copies, `queued` counts waiting pictures, `expired` counts late or excess
pictures and pictures passed over while matching a late start, and `discarded` counts interruptions
such as a seek. The browser's compositor and display can
still skip a refresh. Use `video.getVideoPlaybackQuality()` separately for the source video's dropped frames.
After a gap in a pan the player waits for a continuous queue and a matching drawing
before returning to Cadence. If the browser reports conflicting video timestamps,
the player can stay on the original through nearby holds until the timestamps
agree consistently. An interpolated scene on the timeline can therefore include
short intervals of original playback.

Cadence can sample a 64 by 36 grid on up to eight video frames per run to match the host's colours.
If the browser's 2D canvas misses a brightness change, the worker can measure a GPU copy at the
same presentation time. At most one such frame is in flight. All samples stay local. The video
continues playing while the first comparison finishes. The overlay waits for at most 0.8 seconds
of playback or 0.8 seconds of video, whichever is shorter, then keeps one conversion throughout
the pan.

`displayColour` reports `bt709`, `bt601`, `bt601-truncated`, `bt709-srgb` or `bt709-srgb-truncated`
once available. Cadence uses the declared BT.601 matrix or defaults to BT.709
until it can compare colours. The `srgb` variants match a measured brightness curve.
The `truncated` variants compensate for a player dropping the low bits of ten-bit video.
These adjustments affect display only. The motion checks always use the original source planes.

When entering mid-pan, the surface timestamp usually identifies the drawing. If that timestamp lags
by more than a frame and a half, Cadence needs both a matching presentation timestamp and matching
pixels. It can compare a 160 by 90 grid from the video and the checked picture up to eight times
per pan between interruptions. These samples also stay local and are discarded immediately.

`onEvent` reports `ready` with the decoder, `shot` with the interval in seconds and default decision,
or `original` with a fallback reason, which holds until the next `ready`. When the graphics card failed,
for example because other programs filled its memory, Cadence starts afresh ten seconds later with the
next fragment that arrives. What was buffered by then stays original. Each further failure doubles that
time until the next `run`. If the worker script fails before its first reply, Cadence can try
once more on fresh video after the same delay. Playback keeps its position and settings.
Ending the stream or detaching cancels that retry.
Packets that Cadence cannot convert, for example at another frame rate, keep
the original until then. A positive decision can refer to a future shot. For each shot
`outputs` is the number of planned pictures, `held` is the number kept original and `heldOutputs`
gives their zero-based positions within that shot. Shots without an Auto plan have zero outputs. Changing
settings leaves these events and the Auto counters unchanged. `cadence.destroy()`
stops the worker, closes queued bitmaps, removes listeners and hides the canvas. It is safe to repeat.

## Scope of this alpha

- Clear SDR video at the source resolution, limited-range BT.709 or BT.601, 4:2:0 and a continuous 24 or
  24000/1001 fps timeline. Decimal 23.976 timestamps are also supported. At a nominal rate of
  60 pictures per second the target is 2.5 pictures per source frame. Every rate uses the
  actual presentation timestamps.
- The worker measures the complete picture on a 1920 by 1080 grid, then moves the
  original drawing at its display size. It preserves the aspect ratio, including
  anamorphic video. A square-pixel 4K UHD video gets a 3840 by 2160 overlay.
  The overlay scales down proportionally above 8,388,608 pixels or 8192 pixels
  on a side. A 7680 by 4320 input uses a 3840 by 2160 overlay.
  The video element always keeps the original. One decoded picture
  must fit in 128 MiB. Rotated, cropped or protected tracks stay original.
- Requires a working WebGPU adapter, worker rendering and a host that can play the original video.
  The built-in path uses WebCodecs for 8-bit H.264 when the decoded I420 planes are accessible.
  Above 2,073,600 source pixels, Cadence prefers the optional decoder to avoid slowing
  the audio clock while reading large pictures. If the module cannot load or lacks
  size support, Cadence can still use verified WebCodecs reads.
- For 8-bit H.264 when the browser returns RGB, or 8/10-bit HEVC, supply the optional decoder with
  `decoderUrl: '/cadence-video.wasm'`. Host that asset yourself. It is separate from the npm archive and
  loads only when needed. Replace older decoder files when upgrading. A decoder
  without the `dimensions` export supports only 1920 by 1080. The module assumes
  limited-range BT.709 when the bitstream omits the colour tags.
- H.264 needs an IDR picture at least every 480 frames (20 seconds at 24 fps). Open-GOP H.264 (x264
  `--open-gop`), whose later random access points are not IDR pictures, therefore stays original. When
  480 frames arrive after an IDR picture without another one, the host gets `original` with the reason
  "No usable random access point in twenty seconds." A run that starts after a seek in such a video
  waits for an IDR picture: it converts nothing and sends no event.
- After a seek into an open HEVC group (a CRA picture followed by leading pictures), `@banou/media-player`
  0.10.82 can hand over that group with pictures missing. Cadence leaves that group on the original video
  and starts at the next keyframe. No frame number or time comes from the dropped group. A missing picture
  anywhere else, or in a group that does not start at an open keyframe, still ends the run with `original`.
- Supplying `decoderUrl` also enables an optional WebAssembly SIMD comparison inside the worker.
  It checks the two native I420 reads during analysis and display at the source resolution.
  This check needs no download. If SIMD is unavailable or the browser rejects the private
  buffers, the worker compares the same bytes in JavaScript. Hosts that disallow WebAssembly
  can omit `decoderUrl`.
- The overlay is hidden during pause, buffering, seeking, a hidden tab and native video picture-in-picture.
  During a visible pause, analysis can start on verified pictures from the first
  closed H.264 group through 1080p while more packets arrive. The worker still
  waits for a cut or the actual end before judging a whole shot. Replaying can
  finish pending analysis and revisit shots that ran out of time. A pause or switch to Original can retain the current
  shot's decoder and textures within the existing budget, so playback can resume without starting at
  the last keyframe. In the background the worker accepts buffered input and suspends analysis between
  operations. The display device is released in the background and at the end.
  Returning to the tab or replaying can take a moment to prepare new pictures.
- Auto leaves a shot original when 3% of the picture or more holds still or moves on its own (0.5% in
  a video of up to 960 pixels wide or 540 high). It also checks for fixed
  patterns that could flicker when the camera moves by exactly one repeat.
  The frame checks support up to eight moving tracks plus the stationary track.
  Shots beyond that track limit and incomplete shots
  stay original. Checking resumes at the next shot. Unsupported formats stay original.
  Slow hardware can leave more shots original. WebGPU availability alone cannot guarantee 60 fps.
- During a pan, a change of pose can pull the camera sideways. A turn
  can also look like a new pose. Cadence rechecks doubtful steps on the
  same part of the picture, both for continuous pans and for pans that
  move every two or three drawings. At a fade it checks several steps
  together. If the film confirms a rest where the camera was expected
  to start or finish moving, the drawing stays in place. Cadence keeps
  two camera estimates separate when combining them would turn a
  measured stop into a brief movement back.
- When a zoom changes speed and the tracker loses the painting, Cadence can
  measure adjacent drawings again over the whole picture. This requires one
  clearly dominant zoom. The recovered move ends where the drawings no longer
  confirm it.
- A shot whose independent motion reads within a fraction of a point of Auto's limit on one graphics card
  can be decided differently on another. When that limit was 0.5%, on seven measured episodes (5,444
  shots), a Mac with an Apple GPU and a PC with an RTX 5090 decided 4 shots differently, apart from
  shots given up for time.
- The offline converter allows less than 0.5% of independent motion, so Auto converts pans that it leaves
  original. The small part of the picture that does not follow the camera is then carried with it on the
  pictures between source frames. In eight episodes about 100 shots convert this way. Text, bars or another
  graphic standing still over the moving picture stays in place, or the shot stays original. In the middle of a
  move Auto can miss one that shows for up to 0.6 seconds (a small one 0.8), or up to 1.5 in a shot of 15 seconds.
  It can also miss one that the camera carries by less than a pixel or two while it shows. The pictures in which a
  missed one would shake by half a pixel or more stay original, but for a few while it is still faint. In a video of
  up to 960 pixels wide or 540 high they do only from 3 pixels of a 1080p picture on.
- The stream retains at most 90 seconds or 256 MiB of compressed video. Chrome itself refuses to hold more
  than about 150 MB of a video. `@banou/media-player` up to 0.10.85 then restarts its stream about once a
  second, so above about 25 Mb/s most shots stay original there. Later versions wait for room instead.
  Input waiting for the worker is capped at 48 MiB. With WebCodecs, analysis and display share up to 180
  decoded frames within 640 MiB during active scans. At most 120 spare frames remain when idle.
  The checks of a shot can also keep copies of the frames they compare, up to
  86 where one part stands still, 267 MB at 1080p and 535 MB at 10 bit or 4K, and about 105 where another part moves on
  its own. The display can take an entire checked shot when it is ready to start preparation, or
  at the end of the video. Otherwise the scanner can reuse the space immediately. With
  portable decoding, analysis and display share up to 240 frames within 1,280 MiB. Each of the two background
  decoders can have up to 32 of these on loan. For a while one loan, at most 192 MiB, can come on top. The presentation queue
  has room for 24 images at 60 fps with the default buffer and 66 with the largest buffer.
  At 120 fps those capacities are 48 and 132. The limit includes 100 ms for timing variation.
  Each queued 4K UHD picture costs about 32 MiB.
  GPU buffers and the decoders use additional memory. This is a desktop trial.
- For large pictures Cadence can prepare a nearby checked pan while the video is
  paused and visible. An extra portable decoder can prepare its next drawing while
  the GPU renders the current one. For complete large shots, the renderer can prepare
  two consecutive pictures on separate canvases. A request for 120 fps uses five
  canvases at every size. Each extra canvas uses about 32 MiB for a 4K UHD image. Playback stays on the original until the overlay
  has a matching picture. Slow decoding can still interrupt a pan.
- For a complete shutdown remove the layer or call `destroy()`. The Original comparison mode keeps doing work.
