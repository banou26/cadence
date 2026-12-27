# Cadence

Converts 24 fps anime to 60 fps. Camera moves of the whole picture (pans, tilts, zooms) become continuous;
every drawing stays on screen exactly as long as the animator held it. No frame is synthesised by blending
two drawings: each output frame is one source frame, moved to where the motion puts it at that instant. A
backdrop that slides under held drawings plays as the original for now (DESIGN.md, section 6).

How it works is in [DESIGN.md](./DESIGN.md).

## In a web player

Open a local file in [Player](https://player.fkn.app/) and enable **Settings → Cadence**.
The arrow beside the switch opens the profiles and checks. With **Anime** on, try
**Auto** first. Checked camera moves can become smoother while the original drawings
keep their timing. **Anime** off selects FlyHigh for other video.

Live analysis works across source sizes, including older 4:3 and anamorphic SD
video. The overlay keeps the video's aspect ratio. It uses the original pixels
through 4K UHD and scales larger pictures to fit the GPU working buffers.
The [supported formats](./web/library/README.md#scope-of-this-alpha) describe
the frame rates, colour and decoder requirements.

If a pan briefly switches back to the original, try **Advanced → Playback buffer**
with **Anime** on. You can change it while watching, from 100 to 1000 ms. The
default is 300 ms. Try 500 ms first, then 700 ms for longer pauses in frame
generation. At 1080p, 60 fps and 1× speed those settings queue about 30 and 42
pictures, using about 237 and 332 MiB of pixel data respectively.

If a pan stays original throughout, read the status above the scene timeline.
A bigger buffer only helps once Cadence has finished checking a shot. Pausing
briefly gives it more time to analyse buffered video, and jumping back a few
seconds can give a pan that came too late another chance. A computer that cannot
keep up skips parts of the video, to have the scenes after them ready in time. If **Auto** found
independent motion, try **Interpolation → Keep interpolation**. This lets
Cadence move the whole picture, including drawings meant to hold still.
Keep still requires a verified camera move. When every sample favors
stationary detail, Cadence looks for three visible steps confirmed by
adjacent drawings. With fewer matches the shot stays original.

The same controls are available in [Ripple](https://torrent.fkn.app/), including when
Stub opens a title there. Stub can suggest the profile for each title. **Use automatic**
restores its suggestion after a manual change.

The [npm alpha](./web/library/README.md) analyses buffered video as it plays. It uses the fragmented
MP4 already produced by `@banou/media-player`. No prior pass or sidecar file is needed. The
[React example](./examples/media-player/README.md) includes a live shot timeline and a comparison with
the original. See [the browser project](./web/README.md) for build instructions.

For playback regressions, [save and replay a short scene](./web/README.md#replay-reported-scenes).
Each private clip keeps the original release filename in its Matroska title. The installed-player
check replays the clips when the local archive is present.

## Run

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
./run -m pytest                                                       # synthetic tests
./run -m cadence convert work/shots/market-pan                        # writes out/<NNN>-.../
./run -m cadence evaluate work/shots/market-pan                       # scores next to their controls
./run -m cadence all                                                  # every shot under work/shots
./run -m cadence.episode <video> --start 00:03:30 --duration 120      # a stretch of an episode, with sound
```

`convert` picks one mode per shot and says which in the side by side video and in `summary.json`: `moved` (the
whole frame is one moving image) or `repeat` (nothing it trusts, or a kind that is switched off: the source's
own timing). `layers` (a backdrop moving under drawings) and `planes` (several paintings sliding at different
speeds) are made only when asked for (`--mode`). `cadence.episode` cuts a
video into shots, converts each the same way and writes one video with the sound, plus `shots.json`. A shot over 360
frames (15 s) is converted in overlapping pieces as its frames come (cores of 120 frames, read with 24 more on either
side), each judged as a shot is (DESIGN.md, "Shots over 360 frames: pieces").

For stationary credits over a slow pan, the offline converter accepts `--fault still=local`.
On shifts under one pixel it can restore a stroke from the nearest drawing while the background
keeps moving. If the stroke still moves too much, the output keeps the original drawing.
This option takes extra analysis time. It is off by default and applies only to the offline
conversion. The browser record format cannot reproduce a correction to part of a picture.

`./run` is the project's Python with the GPU libraries on NixOS. A shot is a folder of `f%05d.png` frames.
