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

With **Anime** on, open **Advanced → Playback buffer** to choose how far ahead
Cadence queues finished pictures. You can change it while watching, from 100 to
1000 ms. The default is 300 ms. If a pan briefly switches back to the original,
try 500 ms. At 1× and 60 fps that holds about 30 pictures, or 237 MiB of pixel
data at 1080p. A larger buffer can cover a short worker delay once a shot is ready.

The same controls are available in [Ripple](https://torrent.fkn.app/), including when
Stub opens a title there. Stub can suggest the profile for each title. **Use automatic**
restores its suggestion after a manual change.

The [npm alpha](./web/library/README.md) analyses buffered video as it plays. It uses the fragmented
MP4 already produced by `@banou/media-player`. No prior pass or sidecar file is needed. The
[React example](./examples/media-player/README.md) includes a live shot timeline and a comparison with
the original. See [the browser project](./web/README.md) for build instructions and the reference player.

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
video into shots, converts each the same way and writes one video with the sound, plus `shots.json`.

`./run` is the project's Python with the GPU libraries on NixOS. A shot is a folder of `f%05d.png` frames.
