# Cadence

Converts 24 fps anime to 60 fps. Camera moves, multiplane slides and zooms become continuous; every drawing
stays on screen exactly as long as the animator held it. No frame is synthesised by blending two drawings:
each output frame is one source frame, with its layers moved to where the motion puts them at that instant.

How it works is in [DESIGN.md](./DESIGN.md).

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
whole frame is one moving image), `layers` (a backdrop moving under drawings), `planes` (several paintings
sliding at different speeds) or `repeat` (nothing it trusts: the source's own timing). `cadence.episode` cuts a
video into shots, converts each the same way and writes one video with the sound, plus `shots.json`.

`./run` is the project's Python with the GPU libraries on NixOS. A shot is a folder of `f%05d.png` frames.
