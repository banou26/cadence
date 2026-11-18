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
```

`./run` is the project's Python with the GPU libraries on NixOS. A shot is a folder of `f%05d.png` frames.
