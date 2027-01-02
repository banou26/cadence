# Convert a video offline

Use Python 3.14 and an NVIDIA GPU with a driver that supports CUDA 13. Install FFmpeg with
`libx264` and make sure `ffmpeg` and `ffprobe` are on your PATH. The Python dependencies include
the CUDA build of PyTorch.

Run these commands from the repository root. The `./run` wrapper sets the library path for NixOS.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run -m cadence.episode video.mkv --start 00:03:30 --duration 120
```

This converts two minutes starting at 3:30 and writes a video with sound and a `shots.json` report under `out/`.
Add `--complete` to include the source’s audio, subtitles, fonts and chapters in a Matroska file.

## Work with a single shot

A shot is a folder of frames named `f%05d.png`. Replace `market-pan` with the name of your folder under `work/shots/`.

```sh
./run -m cadence convert work/shots/market-pan
./run -m cadence evaluate work/shots/market-pan
./run -m cadence all
```

`convert` writes a side-by-side video and `summary.json`. The report says `moved` when the whole picture moves together
and `repeat` when Cadence keeps the source timing. The experimental `layers` and `planes` modes require `--mode`.
`evaluate` scores a shot against its controls. `all` processes every shot under `work/shots/`.

For stationary credits over a slow pan, `--fault still=local` can restore strokes that shift by less than a pixel.
If a stroke still moves too much, Cadence holds the drawing. This option adds analysis time and is off by default.
The browser cannot replay these local corrections.

The [design notes](../DESIGN.md) describe how long shots are split into overlapping pieces.
The [browser testing guide](../web/TESTING.md#replay-reported-scenes) covers saving and replaying short scenes.
