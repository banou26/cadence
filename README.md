# cadence

Convert 24 fps hand drawn anime to 60 fps so that **camera motion becomes smooth while drawn
animation keeps the timing the animator gave it**. A drawing held for two or three input frames
stays held. Nothing is ever cross faded between two drawings.

The hard rule the whole project is built around:

> Every output pixel is one source pixel resampled. Never a temporal blend of two drawings, and
> never a pixel invented by a model.

## Where we are

Step one, and nothing else matters until it is right: **recover the full background of a shot**.
Where a character stands in front of the painting in one frame, fill that place with the real
pixels the camera saw at another frame, once the character moved. This is not inpainting in the
generative sense and no model invents anything. Where nothing in the whole shot ever observed a
region, the plate says `unknown` and reports the area.

## Layout

    tools/     mining real footage: scan an episode, rank shots, cut one out, look at it
    cadence/   the library. io.py is the only sanctioned way to read a frame
    eval/      the scoreboard: manufacture ground truth, score against it, watch the result
    probes/    one off measurements of the real footage, kept because the numbers set thresholds
    work/      frames, scans and outputs (not in git)

## Running anything

    ./py <script>

`./py` is the project python. NixOS has no global `/usr/lib`, so the loader path that pip wheels
need is resolved once from `shell.nix` and cached. Plain `python3` has no numpy.

## Two traps already paid for

**PIL silently truncates the 16 bit frames to 8 bit.** No warning, no error, just half the
precision gone. Read frames only through `cadence.io.load16`, which uses cv2 and refuses anything
that is not uint16.

**A frame difference cannot tell a cut from a fast pan.** A pan changes nearly every pixel and
outscores many real cuts. Two continuous shots were rejected as "containing a cut" before the
rule moved to luma histogram distance, where within shot pairs sit at 0.011 median and cuts at
0.53 and above.

## The scoreboard

There is no ground truth background for a real anime shot, so we make one: paste an opaque
occluder onto a real shot, keep the untouched original, and score the builder on pixels it was
never shown.

    ./py eval/make_occluded.py work/shots/market-pan work/occ/market-sweep --mode sweep
    ./py eval/score_plate.py   work/occ/market-sweep work/out/market
    ./py eval/preview_plate.py work/occ/market-sweep/frames work/out/market out.mp4 \
         --truth work/shots/market-pan

`--mode sweep` hides pixels that other frames do see, so everything is recoverable.
`--mode static-bg` pins the occluder to the background so those pixels are never revealed by
anything: the only correct answer there is `unknown`, and a high recovery percentage means
pixels were invented.

The scorer reports a **passthrough** number beside the PSNR: how much the output resembles the
occluded input inside the hidden region. A builder that does nothing scores 9.36 dB against
truth and 99 dB against its own input, and the scoreboard prints FAIL with an 89 dB margin. That
number exists so a broken builder cannot pass quietly.
