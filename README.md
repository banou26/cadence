# cadence

Convert 24 fps hand drawn anime to 60 fps so that **camera motion becomes smooth while drawn
animation keeps the timing the animator gave it**. A drawing held for two or three input frames
stays held. Nothing is ever cross faded between two drawings.

Current research checkpoint and resume instructions: [HANDOFF.md](HANDOFF.md).
The active whole-shot architecture is described in [DECOMPOSITION.md](DECOMPOSITION.md).
It is not yet an artifact-free general-anime solution.

The core `test/` workflow also runs in TypeScript using OpenCV 5 WebAssembly.
See [the migration report](test/TYPESCRIPT.md) for commands, measured Python
differences, performance and the remaining Python research modules.

The new native experiment is documented in [NATIVE.md](NATIVE.md). Run
`./py tools/layered.py <shot-dir> <out-dir>` for the independent source-anchored
renderer, or `./py eval/bench_layered.py` for tests with known intermediate frames.
It does not yet meet the no-artifacts target; measured failures and viewing copies
are recorded in [NATIVE_RESULTS.md](NATIVE_RESULTS.md).

The original plate pipeline below uses this restriction:

> Every output pixel is one source pixel resampled. Never a temporal blend of two drawings, and
> never a pixel invented by a model.

## The pipeline

    tools/scan_shots.py    measure a whole episode once (67 s), per frame statistics
    tools/cuts.py          turn that into shots, ranked by how much background evidence they carry
    tools/extract_shot.py  cut one shot out to lossless 16 bit frames, and verify it is one shot
    tools/peek.py          look at it

    tools/motion.py        solve where every background plane is, in every frame, and PROVE it
    tools/mosaic.py        recover the whole scene's background as one image
    tools/convert.py       24 to 60: camera resampled continuously, drawings held

    eval/                  the scoreboard (see below)
    cadence/               the library. io.py is the only sanctioned way to read a frame

Run anything with `./py <script>`. That is the project python: NixOS has no global `/usr/lib`, so
the loader path pip wheels need is resolved once from `shell.nix` and cached.

Dependencies are managed with [uv](https://docs.astral.sh/uv/). `pyproject.toml` lists them,
`uv.lock` pins every package they pull in, and `.python-version` pins the interpreter.
`nix-shell --run 'uv sync'` creates or updates `.venv` to match the lock exactly, and
`uv add <package>` adds one. The SAM 2 group expects the checkout at `work/models/sam2`.

## How it works, in four claims

**Per background plane the motion is pure translation.** Measured: affine and homography buy at
most 0.026 px and actually RAISE photometric error where parallax exists. Anime is composited from
stacked layers panning at different rates, so a shot can carry several paintings at once: one
measured five, from 0.92 to 22.9 px per frame.

**A registration that is quietly wrong reports healthy residuals the whole way.** Fitting one
global motion to a multi plane shot accumulated 357 px of error while every individual pair
reported 0.245 px. So the solved path is checked against wide independent tile matching that never
sees the chain, and a shot that fails is refused rather than registered badly.

**The plate is provenance, not colour.** Every mosaic pixel records WHICH SOURCE FRAME it came
from. A blend is not expressible, so the no invented pixels rule is enforced by the data structure.
Default is unknown; a pixel becomes known only when a real donor is positively found.

**The painting is what a place HOLDS, not what most frames show.** Where something covers a place
for most of the frames that see it, a median is that thing, and the frames showing the painting
become the outliers that get thrown away. Instead the painting is found as the longest run of
consecutive observations holding one value, so a minority is as admissible as a majority.

## The scoreboard

Two independent tests, both with real ground truth on real footage.

    ./py eval/make_occluded.py work/shots/market-pan work/occ/sweep --mode sweep
    ./py eval/score_plate.py   work/occ/sweep work/out/plate
    ./py eval/bench_region.py  work/out/street-mosaic

`make_occluded` pastes our own opaque occluder onto a real shot and keeps the untouched original,
so we know exactly what is underneath. It reports a **passthrough** number beside the PSNR: a
builder that does nothing scores 9.36 dB against truth and 99 dB against its own input, and the
scoreboard prints FAIL with an 89 dB margin.

`bench_region` is the majority occlusion case: a patch of forest that bears cover in most of the
93 frames that see it, where one frame shows it clean and is therefore ground truth. Passing needs
coverage AND fidelity, because the two ways of failing are opposite.

## Traps already paid for

**PIL silently truncates the 16 bit frames to 8 bit.** No warning. Read frames only through
`cadence.io.load16`.

**A frame difference cannot tell a cut from a fast pan.** A pan changes nearly every pixel and
outscores many real cuts. Cut detection keys on luma histogram distance instead.

**An iterative solver quietly stops short on a long chain.** LSQR at its default limit returned a
total travel of 4.6 px for a shot whose steps sum to 1747.7 px, and reported no error. The normal
equations are solved directly.

**A GAP drops its constraint and disconnects the chain**, so the frames after it are held by
nothing and collapse toward the origin. A weak constant velocity prior spans every gap.

**A check that a never revealed pixel was never revealed is circular.** It is how the pixel got
the label. Verify against a frame that shows the place instead.

## What is not done

Multi plane shots are refused rather than guessed at. Zooms are outside the translation model.
Something that never moves relative to the painting is never disoccluded, so no temporal method
recovers what is behind it, and a standing figure survives into the plate; breaking that tie needs
a non temporal source of evidence.
