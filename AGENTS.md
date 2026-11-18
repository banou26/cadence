# Cadence

24 fps anime to 60 fps: compositing motion resampled continuously, drawings held on the animator's timing.
Restarted from scratch on 2026-11-19 at the owner's request. The earlier TypeScript tree is the branch
`archive/pre-restart-2026-11-19`, the Python tree before it `archive/pre-rewrite-2026-09-22`. Do not port
code from either; their measured facts are in `~/dev/agent/projects/cadence.md`.

Read `DESIGN.md` before changing anything. It is the contract between the modules.

## Working here

- Python 3.14, PyTorch on the GPU. Always go through `./run` (it sets the library path NixOS needs):
  `./run -m pytest tests/test_x.py`, `./run -m cadence ...`. First setup: `python3 -m venv .venv &&
  .venv/bin/pip install -r requirements.txt`.
- Cap memory on every test or shot run: `~/dev/agent/rigs/capped-run/capped.sh -m 12 <name> ./run ...`
  (12 GiB because a 1080p shot is held whole). Keep one process under 8 GiB of GPU memory; other runs share
  the card. A test that proves a bound ends by itself.
- Tests are synthetic and live in `tests/`. A fix comes with a test that fails without it.
- Functions and plain data (`NamedTuple`, `dataclass` without methods), no classes with behaviour. Type hints
  on public functions. A docstring on what another module imports, saying what it promises; no other comments
  unless the code is truly non obvious.
- Footage is in `work/shots/<shot>/f%05d.png` (16 bit RGB, 1920 x 1080, 24000/1001 fps). Never write to
  `work/` or `test/`; they hold the owner's assets and old results.
- Results go to `out/<NNN>-<date>-<time>-<shot>-<what>/` through `cadence.io.run_folder`, never loose files.
- No media in git. Commits: `feat: ✨Title`, at most 72 characters, no body, no attribution. Stage by path.

## Shots

| shot | frames | what it is |
| --- | --- | --- |
| market-pan | 117 | one pan on ones, 21 to 25 px a frame, drawings on threes that move with the camera: one moving image |
| street-busy | 100 | backdrop slides 11.5 px a frame, drawings hold still on screen, glows, a flash: two layers |
| long-pan | 169 | six paintings at -66, -23, -9, -5, -2 and -1 px a frame, a defocused trunk, falling snow: planes |
| s1-day-pan | 43 | a figure tilting on ones up to 92 px a frame, redrawn every third frame 22 px to the side, over a slower blurred background: two layers with a moving front |
| s1-day-busy | 56 | one zoom that steps on threes, then twos (the head follows the same zoom): one moving image on a stepped track |
| cart-parallax | 105 | steps on threes, every step a redraw that carries the travel: animation, left as it is |

Every frame also carries a shared shake of 0.1 to 0.6 px on ones.

## The machine is shared

The owner plays games on this machine while agents work. When a game is running (`pgrep -f steamapps`), keep at
most three agents in flight, one job per agent, and make sure the session's process tree is held at nice 19 on
CPUs 6, 7, 14 and 15 (the lead runs a loop for that). Heavy load has crashed the owner's game before.
