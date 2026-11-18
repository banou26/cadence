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
| market-pan | 117 | pan on ones, about 25 px a frame, drawings on threes that move with the camera |
| street-busy | 100 | backdrop slides 11.5 px a frame, drawings hold still on screen, glows |
| long-pan | 169 | three paintings at different speeds, defocused trunks, falling snow |
| s1-day-pan | 43 | accelerating tilt on ones over a walking figure drawn on threes |
| s1-day-busy | 56 | zoom that steps on threes, then twos |
| cart-parallax | 105 | several cels sliding at different speeds, everything stepping on threes |
