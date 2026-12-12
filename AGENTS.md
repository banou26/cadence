# Cadence

24 fps anime to 60 fps: compositing motion resampled continuously, drawings held on the animator's timing.
Restarted from scratch on 2026-11-19 at the owner's request. The earlier TypeScript tree is the branch
`archive/pre-restart-2026-11-19`, the Python tree before it `archive/pre-rewrite-2026-09-22`. Do not port
code from either; their measured facts are in `~/dev/agent/projects/cadence.md`.

Read `DESIGN.md` before changing anything. It is the contract between the modules.

Automatic mode converts only shots that move as one image (`moved`). The layered kind is switched off
(`cli.AUTO_LAYERS`, DESIGN.md section 6) until a rebuild can prove a layered shot clean.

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
- A whole episode: `./run -m cadence.episode <video> --start 0 --duration <s>`. With `--complete` it also writes
  the Matroska file with the source's sound, subtitles, fonts and chapters; `./run -m cadence.episode out/<run>`
  makes that file for a run already made.
- No media in git. Commits: `feat: ✨Title`, at most 72 characters, no body, no attribution. Stage by path.
  Run the tests to a log and read the exit code before a commit: a pipe into `tail` hides a failure.
  When several agents work here the index is shared: commit in one command with a pathspec
  (`git commit -m "..." -- <paths>`), never a separate `git add` (a staged file was swept into another
  agent's commit under its title on 2026-11-20).
- Run test files one at a time; a whole suite under load has hung on an encoder.
- Motion is measured (phase correlation per pair, a residual against a step a quarter pixel off), never read
  off thumbnails, and a claim about a shot says how it was measured.

## Shots

| shot | frames | what it is |
| --- | --- | --- |
| market-pan | 117 | one pan on ones, 21 to 25 px a frame, drawings on threes that move with the camera: one moving image |
| street-busy | 100 | backdrop slides 11.5 px a frame, drawings hold still on screen, glows, a flash: two layers; repetition in automatic mode (layers switched off; asked for, torn 68, bound 16: fir tips and snow patches cut beside the held bow and under the fireball) |
| long-pan | 169 | six paintings at -66.2 (a trunk, frames 0 to 25), -22.9, -9.2, -5.3, -2.3 and -0.8 px a frame, falling snow: planes when asked for, the snow on the still layer; repetition in automatic mode |
| s1-day-pan | 43 | a continuous tilt along a close figure, 3 to 96 px a frame, the figure redrawn every third pair 22 to 26 px to the side, over a blurred background about 15% slower: two moving tracks, layers, the figure in front; repetition in automatic mode (layers switched off; asked for, its edge strip tears beside each redraw: torn edge 225, bound 16; DESIGN 6) |
| s1-day-busy | 56 | a zoom that steps on threes, then twos; three layers (the head in front, the window, the scenery through the glass) zoom at different rates: only the window's track is found, so left as it is |
| cart-parallax | 105 | steps on threes, every step a redraw that carries the travel: animation, left as it is |

Every frame also carries a shared shake of 0.1 to 0.6 px on ones.

## The machine is shared

The owner plays games on this machine while agents work. When a game is running (`pgrep -f 'steamapp[s]/common'`:
the brackets keep the check from matching the shell that runs it, which a plain `pgrep -f steamapps` always
does; the Steam client alone, idle in the background, is not a game; AND a game installed outside Steam, which
that check does not see: a Windows program run by Wine or Proton from outside `C:\windows`,
`pgrep -fa '^[A-Za-z]:\\' | grep -vi ':\\windows\\'`; on 12 Dec 2026 a full test run started on the card a minute
after the owner started such a game, and was stopped), keep at
most three agents in flight, one job per agent, and make sure the session's process tree is held at nice 19 on
CPUs 6, 7, 14 and 15 (the lead runs a loop for that). Heavy load has crashed the owner's game before.
