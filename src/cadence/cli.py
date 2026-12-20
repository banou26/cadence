"""The command line: `python -m cadence convert | evaluate | all | synth`. See DESIGN.md, sections 4.4 and 4.5."""

import argparse
import json
import math
import queue
import statistics
import time
from dataclasses import asdict, dataclass, replace
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import evaluate, geometry, io, pinned, render, seam
from . import layers as layers_
from . import planes as planes_
from . import tracks as tracks_
from .model import Track

DIVIDER = 2
MODES = ('layers', 'planes', 'moved', 'repeat')
EDGE = 0.05
STRIP = 0.05
WHOLE = 0.01
DRAGGED = 0.1
JUDGED = 50
BLOB = 100
TORN = 16
TORN_ONCE = 64
CARRIED = 50
BORDER = 16
HELD_BACK = 0.005
SLOW = 0.5
SPAN = 8
OVERLAP = 4
KEPT = 16
# The edge of a moved output is not continued (edge3, 11 Dec 2026) where over BARE pixels no frame shows lie in one
# BARE_WINDOW px square (a block is a strip pasted; a lone corner is not seen: none of 15 px or less was seen at 1:1
# on the 193 moved shots, edge1 and edge2), or where a frame that fills it sits over OFF px from the frame it
# continues at the seam (`seam.Seam`: a line that breaks there). Either counts only from `Policy.edge_deep` px deep.
BARE = 15
BARE_WINDOW = 15
OFF = 1.0
# A change of source frame is read alone once DRAG_JUDGED motions are judged there: under 1 / DRAGGED one motion
# taken back would cross the bound alone (on the 49 shots refused as dragged in runs 1898 to 1904, the changes under
# it hold 5 of their 15,403 motions taken back).
DRAG_JUDGED = 10
# A still part carried with the picture is held over STILL pixels in one window, the gate's smallest damage (as TORN:
# more than a 4 x 4 piece; the studies' level A, overlay1 and overlay2 of 19 Dec 2026).
STILL = TORN
CHECKS = ('edge', 'blob', 'stuck', 'torn', 'carried', 'dragged', 'still')
# The checks `--faults` sets: those of before `still`, so that a command line of before it gives what it gave and
# writes what it wrote; `still` is set by its name alone (`--fault still=VALUE`).
FAULTS = CHECKS[:-1]
ACTS = ('keep', 'skip', 'shot')


def _actions(name: str) -> tuple[str, ...]:
    return (*ACTS, 'local') if name == 'still' else ACTS


@dataclass(frozen=True)
class Policy:
    """What a moved shot does when a check finds an output wrong (the owner, 11 Dec 2026: "turn them on/off as we
    want as flags, so users can choose to have frame perfect, or skipped frames, or whole scene discarded").

    One of ACTS per check of CHECKS: 'keep', the output stays moved (the check is still read and reported, but for
    'still', which is then not read at all);
    'skip', the output is HELD: written as its nearest source frame, unmoved, to the bit, the rest of the shot
    converted; 'shot', the shot plays as the original, as the gate did before 11 Dec (the attempt stops at the first
    row that crosses the check's bound). The checks: 'edge' (the strip at the frame's edge: `edge`; as 'shot', any
    flagged output refuses the shot), 'blob' (made up pixels), 'stuck', 'torn' (and a front torn at the frame's edge),
    'carried' (as 'skip' each output that carries a held drawing over the bound; as 'shot' one carried over two
    frame pairs, `carried lasting`), 'dragged' (as 'skip', each change of source frame taken back, in a shot over the
    share dragged, or in every shot with `drag_everywhere`; as 'shot', the share over the whole shot), 'still' (a part
    read in place on screen over a lasting run of frames shown moved, `pinned`: as 'skip' each output that
    carries one over STILL pixels in a window; as 'shot' any such output refuses the shot; 'keep' by default, so that
    a run gives what it gave before the check, to the bit: it is for the shots over today's `apart_share`; set by its
    name alone, never by `faults`, FAULTS). Only 'still' also accepts 'local': repair stationary details in
    subpixel pans, hold the output if a visible patch remains, and use 'skip' elsewhere.
    `edge_deep`: the edge counts from this depth (px); `fill`: 'own', a strip under `render.STRIP` px past frame n is
    that frame's own moved edge, 'neighbour', taken from the frames that show it; `ends`: the track holds at its end
    knots (`tracks.sample`); `held_share`, `held_run`: the fallback (`_fallback`), a shot with over that share of its
    outputs between source frames held, or a run of over that many showing a source frame, plays as the original
    (1.0 and 10 ** 9: never). `apart_share`: 'auto' moves a shot as one image only when under this share of the
    frame holds still or moves on a track of its own (`_order`; `evaluate.IDENTITY` by default). Whatever the
    policy, nothing to gain and the share of made up pixels over the whole frame rule a shot out, and a layered or
    planes attempt is gated as before. `TODAY` gives the converter of before 11 Dec to the bit."""
    edge: str = 'skip'
    blob: str = 'skip'
    stuck: str = 'skip'
    torn: str = 'skip'
    carried: str = 'skip'
    dragged: str = 'skip'
    edge_deep: int = 8
    fill: str = 'own'
    ends: bool = False
    held_share: float = 0.5
    held_run: int = 10 ** 9
    drag_everywhere: bool = False
    still: str = 'keep'
    apart_share: float = evaluate.IDENTITY

    def __post_init__(self):
        for name in CHECKS:
            if getattr(self, name) not in _actions(name):
                raise ValueError(f'{name} must be one of {", ".join(_actions(name))}, not {getattr(self, name)!r}')
        if self.fill not in ('own', 'neighbour'):
            raise ValueError(f"fill must be 'own' or 'neighbour', not {self.fill!r}")
        if self.edge_deep < 1:
            raise ValueError(f'edge depth must be at least 1, not {self.edge_deep}')
        if not 0 <= self.held_share <= 1:
            raise ValueError(f'the held share must be from 0 to 1, not {self.held_share}')
        if not 0 <= self.apart_share <= 1:
            raise ValueError(f'the share apart must be from 0 to 1, not {self.apart_share}')

    def skips(self) -> bool:
        """Whether any check holds outputs (`evaluate.made_up` then judges each output before it writes it)."""
        return self.still == 'local' or any(getattr(self, name) == 'skip' for name in CHECKS)

    @classmethod
    def of(cls, faults: str | None = None, fault: list[str] = (), edge_depth: int | None = None,
           edge_fill: str | None = None, end_hold: str | None = None, held_share: float | None = None,
           base: 'Policy | None' = None, apart_share: float | None = None) -> 'Policy':
        """The policy of the command line: `base` (DEFAULT), every check of FAULTS set to `faults`, then each NAME=VALUE of
        `fault`, the edge's depth and fill, the hold at the end knots ('on' or 'off'), the fallback share and the
        share apart under which a shot is one moving image."""
        out = base or DEFAULT
        if faults is not None:
            out = replace(out, **dict.fromkeys(FAULTS, faults))
        for item in fault:
            name, _, value = item.partition('=')
            if name not in CHECKS:
                raise ValueError(f'no check {name!r}: one of {", ".join(CHECKS)}')
            out = replace(out, **{name: value})
        changes = {'edge_deep': edge_depth, 'fill': edge_fill, 'held_share': held_share, 'apart_share': apart_share,
                   'ends': None if end_hold is None else {'on': True, 'off': False}[end_hold]}
        return replace(out, **{k: v for k, v in changes.items() if v is not None})


# The owner's decisions as they stand (11 Dec 2026): the gate's checks hold a wrong output; at the edge only a strip
# at least 8 px deep is held ("these are BARELY noticeable": a strip of a few rows stays moved); the frame's own edge
# under 1.5 px. The lead's (12 Dec): the track goes on past its end knots (held there, 1903-477, converted before,
# plays as the original: hold1's res/ends.md); a shot with over half of its outputs between source frames held plays
# as the original (of the 283 attempts of runs 1898 to 1904, 20 carry its words: 12 that would convert without it
# and 8 that have nothing to gain anyway; real runs of 12 Dec).
DEFAULT = Policy()
# The fields of Policy that a run writes only where they differ from DEFAULT (`written`): those added after the
# records the browser reads (`web/src/record`) were made. Their DEFAULT values are frozen: a record without one means
# that value, whatever the commit; a field whose DEFAULT changes leaves LATER and is written always from then on.
LATER = ('still', 'apart_share')


def written(policy: Policy) -> dict:
    """The policy as a run's record keeps it: every field of `policy`, but those of LATER only where they differ
    from DEFAULT, so that a run at DEFAULT writes what it wrote before they were flags."""
    return {k: v for k, v in asdict(policy).items() if k not in LATER or v != getattr(DEFAULT, k)}


# The converter as it was before 11 Dec 2026, to the bit: the edge is not read for a verdict, every other check
# refuses the shot, the strip is taken from the neighbours, the track goes on past its end knots.
TODAY = Policy(edge='keep', blob='shot', stuck='shot', torn='shot', carried='shot', dragged='shot', fill='neighbour',
               held_share=1.0)
# The owner's rule of 7 Dec 2026 (DESIGN.md 6): no reading proves a layered shot clean, so 'auto' plays one as the
# original. True gives back 'auto' as it was; an asked mode is not affected.
AUTO_LAYERS = False
Layers = Callable[..., list] | None


class Plan(NamedTuple):
    """The mode a shot is converted with, why (the first reason, then every mode ruled out), the made up scores of
    its output (`evaluate.made_up`, of its worst piece; None for 'repeat'), those of every mode tried up to the
    instant that ruled it out, without the per instant rows, the layers of its last piece, and the seconds spent on
    'layers', 'render', 'score' and 'write'."""
    mode: str
    why: list[str]
    made: dict | None
    tried: dict
    split: Layers
    seconds: dict


class Piece(NamedTuple):
    """Frames `first` to `last` (inclusive) of a shot, made into layers together. Only the output instants whose
    nearest frame lies in `core` (inclusive) come from it; the frames on either side let its tracks run on through
    the junction with the next piece."""
    first: int
    last: int
    core: tuple[int, int]


def _device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _image(x: Tensor) -> Tensor:
    return x if x.is_floating_point() else io.to_float(x)


def tracks_json(tracks: list[Track]) -> list[dict]:
    """Per track: its model, support, runs of equal matrices and the matrices, as plain JSON data."""
    return [{'model': t.model, 'support': t.support, 'runs': tracks_.runs(t), 'matrices': t.matrices.cpu().tolist()}
            for t in tracks]


def rate(fps: Fraction) -> str:
    """An output rate for names and labels: 59.94, 119.88, 60."""
    return f'{float(fps):.3f}'.rstrip('0').rstrip('.')


def caption(text: str, size: tuple[int, int]) -> Tensor:
    """An int map (H, W) of `text` drawn at the top left, scaled with the frame height: 2 on the letters, 1 on the
    dark outline around them, 0 elsewhere."""
    h, w = size
    scale = max(1.2 * h / 1080, 0.3)
    thick = max(1, round(2 * scale))
    font = cv2.FONT_HERSHEY_SIMPLEX
    (_, high), _ = cv2.getTextSize(text, font, scale, thick)
    pad = max(2, round(16 * scale))
    out = np.zeros((h, w), np.uint8)
    cv2.putText(out, text, (pad, pad + high), font, scale, 1, 3 * thick, cv2.LINE_8)
    cv2.putText(out, text, (pad, pad + high), font, scale, 2, thick, cv2.LINE_8)
    return torch.from_numpy(out)


def burn(image: Tensor, mark: Tensor) -> Tensor:
    """`image` (float, 3 x H x W) with a `caption` burnt in: white letters, a black outline."""
    return torch.where(mark == 2, 1.0, torch.where(mark == 1, 0.0, image))


def timed(clock: dict, stage: str, fn: Callable) -> Callable:
    """`fn`, adding the seconds every call takes, the graphics card's work included, to `clock[stage]`."""
    def call(*args):
        start = time.time()
        try:
            return fn(*args)
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            clock[stage] = clock.get(stage, 0.0) + time.time() - start
    return call


def _drain(q: queue.Queue) -> Iterator[Tensor]:
    while (frame := q.get()) is not None:
        yield frame


@contextmanager
def encoders(jobs: list[tuple], fps: Fraction) -> Iterator[Callable[[list[Tensor]], None]]:
    """One `io.encode` per (path, lossless) or (path, lossless, fast), each in its own thread; the yielded
    function sends one frame (3, H, W) to each, in the order of `jobs`, and raises when an encoder stopped. Every
    video is complete when the block is left, with an error or not."""
    queues = [queue.Queue(2) for _ in jobs]
    with ThreadPoolExecutor(len(jobs)) as pool:
        running = [pool.submit(io.encode, _drain(q), path, fps, *how) for q, (path, *how) in zip(queues, jobs)]

        def put(k: int, frame: Tensor | None) -> None:
            while not running[k].done():
                try:
                    return queues[k].put(frame, timeout=1)
                except queue.Full:
                    pass
            if frame is not None:
                running[k].result()
                raise RuntimeError(f'the encoder of {jobs[k][0]} stopped')

        def send(frames: list[Tensor]) -> None:
            for k, frame in enumerate(frames):
                put(k, frame)

        try:
            yield send
        finally:
            for k in range(len(jobs)):
                put(k, None)
        for r in running:
            r.result()


def _lead(tracks: list[Track]) -> Track | None:
    return max((t for t in tracks if render.moves(t)), key=lambda t: t.support, default=None)


def renderer(mode: str, frames: Tensor, tracks: list[Track], split: Layers = None,
             warped: dict | None = None, policy: Policy | None = None, edge: dict | None = None) -> Callable[..., Tensor]:
    """`at(t, n=None)`: the output of `mode` at time `t` (float, 3 x H x W) built from source frame `n`, by default
    `render.nearest(t)`. 'repeat': frame `n` as it is, so a shot left as it is changes drawings and cuts at the
    instants a converted one does. 'moved': the shot moved as one image by its moving track with the most support
    (as `render.single`). 'layers' and 'planes': the layers of `split` (`render.at`), or 'moved' when there are
    none. `warped` and `edge` are handed to `render.at`, and without layers `policy`'s fill and hold at the end knots
    (None: the neighbours' fill, the track going on past its knots)."""
    lead, count = _lead(tracks), len(frames)
    pick = lambda t, n: render.nearest(t, count) if n is None else n
    if mode == 'repeat' or lead is None:
        return lambda t, n=None: _image(frames[pick(t, n)])
    used, layers = (tracks, split) if mode in ('layers', 'planes') and split is not None else ([lead], None)
    ends, own = (policy.ends, policy.fill == 'own') if policy is not None and layers is None else (False, False)
    return lambda t, n=None: render.at(frames, used, pick(t, n), t, layers, warped, ends, own, edge)


def predictor(mode: str, tracks: list[Track], split: Layers = None) -> evaluate.Predict:
    """`predict(past, n, t)` of `mode` for `evaluate.held_pairs`. For 'layers' with `split` (made from every frame)
    the back layer is completed without the frames after `n`, but the labels saw them: an upper bound. Without
    `split` the layers are made from `past` alone, which is causal and slow."""
    def predict(past: Tensor, n: int, t: float) -> Tensor:
        layers = split
        if mode == 'layers' and split is None:
            layers = layers_.split(past, [track._replace(matrices=track.matrices[:len(past)]) for track in tracks])
        elif split is not None:
            later = frozenset(range(n + 1, len(tracks[0].matrices)))
            layers = lambda k: split(k, later)
        return renderer(mode, past, tracks, layers)(t, n)
    return predict


def shares(frames: Tensor, tracks: list[Track]) -> list[float]:
    """Per track, the share of the frame that provably follows it and not the leading track: the median over up to
    SAMPLE frames where the two move at least a pixel apart (1 for the leading track itself).

    A track's own support cannot say this: while a pan rests, everything "holds still" with it. The median, since
    one frame where the leading track is a few pixels off (a shot's first pair) reads as several percent held.
    """
    lead = _lead(tracks)
    if lead is None:
        return [0.0] * len(tracks)
    thr = evaluate.noise(frames, tracks)
    corners, count = geometry.corners(lead.size, lead.matrices.device), len(frames)
    step = lambda track, n: track.matrices[n + 1] @ geometry.inv(track.matrices[n])
    out = []
    for other in tracks:
        if other is lead:
            out.append(1.0)
            continue
        apart = [n for n in range(1, count - 1) if (geometry.apply(step(lead, n), corners)
                                                     - geometry.apply(step(other, n), corners)).norm(dim=-1).max() >= 1]
        picks = apart[::max(1, len(apart) // evaluate.SAMPLE)][:evaluate.SAMPLE]
        seen = [float(layers_.evidence(frames, lead, n, thr, other).front.float().mean()) for n in picks]
        out.append(statistics.median(seen) if seen else 0.0)
    return out


def _apart(carried: list[float], tracks: list[Track]) -> tuple[float, str]:
    """The largest share of the frame that follows something other than the leading track (`carried`, from
    `shares`), and what it does."""
    lead = _lead(tracks)
    found = [(share, t) for share, t in zip(carried, tracks) if t is not lead]
    if not found:
        return 0.0, 'holds still'
    share, other = max(found, key=lambda x: x[0])
    return share, 'moves on a track of its own' if render.moves(other) else 'holds still'


def layered(frames: Tensor, tracks: list[Track], mode: str = 'layers') -> tuple[Layers, str | None]:
    """The layers `mode` makes of the shot, and their kind: 'layers' (a backdrop under a front, `layers.split`) or
    'planes' (rigid paintings of every moving track, `planes.solve`). (None, None) when nothing moves or the kind
    does not apply. The first track that never moves carries what no plane explains (`planes.layers`): falling
    snow, or paint whose plane was not found, keeps source timing. So one moving track and a still one are planes
    too: a painting sliding under particles. The layers of the last KEPT frames asked for are kept: the render reads
    a frame's back layer again up to `render.FAR` frames away, for the border rows a shake leaves that the nearest
    frames do not show (an LRU of 16 made each frame's layers once on five layered shots, where the layers' own few
    made them up to 2.4 times)."""
    if _lead(tracks) is None:
        return None, None
    if mode == 'layers':
        split = layers_.split(frames, tracks)
        return (None, None) if split is None else (lru_cache(KEPT)(split), 'layers')
    used = [i for i, t in enumerate(tracks) if render.moves(t)]
    used += [i for i, t in enumerate(tracks) if not render.moves(t)][:1]
    if mode != 'planes' or len(used) < 2:
        return None, None
    planes = planes_.solve(frames, [tracks[i] for i in used])
    own = planes_.layers(frames, [tracks[i] for i in used], planes)
    return (lambda n, without=frozenset(): [layer._replace(track=used[layer.track]) for layer in own(n)]), 'planes'


def _speed(track: Track, size: tuple[int, int]) -> float:
    """The track's fastest travel, in px a frame at the frame's corners, over SPAN frames (the whole shot when it
    is shorter): a few px of shake inside a second do not make a slow move a fast one."""
    corners = geometry.corners(size, track.matrices.device)
    k = min(SPAN, len(track.matrices) - 1)
    steps = track.matrices[k:] @ geometry.inv(track.matrices[:len(track.matrices) - k])
    return max(float((geometry.apply(step, corners) - corners).norm(dim=-1).max()) for step in steps) / k


def _order(tracks: list[Track], carried: Callable[[], list[float]], mode: str, size: tuple[int, int],
           apart: float = evaluate.IDENTITY) -> tuple[list[str], str]:
    lead = _lead(tracks)
    if lead is None:
        return ['repeat'], 'no moving track was found'
    if mode != 'auto':
        return [mode, 'moved'] if mode in ('layers', 'planes') else [mode], f'{mode} was asked for'
    fastest = max(_speed(t, size) for t in tracks if render.moves(t))
    if fastest < SLOW:
        return ['repeat'], (f'nothing moves faster than {fastest:.2f} px a frame, under {SLOW}: nothing to gain '
                            f'(under a quarter of a pixel between two outputs)')
    if lead.support < evaluate.IDENTITY:
        return ['repeat'], f'no moving track carries {evaluate.IDENTITY:.1%} of the frame (at most {lead.support:.2%})'
    share, does = _apart(carried(), tracks)
    if share < apart:
        return ['moved', 'repeat'], f'{share:.2%} of the frame {does}, under {apart * 100:g}%: one moving image'
    held = f'{share:.2%} of the frame {does} over one moving track'
    if not AUTO_LAYERS:
        return ['repeat'], f'layers are switched off: {held}'
    # Do no harm: planes are left out, as their scores cannot see paint moved with the wrong painting (ep-a366).
    return ['layers', 'repeat'], held


def _still(tracks: list[Track], split: Layers) -> Callable[[int], tuple[Tensor, Tensor] | None]:
    """`still(n)` for `evaluate.made_up`: the colour and transmission of frame `n`'s layer on a track that never
    moves (None when it has none), the last few frames kept."""
    @lru_cache(maxsize=4)
    def still(n: int) -> tuple[Tensor, Tensor] | None:
        held = [layer for layer in split(n) if not render.moves(tracks[layer.track])]
        return (held[-1].colour, held[-1].transmission) if held else None
    return still


def _patch(made: dict, layered: bool, policy: Policy | None = None) -> str | None:
    """The patch bound that `made`, or one instant's row of it, crosses (see `problem`), or None. These are the
    bounds on a maximum over the instants: once one instant crosses them the mode is ruled out. With `policy` (a moved
    attempt), only the checks it sets to 'shot'."""
    on = lambda name: policy is None or getattr(policy, name) == 'shot'
    if not layered and on('blob') and made['blob'] > BLOB:
        return f'a patch of {made["blob"]} made up pixels in a {evaluate.WINDOW} px window, over {BLOB}'
    if on('stuck') and made['stuck blob'] > BLOB:
        return (f'a patch of {made["stuck blob"]} pixels held in place though the frames show them moving, in a '
                f'{evaluate.WINDOW} px window, over {BLOB}')
    if on('torn') and made['torn twice'] > TORN:
        return (f'a tear of {made["torn twice"]} pixels held in place though a frame shows them moving and nothing '
                f'near them holds, in a {evaluate.WINDOW} px window of two outputs within {evaluate.PERSIST} frames, '
                f'over {TORN}')
    if on('torn') and made['torn blob'] > TORN_ONCE:
        return (f'a tear of {made["torn blob"]} pixels held in place though a frame shows them moving and nothing '
                f'near them holds, in a {evaluate.WINDOW} px window of one output, over {TORN_ONCE}')
    if on('carried') and made['carried lasting'] > CARRIED:
        return (f'a drawing of {made["carried lasting"]} pixels moved though the frames show it holding still, in a '
                f'{evaluate.WINDOW} px window, over {CARRIED} in two frame pairs or more')
    if layered and made['held back twice'] > HELD_BACK:
        return (f'{made["held back twice"]:.2%} of the frame held with the drawings though its own frame shows it moving '
                f'with the backdrop, in two outputs in a row, over {HELD_BACK:.1%}')
    if on('torn') and made['border blob'] > BORDER:
        return (f"a moving drawing torn at the frame's edge: {made['border blob']} pixels in the rows its track "
                f'brings in that the other frame does not show, in a {evaluate.WINDOW} px window, over {BORDER}')
    if on('still') and made.get('pinned blob', 0) > STILL:
        return (f'a part read in place on screen (within a pixel a frame, over {pinned.LASTING} source frames or more) '
                f'carried with the picture: {made["pinned blob"]} pixels in a {evaluate.WINDOW} px window, over {STILL}')
    return None


def _held(row: dict, policy: Policy = DEFAULT) -> str | None:
    """Why one output of a moved shot is held (written as its source frame), or None: its row (`evaluate.made_up`'s,
    read as if it were shown) crosses, on its own, the bound of a check `policy` sets to 'skip': over BLOB made up
    pixels or BLOB pixels held in place in one window; a tear over TORN_ONCE, or over TORN while an output shown
    within `evaluate.PERSIST` frames has one too (the second of the pair: the first, alone, is not seen), or a front
    torn at the frame's edge over BORDER; a held drawing carried over CARRIED (each output that shows it: a pair of
    frames that cannot tell a hold from a redraw costs one output, not the shot); a part read in place on screen
    carried with the picture over STILL (`pinned`: credits, a letterbox's edge; the words say what the reading found,
    since a part on a motion of its own is flagged now and then, overlay2's plane of 1910-s157)."""
    on = lambda name: getattr(policy, name) == 'skip'
    if on('blob') and row['blob'] > BLOB:
        return f'a patch of {row["blob"]} made up pixels in a {evaluate.WINDOW} px window of this output, over {BLOB}'
    if on('stuck') and row['stuck blob'] > BLOB:
        return (f'a patch of {row["stuck blob"]} pixels held in place though the frames show them moving, in a '
                f'{evaluate.WINDOW} px window of this output, over {BLOB}')
    if on('torn') and row['torn blob'] > TORN_ONCE:
        return (f'a tear of {row["torn blob"]} pixels held in place though a frame shows them moving and nothing near '
                f'them holds, in a {evaluate.WINDOW} px window of this output, over {TORN_ONCE}')
    if on('torn') and row['torn twice'] > TORN:
        return (f'a tear of {row["torn twice"]} pixels held in place though a frame shows them moving, in a '
                f'{evaluate.WINDOW} px window of this output and of one shown within {evaluate.PERSIST} frames, over {TORN}')
    if on('carried') and row['carried blob'] > CARRIED:
        return (f'a drawing of {row["carried blob"]} pixels moved though the frames show it holding still, in a '
                f'{evaluate.WINDOW} px window of this output, over {CARRIED}')
    if on('torn') and row['border blob'] > BORDER:
        return (f"a moving drawing torn at the frame's edge: {row['border blob']} pixels in the rows its track brings "
                f'in that the other frame does not show, in a {evaluate.WINDOW} px window of this output, over {BORDER}')
    if policy.still == 'local' and row.get('local remaining', 0) > STILL:
        return (f'a stationary patch still moves after repair: {row["local remaining"]} pixels in a '
                f'{evaluate.WINDOW} px window of this output, over {STILL}')
    if (on('still') or policy.still == 'local') and row.get('pinned blob', 0) > STILL:
        return (f'a part read in place on screen (within a pixel a frame, over {pinned.LASTING} source frames or more) '
                f'carried {row["pinned carry"]:.1f} px with the picture: {row["pinned"]} pixels, {row["pinned blob"]} in a '
                f'{evaluate.WINDOW} px window of this output, over {STILL}')
    return None


def _taken(taken: int, judged: int) -> str | None:
    """Why the outputs around one change of source frame are held (`evaluate.made_up`'s `taken_back`), or None: of
    at least DRAG_JUDGED motions judged there, over DRAGGED taken back by the next frame."""
    if judged >= DRAG_JUDGED and taken > DRAGGED * judged:
        return f'{taken} of the {judged} motions at this change of frame are taken back by the next frame, over {DRAGGED:.0%}'
    return None


def _bare(mask: Tensor) -> tuple[int, int, int]:
    """The most pixels of `mask` (bool H x W, at the frame's edge) in one BARE_WINDOW px square, their count, and the
    block's depth: how deep from the nearest edge, in px, the deepest of them reaches within a square that holds over
    BARE of them (0 when none does: a lone pixel deep in a sliver is no block)."""
    count = int(mask.sum())
    if not count:
        return 0, 0, 0
    h, w = mask.shape
    rows, cols = torch.where(mask)
    deep = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device)
    deep[rows, cols] = (torch.minimum(torch.minimum(rows, h - 1 - rows), torch.minimum(cols, w - 1 - cols)) + 1).float()
    k = BARE_WINDOW
    many = (F.avg_pool2d(mask[None, None].float(), k, 1, k // 2, count_include_pad=True)[0, 0] * k * k).round()
    most = int(many.amax())
    block = many > BARE
    return most, count, int(F.max_pool2d(deep[None, None], k, 1, k // 2)[0, 0][block].amax()) if most > BARE else 0


def edge(bare: tuple[int, int, int], pieces: list[list], tau: float, deep: int) -> str | None:
    """Why the edge of one moved output is not continued at `deep` px deep or more, or None: `bare` (`_bare` of
    `render.at`'s 'bare') a block, over BARE pixels in one BARE_WINDOW px square, reaching `deep` px deep, or a piece of
    `pieces` (`seam.Seam.pieces`: [m, side, start, depth, reading, mismatch]) at least `deep` px deep reading over OFF
    px with its mismatch at no shift over `seam.SEEN` times the shot's noise `tau` (codes)."""
    most, count, depth = bare
    if most > BARE and depth >= deep:
        return (f"{most} pixels in a {BARE_WINDOW} px square at the frame's edge ({count} in all, {depth} px deep) that "
                f'no frame of the shot shows, in one output, over {BARE}')
    hit = [q for q in pieces if q[3] >= deep and q[4] is not None and q[4] > OFF and q[5] > seam.SEEN * tau]
    if hit:
        q = max(hit, key=lambda q: q[4])
        return (f"a frame filled in at the {('left', 'right', 'top', 'bottom')[q[1]]} edge, {q[3]} px deep, sits "
                f'{q[4]:.1f} px off the frame it continues at the seam, in one output, over {OFF:.1f} px')
    return None


def _fallback(held: list[float], instants: list[float], policy: Policy = DEFAULT) -> str | None:
    """Why a moved shot plays as the original for the outputs it holds (`held`, of `instants`; a moved shot is one
    piece), or None: over `policy.held_share` of its outputs between source frames (at no whole instant) held, or a
    run of over `policy.held_run` outputs that show a source frame as it stands (held, and those at a whole instant
    between two held ones or after one: the pan stops for that long). The share counts the outputs between source
    frames only, by the lead's decision: those are the outputs a viewer would call skipped frames. An output held at a
    whole instant (only the edge holds one there, on a stepped track) is held and written as its source frame like any
    other, and counts in neither number."""
    if not instants:
        return None
    marked, run, longest = set(held), 0, 0
    for t in instants:
        run = run + 1 if t in marked or (run and t == math.floor(t)) else 0
        longest = max(longest, run)
    between = [t for t in instants if t != math.floor(t)]
    some = sum(t in marked for t in between)
    if some > policy.held_share * len(between):
        return f'{some} of its {len(between)} outputs between source frames held, over {policy.held_share:.0%}'
    if longest > policy.held_run:
        return f'{longest} outputs in a row show a source frame as it stands, over {policy.held_run}'
    return None


def problem(made: dict, policy: Policy | None = None) -> str | None:
    """Why a mode's scores rule it out, or None. In every mode: over BLOB pixels of one window of one instant held
    in place, as written, though the frames show them moving (a patch that judders beside paint that glides), over
    TORN, a 4 x 4 piece, that one frame shows moving with nothing near them proven to hold, in two outputs within
    `evaluate.PERSIST` frames (ep-a38's wagon; one output's speck is not seen), or over TORN_ONCE, an 8 x 8 piece, in
    one (the reference's frames 23238-23242: 101 at its first output, its outline doubled in the next), or over
    CARRIED pixels of one window shown moved though the frames prove they hold, in outputs of source frames two or
    more apart (a held drawing carried with the picture or with a moving layer, Log Horizon 757 and 300; one pair of
    frames cannot tell a hold from a drawing redrawn where it stood: Log Horizon 12204's first frame). With classes (a
    backdrop under held drawings): over HELD_BACK of the frame held with the drawings though the frame's own evidence
    moves it with the backdrop, in two in-between outputs in a row (paint that moves with the backdrop held as front:
    Log Horizon 30865's creatures riding a zoom, 0.78%, Yani Neko 4092's face shaking with the wall, 1.27%, neither
    seen at normal size, and neither the damage the looks saw there; every fit layered shot looked at 0.37% or
    less), over BORDER pixels of one window of a
    moving front held at the frame's edge while the rows beside them move (s1-day-pan beside each redraw), or made up
    shares over EDGE in the edge band or STRIP in the
    strip. Without: over BLOB made up pixels in one window (a ghost, a hole), over DRAGGED of at least JUDGED motions
    dragged (content on the wrong track), or WHOLE of the frame made up. Under held drawings neither of those two rules
    a shot out: the last guard writes a made up patch as its frame has it, which shows only where it is then stuck
    (looked at on four shots with patches of 108 to 225: the two under the stuck bound were clean as written, the two
    over it were not); and the drawings, with the flat paint an encoder leaves untouched from frame to frame, read as
    taken back. With
    `policy` (a moved attempt) the patch bounds and the share dragged are read only for the checks it sets to 'shot'
    (the others hold outputs, or keep them), and the share made up is that of every output as moved where outputs
    are held (`made_up`'s `as moved`): a hold changes what is written, not what is read."""
    shares = made.get('classes')
    if patch := _patch(made, shares is not None, None if shares is not None else policy):
        return patch
    if shares is None:
        if (policy is None or policy.dragged == 'shot') and made['judged'] >= JUDGED and made['dragged'] > DRAGGED:
            return f'{made["dragged"]:.1%} of the motions are taken back by the next frame, over {DRAGGED:.0%}'
        whole = made['as moved']['made up'] if 'as moved' in made else made['made up']
        return f'made up {whole:.2%} of the frame, over {WHOLE:.1%}' if whole > WHOLE else None
    over = [f'{name} {shares[name]:.2%} over {bound:.1%}' for name, bound in (('edge', EDGE), ('strip', STRIP))
            if shares[name] > bound]
    return 'made up ' + ', '.join(over) if over else None


def pieces(count: int, longest: int | None = None, overlap: int = OVERLAP) -> list[Piece]:
    """A shot of `count` frames as one piece, or, when it is longer than `longest`, as cores of near equal length
    that partition it, each read with `overlap` frames of the shot on either side, so no piece is longer than
    `longest`."""
    if longest is None or count <= longest:
        return [Piece(0, count - 1, (0, count - 1))]
    k = math.ceil(count / (longest - 2 * overlap))
    edges = [round(i * count / k) for i in range(k + 1)]
    return [Piece(max(0, lo - overlap), min(count - 1, hi - 1 + overlap), (lo, hi - 1)) for lo, hi in zip(edges, edges[1:])]


def repeat(frames: Tensor, instants: list[float], sink: Callable, clock: dict) -> None:
    """Write the shot as it is through `sink('repeat')` (as in `choose`): at each of `instants`, its nearest frame."""
    draw = renderer('repeat', frames, [])
    with sink('repeat') as feed:
        put = timed(clock, 'write', feed)
        for t in instants:
            put(t, draw(t))


def _attempt(frames: Tensor, tracks: list[Track], mode: str, instants: list[float], sink: Callable | None,
             parts: list[Piece], check: bool, clock: dict, policy: Policy = DEFAULT,
             local: bool = False, levels: bool = False) -> tuple[str, dict | None, Layers, str | None]:
    """`mode` over the shot a piece at a time, written through `sink` as it is scored: the mode it made, the made up
    scores of the piece that rules it out or else of the worst piece, the layers of the last piece, and why the mode
    is ruled out (None when it is not). A moved attempt follows `policy`; with `local` each change of source frame
    taken back holds its outputs where the policy skips that check (`choose`: a shot over the share dragged).
    Where the policy reads the edge (not 'keep'), every moved output's edge is read and kept in `made['edges']`
    ({t: [`_bare`, `seam.Seam.pieces`]}), with the shot's noise in `made['tau']`: the pieces at the policy's depth, or
    with `levels` at every depth whatever the policy (a measurement), so that any level can be judged later."""
    count, kind, worst, moved = len(frames), mode if mode == 'moved' else None, None, [0.0, 0]
    where = lambda p: 'this shot' if len(parts) == 1 else f'frames {p.first}-{p.last}'
    with ExitStack() as stack:
        feed = None
        for p in parts:
            split = draw = classes = None
            sub = frames[p.first:p.last + 1]
            tr = [t._replace(matrices=t.matrices[p.first:p.last + 1]) for t in tracks]
            if kind != 'moved' and (kind is None or _lead(tr) is not None):
                split, built = timed(clock, 'layers', layered)(sub, tr, kind or mode)
                if split is None:
                    return kind or mode, worst, None, f'{kind or mode} do not apply to {where(p)}'
                kind = built
            feed = feed or (stack.enter_context(sink(kind)) if sink else lambda t, image: image)
            pol = policy if kind == 'moved' else None
            warped, edges, flagged, seen = {}, {}, {}, {}
            # the edge is read only where a check needs it, or for a measurement (`levels`)
            reads = pol is not None and _lead(tr) is not None and (pol.edge != 'keep' or levels)
            drawing = renderer(kind, sub, tr, split, warped, pol, seen if reads else None)
            reader = seam.Seam(sub, _lead(tr), lambda: evaluate.noise(sub, tr) * 255) if reads else None

            def counted(t: float) -> Tensor:
                seen.clear()
                image = drawing(t)
                if reader is not None and 'bare' in seen:
                    here, read = _bare(seen['bare']), reader.pieces(seen['fills'], 1 if levels else pol.edge_deep)
                    edges[t] = [list(here), read]
                    if why := edge(here, read, reader.tau or 0.0, pol.edge_deep):
                        flagged[t] = why
                return image
            draw, put = timed(clock, 'render', counted), timed(clock, 'write', feed)
            own = [t - p.first for t in instants if p.core[0] <= render.nearest(t, count) <= p.core[1]]
            classes = evaluate.layer_classes(len(sub), tr, split) if kind == 'layers' and split is not None else None
            # Under held drawings, and between planes, the picture holds still past the shot's ends: moving on to
            # the cut would uncover paint that no frame near shows.
            drawn, shown = [min(max(t, 0.0), len(sub) - 1.0) for t in own] if kind != 'moved' else own, iter(own)
            start, inner = time.time(), clock['render'] + clock['write']
            holding = pol is not None and pol.skips()
            edged = lambda: next(iter(flagged.values()), None) if pol is not None and pol.edge == 'shot' else None
            # the still part is read only where its check is not 'keep': at DEFAULT a row is what it was before it
            pins = (pinned.Reader(sub, _lead(tr), pol.ends)
                    if pol is not None and pol.still != 'keep' and _lead(tr) is not None else None)
            repair = None
            if pins is not None and pol.still == 'local':
                repair = lambda image, n, t, tau: pinned.local_hold(pins, image, n, t, tau, STILL)
            made = evaluate.made_up(sub, tr, draw, classes, drawn, lambda t, image: put(next(shown) + p.first, image),
                                    still=_still(tr, split) if kind == 'planes' else None,
                                    stop=lambda row: check and (_patch(row, classes is not None, pol) or edged()),
                                    front=(lambda m: split(m)[-1]) if classes is not None else None, warped=warped,
                                    hold=(lambda t, row: (flagged.get(t) if pol.edge == 'skip' else None)
                                          or (_held(row, pol) if row is not None else None)) if holding else None,
                                    taken_back=_taken if holding and pol.dragged == 'skip' and (pol.drag_everywhere or local)
                                    else None, ends=pol.ends if pol is not None else False, pins=pins, repair=repair)
            clock['score'] += time.time() - start - (clock['render'] + clock['write'] - inner)
            if reader is not None:
                made['edges'], made['tau'] = edges, reader.tau
            wrong = (problem(made, pol) or edged()) if check else None
            if check and not wrong and pol is not None and (wrong := _fallback(made['held'], drawn, pol)):
                made['fell back'] = True
            if wrong or worst is None or made['made up'] > worst['made up']:
                worst = made
            if wrong:
                return kind, worst, split, f'{kind} ruled out{"" if len(parts) == 1 else " on " + where(p)}: {wrong}'
            # nothing to gain reads the outputs as written: it finds no fault, it asks what the viewer is shown, and a
            # held output is shown as its source frame (whatever goes wrong in a shot that barely moves is pure loss)
            # a shot all of whose in-between outputs are held shows no row: it changes nothing (0 of its rows)
            moved = [moved[0] + made['moved'] * len(made['frames']),
                     moved[1] + (made['as moved']['rows'] if 'as moved' in made else len(made['frames']))]
    if check and moved[1] and moved[0] / moved[1] < evaluate.IDENTITY:
        return kind, worst, split, (f'{kind} ruled out: it changes {moved[0] / moved[1]:.2%} of the picture, under '
                                    f'{evaluate.IDENTITY:.1%}: nothing to gain')
    return kind, worst, split, None


def choose(frames: Tensor, tracks: list[Track], mode: str = 'auto', instants: list[float] | None = None,
           sink: Callable | None = None, longest: int | None = None, policy: Policy | None = None,
           levels: bool = False) -> Plan:
    """The one mode to convert the shot with, its outputs written as they are scored, so what is judged is what is
    written. 'auto' tries 'layers' (`layered`) when at least `policy.apart_share` (`evaluate.IDENTITY` at DEFAULT) of
    the frame holds still or moves on a second track (`shares`) and AUTO_LAYERS is on (off, such a shot is 'repeat', its reason starting 'layers are
    switched off' and keeping the share), 'moved' when the whole frame is one moving image, 'repeat' when no moving
    track carries `evaluate.IDENTITY` of the frame (its support), and goes on to the next, in the end to 'repeat',
    while a mode does not apply, `problem` rules it out, or its outputs differ from both source frames around them on
    under `evaluate.IDENTITY` of the picture (nothing to gain, and whatever goes wrong is pure loss: a shot whose only
    tracks followed a drawing changed 0.2% of the picture and made a face shimmer). A shot in which something holds
    still or follows another track is never moved as one image: that would drag it; nor is one in which a held drawing
    would be carried (`problem`), however small: layers are tried for it next (with AUTO_LAYERS off it is 'repeat',
    with a reason starting 'layers are switched off'). 'planes' only when asked for.
    An asked mode is kept whatever it makes up; asked layers or planes that do not apply give 'moved'.

    Each of `instants` (output times in the shot's frames, by default `render.times`) is drawn once per mode tried,
    from its nearest frame. With `longest`, layers are made a piece (`pieces`) at a time, and a piece whose layers
    do not apply or that `problem` rules out rules the mode out for the whole shot. Planes are solved on the whole
    shot: a painting needs every frame that shows it (long-pan's first 38 frames alone made up 1.2% of the frame,
    the whole shot 0.1%), and they hold one image per track, not layers per frame. `sink(mode)`, when given, is a
    context manager whose `feed(t, image)` takes every output of an attempt in order, up to the instant whose patch
    rules it out, and returns the image; an attempt ruled out is followed by a whole new one. A moved attempt follows
    `policy` (`Policy`, by default DEFAULT): where it skips the motions taken back and the shot is over the share dragged, it is made
    again with each change taken back held. With `levels` every output's edge is read at every depth whatever the
    policy (for a measurement: `made['edges']`; it changes no output and no verdict); without it the edge is read only
    where the policy does not keep it.
    """
    count, policy = len(frames), DEFAULT if policy is None else policy
    instants = render.times(count) if instants is None else instants
    order, reason = _order(tracks, lambda: shares(frames, tracks), mode, tuple(frames.shape[-2:]), policy.apart_share)
    why, tried, clock = [reason], {}, dict.fromkeys(('layers', 'render', 'score', 'write'), 0.0)
    for m in order:
        if m == 'repeat':
            if sink:
                repeat(frames, instants, sink, clock)
            return Plan(m, why, None, tried, None, clock)
        parts = pieces(count, longest if m == 'layers' else None)
        kind, made, split, wrong = _attempt(frames, tracks, m, instants, sink, parts, mode == 'auto', clock, policy,
                                            levels=levels)
        if (wrong is None and kind == 'moved' and policy.dragged == 'skip' and not policy.drag_everywhere
                and mode == 'auto' and made['judged'] >= JUDGED and made['dragged'] > DRAGGED):
            # over the share dragged: made again, each change taken back over DRAGGED held (`_taken`)
            kind, made, split, wrong = _attempt(frames, tracks, m, instants, sink, parts, True, clock, policy, local=True,
                                                levels=levels)
            made['local'] = True
        if made is not None:
            tried[kind] = {k: v for k, v in made.items() if k != 'frames'}
        if wrong is None:
            return Plan(kind, why, made, tried, split, clock)
        why.append(wrong)
        if kind == 'moved' and made['carried lasting'] > CARRIED and 'layers' not in order:
            if AUTO_LAYERS:
                order.insert(order.index(m) + 1, 'layers')
            else:
                why.append('layers are switched off: the held drawing is not tried under layers')
        del split


def held_of(plan: Plan) -> dict:
    """What the record keeps of a shot's moved attempt (the one written, or the one ruled out): the instants it held,
    their reasons and whether the shot fell back to the original for them (`_fallback`); {} without a moved attempt."""
    made = plan.made if plan.mode == 'moved' else plan.tried.get('moved')
    if made is None or 'held' not in made:
        return {}
    return {'held': made['held'], 'held why': made.get('held why', []), 'fell back': bool(made.get('fell back'))}


def line(summary: dict) -> str:
    """One line for a converted shot: the mode, the share of output pixels that moved, the made up shares with
    their controls and the flips; or plainly that the shot was not converted, and why."""
    scores = summary['scores']
    made = scores['made up']
    if summary['mode'] == 'repeat':
        return f'{summary["shot"]}: NOT CONVERTED, plain repetition only ({"; ".join(summary["why"])})'
    parts = [f'{summary["shot"]}: {summary["mode"]}', f'moved {made["moved"]:.1%}', f'made up {made["made up"]:.2%}']
    if 'classes' in made:
        parts.append(' '.join(f'{name} {share:.2%}' for name, share in made['classes'].items()))
    c = made['controls']
    grey = '' if c['grey strip'] is None else f', grey strip {c["grey strip"]:.1%}'
    parts.append(f'controls: whole t {c["whole t"]:.2%}, repetition {c["repetition"]:.2%}{grey}')
    if 'flips' in scores:
        parts.append(f'flips {scores["flips"]["flips"]:.2%} (shrunk front {scores["flips"]["control"]:.1%})')
    if len(summary['why']) > 1:
        parts.append('fell back: ' + '; '.join(summary['why'][1:]))
    return ', '.join(parts)


def convert(shot: str | Path, fps: Fraction = io.FPS_OUT, what: str = 'convert', mode: str = 'auto', first: int = 0,
            count: int | None = None, lossless: bool = False, policy: Policy | None = None) -> tuple[dict, Path]:
    """Convert a shot folder in the mode `choose` picks. Writes into a new run folder `<shot>-<rate>.mp4`,
    `<shot>-<rate>-side-by-side.mp4` (plain repetition left, the conversion right, each labelled), tracks.json and
    summary.json (mode, why, the share of output pixels that moved, the scores, the policy, and of a moved attempt the
    outputs held, their reasons and whether it fell back: `held_of`), and with `lossless` a 16 bit
    `.mkv` (about 14 MB an output frame at 1080 lines). Returns the summary and the folder."""
    frames = io.load_shot(shot, _device(), first, count)
    name = Path(shot).name
    tracks = tracks_.estimate(frames)
    folder = io.run_folder(name, what, {'fps': str(fps), 'mode': mode, 'first': first, 'count': len(frames)})
    stem, size = f'{name}-{rate(fps)}', tuple(frames.shape[-2:])
    left = caption(f'{name} | plain repetition | {rate(fps)} fps', size).to(frames.device)

    @contextmanager
    def sink(m: str):
        right = caption(f'{name} | {m} | {rate(fps)} fps', size).to(frames.device)
        bar = torch.ones(3, size[0], DIVIDER, device=frames.device)
        jobs = [(folder / f'{stem}.mp4', False)] + [(folder / f'{stem}.mkv', True)] * lossless
        with encoders(jobs + [(folder / f'{stem}-side-by-side.mp4', False, True)], fps) as send:
            def feed(t: float, image: Tensor) -> Tensor:
                both = torch.cat([burn(_image(frames[math.floor(t)]), left), bar, burn(image, right)], -1)
                send([io.to_u16(image)] * len(jobs) + [io.to_u16(both)])
                return image
            yield feed

    plan = choose(frames, tracks, mode, render.times(len(frames), io.FPS_IN, fps), sink, policy=policy)
    scores = {'made up': plan.made}
    if plan.mode == 'layers':
        scores['flips'] = evaluate.flips(frames, tracks, plan.split)
    summary = {'shot': name, 'frames': len(frames), 'fps': str(fps), 'mode': plan.mode, 'why': plan.why,
               'converted': plan.mode != 'repeat', 'moved': plan.made['moved'] if plan.made else 0.0,
               'holds still': evaluate.still_share(tracks), 'tried': plan.tried, 'scores': scores,
               'policy': written(DEFAULT if policy is None else policy)} | held_of(plan)
    (folder / 'tracks.json').write_text(json.dumps(tracks_json(tracks), indent=1) + '\n')
    (folder / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary, folder


def scores(frames: Tensor, tracks: list[Track], mode: str = 'auto', fps: Fraction = io.FPS_OUT,
           estimate: Callable[[Tensor], list[Track]] | None = None, policy: Policy | None = None) -> dict:
    """Every score of the mode `choose` picks, each next to its control: made up shares, flips (layers), held pairs
    (causal; for layers also the upper bound; plain repetition), the identity check and the dropped frame holdout
    with plain repetition. `estimate` (`tracks.estimate` by default) is called once more, on the even frames. A
    dropped frame is rendered from the even frame before it, the one its judged pixels are read from. `policy`
    (`Policy`, by default DEFAULT) is the plan's, and a moved shot is rendered with its fill and end hold."""
    policy = DEFAULT if policy is None else policy
    plan = choose(frames, tracks, mode, render.times(len(frames), io.FPS_IN, fps), policy=policy)
    split, plan = plan.split, plan._replace(split=None)
    drawn = policy if plan.mode == 'moved' else None
    out = {'mode': plan.mode, 'why': plan.why, 'tried': plan.tried, 'made up': plan.made}
    known = {len(frames): tracks}
    made = {}

    def once(f: Tensor) -> list[Track]:
        if len(f) not in known:
            known[len(f)] = (estimate or tracks_.estimate)(f)
        return known[len(f)]

    def even_at(f: Tensor, tr: list[Track], t: float) -> Tensor:
        if len(f) not in made:
            made[len(f)] = renderer(plan.mode, f, tr, layered(f, tr, plan.mode)[0], policy=drawn)
        return made[len(f)](t, math.floor(t))

    if plan.mode == 'layers':
        out['flips'] = evaluate.flips(frames, tracks, split)
        out['held pairs, upper bound'] = evaluate.held_pairs(frames, tracks, predictor('layers', tracks, split))
    out['identity'] = evaluate.identity(frames, tracks, renderer(plan.mode, frames, tracks, split, policy=drawn))
    out['dropped frames'] = evaluate.dropped(frames, once, even_at)
    out['dropped frames, repetition'] = evaluate.dropped(frames, once, lambda f, tr, t: f[math.floor(t)])
    del split, made
    out['held pairs'] = evaluate.held_pairs(frames, tracks, predictor(plan.mode, tracks), causal=True,
                                            sample=evaluate.SAMPLE if plan.mode == 'layers' else None)
    out['held pairs, repetition'] = evaluate.held_pairs(frames, tracks, predictor('repeat', tracks), causal=True)
    return out


def synth_scores(shot, tracks: list[Track] | None = None) -> dict:
    """A synthetic shot's outputs against its truth: rendered from the true tracks and layers (the renderer alone),
    from the true tracks without layers, by the converter from estimated `tracks` when given, and plain repetition
    as the control."""
    repeat = (shot.clean[math.floor(t)] for t in render.times(len(shot.clean)))
    out = {
        'true layers': evaluate.against_truth(shot, render.convert(shot.clean, shot.tracks, shot.layers)),
        'true tracks, no layers': evaluate.against_truth(shot, render.convert(shot.clean, shot.tracks)),
        'repetition': evaluate.against_truth(shot, repeat),
    }
    if tracks is not None:
        out['converter'] = evaluate.against_truth(shot, render.convert(shot.frames, tracks))
    return out


def _row(name: str, s: dict, judged: float | None) -> str:
    t = s['total']
    share = [100 * t[f'over{c}'] / max(t['pixels'], 1) for c in evaluate.CODES]
    j = f'{100 * judged:7.1f}%' if judged is not None else f'{"":8}'
    return f'{name:42}{j}' + ''.join(f'{x:7.2f}%' for x in share) + f'{t["mean"]:7.2f}{t["psnr"]:7.1f}'


def table(results: dict) -> str:
    """A short table: the mode, the made up shares with their controls, the flips with theirs, then per error score
    the judged share, pixels over 4, 12 and 24 codes as a share of the judged pixels, the mean difference in codes
    and the PSNR; held pairs split into pairs whose drawings held and redraws."""
    lines = []
    if 'mode' in results:
        lines.append(f'mode: {results["mode"]} ({"; ".join(results["why"])})')
    if results.get('made up'):
        made = results['made up']
        c = made['controls']
        classes = ''.join(f', {k} {v:.2%}' for k, v in made.get('classes', {}).items())
        grey = '' if c['grey strip'] is None else f', grey strip {c["grey strip"]:.1%}'
        lines.append(f'made up {made["made up"]:.2%}{classes}, moved {made["moved"]:.1%} | controls: whole t '
                     f'{c["whole t"]:.2%}, repetition {c["repetition"]:.2%}{grey}')
    if 'flips' in results:
        f = results['flips']
        lines.append(f'flips {f["flips"]:.2%} of held pixels | control, front shrunk {evaluate.CRAWL} px: '
                     f'{f["control"]:.1%}')
    lines.append(f'{"":42}{"judged":>8}{"over4":>8}{"over12":>8}{"over24":>8}{"mean":>7}{"psnr":>7}')
    for name, s in results.items():
        if name.startswith('held pairs'):
            for part in ('held', 'redraw'):
                lines.append(_row(f'{name}, {part} ({len(s[part]["pairs"])})', s[part], s['judged']))
        elif isinstance(s, dict) and 'total' in s:
            lines.append(_row(name, s, s.get('judged')))
    return '\n'.join(lines)


def _report(folder: Path, results: dict) -> None:
    (folder / 'scores.json').write_text(json.dumps(results, indent=1) + '\n')
    print(table(results))
    print(folder)


def _fault(text: str) -> str:
    name, _, value = text.partition('=')
    if name not in CHECKS or value not in _actions(name):
        raise argparse.ArgumentTypeError(f'{text!r}: CHECK=VALUE, the check one of {", ".join(CHECKS)}, the value one '
                                         f'of {", ".join(ACTS)}, or local for still')
    return text


def _depth(text: str) -> int:
    try:
        depth = int(text)
    except ValueError:
        depth = 0
    if depth < 1:
        raise argparse.ArgumentTypeError(f'{text!r}: a whole number of px, at least 1')
    return depth


def _share(text: str) -> float:
    try:
        share = float(text)
    except ValueError:
        share = math.nan
    if not 0 <= share <= 1:
        raise argparse.ArgumentTypeError(f'{text!r}: a share from 0 to 1')
    return share


def policy_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags of `Policy` (`policy_of` reads them back). A value out of its range is the parser's usage error."""
    parser.add_argument('--faults', choices=ACTS, help=f'what every check of {", ".join(FAULTS)} (not still, which '
                        '--fault sets alone) does with an output it finds wrong: keep it moved, skip it (show its drawn '
                        'frame), or refuse the whole shot (default: the owner\'s policy)')
    parser.add_argument('--fault', action='append', default=[], metavar='CHECK=VALUE', type=_fault,
                        help=f'one check ({", ".join(CHECKS)}) set to one of {", ".join(ACTS)}; repeatable. '
                        'still=local restores stationary strokes on subpixel pans before checking the output')
    parser.add_argument('--edge-depth', type=_depth, help='the edge counts from this depth, px (default 8)')
    parser.add_argument('--edge-fill', choices=('own', 'neighbour'), help="a strip under 1.5 px: the frame's own edge, "
                        "or the neighbours' (default own)")
    parser.add_argument('--end-hold', choices=('on', 'off'), help="the track held at its end knots (default off)")
    parser.add_argument('--held-share', type=_share, help='a moved shot with over this share of its outputs between '
                        'source frames held plays as the original (default 0.5; 1 never)')
    parser.add_argument('--apart-share', type=_share, help='a shot is moved as one image only when under this share of '
                        f'the frame holds still or moves on a track of its own (default {evaluate.IDENTITY:g}; the '
                        "lead's support test stays at it); meant with --fault still=skip: alone, a still part carried "
                        'under 3 px is shown moved')
    parser.add_argument('--today', action='store_true', help='the converter of before 11 Dec 2026 (the policy TODAY), '
                        'then the flags above')


def policy_of(args: argparse.Namespace) -> Policy:
    """The `Policy` of the flags of `policy_arguments`."""
    return Policy.of(args.faults, args.fault, args.edge_depth, args.edge_fill, args.end_hold, args.held_share,
                     TODAY if args.today else DEFAULT, args.apart_share)


def main(argv: list[str] | None = None) -> None:
    """Parse `argv` and run one command."""
    parser = argparse.ArgumentParser(prog='cadence')
    commands = parser.add_subparsers(dest='command', required=True)
    c = commands.add_parser('convert', help='convert a shot folder of frames')
    c.add_argument('shot')
    c.add_argument('--fps', default=str(io.FPS_OUT))
    c.add_argument('--what', default='convert')
    c.add_argument('--mode', default='auto', choices=('auto', *MODES))
    c.add_argument('--first', type=int, default=0)
    c.add_argument('--count', type=int)
    c.add_argument('--lossless', action='store_true', help='also write a 16 bit .mkv')
    policy_arguments(c)
    e = commands.add_parser('evaluate', help='every score of the chosen mode on a shot folder')
    e.add_argument('shot')
    e.add_argument('--fps', default=str(io.FPS_OUT))
    e.add_argument('--mode', default='auto', choices=('auto', *MODES))
    policy_arguments(e)
    a = commands.add_parser('all', help='convert every shot folder under work/shots')
    a.add_argument('--fps', default=str(io.FPS_OUT))
    policy_arguments(a)
    s = commands.add_parser('synth', help='score the converter on a synthetic shot against its truth')
    s.add_argument('scene')
    s.add_argument('--size', default='270x480')
    s.add_argument('--frames', type=int, default=24)
    args = parser.parse_args(argv)

    if args.command == 'convert':
        summary, folder = convert(args.shot, Fraction(args.fps), args.what, args.mode, args.first, args.count,
                                  args.lossless, policy_of(args))
        print(line(summary))
        print(folder)
    elif args.command == 'evaluate':
        frames = io.load_shot(args.shot, _device())
        policy = policy_of(args)
        results = scores(frames, tracks_.estimate(frames), args.mode, Fraction(args.fps), policy=policy)
        _report(io.run_folder(Path(args.shot).name, 'evaluate', {'mode': args.mode, 'fps': args.fps,
                                                                  'policy': written(policy)}), results)
    elif args.command == 'all':
        lines = []
        for shot in sorted(p for p in (io.ROOT / 'work' / 'shots').iterdir() if p.is_dir() and not p.is_symlink()):
            try:
                summary, folder = convert(shot, Fraction(args.fps), 'all', policy=policy_of(args))
                lines.append(line(summary))
            except Exception as error:
                lines.append(f'{shot.name}: FAILED, {type(error).__name__}: {error}')
            print(lines[-1], flush=True)
            torch.cuda.empty_cache()
        print('\n'.join(lines))
    else:
        from . import synth
        h, w = (int(x) for x in args.size.split('x'))
        shot = synth.make(args.scene, (h, w), args.frames, 0, _device())
        folder = io.run_folder(f'synth-{args.scene}', 'synth', {'size': [h, w], 'frames': args.frames})
        _report(folder, synth_scores(shot, tracks_.estimate(shot.frames)))
