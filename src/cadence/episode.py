"""A time range of a video file in, the converted video with its sound out: `python -m cadence.episode`.

One streamed decode of the range, in a thread of its own that runs ahead of the conversion and finds the cuts as the
frames pass. Each shot is converted whole once its last frame is in, in the one mode `cadence.cli.choose` picks for it,
and its outputs are handed, as they are scored, to a thread that writes them to the shot's own video behind the
conversion; the shots' videos are joined and the sound added at the end.
"""

import argparse
import functools
import itertools
import json
import math
import mmap
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, NamedTuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from . import cli, evaluate, geometry, io, layers, render
from . import tracks as tracks_
from .model import Track

SMALL = (270, 480)
BLOCK = 8
PEAKS = 3
TOP = 0.9
FAR = 40
FLAT = 2 / 255
MATCH = 0.8
CUT = 0.75
TELLS = 0.1
AROUND = 9
ZOOMS = (-0.05, -0.025, 0.025, 0.05)
TWO = 0.05
GOES = 0.12
BEFORE = 0.1
REACH = 3
MOVES = 40
CELLS = (6, 8)
CODES = 12
LAID = 0.25
TRAIL = 12
STEADY = 6
HITS = 2
COVER = (0.1, 0.75)
HOLD = 0.25
CALM = 6
STAYS = 0.6
SHOT = 360
# A shot over SHOT frames is converted in pieces (`cores`): cores of PIECE frames, each read with MARGIN frames on
# either side. 120 (the lead's decision, 20 Dec 2026): what a stretch that spoils a piece's verdict spoils is 5 s, not
# 10, and a piece is at most 168 frames on the card (one of 317 ran out at 7.06 GiB, long1, 19 Dec 2026). A last
# piece read back to 288 frames gave the same pictures on the 12 long shots of seven episodes (long2, 20 Dec 2026,
# cores of 240), so it reads its margin only.
PIECE = 120
# The longest look back of a check that holds outputs: `torn twice` holds an output at t where one at s, t - s <=
# PERSIST, was torn too. A core's first output lies from c - 1/2 (c its first frame), so the outputs it must see
# reach back to c - PERSIST - 1/2, those of frame c - PERSIST: a margin of PERSIST frames holds them, one less does
# not. The other reaches are shorter, either way: the edge fill draws from frames within `render.FAR` (12), the still
# check reads `pinned.SPAN` (6) frames on either side.
MARGIN = evaluate.PERSIST
AHEAD = 128
BEHIND = 256
PENDING = 16
LONGEST = 48
TRIES = 20
WAIT = 30
COLOUR = 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc:flags=accurate_rnd:in_chroma_loc=center'
CARD = ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
LUMA = (0.2126, 0.7152, 0.0722)


class Source(NamedTuple):
    """A range of a video file: `count` frames from frame `first`, at `fps`, of `size` (H, W). `offset` is when the
    video stream starts, in seconds after the file's start (where ffmpeg's `-ss` counts from). `pix_fmt` is the
    stream's pixel format as ffprobe reports it, when known."""
    path: Path
    first: int
    count: int
    fps: Fraction
    size: tuple[int, int]
    offset: float
    pix_fmt: str | None = None


class Pair(NamedTuple):
    """How a consecutive pair was judged: the share of the blocks that can tell (enough texture in both frames),
    the share of those that no motion explains, whether it is a cut, how many frames back the frame it was judged
    against lies (1, or more across frames too flat to tell), where two rich frames could not tell the share of each
    one's own textured blocks that no motion explains in the other (`alone`), and the highest phase peak (`lead`,
    rows and columns at half the small size, None when none lies within `FAR`) with the share of the blocks that can
    tell it explains (`led`). Where the detector called a cut it did not judge alone, `cuts` asks whether the camera's
    motion goes on: `x`, the share of the moving blocks a translation or a zoom explains; `motion`, the one motion that
    explains the most of them (log scale, rows, columns); `before`, the share of the moving blocks it explains in the
    pair `at` pairs before (None when no pair there moves, or `x` is under `GOES`); `layout`, the share of the frames'
    coarse colour cells that stay; `cut` is then the verdict after the rule. Under a steady overlay (`cuts`), where the
    scene shows: `cover`, the overlay's share of the block grid; `since`, how many frames back the frame its scene was
    judged against lies; `lost`, the share of the scene's blocks that can tell that no motion explains (or of each
    frame's own, the smaller, where they cannot tell); `calm`, the pairs in a row before it whose scene held or was too
    flat to tell; `kept`, where `lost` and `calm` reach their bounds, the share of the scene's colour cells that stay."""
    tells: float
    unexplained: float
    cut: bool
    back: int = 1
    alone: tuple[float, float] | None = None
    lead: tuple[int, int] | None = None
    led: float = 0.0
    x: float | None = None
    motion: tuple[float, int, int] | None = None
    before: float | None = None
    at: int | None = None
    layout: float | None = None
    cover: float | None = None
    since: int | None = None
    lost: float | None = None
    calm: int | None = None
    kept: float | None = None


class Scan(NamedTuple):
    """The cuts of a range as `cuts` finds them: `cuts` (the range indices where a shot starts, 0 first),
    `pairs[n - 1]` for the pair (n - 1, n), `firsts` (each shot's first frame, small, `uint16` on the CPU), `rich`
    (each frame's share of textured blocks) and `around` (the luma `_luma` made, float16 on the CPU, of the two
    frames before and the two from each cut the detector called, mended or not, and of the frame it was judged against
    with the three before that). A range of `len(pairs) + 1` frames."""
    cuts: list[int]
    pairs: list[Pair]
    firsts: list[Tensor]
    rich: list[float]
    around: dict[int, Tensor]


def seconds(text: str) -> float:
    """'00:03:30', '3:30', '210' or '210.5' as seconds."""
    total = 0.0
    for part in text.split(':'):
        total = 60 * total + float(part)
    return total


def probe(path: str | Path, start: float, duration: float) -> Source:
    """The frames of the first video stream of `path` shown from `start` for `duration` seconds: the first frame
    at or after `start` through the last one before `start + duration`, both counted from the file's start as a
    player shows it."""
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=r_frame_rate,width,height,start_time,pix_fmt:format=start_time', '-of', 'json', str(path)],
                         capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    stream = info['streams'][0]
    fps = Fraction(stream['r_frame_rate'])
    offset = float(stream.get('start_time') or 0.0) - float(info['format'].get('start_time') or 0.0)
    first = math.ceil((start - offset) * fps - 1e-6)
    count = math.ceil((start + duration - offset) * fps - 1e-6) - first
    return Source(Path(path), first, count, fps, (int(stream['height']), int(stream['width'])), offset,
                  stream.get('pix_fmt'))


def _time(source: Source, n: float) -> float:
    return source.offset + float(Fraction(n) / source.fps)


def decode(source: Source, device: str | None = 'cpu') -> Iterator[Tensor]:
    """The range's frames in order, one `uint16` tensor (3, H, W) RGB at a time on `device` (with None, a new one on the
    host over (H, W, 3) memory as ffmpeg writes it), never the range in memory.

    Converted as the shots in `work/shots` were (BT.709 limited range to full range RGB, 16 bit, ffmpeg's
    scaler with centred chroma), so a frame decoded here equals that shot's PNG bit for bit (all 117 of market-pan,
    decoded from 00:03:30). White is at `io.WHITE`. An 8 bit stream decodes to the same
    picture (`accurate_rnd`: without it the scaler took 8 bits by a fast path, 1.3 to 2.5 codes dark, white at
    65535). The card's decoder gives the same frames bit for bit on 4:2:0 streams (750 of 750 from five 8 bit
    episodes, 2000 of 2000 from 5:20 of the 10 bit Mushoku Tensei S2 01). Without CUDA the first read is
    in software. Where the card refuses the stream,
    from the first frame or a later one, or cannot give it so, the rest is decoded in software, which is said on
    stderr. Stops early only on a clean end of file. A partial frame or a decoder failure left after the software
    retry raises with the missing frame's index. A frame on the host is a mapping of its own, given back to the
    system when it is freed, at 2 ms a frame: malloc kept for good what the longest shot
    had held (4 GiB lay free in its arena from the first long shot on, of the 10.5 an episode peaked at).
    """
    h, w = source.size
    download = 'nv12' if source.pix_fmt == 'yuv420p' else 'p010le'
    done = 0
    attempts = (True, False) if CARD and torch.cuda.is_available() else (False,)
    for card in attempts:
        part = source._replace(first=source.first + done, count=source.count - done)
        # Every decoded frame exactly once: at a constant output rate ffmpeg drops and repeats frames whose millisecond
        # timestamps collide after rounding (seen on an x265 file seeked mid GOP).
        process = subprocess.Popen(
            ['ffmpeg', '-v', 'error', '-nostdin', *(CARD if card else []), '-ss',
             f'{_time(part, part.first - Fraction(1, 2)):.6f}', '-i', str(source.path), '-map', '0:v:0', '-frames:v',
             str(part.count), '-fps_mode', 'passthrough', '-enc_time_base', 'demux', '-vf',
             (f'hwdownload,format={download},' if card else '') + COLOUR, '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'],
            stdout=subprocess.PIPE)
        try:
            while done < source.count:
                buffer = mmap.mmap(-1, 6 * h * w)
                received = process.stdout.readinto(buffer)
                if received != len(buffer):
                    break
                done += 1
                host = torch.frombuffer(buffer, dtype=torch.uint16).view(h, w, 3)
                yield host.permute(2, 0, 1) if device is None else _on(host.permute(2, 0, 1), device)
            else:
                return
            status = process.wait()
            if status == 0 and received == 0:
                return
            if not card:
                raise RuntimeError(f'software decoder stopped at frame {source.first + done} '
                                   f'({received} of {len(buffer)} bytes, ffmpeg exit {status})')
        finally:
            process.stdout.close()
            process.kill()
            process.wait()
        print(f'decode: the card decoder stopped before frame {source.first + done}, the rest is decoded in software',
              file=sys.stderr, flush=True)


def _on(frame: Tensor, device: str | torch.device) -> Tensor:
    return frame.to(device).contiguous()


def _patient(what: str, fn: Callable, *args):
    """`fn(*args)`, asked again `WAIT` seconds later while the card has no memory left for it, `TRIES` times in all, as
    a shot's conversion is; then an error that says the card stayed full `what`."""
    for left in reversed(range(TRIES)):
        try:
            return fn(*args)
        except torch.OutOfMemoryError as error:
            if not left:
                raise RuntimeError(f'the card stayed full {what} ({TRIES} tries {WAIT} s apart): {error}') from None
        torch.cuda.empty_cache()
        time.sleep(WAIT)


def _small(frame: Tensor) -> Tensor:
    return F.adaptive_avg_pool2d(frame[None].float(), SMALL)[0].round().to(torch.uint16)


def _luma(frame: Tensor) -> Tensor:
    """Luma at half resolution, less its mean over `AROUND` px: what is left is texture and edges."""
    w = torch.tensor(LUMA, device=frame.device).view(3, 1, 1) / 65535
    y = F.avg_pool2d((frame.float() * w).sum(0, keepdim=True)[None], 2)
    return (y - F.avg_pool2d(y, AROUND, 1, AROUND // 2, count_include_pad=False))[0, 0]


def _pool(x: Tensor) -> Tensor:
    return F.avg_pool2d(x, BLOCK)


def _textured(y: Tensor) -> Tensor:
    y = y[None, None]
    return ((_pool(y * y) - _pool(y) ** 2) > FLAT ** 2)[0, 0]


def _peaks(a: Tensor, b: Tensor) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The `PEAKS` highest peaks of the phase correlation of `a` and `b`: where `a`'s content sits in `b`, as
    (rows, columns), at most `FAR` away; and the tops of those peaks, every point within 2 of one that reaches `TOP` of
    its height: a flat top's highest point moves with a code of noise, so the whole top is offered."""
    h, w = a.shape
    win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
    fa, fb = torch.fft.rfft2((a - a.mean()) * win), torch.fft.rfft2((b - b.mean()) * win)
    cross = fb * fa.conj()
    r = torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w))
    top = r == F.max_pool2d(r[None, None], 5, 1, 2)[0, 0]
    at = torch.where(top, r, -1.0).flatten().topk(PEAKS).indices
    d = torch.arange(-2, 3, device=a.device)
    near = r[((at // w)[:, None, None] + d[:, None]) % h, ((at % w)[:, None, None] + d) % w] >= TOP * r.flatten()[at, None, None]
    peaks, tops = [], []
    for i, block in zip(at.tolist(), near.tolist()):
        dy, dx = (i // w + h // 2) % h - h // 2, (i % w + w // 2) % w - w // 2
        if max(abs(dy), abs(dx)) <= FAR:
            peaks.append((dy, dx))
            tops += [(dy + u - 2, dx + v - 2) for u, row in enumerate(block) for v, on in enumerate(row) if on]
    return peaks, tops


def _round(peak: tuple[int, int]) -> list[tuple[int, int]]:
    return [(peak[0] + dy, peak[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def _offer(ya: Tensor, yb: Tensor) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    peaks, tops = _peaks(ya, yb)
    return peaks, list(dict.fromkeys([s for p in peaks + tops for s in _round(p)] + [(0, 0)]))


def _scores(ya: Tensor, yb: Tensor, offered: list[tuple[int, int]]) -> Tensor:
    """Per shift of `offered`, per block of `ya`, its normalized cross correlation with `yb` moved by it."""
    h, w = ya.shape
    shifts = torch.tensor(offered, device=ya.device)
    pad = max(max(abs(dy), abs(dx)) for dy, dx in offered)
    padded = F.pad(yb[None, None], (pad, pad, pad, pad), mode='replicate')[0, 0]
    rows = (pad + shifts[:, 0])[:, None, None] + torch.arange(h, device=ya.device)[None, :, None]
    cols = (pad + shifts[:, 1])[:, None, None] + torch.arange(w, device=ya.device)[None, None, :]
    moved = padded[rows, cols][:, None]
    a = ya[None, None]
    ma, mb = _pool(a), _pool(moved)
    va, vb = (_pool(a * a) - ma ** 2).clamp(min=0), (_pool(moved * moved) - mb ** 2).clamp(min=0)
    return ((_pool(a * moved) - ma * mb) / (va * vb).sqrt().clamp(min=1e-12))[:, 0]


def _judge(ya: Tensor, yb: Tensor, back: int = 1) -> tuple[Pair, tuple]:
    peaks, offered = _offer(ya, yb)
    scores = _scores(ya, yb, offered)
    tells = _textured(ya) & _textured(yb)
    ok = scores >= MATCH
    shifts = [p for p in peaks if p != (0, 0)]
    still = tells & ~ok[offered.index((0, 0))]
    moved = [still & functools.reduce(torch.logical_or, [ok[offered.index(s)] for s in _round(p) if s != (0, 0)])
             for p in shifts]
    counts = [tells, tells & ~ok.any(0), tells & ok[:9 * bool(peaks)].any(0), *moved]
    share, n, missed, led, *sizes = torch.stack([tells.float().mean(), *(c.sum().float() for c in counts)]).tolist()
    unexplained = missed / max(n, 1)
    k = max(range(len(shifts)), key=sizes.__getitem__, default=None)
    return (Pair(share, unexplained, share >= TELLS and unexplained >= CUT, back, None, peaks[0] if peaks else None,
                 led / max(n, 1)), (None if k is None else shifts[k], None if k is None else moved[k], tells, counts[1]))


def _alone(ya: Tensor, yb: Tensor, scene: Tensor | bool = True) -> float:
    own = _textured(ya) & scene
    missed, n = torch.stack([(own & (_scores(ya, yb, _offer(ya, yb)[1]).amax(0) < MATCH)).sum(), own.sum()]).tolist()
    return missed / max(n, 1)


def _zoomed(y: Tensor, scale: float) -> Tensor:
    """`y` read at its centre plus exp(`scale`) times the way from it, bilinear, the border repeated."""
    if not scale:
        return y
    h, w = y.shape
    rows, cols = (torch.linspace(-1, 1, k, device=y.device) * math.exp(scale) for k in (h, w))
    grid = torch.stack(torch.meshgrid(cols, rows, indexing='xy'), -1)[None]
    return F.grid_sample(y[None, None], grid, align_corners=True, padding_mode='border')[0, 0]


def _two(y: Tensor) -> Tensor:
    """Per block, the smaller over the larger eigenvalue of the mean outer product of the luma's gradient: near 0 on a
    line or a streak, which matches itself anywhere along its length."""
    gy, gx = torch.zeros_like(y), torch.zeros_like(y)
    gy[1:-1], gx[:, 1:-1] = (y[2:] - y[:-2]) / 2, (y[:, 2:] - y[:, :-2]) / 2
    a, b, c = (_pool(v[None, None])[0, 0] for v in (gx * gx, gy * gy, gx * gy))
    mean, root = (a + b) / 2, (((a - b) / 2) ** 2 + c * c).sqrt()
    return (mean - root) / (mean + root).clamp(min=1e-12)


def _motion(ya: Tensor, yb: Tensor) -> tuple[float, tuple[float, int, int] | None]:
    tells = _textured(ya) & _textured(yb)
    wholes, counts, motions = [], [], []
    for scale in (0.0, *ZOOMS):
        yz = _zoomed(yb, scale)
        peaks, offered = _offer(ya, yz)
        ok = _scores(ya, yz, offered) >= MATCH
        if not scale:
            moving = tells & ~ok[offered.index((0, 0))]
            good = moving & (torch.minimum(_two(ya), _two(yb)) >= TWO)
        wholes.append(tells & ok.any(0))
        counts += [(good & ok[[offered.index(s) for s in _round(p)]].any(0)).sum() for p in peaks]
        motions += [(scale, *p) for p in peaks]
    zooms = torch.stack(wholes[1:])
    zoom = zooms[(zooms & moving).sum((1, 2)).argmax()]
    explained, n = torch.stack([((wholes[0] | zoom) & good).sum(), moving.sum()]).tolist()
    return explained / max(n, 1), motions[int(torch.stack(counts).argmax())] if counts else None


def _share(yc: Tensor, yd: Tensor, motion: tuple[float, int, int]) -> float | None:
    moving = _textured(yc) & _textured(yd) & (_scores(yc, yd, [(0, 0)])[0] < MATCH)
    found = moving & (_scores(yc, _zoomed(yd, motion[0]), _round(motion[1:])) >= MATCH).any(0)
    explained, n = torch.stack([found.sum(), moving.sum()]).tolist()
    return explained / n if n >= MOVES else None


def _layout(a: Tensor, b: Tensor) -> float:
    # 8 bit codes on a thumbnail of 54 x 96 first, as the check measured the guard
    cells = [F.adaptive_avg_pool2d((F.adaptive_avg_pool2d(s[None].float(), (54, 96)) / 257).round(), CELLS) for s in (a, b)]
    return float(((cells[0] - cells[1]).abs().amax(1) <= CODES).float().mean())


def _goes(pair: Pair, n: int, held: dict[int, tuple[Tensor, Tensor]], y: Tensor, small: Tensor) -> Pair:
    a = n - pair.back
    x, motion = _motion(held[a][0], y)
    before = at = None
    for j in range(REACH if motion is not None and x >= GOES else 0):
        if a - j - 1 not in held:
            break
        if (before := _share(held[a - j - 1][0], held[a - j][0], motion)) is not None:
            at = j + 1
            break
    layout = _layout(held[a][1], small)
    mended = x >= GOES and before is not None and before >= BEFORE and layout >= LAID
    return pair._replace(cut=not mended, x=x, motion=motion, before=before, at=at, layout=layout)


def _judged(frame: Tensor, device: str | None, prev: Tensor | None, last: Tensor | None,
            since: int) -> tuple[Tensor, Tensor, Tensor, Pair | None, tuple | None]:
    small = _small(_on(frame, device or frame.device))
    y = _luma(small)
    own = _textured(y)
    rich = float(own.float().mean())
    pair, step = (None, None) if prev is None else _judge(prev, y)
    if pair is not None and pair.tells < TELLS and rich >= TELLS and last is not None:
        pair = _judge(last, y, since)[0] if since > 1 else pair
        if pair.tells < TELLS:
            alone = _alone(last, y), _alone(y, last)
            pair = pair._replace(cut=min(alone) >= CUT, alone=alone)
    return small, y, own, pair, step


def _overlay(trail: list[tuple]) -> Tensor | None:
    """The blocks of a steady overlay over the pairs of `trail` (per pair the shift, not the identity, that moves the
    most blocks the identity does not explain, and those blocks), or None."""
    near = lambda p, q: p is not None and max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= 1
    best = max({s[0] for s in trail if s[0] is not None}, key=lambda q: sum(near(s[0], q) for s in trail), default=None)
    if best is None or sum(near(s[0], best) for s in trail) < STEADY:
        return None
    hits = torch.stack([s[1] for s in trail if near(s[0], best)]).sum(0) >= HITS
    mask = F.max_pool2d(hits[None, None].float(), 3, 1, 1)[0, 0] > 0
    return mask if COVER[0] <= float(mask.float().mean()) <= COVER[1] else None


def _cells(small: Tensor, scene: Tensor) -> tuple[Tensor, Tensor]:
    k = small.shape[-1] // scene.shape[-1]
    m = F.pad(scene.float().repeat_interleave(k, 0).repeat_interleave(k, 1), (0, 0, 0, small.shape[-2] - k * scene.shape[0]))
    share = F.adaptive_avg_pool2d(m[None, None], CELLS)[0, 0]
    return F.adaptive_avg_pool2d(small[None].float() * m, CELLS)[0] / share.clamp(min=1e-6) / 257, share >= 0.5


def _peeled(pair: Pair, n: int, scene: Tensor, stage: tuple[int, Tensor, Tensor, Tensor], y: Tensor, small: Tensor,
            step: tuple, calm: int) -> Pair:
    a, ya, sa, _ = stage
    tells, missed = step[2:] if a == n - 1 else _judge(ya, y)[1][2:]
    told, lost, area = torch.stack([(tells & scene).sum(), (missed & scene).sum(), scene.sum()]).tolist()
    lost = lost / told if told >= TELLS * area else min(_alone(ya, y, scene), _alone(y, ya, scene))
    kept = None
    if lost >= CUT and calm >= CALM:
        (ca, wa), (cb, _) = _cells(sa, scene), _cells(small, scene)
        kept = float((((ca - cb).abs().amax(0) <= CODES) & wa).sum() / wa.sum().clamp(min=1))
    cut = pair.cut or pair.x is None and kept is not None and kept < STAYS
    return pair._replace(cut=cut, cover=1 - area / scene.numel(), since=n - a, lost=lost, calm=calm, kept=kept)


def cuts(frames: Iterable[Tensor], found: Scan, device: str | None = None) -> Iterator[tuple[Tensor, bool]]:
    """Each frame of a range (`uint16` (3, H, W)) as it comes, with whether a shot starts at it (the first frame
    does), judged on `device` (by default the frame's own: a frame on the host is moved there for the judging only);
    `found`, empty at first, gets the cuts, the pairs, the shots' first frames and the rest of a `Scan` as they come.
    A frame the card has no memory for is waited for (`_patient`).

    A pair is judged on the frames made `SMALL` (the mean of the pixels each small pixel covers: a 4 x 4 block at
    1080 lines). It is a cut when no motion of the scene explains at least `CUT` of the blocks that can tell: per
    `BLOCK` x `BLOCK` block of luma at half resolution, less its local mean (so a smooth gradient cannot match any
    other by chance), the best normalized cross correlation of the first frame's block with the second frame moved
    by the identity or within a pixel of one of the peaks of the frames' phase correlation or of their tops; a block
    is explained when it reaches `MATCH`. A flat top's highest point moves with a code of noise, so the whole top is
    offered (on seven episodes: 111 false cuts fewer and none added; all 465 labelled true cuts kept). The
    correlation ignores a change of gain and offset, so a flash or a fade is no cut, and the few motions on offer are
    the scene's, so a redrawn figure is not explained by chance. A block can tell when it spreads over `FLAT` in both
    frames. A pair where under `TELLS` of the blocks can tell (a flash to white,
    black between two shots) is judged again against the last frame that could, so a cut hidden behind frames too
    flat to tell is still found, at the first frame that can. Two rich frames (`TELLS` of the blocks textured in
    each) that still cannot tell, their textures apart (a figure left of a flat wall, then one right of another), are
    a cut when `CUT` of each one's own textured blocks are unexplained in the other: so is a drawing redrawn out of
    the peaks' reach on flat paint, at every redraw.

    Such a cut, not judged alone, is no cut where the camera's motion goes on across it: of the blocks that can tell
    and that the identity does not explain (moving), at least `GOES` have a texture two-dimensional in both frames
    (`TWO`: a streak matches itself anywhere along it) and are explained by the peaks at scale 1 or under the zoom
    of `ZOOMS` (about the centre, a push-in or a pull-back) that explains the most moving blocks; the one motion
    (scale and peak) that explains the most of those blocks explains `BEFORE` of the moving blocks of the nearest of
    the `REACH` pairs before the frame judged against that has `MOVES` of them; and `LAID` of the frames' `CELLS`
    cells of mean colour stay within `CODES` codes in every channel (text rolled over a cut moves as a camera does).
    A redrawn figure over a pan or a push-in is then no cut, while a true cut's chance motion did not move the shot
    before it. Measured by check-mend1 on five episodes of five series: 557 false cuts mended without the guard, which
    keeps 44 of them; none of 456 labelled true cuts and none of 26,372 made ones lost.

    A pair the camera rule did not mend is also a cut where the picture changes under a steady overlay (credits rolled
    over a montage explain their own blocks by their roll, and keep the frame rich through black). The overlay: a shift,
    not the identity, that moves blocks the identity does not explain, the one moving the most of them in a pair, within
    a pixel in `STEADY` of the `TRAIL` pairs before; its blocks are those it moved in `HITS` of those pairs, grown by a
    block (the text's rim, explained by its roll, would explain the scene's change too), and must cover `COVER` of the
    grid. The rest is the scene. A frame whose scene has `TELLS` of its blocks textured is judged against the last one
    that did (across black behind the text, the picture before it): a cut where `CUT` of the scene's blocks that can
    tell are explained by none of the pair's motions (or, where they cannot tell, of each frame's own textured scene
    blocks), the scene held (under `HOLD` of it unexplained) or was too flat to tell in each of the `CALM` pairs before,
    and under `STAYS` of its `CELLS` cells of mean colour (those it covers half of) stay within `CODES`. A drawing
    redrawn under a backdrop that glides is the scene too: it never holds long on twos or threes, and after a long hold
    it keeps its colours. Measured on Death Note 01's ending: the four picture changes missed under its rolled credits
    are found, with two more out of black; on five episodes of five series two cuts more, a lightning flash and a burst
    of smoke out of dark frames, both in repeated shots; on three more, a true cut, one 3 frames late and two false (a
    foot redrawn in a walk; a fly-over judged 32 frames back).

    Measured on 00:03:30 to 00:05:30 of Mushoku Tensei S2 01 (2878 frames, 31 cuts): every cut at 0.94 or more,
    every other pair at 0.69 or less (a crowd walking out of frame), a snowy night at 0.64.
    """
    prev = last = stage = None
    since, held, behind, called, trail, calm = 0, {}, {}, -2, [], 0
    for n, frame in enumerate(frames):
        small, y, own, pair, step = _patient('while the cuts were sought', _judged, frame, device, prev, last, since)
        rich = float(own.float().mean())
        if n and pair.cut and pair.alone is None:
            pair = _patient('while the cuts were sought', _goes, pair, n, held | behind, y, small)
        mask = _overlay(trail) if len(trail) >= STEADY else None
        scene = None if mask is None else ~mask
        told, area = (0, 0) if scene is None else torch.stack([(own & scene).sum(), scene.sum()]).tolist()
        shows = scene is not None and told >= TELLS * area
        if shows and stage is not None:
            pair = _patient('while the cuts were sought', _peeled, pair, n, scene, stage, y, small, step, calm)
        calm = 0 if scene is None or shows and (pair.lost is None or pair.lost >= HOLD) else calm + 1
        judged, stage = stage, (n, y, small, own) if shows else stage if scene is not None else None
        trail = [*trail, step][-TRAIL:] if n else trail
        found.rich.append(rich)
        if n:
            found.pairs.append(pair)
        if not n or pair.cut:
            found.cuts.append(n)
            found.firsts.append(small.cpu())
        seen = held | behind | ({judged[0]: judged[1:3]} if judged else {}) | {n: (y, small)}
        if n and (pair.cut or pair.x is not None):
            called, a = n, n - pair.back
            keep = {a - 3, a - 2, a - 1, a, n - 2, n - 1, n} | ({n - pair.since} if pair.kept is not None else set())
        else:
            keep = {n} if called == n - 1 else set()
        found.around.update({k: seen[k][0].half().cpu() for k in keep if k in seen and k not in found.around})
        yield frame, not n or pair.cut
        held = {k: v for k, v in held.items() if k > n - 4} | {n: (y, small)}
        since = 1 if rich >= TELLS else since + 1
        if rich >= TELLS:
            last, behind = y, held
        prev = y


def _record(found: Scan, path: Path) -> None:
    """What `cuts` saw, as an npz at `path`: `pairs`, a row per pair (n - 1, n) of the `columns` (its `Pair` but the cut,
    NaN where not measured), `rich` per frame, the bounds `TELLS`, `CUT`, `GOES`, `BEFORE`, `LAID`, `CALM` and `STAYS`,
    and the `lumas` (`Scan.around`) of the `frames`."""
    at, nan, num = sorted(found.around), (math.nan,) * 3, lambda v: math.nan if v is None else v
    columns = ['tells', 'unexplained', 'back', 'alone first', 'alone second', 'lead rows', 'lead columns', 'led', 'x',
               'motion scale', 'motion rows', 'motion columns', 'before', 'before at', 'layout', 'cover', 'since', 'lost',
               'calm', 'kept']
    np.savez(path, columns=np.array(columns), rich=np.array(found.rich), TELLS=TELLS, CUT=CUT, GOES=GOES, BEFORE=BEFORE,
             LAID=LAID, CALM=CALM, STAYS=STAYS, pairs=np.array([(p.tells, p.unexplained, p.back, *(p.alone or nan[:2]), *(p.lead or nan[:2]), p.led,
                                         num(p.x), *(p.motion or nan), num(p.before), num(p.at), num(p.layout),
                                         *map(num, (p.cover, p.since, p.lost, p.calm, p.kept)))
                                        for p in found.pairs]).reshape(-1, len(columns)), frames=np.array(at, int),
             lumas=np.array([found.around[k].numpy() for k in at], np.float16))


def _put(q: queue.Queue, item, going: Callable[[], bool]) -> bool:
    """Put `item` in `q`, waiting while it is full and `going()` holds; whether it was put."""
    while going():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            pass
    return False


def ahead(items: Iterable, depth: int) -> Iterator:
    """`items` in order, taken in a thread of their own up to `depth` ahead of the caller. An error there is raised
    here, after the items before it; when the caller stops early, the thread ends, and `items` with it."""
    q, stop = queue.Queue(depth), threading.Event()
    going = lambda: not stop.is_set()

    def run() -> None:
        end = None
        try:
            for item in items:
                if not _put(q, (True, item), going):
                    return
        except BaseException as error:
            end = error
        _put(q, (False, end), going)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        while (got := q.get())[0]:
            yield got[1]
        if got[1] is not None:
            raise got[1]
    finally:
        stop.set()
        thread.join()


def _write(q: queue.Queue, fps: Fraction) -> None:
    """Write the videos `q` hands on, in order: per video (path, on the card's encoder, size, a future), its frames as
    `io.yuv420` makes them, on the host, each with how many outputs in a row it is, then None; a None in place of a
    video ends. A video's future gets the writer's recovery note or its error, if any. Remaining frames
    of a failed video are passed over."""
    while (video := q.get()) is not None:
        path, fast, size, done = video
        frames = iter(q.get, None)
        try:
            note = io.encode((frame for frame, count in frames for _ in range(count)), path, fps, fast=fast, size=size)
            done.set_result(note)
        except Exception as error:
            done.set_exception(error)
        for _ in frames:
            pass


def _hand(q: queue.Queue, writing: Future, item) -> None:
    """Put `item` in a writer's queue (`_put`); an error when the writer is gone (none for the None that would have
    ended it)."""
    if not _put(q, item, lambda: not writing.done()) and item is not None:
        writing.result()
        raise io.EncoderError('the writer stopped')


def _stack(held: list[Tensor], device: str) -> Tensor:
    """The frames of `held` (on the host) as one tensor on `device`, moved there one at a time: never twice there."""
    stack = torch.empty((len(held), *held[0].shape), dtype=held[0].dtype, device=device)
    for k, frame in enumerate(held):
        stack[k] = frame.to(device)
    return stack


def still(frames: Tensor) -> bool:
    """Whether nothing moves in the frames (N, 3, H, W): in every consecutive pair, all but `tracks.SUPPORT` of the
    pixels pass the interval test under the identity, with the shot's match threshold (`layers.noise`). The track
    estimator could not find a track with more support than that, so such a shot is repeated as it is."""
    if len(frames) < 2:
        return True
    eye = torch.eye(3, dtype=torch.float64, device=frames.device)
    tau = layers.noise(frames, Track(eye.repeat(len(frames), 1, 1), 'identity', tuple(frames.shape[-2:])))
    for n in range(len(frames) - 1):
        r, _ = geometry.interval_residual(io.to_float(frames[n]), io.to_float(frames[n + 1]), eye)
        if float((r > tau).float().mean()) > tracks_.SUPPORT:
            return False
    return True


def _brief(track: Track) -> dict:
    h, w = track.size
    centre = torch.tensor([(w - 1) / 2, (h - 1) / 2, 1], dtype=torch.float64, device=track.matrices.device)
    seen = geometry.inv(track.matrices) @ centre
    seen = seen[:, :2] / seen[:, 2:]
    steps = (seen[1:] - seen[:-1]).norm(dim=-1) if len(seen) > 1 else seen.new_zeros(1)
    return {'model': track.model, 'support': round(track.support, 4), 'holds': len(tracks_.runs(track)),
            'px per frame': round(float(steps.mean()), 2), 'largest step': round(float(steps.max()), 2)}


def convert_shot(frames: Tensor, instants: list[float], sink: Callable, clock: dict,
                 policy: 'cli.Policy | None' = None, seen: dict | None = None) -> dict:
    """Convert one shot (N, 3, H, W, `uint16` on the GPU) in the one mode `cli.choose` picks in 'auto', its outputs
    at `instants` (in the shot's frames) written through `sink` (as `cli.choose` takes it) as they are scored, and
    say what was done: mode, why, the tracks in brief, the made up shares, and of a moved attempt the outputs held,
    their reasons and whether the shot fell back to the original (`cli.held_of`). `clock` gets the seconds per stage.
    `policy` (`cli.Policy`, by default `cli.DEFAULT`) says what a moved shot does with an output a check finds wrong.
    `seen`, when given, gets the tracks found (`'tracks'`), for the joint between pieces of a long shot.

    Layers are made `LONGEST` frames at a time. A shot too short for a track (`tracks.CHAIN` frames or fewer) or in
    which nothing moves (`still`) is repeated without estimating tracks, and so is one whose candidates allow no moving
    track `evaluate.IDENTITY` of the frame (`tracks.reach`, said as 'candidates allow' for every shot tracked): the gate
    would repeat it whatever the linking found. Any error repeats the whole shot, with the error as the reason, never a
    failure, but for two that are the shared machine's and not the shot's: a card with no memory left is waited for
    (`TRIES` times, `WAIT` seconds apart) before the shot is given up, and an encoder that fails is the caller's to
    replace (`io.EncoderError` is raised on).
    """
    info: dict = {}
    for left in reversed(range(TRIES)):
        try:
            return _converted(frames, instants, sink, clock, info, policy, seen)
        except io.EncoderError:
            raise
        except Exception as error:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            why = [f'error, repeated: {type(error).__name__}: {error}']
            if not (left and isinstance(error, torch.OutOfMemoryError)):
                break
            time.sleep(WAIT)
    cli.repeat(frames, instants, sink, clock)
    return info | {'mode': 'repeat', 'why': why}


def _converted(frames: Tensor, instants: list[float], sink: Callable, clock: dict, info: dict,
               policy: 'cli.Policy | None' = None, seen: dict | None = None) -> dict:
    if len(frames) <= tracks_.CHAIN:
        cli.repeat(frames, instants, sink, clock)
        return info | {'mode': 'repeat', 'why': [f'{len(frames)} frames: no track is followed over fewer than '
                                                 f'{tracks_.CHAIN + 1}']}
    if cli.timed(clock, 'still', still)(frames):
        cli.repeat(frames, instants, sink, clock)
        return info | {'mode': 'repeat', 'why': ['nothing moves: every pair matches under the identity']}
    first = cli.timed(clock, 'tracks', tracks_.candidates)(frames)
    bound = tracks_.reach(first)
    info['candidates allow'] = round(bound, 5)
    found = cli.timed(clock, 'tracks', tracks_.estimate)(frames, first) if bound >= evaluate.IDENTITY else None
    del first
    if found is None:
        cli.repeat(frames, instants, sink, clock)
        return info | {'mode': 'repeat', 'why': [f'no moving track can carry {evaluate.IDENTITY:.1%} of the frame (its '
                                                 f'candidates allow {bound:.2%} at most)']}
    info['tracks'] = [_brief(t) for t in found]
    if seen is not None:
        seen['tracks'] = found
    plan = cli.choose(frames, found, 'auto', instants, sink, LONGEST, policy or cli.DEFAULT)
    for stage, spent in plan.seconds.items():
        clock[stage] = clock.get(stage, 0.0) + spent
    made = plan.made or {}
    return info | {'mode': plan.mode, 'why': plan.why, 'holds still': round(evaluate.still_share(found), 4)} | {
        k: made[k] for k in ('made up', 'moved', 'classes') if k in made} | cli.held_of(plan)


def _name(path: Path, start: float) -> str:
    stem = re.sub(r'\[[^]]*\]|\([^)]*\)', '', path.stem)
    slug = re.sub(r'[^a-z0-9]+', '-', stem.lower()).strip('-')[:40] or 'video'
    return f'{slug}-{int(start) // 60:02d}{int(start) % 60:02d}'


def _mux(videos: list[Path], source: Source, out: Path) -> None:
    """`videos` joined in order, with the source's sound over the range (AAC), into `out`; `videos` are removed."""
    joined = out.with_suffix('.txt')
    joined.write_text(''.join(f"file '{v.resolve()}'\n" for v in videos))
    subprocess.run(
        ['ffmpeg', '-v', 'error', '-nostdin', '-y', '-f', 'concat', '-safe', '0', '-i', str(joined),
         '-ss', f'{_time(source, source.first):.6f}', '-t', f'{float(source.count / source.fps):.6f}', '-i', str(source.path),
         '-map', '0:v:0', '-map', '1:a:0?', '-map_chapters', '-1', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
         '-movflags', '+faststart', str(out)],
        check=True)
    for path in [joined, *videos]:
        path.unlink()


def _stamp(t: float) -> str:
    cs = round(t * 100)
    return f'{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}'


def _retimed(ass: str, start: float) -> str:
    """An ASS file with its events `start` seconds earlier: one over by then is dropped, one under way starts at 0."""
    lines = []
    for line in ass.splitlines(keepends=True):
        if line.startswith('Dialogue:'):
            head, a, b, rest = line.split(',', 3)
            a, b = seconds(a) - start, seconds(b) - start
            if b <= 0:
                continue
            line = ','.join([head, _stamp(max(a, 0)), _stamp(b), rest])
        lines.append(line)
    return ''.join(lines)


def write_complete(video: Path, source: Source, out: Path) -> None:
    """Write `out`, a Matroska file a viewer can use: the picture of `video` (the range's mp4) copied as it is, with
    every sound track, subtitle track, attachment and chapter of the source's file, the tracks' tags and default marks,
    on the range's clock (its first frame at 0).

    Sound is copied from the first packet at or after the range's start (every packet when the range starts the file)
    to the last before its end. Subtitles are read as ASS text from the file's start, so an event under way at the
    range's start is shown from 0 to its end (its own animation restarts there); a text track of another form becomes
    ASS. Chapters are moved and cut to the range. Where it cannot (a bitmap subtitle track, a sound codec Matroska
    does not take) it raises RuntimeError with ffmpeg's first line of error and leaves nothing behind.

    Four things ffmpeg does by itself are kept out: its cut loses a subtitle event under way at the cut; where it seeks
    a sound track to the picture's key frame before the start (an mp4) it shifts every track later; given no default
    mark, it marks the first track of each kind default; and an attachment mapped from the sound's own input makes it
    read that whole input first (the sound ahead of the picture, or held in memory): the source is opened again for them.
    """
    start, length = _time(source, source.first), float(source.count / source.fps)
    run = lambda *args: subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-y', *args], capture_output=True, check=True)
    texts, partial = [], out.with_suffix('.part')
    try:
        found = json.loads(subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 's', '-show_entries', 'stream_tags:stream_disposition', '-of',
             'json', str(source.path)], capture_output=True, check=True).stdout)['streams']
        texts = [out.with_name(f'{out.stem}-{k}.ass') for k in range(len(found))]
        if texts:
            run('-i', str(source.path),
                *[a for k, text in enumerate(texts) for a in ('-map', f'0:s:{k}', '-c:s', 'ass', str(text))])
        subs = []
        for k, (text, s) in enumerate(zip(texts, found)):
            text.write_bytes(_retimed(text.read_bytes().decode(), start).encode())
            marks = '+'.join(d for d, on in s['disposition'].items() if on) or '0'
            subs += ['-map', f'{k + 3}:s', f'-disposition:s:{k}', marks,
                     *[a for tag in s.get('tags', {}).items() for a in (f'-metadata:s:s:{k}', '='.join(tag))]]
        cut = (['-ss', f'{start:.6f}'], ['-copypriorss', '0']) if start else ([], [])
        run('-i', str(video), *cut[0], '-i', str(source.path), '-i', str(source.path),
            *[a for text in texts for a in ('-i', str(text))], '-map', '0:v:0', '-map', '1:a?', *subs, '-map', '2:t?',
            '-map_metadata', '1', '-c', 'copy', *cut[1], '-t', f'{length:.6f}', '-disposition:v:0', 'default', '-f',
            'matroska', str(partial))
        partial.rename(out)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(error.stderr.decode(errors='replace').strip().split('\n')[0]) from None
    finally:
        for path in [partial, *texts]:
            path.unlink(missing_ok=True)


def complete_run(folder: Path) -> tuple[Path, float]:
    """The complete file (`write_complete`) of the run `convert` made in `folder`, from its mp4 and its source, written
    into a new run folder, with no conversion; that folder and the seconds it took. `folder` is only read."""
    began, summary = time.time(), json.loads((folder / 'shots.json').read_text())
    path, start, fps = Path(summary['video']), summary['start'], Fraction(summary['fps out'])
    source = probe(path, start, summary['duration'])._replace(first=summary['first frame'], count=summary['frames'])
    name = _name(path, start)
    out = io.run_folder(name, 'complete', {'from': str(folder), 'video': str(path), 'start': start,
                                           'duration': summary['duration']})
    stem = f'{name}-{cli.rate(fps)}'
    write_complete(folder / f'{stem}.mp4', source, out / f'{stem}.mkv')
    return out, round(time.time() - began, 2)


def _sheet(firsts: list[Tensor], labels: list[str], path: Path, cols: int = 6) -> None:
    images = []
    for frame, text in zip(firsts, labels):
        im = (frame.float() * (255 / io.WHITE)).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()[..., ::-1]
        im = cv2.resize(np.ascontiguousarray(im), (240, 135), interpolation=cv2.INTER_AREA)
        for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(im, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, thick)
        images.append(im)
    rows = -(-len(images) // cols)
    sheet = np.zeros((rows * 137, cols * 242, 3), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * 137:r * 137 + 135, c * 242:c * 242 + 240] = im
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def cores(count: int) -> list['cli.Piece']:
    """The pieces a shot of `count` frames over `SHOT` is converted in, in its own frames, as `shots` cuts it while its
    frames come: from its first frame, cores of `PIECE` frames, each read with `MARGIN` frames on either side (none
    before the shot's first). A core closes once its piece's last frame is in: frame `(k + 1) PIECE + MARGIN - 1` for
    core k, so the look ahead is `MARGIN` frames. The cut ends the last core, whatever is left: from `MARGIN` to
    `PIECE + MARGIN - 1` frames, read with `MARGIN` frames before it and none past the cut. No piece is over
    `PIECE + 2 MARGIN` frames."""
    out, c = [], 0
    while c + PIECE + MARGIN <= count:
        out.append(cli.Piece(max(0, c - MARGIN), c + PIECE + MARGIN - 1, (c, c + PIECE - 1)))
        c += PIECE
    return [*out, cli.Piece(max(0, c - MARGIN), count - 1, (c, count - 1))]


def _span(step: Fraction, lo: int, hi: int, last: bool) -> range:
    """The output indices `k` whose instant `k * step` has its nearest frame in `lo` to `hi` (range frames), or, in
    the range's last shot (`last`), lies from `lo - 1/2` to before `hi + 1`."""
    return range(max(0, math.ceil((lo - Fraction(1, 2)) / step)), math.ceil((hi + (1 if last else Fraction(1, 2))) / step))


def _instants(k: int, step: Fraction, b: int, last: bool) -> list[float]:
    """The output times `k * step`, from output `k` on (as `render.times` makes them), whose nearest frame lies
    before `b`, or, in the range's last shot, all those before `b`."""
    out = []
    while (t := float((k + len(out)) * step)) < b and (last or render.nearest(t, b + 1) < b):
        out.append(t)
    return out


def shots(source: Source, parts: Path, fps: Fraction = io.FPS_OUT, device: str = 'cpu', side: bool = False,
          found: Scan | None = None, policy: 'cli.Policy | None' = None) -> Iterator[dict]:
    """Decode the range once, finding its cuts on the way (`cuts`, into `found`), convert it a shot at a time and
    yield, per shot, once its video is written, what was done (`convert_shot`), its frames, the seconds per stage and
    the GPU memory it took. Shot `s` is written to `parts/NNN.mp4` and, with `side`, to `parts/NNN-side.mp4` (plain
    repetition left, the conversion right, each labelled with the shot and its mode), on the graphics card's encoder.

    An output instant `t` (in source frames of the range, `k * fps_in / fps_out` at the source's own rate) belongs to
    the shot of its nearest frame. The range is decoded in a thread of its own (`ahead`), up to `AHEAD` frames ahead of
    the shot being collected; a shot waits on the host until its last frame is in, and is on `device` only while it is
    converted. A shot longer than `SHOT` frames is converted in pieces as its frames come (`cores`): each piece on
    `device` only while it is converted, as a shot is, into `parts/NNN-pPP.mp4` (its core's outputs), the host holding
    only the frames a piece still to come may read; its record says so ('mode' 'pieces' when a piece moved, 'repeat'
    when none did) and has each piece's record. Each output goes, as 8 bit 4:2:0
    on the host, to a thread per video (`_write`) that writes it behind the conversion, once with a count where it
    equals the outputs before it; a conversion `BEHIND` frames ahead of it waits. A shot's video is checked once
    written, up to `PENDING` shots converted meanwhile. An early card failure can use the saved frames for a
    software retry. If the writer reports an error, decode and convert the shot again with software encoding.
    Both recoveries are recorded. The next shot asks the card again. A shot in pieces is not converted again: a
    writer error there is raised.
    """
    found = Scan([], [], [], [], {}) if found is None else found
    size, rate, step = source.size, cli.rate(fps), Fraction(source.fps) / Fraction(fps)
    bar = torch.ones(3, size[0], cli.DIVIDER, device=device)
    queues = [queue.Queue(BEHIND) for _ in range(1 + side)]

    def shoot(*a, **more) -> dict:
        return convert_shot(*a, **more) if policy is None else convert_shot(*a, policy=policy, **more)

    def sink_of(s: int, shown: dict, opened: list, card: bool = True, name: str | None = None) -> Callable:
        left = cli.caption(f'shot {s} | plain repetition | {rate} fps', size).to(device)
        stem = f'{s:03d}' if name is None else name

        @contextmanager
        def sink(mode: str) -> Iterator[Callable[[float, Tensor], Tensor]]:
            right = cli.caption(f'shot {s} | {mode} | {rate} fps', size).to(device)
            videos = [(f'{stem}.mp4', size), (f'{stem}-side.mp4', (size[0], 2 * size[1] + cli.DIVIDER))][:1 + side]
            # The card's encoder needs 610 MiB at 1080 lines: what this process keeps cached and unused goes first.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            futures, held = [Future() for _ in videos], [None] * len(videos)
            opened.append(futures)
            try:
                for q, w, (name, shape), done in zip(queues, writing, videos, futures):
                    _hand(q, w, (parts / name, card, shape, done))

                def feed(t: float, image: Tensor) -> Tensor:
                    out = [io.to_u16(image)]
                    if side:
                        plain = cli.burn(io.to_float(shown[math.floor(t)]), left)
                        out.append(io.to_u16(torch.cat([plain, bar, cli.burn(io.to_float(out[0]), right)], -1)))
                    for k, (q, w, done, frame) in enumerate(zip(queues, writing, futures, out)):
                        if done.done():
                            raise io.EncoderError(str(done.exception()))
                        if held[k] and torch.equal(held[k][0], frame):
                            held[k][2] += 1
                            continue
                        if held[k]:
                            _hand(q, w, tuple(held[k][1:]))
                        held[k] = [frame, io.yuv420(frame).cpu(), 1]
                    return image
                yield feed
                for q, w, last in zip(queues, writing, held):
                    if last:
                        _hand(q, w, tuple(last[1:]))
            finally:
                for q, w in zip(queues, writing):
                    _hand(q, w, None)
        return sink

    def only(sink: Callable, core: set[float], aside: dict[float, int], kept: dict, shown: dict) -> Callable:
        """`sink` for a piece: the outputs of `core` written, the others (its margins') judged and not written, and
        those of `aside` (its frames beside a hand-over: t to the output's index) kept, each with the plain frame its
        side by side shows, in `kept`, for the joint (`joint`) to write. Every attempt starts it again."""
        @contextmanager
        def piece(mode: str) -> Iterator[Callable[[float, Tensor], Tensor]]:
            kept.clear()

            def feed(t: float, image: Tensor) -> Tensor:
                if t in aside:
                    kept[aside[t]] = (io.to_u16(image).cpu(), shown[math.floor(t)].cpu() if side else None)
                    return image
                return put(t, image) if t in core else image
            with sink(mode) as put:
                yield feed
        return piece

    def joint(s: int, a: int, i: int, before: tuple, after: tuple, host: dict, clock: dict) -> tuple[dict, list]:
        """The hand-over from piece `i - 1` to piece `i` of shot `s` (each: its `cli.Piece`, its mode, its lead or None,
        the outputs it kept beside the hand-over, by index): where both moved, their leads' placements of the outputs
        of the two frames around it (`_apart`); over `cli.OFF` px, those between source frames are written as their
        nearest frame. Its record and its video's futures."""
        (p, mode_p, lead_p, tail), (q, mode_q, lead_q, head) = before, after
        outputs, ends, held = tail | head, (policy or cli.DEFAULT).ends, set()
        record = {'frame': a + q.core[0], 'modes': [mode_p, mode_q], 'steps apart': None, 'hand-over apart': None,
                  'held': []}
        if lead_p is not None and lead_q is not None:
            between = [j for j in sorted(outputs) if (j * step).denominator != 1]
            gap = max(_apart(lead_p, p.first, lead_q, q.first, float(j * step) - a, ends) for j in between)
            record['steps apart'] = round(_steps(lead_p, p.first, lead_q, q.first, range(q.first, p.last)), 4)
            record['hand-over apart'] = round(gap, 4)
            if gap > cli.OFF:
                held = set(between)
                record['held'] = [float(j * step) - a for j in between]
        shown = {math.floor(float(j * step) - a): plain.to(device) for j, (_, plain) in outputs.items() if plain is not None}
        opened = []
        with sink_of(s, shown, opened, name=f'{s:03d}-j{i - 1:02d}')(f'{mode_p} then {mode_q}' + ', held' * bool(held)) as feed:
            put = cli.timed(clock, 'write', feed)
            for j in sorted(outputs):
                t = float(j * step) - a
                put(t, io.to_float((host[math.floor(t + 0.5)] if j in held else outputs[j][0]).to(device)))
        return record, opened[-1]

    def long(s: int, a: int, held: list[Tensor], k: int, clock: dict, pull: Callable) -> tuple:
        """Shot `s` from range frame `a`, over `SHOT` frames (`held` so far), converted in pieces (`cores`) as its
        frames come, each piece through `convert_shot` and into a video of its own, its core's outputs only, but for
        those of the two frames around each hand-over, which wait for the next piece and are written by `joint`; on
        the host at most the frames a piece still to come may read. Its record, its end, the next shot's first frame,
        its last frame on `device`, the next output's index and the videos' futures."""
        host, have, got, ended, pieces, joints, videos = dict(enumerate(held)), len(held), None, False, [], [], []
        held.clear()
        earlier = None
        while True:
            parts = cores(have)
            for i, p in list(enumerate(parts if ended else parts[:-1]))[len(pieces):]:
                final = ended and i == len(parts) - 1
                last = final and got is None
                ks, core = _span(step, a + p.first, a + p.last, last), _span(step, a + p.core[0], a + p.core[1], last)
                at = lambda j: float(j * step) - (a + p.first)
                head = set(_span(step, a + p.core[0], a + p.core[0], False)) if i else set()
                tail = set() if final else set(_span(step, a + p.core[1], a + p.core[1], False))
                stack = _patient(f'while shot {s} was moved onto it', _stack, [host[n] for n in range(p.first, p.last + 1)],
                                 device)
                shown, opened, kept, seen = ({-1: before} if p.first == 0 else {}) | dict(enumerate(stack)), [], {}, {}
                sink = only(sink_of(s, shown, opened, name=f'{s:03d}-p{i:02d}'), {at(j) for j in core},
                            {at(j): j for j in head | tail}, kept, shown)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                began, spent = time.time(), {}
                info = shoot(stack, [at(j) for j in ks], sink, spent, seen=seen)
                videos += opened[-1]
                for stage, took in spent.items():
                    clock[stage] = clock.get(stage, 0.0) + took
                index = {at(j): j for j in ks}
                if 'held' in info:
                    info['held'] = [float(index[t] * step) - a for t in info['held']]
                pieces.append({'frames': [a + p.first, a + p.last], 'core': [a + p.core[0], a + p.core[1]]} | info | {
                    'seconds': {stage: round(took, 2) for stage, took in spent.items()} | {
                        'total': round(time.time() - began, 2)},
                    'gpu GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0, 2)})
                lead = cli._lead(seen['tracks']) if info['mode'] != 'repeat' and 'tracks' in seen else None
                if earlier is not None:
                    record, done = joint(s, a, i, earlier, (p, info['mode'], lead, {j: kept[j] for j in head}), host, clock)
                    joints.append(record)
                    videos += done
                earlier = p, info['mode'], lead, {j: kept[j] for j in tail}
                if final:
                    k, end = core.stop, stack[-1].clone()
                del stack, shown, kept
            if ended:
                break
            host = {n: frame for n, frame in host.items() if n >= parts[-1].core[0] - MARGIN}
            got = pull(frames, None)
            if got is None or got[1]:
                ended = True
                continue
            host[have], have, got = got[0], have + 1, None
        moved = sum(p['mode'] != 'repeat' for p in pieces)
        info = {'mode': 'pieces' if moved else 'repeat',
                'why': [f'{have} frames, over {SHOT}: in {len(pieces)} pieces, {moved or "none"} moved'], 'pieces': pieces,
                'joints': joints}
        return info, a + have, got, end, k, videos

    def settle(s: int, a: int, b: int, own: list[float] | None, info: dict | None, error: str | None,
               videos: list[Future], clock: dict, spent: float, gpu: float) -> dict:
        start = time.time()
        for done in videos:
            error = error or done.exception() and str(done.exception())
        clock['write'] = clock.get('write', 0.0) + time.time() - start
        if error and own is None:
            raise io.EncoderError(f'shot {s}, in pieces: {error}')
        if error:
            again = list(decode(source._replace(first=source.first + max(a - 1, 0), count=b - max(a - 1, 0)), None))
            shown, opened = {-1: _on(again[0], device)} if a else {}, []
            stack = _patient(f'while shot {s} was moved onto it', _stack, again[min(a, 1):], device)
            del again
            info = shoot(stack, own, sink_of(s, shown | dict(enumerate(stack)), opened, False), clock)
            del stack, shown
            for done in opened[-1]:
                done.result()
            info['why'] = [*info['why'], f'written by the software encoder: {error}']
        else:
            for done in videos:
                if note := done.result():
                    info['why'] = [*info['why'], note]
        return info | {'shot': s, 'frames': [a, b - 1], 'gpu GiB': gpu, 'seconds': {
            stage: round(took, 2) for stage, took in clock.items()} | {'total': round(spent + time.time() - start, 2)}}

    frames = ahead(cuts(decode(source, None), found, device), AHEAD)
    with ThreadPoolExecutor(len(queues)) as pool:
        writing, waiting = [pool.submit(_write, q, fps) for q in queues], []
        try:
            got, k, before = next(frames, None), 0, None
            for s in itertools.count():
                if got is None:
                    break
                clock, start, opened, failed = {}, time.time(), [], None
                pull = cli.timed(clock, 'decode', next)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                a, held, got = found.cuts[s], [got[0]], None
                while len(held) <= SHOT and (got := pull(frames, None)) and not got[1]:
                    held.append(got[0])
                    got = None
                if len(held) <= SHOT:
                    b = a + len(held)
                    own = [t - a for t in _instants(k, step, b, got is None)]
                    k, stack, held = k + len(own), _patient(f'while shot {s} was moved onto it', _stack, held, device), None
                    try:
                        info = shoot(stack, own, sink_of(s, {-1: before} | dict(enumerate(stack)), opened), clock)
                    except io.EncoderError as error:
                        # Its text only: the error holds the failed attempt's tensors (3.3 GiB at 8710e06).
                        info, failed = None, str(error)
                    before = stack[-1].clone()
                    del stack
                    videos = opened[-1]
                else:
                    own = None
                    info, b, got, before, k, videos = long(s, a, held, k, clock, pull)
                    held = None
                gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
                if own is None:
                    gpu = max([gpu] + [p['gpu GiB'] for p in info['pieces']])
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                waiting.append((s, a, b, own, info, failed, videos, clock, time.time() - start, round(gpu, 2)))
                while len(waiting) > PENDING:
                    yield settle(*waiting.pop(0))
            while waiting:
                yield settle(*waiting.pop(0))
        finally:
            frames.close()
            for q, w in zip(queues, writing):
                _hand(q, w, None)


def videos(shot: dict) -> list[str]:
    """The names of the videos `shots` wrote for `shot` (its record), in the order they play: `NNN`, or for a shot in
    pieces each piece's `NNN-pPP` with, between two, their joint's `NNN-jPP`."""
    s = shot['shot']
    if 'pieces' not in shot:
        return [f'{s:03d}']
    return [name for i in range(len(shot['pieces'])) for name in (f'{s:03d}-j{i - 1:02d}', f'{s:03d}-p{i:02d}')][1:]


def _placed(track: Track, first: int, t: float, ends: bool) -> Tensor:
    """The matrix that draws output `t` (in a shot's frames) from its nearest frame by `track`, of a piece whose frames
    start at the shot's frame `first`, as `render.at` draws it."""
    t = t - first
    return track.matrices[render.nearest(t, len(track.matrices))] @ geometry.inv(tracks_.sample(track, t, ends))


def _apart(a: Track, first_a: int, b: Track, first_b: int, t: float, ends: bool) -> float:
    """How far, in px at the frame's corners, two pieces' tracks place output `t` (`_placed`)."""
    corners = geometry.corners(a.size, a.matrices.device)
    placed = [geometry.apply(_placed(x, f, t, ends), corners) for x, f in ((a, first_a), (b, first_b))]
    return float((placed[0] - placed[1]).norm(dim=-1).max())


def _steps(a: Track, first_a: int, b: Track, first_b: int, frames: range) -> float:
    """The largest gap, in px at the frame's corners, between two pieces' tracks' steps from frame n to n + 1 over
    `frames` (a shot's frames both hold, with the next)."""
    corners = geometry.corners(a.size, a.matrices.device)
    step = lambda x, f, n: geometry.apply(x.matrices[n + 1 - f] @ geometry.inv(x.matrices[n - f]), corners)
    return max(float((step(a, first_a, n) - step(b, first_b, n)).norm(dim=-1).max()) for n in frames)


def failed(shots: list[dict]) -> list[int]:
    """The numbers of the shots that are repetition because their conversion raised (a card that stayed full, most
    often), or that have a piece that is: conversions lost to the machine, not refused by the gate."""
    return [s['shot'] for s in shots if any(x['why'][0].startswith('error, repeated') for x in [s, *s.get('pieces', [])])]


def convert(path: str | Path, start: float, duration: float, fps: Fraction = io.FPS_OUT,
            what: str = 'episode', side: bool = False, complete: bool = False,
            policy: 'cli.Policy | None' = None) -> tuple[dict, Path]:
    """Convert `duration` seconds of the video `path` from `start`: find the cuts and convert every shot in one
    decode, encode.

    Writes into a new run folder `<name>-<rate>.mp4` (the conversion with the source's sound for the range), with
    `side` `<name>-<rate>-side-by-side.mp4` (plain repetition left, the conversion right, each labelled with its shot
    and mode), `shots.jpg` (the first frame of every shot) and `shots.json` (per shot its frames, mode, why, what its
    candidates allow, tracks in brief, made up shares and seconds, 'decode' counting the cut scan; the cuts with their
    scores; the seconds per stage) and `scan.npz` (what the scan saw of every pair: `_record`; the cuts follow from it
    alone). With `complete`, once those are written, `<name>-<rate>.mkv` too
    (`write_complete`), its seconds as 'complete' beside 'mux'; where it cannot be written the run says why in one line
    and goes on. Returns that summary and the folder. `policy` (`cli.Policy`, by default `cli.DEFAULT`) is every moved
    shot's, and the run's record keeps it.
    """
    path = Path(path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    source = probe(path, start, duration)
    began, name = time.time(), _name(path, start)
    folder = io.run_folder(name, what, {'video': str(path), 'start': start, 'duration': duration, 'fps': str(fps),
                                        'first frame': source.first, 'side by side': side, 'complete': complete,
                                        'policy': cli.written(policy or cli.DEFAULT)})
    parts, found, done = folder / 'parts', Scan([], [], [], [], {}), []
    for shot in shots(source, parts, fps, device, side, found, policy):
        a, b = shot['frames']
        shot |= {'source frames': [source.first + a, source.first + b], 'start': round(_time(source, source.first + a), 3)}
        print(f'shot {shot["shot"]} [{a}-{b}]: {shot["mode"]} ({"; ".join(shot["why"])}) {json.dumps(shot["seconds"])} '
              f'{shot["gpu GiB"]} GiB', flush=True)
        done.append(shot)
    source = source._replace(count=len(found.pairs) + 1)
    joined = time.time()
    stem = f'{name}-{cli.rate(fps)}'
    for suffix, part in (('', ''), ('-side-by-side', '-side'))[:1 + side]:
        _mux([parts / f'{v}{part}.mp4' for shot in done for v in videos(shot)], source, folder / f'{stem}{suffix}.mp4')
    shutil.rmtree(parts)
    stages = Counter()
    for shot in done:
        stages.update({k: v for k, v in shot['seconds'].items() if k != 'total'})
    summary = {
        'video': str(path), 'start': start, 'duration': duration, 'first frame': source.first, 'frames': source.count,
        'fps in': str(source.fps), 'fps out': str(fps), 'outputs': len(render.times(source.count, source.fps, fps)),
        'seconds': {**{k: round(v, 2) for k, v in stages.items()}, 'mux': round(time.time() - joined, 2),
                    'total': round(time.time() - began, 2)},
        'modes': dict(Counter(s['mode'] for s in done)), 'errors': failed(done),
        'cuts': [{'frame': n, 'unexplained': round(found.pairs[n - 1].unexplained, 4),
                  'tells': round(found.pairs[n - 1].tells, 4), 'back': found.pairs[n - 1].back}
                 for n in found.cuts[1:]],
        'shots': done,
    }
    _sheet(found.firsts, [f'{s["shot"]} @{s["frames"][0]} {s["mode"]}' for s in done], folder / 'shots.jpg')
    _record(found, folder / 'scan.npz')
    (folder / 'shots.json').write_text(json.dumps(summary, indent=1) + '\n')
    if complete:
        started = time.time()
        try:
            write_complete(folder / f'{stem}.mp4', source, folder / f'{stem}.mkv')
        except Exception as error:
            print(f'the complete file was not written: {error}', file=sys.stderr, flush=True)
        summary['seconds']['complete'] = round(time.time() - started, 2)
        (folder / 'shots.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary, folder


def main(argv: list[str] | None = None) -> None:
    """Parse `argv` and convert a range of a video file, or make the complete file of a run already made."""
    parser = argparse.ArgumentParser(prog='cadence.episode', description='convert a time range of a video file')
    parser.add_argument('video', help='a video file, or a run folder of this command: its complete file is then made '
                                      'from its mp4 and its source into a new run folder, with no conversion')
    parser.add_argument('--start', default='0', help='seconds, or [hh:]mm:ss')
    parser.add_argument('--duration', default='120', help='seconds, or [hh:]mm:ss')
    parser.add_argument('--fps', default=str(io.FPS_OUT))
    parser.add_argument('--what', default='episode')
    parser.add_argument('--side', action='store_true', help='also write the side-by-side video')
    parser.add_argument('--complete', action='store_true', help="also write the complete file: the same picture with "
                        "the source's own sound, subtitles, fonts and chapters, as Matroska")
    cli.policy_arguments(parser)
    args = parser.parse_args(argv)
    if Path(args.video).is_dir():
        folder, took = complete_run(Path(args.video))
        print(json.dumps({'complete': took}))
        print(folder)
        return
    policy = cli.policy_of(args)
    summary, folder = convert(args.video, seconds(args.start), seconds(args.duration), Fraction(args.fps), args.what,
                              args.side, args.complete, **({} if policy == cli.DEFAULT else {'policy': policy}))
    print(json.dumps(summary['modes']), json.dumps(summary['seconds']))
    if summary['errors']:
        print(f"REPEATED AFTER AN ERROR, not by the gate's choice: shots {summary['errors']} (see shots.json)", file=sys.stderr)
    print(folder)


if __name__ == '__main__':
    main()
