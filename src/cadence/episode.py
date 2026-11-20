"""A time range of a video file in, the converted video with its sound out: `python -m cadence.episode`.

One streamed decode of the range. The cuts are found on small frames made from the decoded ones as they pass, and
each shot is converted whole once its last frame is in, in the one mode `cadence.cli.choose` picks for it, and
written to its own video as it is scored; the shots' videos are joined and the sound added at the end.
"""

import argparse
import gc
import itertools
import json
import math
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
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
FAR = 40
FLAT = 2 / 255
MATCH = 0.8
CUT = 0.75
TELLS = 0.1
AROUND = 9
SHOT = 360
ROOM = 8 * 2 ** 30
LONGEST = 48
TRIES = 3
WAIT = 30
COLOUR = 'scale=in_color_matrix=bt709:in_range=tv:out_range=pc'
CARD = ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda']
LUMA = (0.2126, 0.7152, 0.0722)


class Source(NamedTuple):
    """A range of a video file: `count` frames from frame `first`, at `fps`, of `size` (H, W). `offset` is when the
    video stream starts, in seconds after the file's start (where ffmpeg's `-ss` counts from)."""
    path: Path
    first: int
    count: int
    fps: Fraction
    size: tuple[int, int]
    offset: float


class Pair(NamedTuple):
    """How a consecutive pair was judged: the share of the blocks that can tell (enough texture in both frames),
    the share of those that no motion explains, whether that makes it a cut, and how many frames back the frame it
    was judged against lies (1, or more across frames too flat to tell)."""
    tells: float
    unexplained: float
    cut: bool
    back: int = 1


class Scan(NamedTuple):
    """The cuts of a range as `cuts` finds them: `cuts` (the range indices where a shot starts, 0 first),
    `pairs[n - 1]` for the pair (n - 1, n) and `firsts` (each shot's first frame, small, `uint16` on the CPU). A
    range of `len(pairs) + 1` frames."""
    cuts: list[int]
    pairs: list[Pair]
    firsts: list[Tensor]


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
                          'stream=r_frame_rate,width,height,start_time:format=start_time', '-of', 'json', str(path)],
                         capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    stream = info['streams'][0]
    fps = Fraction(stream['r_frame_rate'])
    offset = float(stream.get('start_time') or 0.0) - float(info['format'].get('start_time') or 0.0)
    first = math.ceil((start - offset) * fps - 1e-6)
    count = math.ceil((start + duration - offset) * fps - 1e-6) - first
    return Source(Path(path), first, count, fps, (int(stream['height']), int(stream['width'])), offset)


def _time(source: Source, n: float) -> float:
    return source.offset + float(Fraction(n) / source.fps)


def decode(source: Source, device: str = 'cpu') -> Iterator[Tensor]:
    """The range's frames in order, one `uint16` tensor (3, H, W) RGB at a time, never the range in memory.

    Converted as the shots in `work/shots` were (BT.709 limited range to full range RGB, 16 bit, ffmpeg's
    scaler), so a frame decoded here equals that shot's PNG bit for bit (all 117 of market-pan, decoded from
    00:03:30). A 10 bit 4:2:0 stream is decoded on the graphics card's decoder, which gives the same frames bit for
    bit (2000 of 2000 from 5:20 of Mushoku Tensei S2 01) for half the CPU time; where the card refuses the stream,
    from the first frame or a later one, or cannot give it so, the rest is decoded in software, which is said on
    stderr. Each frame reaches `device` through pinned memory. Stops early, without an error, when the file ends
    before the range does.
    """
    h, w = source.size
    host = torch.empty((h, w, 3), dtype=torch.uint16, pin_memory=device != 'cpu')
    view, done = memoryview(host.numpy()).cast('B'), 0
    for card in (True, False):
        part = source._replace(first=source.first + done, count=source.count - done)
        # Every decoded frame exactly once: at a constant output rate ffmpeg drops and repeats frames whose millisecond
        # timestamps collide after rounding (seen on an x265 file seeked mid GOP).
        process = subprocess.Popen(
            ['ffmpeg', '-v', 'error', '-nostdin', *(CARD if card else []), '-ss',
             f'{_time(part, part.first - Fraction(1, 2)):.6f}', '-i', str(source.path), '-map', '0:v:0', '-frames:v',
             str(part.count), '-fps_mode', 'passthrough', '-enc_time_base', 'demux', '-vf',
             ('hwdownload,format=p010le,' if card else '') + COLOUR, '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-'],
            stdout=subprocess.PIPE)
        try:
            while done < source.count and process.stdout.readinto(view) == len(view):
                done += 1
                yield host.to(device).permute(2, 0, 1).contiguous()
            failed = done < source.count and process.wait() != 0
        finally:
            process.stdout.close()
            process.kill()
            process.wait()
        if not (card and failed):
            return
        print(f'decode: the card decoder stopped before frame {source.first + done}, the rest is decoded in software',
              file=sys.stderr, flush=True)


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


def _peaks(a: Tensor, b: Tensor) -> list[tuple[int, int]]:
    """The `PEAKS` highest peaks of the phase correlation of `a` and `b`: where `a`'s content sits in `b`, as
    (rows, columns), at most `FAR` away."""
    h, w = a.shape
    win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
    fa, fb = torch.fft.rfft2((a - a.mean()) * win), torch.fft.rfft2((b - b.mean()) * win)
    cross = fb * fa.conj()
    r = torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w))
    top = r == F.max_pool2d(r[None, None], 5, 1, 2)[0, 0]
    out = []
    for i in torch.where(top, r, -1.0).flatten().topk(PEAKS).indices.tolist():
        dy, dx = (i // w + h // 2) % h - h // 2, (i % w + w // 2) % w - w // 2
        if max(abs(dy), abs(dx)) <= FAR:
            out.append((dy, dx))
    return out


def _judge(ya: Tensor, yb: Tensor, back: int = 1) -> Pair:
    h, w = ya.shape
    shifts = {(0, 0)} | {(py + dy, px + dx) for py, px in _peaks(ya, yb) for dy in (-1, 0, 1) for dx in (-1, 0, 1)}
    shifts = torch.tensor(sorted(shifts), device=ya.device)
    pad = int(shifts.abs().max())
    padded = F.pad(yb[None, None], (pad, pad, pad, pad), mode='replicate')[0, 0]
    rows = (pad + shifts[:, 0])[:, None, None] + torch.arange(h, device=ya.device)[None, :, None]
    cols = (pad + shifts[:, 1])[:, None, None] + torch.arange(w, device=ya.device)[None, None, :]
    moved = padded[rows, cols][:, None]
    a = ya[None, None]
    ma, mb = _pool(a), _pool(moved)
    va, vb = (_pool(a * a) - ma ** 2).clamp(min=0), (_pool(moved * moved) - mb ** 2).clamp(min=0)
    best = ((_pool(a * moved) - ma * mb) / (va * vb).sqrt().clamp(min=1e-12)).amax(0)[0]
    tells = _textured(ya) & _textured(yb)
    share = float(tells.float().mean())
    unexplained = float((tells & (best < MATCH)).sum()) / max(int(tells.sum()), 1)
    return Pair(share, unexplained, share >= TELLS and unexplained >= CUT, back)


def cuts(frames: Iterable[Tensor], found: Scan) -> Iterator[tuple[Tensor, bool]]:
    """Each frame of a range (`uint16` (3, H, W)) as it comes, with whether a shot starts at it (the first frame
    does); `found`, its lists empty at first, gets the cuts, the pairs and the shots' first frames as they are found.

    A pair is judged on the frames made `SMALL` (the mean of the pixels each small pixel covers: a 4 x 4 block at
    1080 lines). It is a cut when no motion of the scene explains at least `CUT` of the blocks that can tell: per
    `BLOCK` x `BLOCK` block of luma at half resolution, less its local mean (so a smooth gradient cannot match any
    other by chance), the best normalized cross correlation of the first frame's block with the second frame moved
    by the identity or within a pixel of one of the peaks of the frames' phase correlation; a block is explained
    when it reaches `MATCH`. The correlation ignores a change of gain and offset, so a flash or a fade is no cut,
    and the few motions on offer are the scene's, so a redrawn figure is not explained by chance. A block can tell
    when it spreads over `FLAT` in both frames. A pair where under `TELLS` of the blocks can tell (a flash to white,
    black between two shots) is judged again against the last frame that could, so a cut hidden behind frames too
    flat to tell is still found, at the first frame that can.

    Measured on 00:03:30 to 00:05:30 of Mushoku Tensei S2 01 (2878 frames, 31 cuts): every cut at 0.94 or more,
    every other pair at 0.69 or less (a crowd walking out of frame), a snowy night at 0.64.
    """
    prev = last = None
    since = 0
    for n, frame in enumerate(frames):
        small = _small(frame)
        y = _luma(small)
        rich = float(_textured(y).float().mean()) >= TELLS
        pair = None
        if n:
            pair = _judge(prev, y)
            if pair.tells < TELLS and rich and last is not None and since > 1:
                pair = _judge(last, y, since)
            found.pairs.append(pair)
        if not n or pair.cut:
            found.cuts.append(n)
            found.firsts.append(small.cpu())
        yield frame, not n or pair.cut
        since = 1 if rich else since + 1
        if rich:
            last = y
        prev = y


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
    centre = torch.tensor([(w - 1) / 2, (h - 1) / 2], dtype=torch.float64, device=track.matrices.device)
    seen = torch.stack([geometry.apply(torch.linalg.inv(m), centre) for m in track.matrices])
    steps = (seen[1:] - seen[:-1]).norm(dim=-1) if len(seen) > 1 else seen.new_zeros(1)
    return {'model': track.model, 'support': round(track.support, 4), 'holds': len(tracks_.runs(track)),
            'px per frame': round(float(steps.mean()), 2), 'largest step': round(float(steps.max()), 2)}


def convert_shot(frames: Tensor, instants: list[float], sink: Callable, clock: dict) -> dict:
    """Convert one shot (N, 3, H, W, `uint16` on the GPU) in the one mode `cli.choose` picks in 'auto', its outputs
    at `instants` (in the shot's frames) written through `sink` (as `cli.choose` takes it) as they are scored, and
    say what was done: mode, why, the tracks in brief, the made up shares. `clock` gets the seconds per stage.

    Layers and planes are made `LONGEST` frames at a time. A shot in which nothing moves (`still`) is repeated
    without estimating tracks. Any error repeats the whole shot, with the error as the reason, never a failure,
    but for two that are the shared machine's and not the shot's: a card with no memory left is waited for
    (`TRIES` times, `WAIT` seconds apart) before the shot is given up, and an encoder that fails is the caller's
    to replace (`io.EncoderError` is raised on).
    """
    info: dict = {}
    for left in reversed(range(TRIES)):
        try:
            return _converted(frames, instants, sink, clock, info)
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


def _converted(frames: Tensor, instants: list[float], sink: Callable, clock: dict, info: dict) -> dict:
    if cli.timed(clock, 'still', still)(frames):
        cli.repeat(frames, instants, sink, clock)
        return info | {'mode': 'repeat', 'why': ['nothing moves: every pair matches under the identity']}
    found = cli.timed(clock, 'tracks', tracks_.estimate)(frames)
    info['tracks'] = [_brief(t) for t in found]
    plan = cli.choose(frames, found, 'auto', instants, sink, LONGEST)
    for stage, spent in plan.seconds.items():
        clock[stage] = clock.get(stage, 0.0) + spent
    made = plan.made or {}
    return info | {'mode': plan.mode, 'why': plan.why, 'holds still': round(evaluate.still_share(found), 4)} | {
        k: made[k] for k in ('made up', 'moved', 'classes') if k in made}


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


def _sheet(firsts: list[Tensor], labels: list[str], path: Path, cols: int = 6) -> None:
    images = []
    for frame, text in zip(firsts, labels):
        im = np.ascontiguousarray((frame.float() / 257).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()[..., ::-1])
        im = cv2.resize(im, (240, 135), interpolation=cv2.INTER_AREA)
        for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
            cv2.putText(im, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, thick)
        images.append(im)
    rows = -(-len(images) // cols)
    sheet = np.zeros((rows * 137, cols * 242, 3), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * 137:r * 137 + 135, c * 242:c * 242 + 240] = im
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _instants(k: int, step: Fraction, b: int, last: bool) -> list[float]:
    """The output times `k * step`, from output `k` on (as `render.times` makes them), whose nearest frame lies
    before `b`, or, in the range's last shot, all those before `b`."""
    out = []
    while (t := float((k + len(out)) * step)) < b and (last or render.nearest(t, b + 1) < b):
        out.append(t)
    return out


def _stacked(held: list[Tensor]) -> Tensor:
    """The frames of `held`, which is emptied, as one tensor: made on the card when it has room for them a second time
    within this process's `ROOM`, else through the host (7 ms a frame), so that the card is never asked for a shot
    twice beyond that (one decode holds a shot's frames before it knows how many there are)."""
    tight = held[0].is_cuda and (min(torch.cuda.mem_get_info()[0], ROOM - torch.cuda.memory_allocated())
                                 < len(held) * held[0].nbytes)
    stack = torch.empty((len(held), *held[0].shape), dtype=held[0].dtype) if tight else torch.stack(held)
    for k, frame in enumerate(held if tight else []):
        stack[k] = frame
    device = held[0].device
    held.clear()
    torch.cuda.empty_cache()
    return stack.to(device)


def shots(source: Source, parts: Path, fps: Fraction = io.FPS_OUT, device: str = 'cpu', side: bool = False,
          found: Scan | None = None) -> Iterator[dict]:
    """Decode the range once, finding its cuts on the way (`cuts`, into `found`), convert it a shot at a time and
    yield, per shot, what was done (`convert_shot`), its frames, the seconds per stage and the GPU memory it took.
    Shot `s` is written to `parts/NNN.mp4` and, with `side`, to `parts/NNN-side.mp4` (plain repetition left, the
    conversion right, each labelled with the shot and its mode), on the graphics card's encoder.

    An output instant `t` (in source frames of the range, `k * fps_in / fps_out` at the source's own rate) belongs to
    the shot of its nearest frame. A shot's frames are on `device` only while it is converted, and a shot longer than
    `SHOT` frames is passed through, a frame at a time.
    """
    found = Scan([], [], []) if found is None else found
    size, rate, step = source.size, cli.rate(fps), Fraction(source.fps) / Fraction(fps)
    frames = cuts(decode(source, device), found)
    bar = torch.ones(3, size[0], cli.DIVIDER, device=device)
    got, k, before = next(frames, None), 0, None
    for s in itertools.count():
        if got is None:
            return
        clock, start, card = {}, time.time(), True
        pull = cli.timed(clock, 'decode', next)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        a, held, shown, got = found.cuts[s], [got[0]], {-1: before}, None
        while len(held) <= SHOT and (got := pull(frames, None)) and not got[1]:
            held.append(got[0])
            got = None
        left = cli.caption(f'shot {s} | plain repetition | {rate} fps', size).to(device)

        @contextmanager
        def sink(mode: str) -> Iterator[Callable[[float, Tensor], Tensor]]:
            right = cli.caption(f'shot {s} | {mode} | {rate} fps', size).to(device)
            jobs = [(parts / f'{s:03d}.mp4', False, card)] + [(parts / f'{s:03d}-side.mp4', False, card)] * side
            # The card's encoder needs 610 MiB at 1080 lines: what this process keeps cached and unused goes first.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            with cli.encoders(jobs, fps) as send:
                def feed(t: float, image: Tensor) -> Tensor:
                    out = io.to_u16(image)
                    if side:
                        plain = cli.burn(io.to_float(shown[math.floor(t)]), left)
                        send([out, io.to_u16(torch.cat([plain, bar, cli.burn(io.to_float(out), right)], -1))])
                    else:
                        send([out])
                    return image
                yield feed

        if len(held) <= SHOT:
            b = a + len(held)
            own = _instants(k, step, b, got is None)
            k, own, stack = k + len(own), [t - a for t in own], _stacked(held)
            shown |= dict(enumerate(stack))
            try:
                info, refused = convert_shot(stack, own, sink, clock), None
            except io.EncoderError as error:
                refused = f'written by the software encoder: {error}'
            if refused:
                # The card's encoder is refused when other work fills the card: the shot is converted again and
                # written by the software encoder, slower, rather than lost. The error's thread's future holds it, a
                # cycle that kept the attempt's tensors on the card (3.3 GiB, 54 shots, three more refusals at 8710e06).
                gc.collect()
                card = False
                info = convert_shot(stack, own, sink, clock)
                info['why'] = [*info['why'], refused]
            before, shown = stack[-1].clone(), None
            del stack
        else:
            with sink('repeat') as feed:
                put, b = cli.timed(clock, 'write', feed), a
                while held:
                    if len(held) == 1 and got is None and (got := pull(frames, None)) and not got[1]:
                        held.append(got[0])
                        got = None
                    before = held.pop(0)
                    shown = {b - a - 1: shown[b - a - 1], b - a: before}
                    own = _instants(k, step, b + 1, not held and got is None)
                    for t in own:
                        put(t - a, io.to_float(before))
                    k, b = k + len(own), b + 1
            info = {'mode': 'repeat', 'why': [f'{b - a} frames, over {SHOT}: passed through']}
        gpu = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        yield info | {'shot': s, 'frames': [a, b - 1], 'gpu GiB': round(gpu, 2), 'seconds': {
            stage: round(spent, 2) for stage, spent in clock.items()} | {'total': round(time.time() - start, 2)}}


def convert(path: str | Path, start: float, duration: float, fps: Fraction = io.FPS_OUT,
            what: str = 'episode', side: bool = False) -> tuple[dict, Path]:
    """Convert `duration` seconds of the video `path` from `start`: find the cuts and convert every shot in one
    decode, encode.

    Writes into a new run folder `<name>-<rate>.mp4` (the conversion with the source's sound for the range), with
    `side` `<name>-<rate>-side-by-side.mp4` (plain repetition left, the conversion right, each labelled with its shot
    and mode), `shots.jpg` (the first frame of every shot) and `shots.json` (per shot its frames, mode, why, tracks in
    brief, made up shares and seconds, 'decode' counting the cut scan; the cuts with their scores; the seconds per
    stage). Returns that summary and the folder.
    """
    path = Path(path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    source = probe(path, start, duration)
    began, name = time.time(), _name(path, start)
    folder = io.run_folder(name, what, {'video': str(path), 'start': start, 'duration': duration, 'fps': str(fps),
                                        'first frame': source.first, 'side by side': side})
    parts, found, done = folder / 'parts', Scan([], [], []), []
    for shot in shots(source, parts, fps, device, side, found):
        a, b = shot['frames']
        shot |= {'source frames': [source.first + a, source.first + b], 'start': round(_time(source, source.first + a), 3)}
        print(f'shot {shot["shot"]} [{a}-{b}]: {shot["mode"]} ({"; ".join(shot["why"])}) {json.dumps(shot["seconds"])} '
              f'{shot["gpu GiB"]} GiB', flush=True)
        done.append(shot)
    source = source._replace(count=len(found.pairs) + 1)
    joined = time.time()
    stem = f'{name}-{cli.rate(fps)}'
    for suffix, part in (('', ''), ('-side-by-side', '-side'))[:1 + side]:
        _mux([parts / f'{s:03d}{part}.mp4' for s in range(len(done))], source, folder / f'{stem}{suffix}.mp4')
    shutil.rmtree(parts)
    stages = Counter()
    for shot in done:
        stages.update({k: v for k, v in shot['seconds'].items() if k != 'total'})
    summary = {
        'video': str(path), 'start': start, 'duration': duration, 'first frame': source.first, 'frames': source.count,
        'fps in': str(source.fps), 'fps out': str(fps), 'outputs': len(render.times(source.count, source.fps, fps)),
        'seconds': {**{k: round(v, 2) for k, v in stages.items()}, 'mux': round(time.time() - joined, 2),
                    'total': round(time.time() - began, 2)},
        'modes': dict(Counter(s['mode'] for s in done)),
        'cuts': [{'frame': n, 'unexplained': round(found.pairs[n - 1].unexplained, 4),
                  'tells': round(found.pairs[n - 1].tells, 4), 'back': found.pairs[n - 1].back}
                 for n in found.cuts[1:]],
        'closest non cuts': [{'frame': n + 1, 'unexplained': round(p.unexplained, 4), 'tells': round(p.tells, 4)}
                             for n, p in sorted(enumerate(found.pairs), key=lambda x: -x[1].unexplained)
                             if not p.cut][:5],
        'shots': done,
    }
    _sheet(found.firsts, [f'{s["shot"]} @{s["frames"][0]} {s["mode"]}' for s in done], folder / 'shots.jpg')
    (folder / 'shots.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary, folder


def main(argv: list[str] | None = None) -> None:
    """Parse `argv` and convert a range of a video file."""
    parser = argparse.ArgumentParser(prog='cadence.episode', description='convert a time range of a video file')
    parser.add_argument('video')
    parser.add_argument('--start', default='0', help='seconds, or [hh:]mm:ss')
    parser.add_argument('--duration', default='120', help='seconds, or [hh:]mm:ss')
    parser.add_argument('--fps', default=str(io.FPS_OUT))
    parser.add_argument('--what', default='episode')
    parser.add_argument('--side', action='store_true', help='also write the side-by-side video')
    args = parser.parse_args(argv)
    summary, folder = convert(args.video, seconds(args.start), seconds(args.duration), Fraction(args.fps), args.what,
                              args.side)
    print(json.dumps(summary['modes']), json.dumps(summary['seconds']))
    print(folder)


if __name__ == '__main__':
    main()
