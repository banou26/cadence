"""Frames in, frames and videos out, and the numbered run folders results go to."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from itertools import chain
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

FPS_IN = Fraction(24000, 1001)
FPS_OUT = Fraction(60000, 1001)
ROOT = Path(__file__).resolve().parents[2]
THREADS = 4
STALL = 120
STARTUP = 15
EARLY = 16
WHITE = 65283
BAYER = (0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30,
         54, 22, 3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23,
         61, 29, 53, 21)


def frame_paths(shot: str | Path) -> list[Path]:
    """The shot's frames in order: `f00000.png`, `f00001.png`, ..."""
    return sorted(Path(shot).glob('f[0-9]*.png'))


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    if image.dtype == np.uint8:
        image = image.astype(np.uint16) * 257
    return np.ascontiguousarray(image[..., 2::-1].transpose(2, 0, 1))


def load_shot(shot: str | Path, device: str = 'cuda', first: int = 0, count: int | None = None) -> Tensor:
    """A shot's frames as one `uint16` tensor (N, 3, H, W), RGB, on `device`."""
    paths = frame_paths(shot)[first:None if count is None else first + count]
    if not paths:
        raise FileNotFoundError(f'no frames in {shot}')
    with ThreadPoolExecutor(8) as pool:
        frames = list(pool.map(_read, paths))
    return torch.from_numpy(np.stack(frames)).to(device)


def to_float(frames: Tensor) -> Tensor:
    """`uint16` frames as `float32` in [0, 1]."""
    return frames.to(torch.float32) / 65535


def to_u16(frames: Tensor) -> Tensor:
    """Float frames in [0, 1], clamped and rounded to `uint16`."""
    return (frames.clamp(0, 1) * 65535).round().to(torch.uint16)


def save_png(path: str | Path, image: Tensor) -> None:
    """Write one image (3, H, W) or (H, W), float in [0, 1] or `uint16`, as a 16 bit PNG."""
    if image.dtype != torch.uint16:
        image = to_u16(image)
    array = image.cpu().numpy()
    if array.ndim == 3:
        array = array[::-1].transpose(1, 2, 0)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.ascontiguousarray(array))


class EncoderError(RuntimeError):
    """An encoder would not start, stopped or stalled: on a shared machine the card's encoder can be refused."""


def _dithered(plane: Tensor, low: int, high: int) -> Tensor:
    h, w = plane.shape
    d = (torch.tensor(BAYER, device=plane.device, dtype=plane.dtype).view(8, 8) + 0.5) / 64
    return torch.floor(plane + d.repeat(-(-h // 8), -(-w // 8))[:h, :w]).clamp(low, high).to(torch.uint8)


def yuv420(frame: Tensor) -> Tensor:
    """A frame (3, H, W; H and W even) as 8 bit BT.709 limited range 4:2:0: the Y, Cb and Cr planes one after the
    other (uint8, 1.5 H W values), on the frame's device. It is what an H.264 file holds, so ffmpeg has nothing
    left to convert. Chroma is the mean of each 2 x 2, the siting ffmpeg's own conversion assumes when it decodes
    the source and when a player's does not say otherwise, so chroma ends where it started. The rounding to 8 bits
    is dithered (ordered, 8 x 8) so that a slow gradient does not band, as ffmpeg's conversion does. White is taken
    at `WHITE`, where ffmpeg's scaler puts Y' 235 in 16 bit full range (its gain is 65282.5 / 219 a code within one
    unit, not 65280 / 219), so a decoded frame is written with its source's own levels."""
    r, g, b = (frame if frame.is_floating_point() else to_float(frame)) * (65535 / WHITE)
    h, w = r.shape
    if h % 2 or w % 2:
        raise ValueError(f'4:2:0 needs even sizes, got {w} x {h}')
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb, cr = 128 + 224 * F.avg_pool2d(torch.stack([(b - y) / 1.8556, (r - y) / 1.5748])[None], 2)[0]
    return torch.cat([_dithered(16 + 219 * y, 16, 235).flatten(), _dithered(cb, 16, 240).flatten(),
                      _dithered(cr, 16, 240).flatten()])


def encode(frames: Iterable[Tensor], path: str | Path, fps: Fraction = FPS_OUT, lossless: bool = False,
           fast: bool = False, size: tuple[int, int] | None = None) -> str | None:
    """Encode frames (3, H, W) to a video with ffmpeg.

    The default is H.264, 8 bit 4:2:0 at a quality meant for review in any player (x264, slow), converted from
    RGB on the frames' device (`yuv420`), which is several times quicker than letting ffmpeg do it. `fast` uses the
    graphics card's H.264 encoder when CUDA is available. A CPU machine goes straight to x264. `lossless`
    writes FFV1 at 16 bit RGB instead (use a `.mkv` path). A software encoder takes `THREADS` threads: the
    machine is shared. An ffmpeg that takes no frame for `STALL` seconds, or, once the last one is in, whose file
    does not grow for as long (a slow encoder still has its lookahead to encode then, and writes as it goes), is
    stopped and reported: the card's encoder was seen spinning forever after a few frames with the machine under
    load, and hanging, asleep, after an error. If the encoder fails with at most `EARLY` frames accepted, replay
    the saved bytes once in software, including the interrupted write. The card has a shorter `STARTUP` wait
    while the frames can still be replayed. Return a note naming the video if an early hardware failure
    was recovered in software, otherwise None. Raises `EncoderError` if the
    encoder fails after that. With `size` (H, W) the frames come converted already, as `yuv420` makes them, on the host:
    the writer copies only the frames it may need for a retry. If the source raises, the encoder is stopped
    and the original exception is raised.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fast = fast and not lossless and torch.cuda.is_available()
    tags = ['-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709']
    review = ['-pix_fmt', 'yuv420p', *tags, '-movflags', '+faststart', '-video_track_timescale', str(fps.numerator)]
    software = [*review, '-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-threads', str(THREADS)]
    if lossless:
        source, codec = ['-pix_fmt', 'rgb48le'], ['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'rgb48le', '-threads', str(THREADS)]
    elif fast:
        source = ['-pix_fmt', 'yuv420p', *tags]
        codec = [*review, '-c:v', 'h264_nvenc', '-preset', 'p5', '-tune', 'hq', '-rc', 'constqp', '-qp', '16']
    else:
        source = ['-pix_fmt', 'yuv420p', *tags]
        codec = software
    iterator = iter(frames)
    first = next(iterator, None)
    if first is None:
        raise ValueError('no frames to encode')
    h, w = size or first.shape[-2:]
    stream = chain((first,), iterator)
    del first
    command = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', *source, '-s', f'{w}x{h}',
               '-r', f'{fps.numerator}/{fps.denominator}', '-i', '-']
    kept: list[bytes] | None = []

    def packets():
        nonlocal kept
        for frame in stream:
            if size:
                data = frame.numpy()
                if kept is not None:
                    data = data.tobytes()
            elif lossless:
                image = frame if frame.dtype == torch.uint16 else to_u16(frame)
                data = image.permute(1, 2, 0).contiguous().cpu().numpy().astype('<u2').tobytes()
            else:
                data = yuv420(frame).cpu().numpy().tobytes()
            if kept is not None:
                kept.append(data)
            yield data
            if kept is not None and len(kept) > EARLY:
                kept = None

    pending = packets()
    if _pipe([*command, *codec, str(path)], path, pending, early=fast):
        return None
    if kept is not None:
        retry, kept = chain(kept, pending), None
        if _pipe([*command, *(software if fast else codec), str(path)], path, retry):
            return f'wrote {path.name} in software after a hardware encoder startup failure' if fast else None
    raise EncoderError(f'ffmpeg failed or stalled writing {path}')


def _pipe(command, path, frames, early: bool = False) -> bool:
    """One encoder session. Time only writes and the final drain, never the wait for a source frame."""
    due = written = None
    stall = min(STARTUP, STALL) if early else STALL
    done = threading.Event()

    def watch():
        nonlocal due, written
        while not done.wait(min(5.0, stall / 4)):
            if written is not None:
                try:
                    grown = path.stat().st_size
                except FileNotFoundError:
                    grown = 0
                if grown > written:
                    written, due = grown, time.monotonic() + stall
            deadline = due
            if deadline is not None and time.monotonic() > deadline and deadline == due:
                process.kill()
                return

    path.unlink(missing_ok=True)
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    watcher = threading.Thread(target=watch, daemon=True)
    try:
        watcher.start()
        for i, data in enumerate(frames):
            if i >= EARLY:
                stall = STALL
            due = time.monotonic() + stall
            try:
                process.stdin.write(data)
            except BrokenPipeError:
                return False
            due = None
        written, due = -1, time.monotonic() + stall
        try:
            process.stdin.close()
        except BrokenPipeError:
            return False
        return process.wait() == 0
    finally:
        done.set()
        if process.poll() is None:
            process.kill()
        process.wait()
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        if watcher.is_alive():
            watcher.join()


def _git(*args: str) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def run_folder(shot: str, what: str, settings: dict | None = None, root: str | Path | None = None) -> Path:
    """Create and return `out/<NNN>-<date>-<time>-<shot>-<what>/`, with a `run.json` saying how it was made.

    The number is one more than the highest in `out/`, so the newest result is the highest number.
    """
    out = Path(root) if root else ROOT / 'out'
    out.mkdir(parents=True, exist_ok=True)
    numbers = [int(n) for n in (p.name.split('-', 1)[0] for p in out.iterdir() if p.is_dir()) if n.isdigit()]
    folder = out / f'{max(numbers, default=0) + 1:03d}-{datetime.now():%Y%m%d-%H%M}-{shot}-{what}'
    folder.mkdir()
    (folder / 'run.json').write_text(json.dumps({
        'commit': _git('rev-parse', 'HEAD'),
        'dirty': _git('status', '--porcelain').splitlines(),
        'command': sys.argv,
        'settings': settings or {},
    }, indent=2) + '\n')
    return folder
