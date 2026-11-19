"""Frames in, frames and videos out, and the numbered run folders results go to."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from torch import Tensor

FPS_IN = Fraction(24000, 1001)
FPS_OUT = Fraction(60000, 1001)
ROOT = Path(__file__).resolve().parents[2]
THREADS = 4
STALL = 120
FINISH = 900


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


def encode(frames: Iterable[Tensor], path: str | Path, fps: Fraction = FPS_OUT, lossless: bool = False,
           fast: bool = False) -> None:
    """Encode frames (3, H, W) to a video with ffmpeg.

    The default is H.264, 8 bit 4:2:0 at a quality meant for review in any player (x264, slow). `fast` uses the
    graphics card's H.264 encoder at a matching quality, about ten times quicker, for long outputs. `lossless`
    writes FFV1 at 16 bit RGB instead (use a `.mkv` path). A software encoder takes `THREADS` threads: the
    machine is shared. An ffmpeg that takes no frame for `STALL` seconds, or has not finished `FINISH` seconds
    after the last one (a slow encoder still has its lookahead to encode then), is stopped and reported: the
    card's encoder was seen spinning forever after a few frames, with the machine under load.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    review = ['-vf', 'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p',
              '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-movflags', '+faststart',
              '-video_track_timescale', str(fps.numerator)]
    if lossless:
        codec = ['-c:v', 'ffv1', '-level', '3', '-pix_fmt', 'rgb48le', '-threads', str(THREADS)]
    elif fast:
        codec = [*review, '-c:v', 'h264_nvenc', '-preset', 'p5', '-tune', 'hq', '-rc', 'constqp', '-qp', '16']
    else:
        codec = [*review, '-c:v', 'libx264', '-preset', 'slow', '-crf', '12', '-threads', str(THREADS)]
    process, due = None, [None]

    def watch() -> None:
        while process.poll() is None:
            if due[0] is not None and time.time() > due[0]:
                process.kill()
            time.sleep(min(5.0, STALL / 4))
    try:
        for frame in frames:
            if frame.dtype != torch.uint16:
                frame = to_u16(frame)
            if process is None:
                h, w = frame.shape[-2:]
                process = subprocess.Popen(
                    ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{w}x{h}',
                     '-r', f'{fps.numerator}/{fps.denominator}', '-i', '-', *codec, str(path)],
                    stdin=subprocess.PIPE,
                )
                threading.Thread(target=watch, daemon=True).start()
            data = frame.permute(1, 2, 0).contiguous().cpu().numpy().astype('<u2').tobytes()
            due[0] = time.time() + STALL
            process.stdin.write(data)
            due[0] = None
        if process is None:
            raise ValueError('no frames to encode')
        due[0] = time.time() + FINISH
        process.stdin.close()
    except BrokenPipeError:
        pass
    if process.wait() != 0:
        raise RuntimeError(f'ffmpeg failed or stalled writing {path}')


def _git(*args: str) -> str:
    return subprocess.run(['git', '-C', str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def run_folder(shot: str, what: str, settings: dict | None = None, root: str | Path | None = None) -> Path:
    """Create and return `out/<NNN>-<date>-<time>-<shot>-<what>/`, with a `run.json` saying how it was made.

    The number is one more than the highest in `out/`, so the newest result is the highest number.
    """
    out = Path(root) if root else ROOT / 'out'
    out.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[:3]) for p in out.iterdir() if p.is_dir() and p.name[:3].isdigit()]
    folder = out / f'{max(numbers, default=0) + 1:03d}-{datetime.now():%Y%m%d-%H%M}-{shot}-{what}'
    folder.mkdir()
    (folder / 'run.json').write_text(json.dumps({
        'commit': _git('rev-parse', 'HEAD'),
        'dirty': _git('status', '--porcelain').splitlines(),
        'command': sys.argv,
        'settings': settings or {},
    }, indent=2) + '\n')
    return folder
