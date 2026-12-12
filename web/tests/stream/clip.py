"""A synthetic file for the installed player's live analysis and seek check."""

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from cadence import io

SHOTS = [(408, 0), (60, 6), (384, 0), (72, -8), (384, 0), (48, 4), (48, 0)]


def _frames() -> Iterator[bytes]:
    rng = np.random.default_rng(588)
    for count, step in SHOTS:
        image = np.zeros((1080, 3008), dtype=np.float32)
        for scale, contrast in [(4, 25), (16, 33), (32, 42)]:
            size = tuple((n + scale - 1) // scale for n in image.shape)
            blocks = rng.uniform(-contrast, contrast, size)
            image += blocks.repeat(scale, 0).repeat(scale, 1)[:1080, :3008]
        image[145:540, 890:1040] += 37
        image[664:682] -= 22
        near = np.roll(image, 1, 0) + np.roll(image, -1, 0) + np.roll(image, 1, 1) + np.roll(image, -1, 1)
        y = (123 + 0.5 * image + 0.125 * near).clip(16, 235).astype(np.uint8)
        uv = b''.join(bytes([int(v)]) * (540 * 960) for v in rng.integers(92, 154, 2))
        for n in range(count):
            x = 64 + (n if step >= 0 else count - 1 - n) * abs(step)
            yield y[:, x:x + 1920].tobytes() + uv


def _clip(root: Path | None) -> Path:
    folder = io.run_folder('live', 'player-clip', {'shots': SHOTS, 'fps': [24000, 1001]}, root=root)
    path = folder / 'live.mkv'
    command = [
        'ffmpeg', '-v', 'error', '-nostdin', '-f', 'rawvideo', '-s', '1920x1080', '-pix_fmt', 'yuv420p',
        '-framerate', '24000/1001', '-i', '-', '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-shortest',
        '-c:a', 'aac', '-c:v', 'libx264', '-crf', '15', '-threads', '4', '-preset', 'veryfast', '-g', '48',
        '-bf', '3', '-pix_fmt', 'yuv420p', '-color_range', 'tv', '-colorspace', 'bt709',
        '-color_primaries', 'bt709', '-color_trc', 'bt709', str(path),
    ]
    if not io._pipe(command, path, _frames()):
        raise io.EncoderError(f'Could not write {path}')
    return path.resolve()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    print(_clip(parser.parse_args().root))
