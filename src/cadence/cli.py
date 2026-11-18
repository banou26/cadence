"""The command line: `python -m cadence convert | evaluate | synth`. See DESIGN.md, sections 4.4 and 4.5."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Iterator

import torch
from torch import Tensor

from . import evaluate, io, render
from . import tracks as tracks_
from .model import Track

DIVIDER = 2


def _device() -> str:
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def tracks_json(tracks: list[Track]) -> list[dict]:
    """Per track: its model, support, runs of equal matrices and the matrices, as plain JSON data."""
    return [{'model': t.model, 'support': t.support, 'runs': tracks_.runs(t), 'matrices': t.matrices.cpu().tolist()}
            for t in tracks]


def repeat(frames: Tensor, fps_out: Fraction = io.FPS_OUT) -> Iterator[Tensor]:
    """Plain frame repetition at `fps_out`: source frame `floor(t)` at every output time, as `uint16`."""
    for t in render.times(len(frames), io.FPS_IN, fps_out):
        frame = frames[math.floor(t)]
        yield frame if frame.dtype == torch.uint16 else io.to_u16(frame)


def side_by_side(left: Iterable[Tensor], right: Iterable[Tensor]) -> Iterator[Tensor]:
    """Two streams of frames joined left to right with a thin white divider."""
    for a, b in zip(left, right, strict=True):
        bar = torch.full((3, a.shape[-2], DIVIDER), 65535, dtype=a.dtype, device=a.device)
        yield torch.cat([a, bar, b], -1)


def write(folder: Path, frames: Tensor, tracks: list[Track], fps: Fraction = io.FPS_OUT) -> None:
    """Into `folder`: converted.mp4, converted.mkv (lossless), side-by-side.mp4 (left converted, right plain
    repetition, same output rate) and tracks.json."""
    io.encode(render.convert(frames, tracks, fps_out=fps), folder / 'converted.mp4', fps)
    io.encode(render.convert(frames, tracks, fps_out=fps), folder / 'converted.mkv', fps, lossless=True)
    io.encode(side_by_side(render.convert(frames, tracks, fps_out=fps), repeat(frames, fps)),
              folder / 'side-by-side.mp4', fps)
    (folder / 'tracks.json').write_text(json.dumps(tracks_json(tracks), indent=1) + '\n')


def scores(frames: Tensor, tracks: list[Track], estimate: Callable[[Tensor], list[Track]]) -> dict:
    """The held pair score, the dropped frame holdout (each with plain repetition as its control) and the identity
    check of the converter without layers. `estimate` is called once per frame count."""
    known = {len(frames): tracks}

    def once(f: Tensor) -> list[Track]:
        if len(f) not in known:
            known[len(f)] = estimate(f)
        return known[len(f)]

    def at(f: Tensor, tr: list[Track], t: float) -> Tensor:
        return render.at(f, tr, math.floor(t), t)

    def held(f: Tensor, tr: list[Track], t: float) -> Tensor:
        return f[math.floor(t)]

    return {
        'held pairs': evaluate.held_pairs(frames, tracks, lambda n: render.at(frames[:n + 1], tracks, n, n + 1)),
        'held pairs, repetition': evaluate.held_pairs(frames, tracks, lambda n: frames[n]),
        'dropped frames': evaluate.dropped(frames, once, at),
        'dropped frames, repetition': evaluate.dropped(frames, once, held),
        'identity': evaluate.identity(frames, tracks),
    }


def synth_scores(shot, tracks: list[Track] | None = None) -> dict:
    """A synthetic shot's outputs against its truth: rendered from the true tracks and layers (the renderer alone),
    from the true tracks without layers, by the converter from estimated `tracks` when given, and plain repetition
    as the control."""
    layers = shot.layers.__getitem__
    out = {
        'true layers': evaluate.against_truth(shot, render.convert(shot.clean, shot.tracks, layers)),
        'true tracks, no layers': evaluate.against_truth(shot, render.convert(shot.clean, shot.tracks)),
        'repetition': evaluate.against_truth(shot, repeat(shot.clean)),
    }
    if tracks is not None:
        out['converter'] = evaluate.against_truth(shot, render.convert(shot.frames, tracks))
    return out


def table(results: dict) -> str:
    """A short table of scores: judged share, pixels over 4, 12 and 24 codes as a share of the judged pixels, the
    mean difference in codes and the PSNR."""
    lines = [f'{"":28}{"judged":>8}{"over4":>8}{"over12":>8}{"over24":>8}{"mean":>7}{"psnr":>7}']
    for name, s in results.items():
        t = s['total']
        share = [100 * t[f'over{c}'] / max(t['pixels'], 1) for c in evaluate.CODES]
        judged = f'{100 * s["judged"]:7.1f}%' if 'judged' in s else f'{"":8}'
        lines.append(f'{name:28}{judged}' + ''.join(f'{x:7.2f}%' for x in share) + f'{t["mean"]:7.2f}{t["psnr"]:7.1f}')
    return '\n'.join(lines)


def _report(folder: Path, results: dict) -> None:
    (folder / 'scores.json').write_text(json.dumps(results, indent=1) + '\n')
    print(table(results))
    print(folder)


def main(argv: list[str] | None = None) -> None:
    """Parse `argv` and run one command."""
    parser = argparse.ArgumentParser(prog='cadence')
    commands = parser.add_subparsers(dest='command', required=True)
    c = commands.add_parser('convert', help='convert a shot folder of frames to 60 fps')
    c.add_argument('shot')
    c.add_argument('--fps', default=str(io.FPS_OUT))
    c.add_argument('--what', default='convert')
    c.add_argument('--first', type=int, default=0)
    c.add_argument('--count', type=int)
    e = commands.add_parser('evaluate', help='score the converter on a shot folder')
    e.add_argument('shot')
    s = commands.add_parser('synth', help='convert a synthetic shot and score it against its truth')
    s.add_argument('scene')
    s.add_argument('--size', default='270x480')
    s.add_argument('--frames', type=int, default=24)
    args = parser.parse_args(argv)

    if args.command == 'convert':
        frames = io.load_shot(args.shot, _device(), args.first, args.count)
        fps = Fraction(args.fps)
        tracks = tracks_.estimate(frames)
        folder = io.run_folder(Path(args.shot).name, args.what, {'fps': str(fps), 'first': args.first,
                                                                  'count': len(frames)})
        write(folder, frames, tracks, fps)
        print(folder)
    elif args.command == 'evaluate':
        frames = io.load_shot(args.shot, _device())
        results = scores(frames, tracks_.estimate(frames), tracks_.estimate)
        _report(io.run_folder(Path(args.shot).name, 'evaluate'), results)
    else:
        from . import synth
        h, w = (int(x) for x in args.size.split('x'))
        shot = synth.make(args.scene, (h, w), args.frames, 0, _device())
        tracks = tracks_.estimate(shot.frames)
        folder = io.run_folder(f'synth-{args.scene}', 'synth', {'size': [h, w], 'frames': args.frames})
        write(folder, shot.frames, tracks)
        _report(folder, synth_scores(shot, tracks))
