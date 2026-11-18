"""The command line: `python -m cadence convert | evaluate | all | synth`. See DESIGN.md, sections 4.4 and 4.5."""

import argparse
import json
import math
import queue
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator, NamedTuple

import cv2
import numpy as np
import torch
from torch import Tensor

from . import evaluate, geometry, io, render
from . import layers as layers_
from . import planes as planes_
from . import tracks as tracks_
from .model import Track

DIVIDER = 2
MODES = ('layers', 'planes', 'moved', 'repeat')
EDGE = 0.2
STRIP = 0.2
WHOLE = 0.01
Layers = Callable[..., list] | None


class Plan(NamedTuple):
    """The mode a shot is converted with, why (the first reason, then every mode that was ruled out), the made up
    scores of its output (`evaluate.made_up`), and those of every mode tried, without the per instant rows."""
    mode: str
    why: list[str]
    made: dict
    tried: dict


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


def _burn(image: Tensor, mark: Tensor) -> Tensor:
    return torch.where(mark == 2, 1.0, torch.where(mark == 1, 0.0, image))


def _drain(q: queue.Queue) -> Iterator[Tensor]:
    while (frame := q.get()) is not None:
        yield frame


@contextmanager
def _encoders(jobs: list[tuple], fps: Fraction) -> Iterator[Callable[[list[Tensor]], None]]:
    """One `io.encode` per (path, lossless) or (path, lossless, fast), each in its own thread; the yielded
    function sends one frame to each."""
    queues = [queue.Queue(2) for _ in jobs]
    with ThreadPoolExecutor(len(jobs)) as pool:
        running = [pool.submit(io.encode, _drain(q), path, fps, *how) for q, (path, *how) in zip(queues, jobs)]

        def put(k: int, frame: Tensor | None) -> None:
            while True:
                try:
                    return queues[k].put(frame, timeout=1)
                except queue.Full:
                    if running[k].done():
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


def renderer(mode: str, frames: Tensor, tracks: list[Track], split: Layers = None) -> Callable[..., Tensor]:
    """`at(t, n=None)`: the output of `mode` at time `t` (float, 3 x H x W) built from source frame `n`, by default
    `floor(t)` for 'repeat' (plain repetition) and `render.nearest(t)` otherwise. 'moved': the shot moved as one
    image by its moving track with the most support (as `render.single`). 'layers' and 'planes': the layers of
    `split` (`render.at`), or 'moved' when there are none."""
    lead = _lead(tracks)
    if mode == 'repeat' or lead is None:
        return lambda t, n=None: _image(frames[math.floor(t) if n is None else n])
    used, layers = (tracks, split) if mode in ('layers', 'planes') and split is not None else ([lead], None)
    count = len(frames)
    return lambda t, n=None: render.at(frames, used, render.nearest(t, count) if n is None else n, t, layers)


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
    """Per track, the share of the frame that provably follows it and not the leading track, measured on up to
    SAMPLE frames where the two move at least a pixel apart (1 for the leading track itself).

    A track's own support cannot say this: while a pan rests, everything "holds still" with it.
    """
    lead = _lead(tracks)
    if lead is None:
        return [0.0] * len(tracks)
    thr = evaluate.noise(frames, tracks)
    (h, w), count = lead.size, len(frames)
    corners = torch.tensor([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], dtype=torch.float64, device=lead.matrices.device)
    step = lambda track, n: track.matrices[n + 1] @ torch.linalg.inv(track.matrices[n])
    out = []
    for other in tracks:
        if other is lead:
            out.append(1.0)
            continue
        apart = [n for n in range(1, count - 1) if (geometry.apply(step(lead, n), corners)
                                                     - geometry.apply(step(other, n), corners)).norm(dim=-1).max() >= 1]
        picks = apart[::max(1, len(apart) // evaluate.SAMPLE)][:evaluate.SAMPLE]
        seen = [float(layers_.evidence(frames, lead, n, thr, other).front.float().mean()) for n in picks]
        out.append(sum(seen) / len(seen) if seen else 0.0)
    return out


def _apart(frames: Tensor, tracks: list[Track]) -> tuple[float, str]:
    """The largest share of the frame that follows something other than the leading track, and what it does."""
    lead = _lead(tracks)
    found = [(share, t) for share, t in zip(shares(frames, tracks), tracks) if t is not lead]
    if not found:
        return 0.0, 'holds still'
    share, other = max(found, key=lambda x: x[0])
    return share, 'moves on a track of its own' if render.moves(other) else 'holds still'


def _split(frames: Tensor, tracks: list[Track], mode: str) -> Layers:
    """The shot's layers when they may be used: asked for, or 'auto' with enough of the frame off the leading track."""
    wanted = mode == 'layers' or (mode == 'auto' and _apart(frames, tracks)[0] >= evaluate.IDENTITY)
    return layers_.split(frames, tracks) if wanted and _lead(tracks) is not None else None


def _planes(frames: Tensor, tracks: list[Track], mode: str) -> Layers:
    """The shot's layers as rigid paintings (`cadence.planes`) when they may be used: asked for, or 'auto' with at
    least two moving tracks that each carry `evaluate.IDENTITY` of the frame (`shares`). Tracks that never move are left out:
    what holds still on such a shot (falling snow) stays in the picture as residual."""
    moving = [i for i, t in enumerate(tracks) if render.moves(t)]
    carried = shares(frames, tracks) if mode == 'auto' else []
    carrying = [i for i in moving if mode == 'auto' and carried[i] >= evaluate.IDENTITY]
    if not (mode == 'planes' and len(moving) >= 2) and not (mode == 'auto' and len(carrying) >= 2):
        return None
    used = moving if mode == 'planes' else carrying
    planes = planes_.solve(frames, [tracks[i] for i in used])
    own = planes_.layers(frames, [tracks[i] for i in used], planes)
    return lambda n, without=frozenset(): [layer._replace(track=used[layer.track]) for layer in own(n)]


def layered(frames: Tensor, tracks: list[Track], mode: str) -> tuple[Layers, str | None]:
    """The shot's layers and the mode that makes them: 'layers' (a backdrop under a front), else 'planes' (several
    rigid paintings), else none."""
    split = None if mode == 'planes' else _split(frames, tracks, mode)
    if split is not None:
        return split, 'layers'
    planes = _planes(frames, tracks, mode)
    return planes, None if planes is None else 'planes'


def _order(frames: Tensor, tracks: list[Track], split: Layers, mode: str, kind: str = 'layers') -> tuple[list[str], str]:
    if _lead(tracks) is None:
        return ['repeat'], 'no moving track was found'
    share, does = _apart(frames, tracks) if mode == 'auto' else (0.0, '')
    if mode in ('layers', 'planes') and split is None:
        return ['moved'], f'{mode} were asked for but do not apply to this shot'
    if mode != 'auto':
        return [mode], f'{mode} was asked for'
    if share < evaluate.IDENTITY:
        return ['moved', 'repeat'], f'{share:.2%} of the frame {does}, under {evaluate.IDENTITY:.1%}: one moving image'
    if split is None:
        return ['repeat'], f'{share:.2%} of the frame {does} and the layers do not apply to this shot'
    return [kind, 'repeat'], f'{share:.2%} of the frame {does} over one moving track'


def problem(made: dict) -> str | None:
    """Why a mode's made up shares rule it out (over EDGE in the edge band or STRIP in the strip, or WHOLE of the
    frame when there are no classes), or None."""
    shares = made.get('classes')
    if shares is None:
        return f'made up {made["made up"]:.2%} of the frame, over {WHOLE:.1%}' if made['made up'] > WHOLE else None
    over = [f'{name} {shares[name]:.2%} over {bound:.1%}' for name, bound in (('edge', EDGE), ('strip', STRIP))
            if shares[name] > bound]
    return 'made up ' + ', '.join(over) if over else None


def choose(frames: Tensor, tracks: list[Track], split: Layers, mode: str = 'auto', fps: Fraction = io.FPS_OUT,
           sink: Callable | None = None, kind: str = 'layers') -> Plan:
    """The mode to convert with. 'auto' starts at 'layers' when at least `evaluate.IDENTITY` of the frame holds still
    or moves on a second track and `split` applies, at 'moved' when the whole frame is one moving image, else at
    'repeat', and falls back to 'repeat' while `problem` rules one out. A shot in which something follows another
    track is never moved as one image: that would drag it. An asked mode is kept whatever it makes up.

    `split` and `kind` come from `layered`. `sink(mode)`, when given, is a context manager whose value
    `feed(t, image)` sees every output of an attempt as it is scored and returns the image, so a caller can write
    the attempt while it is judged.
    """
    order, reason = _order(frames, tracks, split, mode, kind)
    classes = evaluate.layer_classes(len(frames), tracks, split) if split is not None and kind == 'layers' else None
    why, tried = [reason], {}
    for m in order:
        draw = renderer(m, frames, tracks, split)
        with sink(m) if sink else nullcontext() as feed:
            at = draw if feed is None else (lambda t: feed(t, draw(t)))
            made = evaluate.made_up(frames, tracks, at, classes, fps)
        tried[m] = {k: v for k, v in made.items() if k != 'frames'}
        wrong = problem(made) if mode == 'auto' and m != 'repeat' else None
        if wrong is None:
            return Plan(m, why, made, tried)
        why.append(f'{m} ruled out: {wrong}')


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
            count: int | None = None) -> tuple[dict, Path]:
    """Convert a shot folder in the mode `choose` picks. Writes into a new run folder `<shot>-<rate>.mp4`, a
    lossless `.mkv`, `<shot>-<rate>-side-by-side.mp4` (plain repetition left, the conversion right, each labelled),
    tracks.json and summary.json (mode, why, the share of output pixels that moved, the scores). Returns the
    summary and the folder."""
    frames = io.load_shot(shot, _device(), first, count)
    name = Path(shot).name
    tracks = tracks_.estimate(frames)
    split, kind = layered(frames, tracks, mode)
    folder = io.run_folder(name, what, {'fps': str(fps), 'mode': mode, 'first': first, 'count': len(frames)})
    stem, size = f'{name}-{rate(fps)}', tuple(frames.shape[-2:])
    left = caption(f'{name} | plain repetition | {rate(fps)} fps', size).to(frames.device)

    @contextmanager
    def sink(m: str):
        right = caption(f'{name} | {m} | {rate(fps)} fps', size).to(frames.device)
        bar = torch.ones(3, size[0], DIVIDER, device=frames.device)
        jobs = [(folder / f'{stem}.mp4', False), (folder / f'{stem}.mkv', True),
                (folder / f'{stem}-side-by-side.mp4', False, True)]
        with _encoders(jobs, fps) as send:
            def feed(t: float, image: Tensor) -> Tensor:
                both = torch.cat([_burn(_image(frames[math.floor(t)]), left), bar, _burn(image, right)], -1)
                out = io.to_u16(image)
                send([out, out, io.to_u16(both)])
                return image
            yield feed

    plan = choose(frames, tracks, split, mode, fps, sink, kind or 'layers')
    scores = {'made up': plan.made}
    if plan.mode == 'layers':
        scores['flips'] = evaluate.flips(frames, tracks, split)
    summary = {'shot': name, 'frames': len(frames), 'fps': str(fps), 'mode': plan.mode, 'why': plan.why,
               'converted': plan.mode != 'repeat', 'moved': plan.made['moved'],
               'holds still': evaluate.still_share(tracks), 'tried': plan.tried, 'scores': scores}
    (folder / 'tracks.json').write_text(json.dumps(tracks_json(tracks), indent=1) + '\n')
    (folder / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return summary, folder


def scores(frames: Tensor, tracks: list[Track], mode: str = 'auto', fps: Fraction = io.FPS_OUT,
           estimate: Callable[[Tensor], list[Track]] | None = None) -> dict:
    """Every score of the mode `choose` picks, each next to its control: made up shares, flips (layers), held pairs
    (causal; for layers also the upper bound; plain repetition), the identity check and the dropped frame holdout
    with plain repetition. `estimate` (`tracks.estimate` by default) is called once more, on the even frames. A
    dropped frame is rendered from the even frame before it, the one its judged pixels are read from."""
    split, kind = layered(frames, tracks, mode)
    plan = choose(frames, tracks, split, mode, fps, kind=kind or 'layers')
    out = {'mode': plan.mode, 'why': plan.why, 'tried': plan.tried, 'made up': plan.made}
    known = {len(frames): tracks}
    made = {}

    def once(f: Tensor) -> list[Track]:
        if len(f) not in known:
            known[len(f)] = (estimate or tracks_.estimate)(f)
        return known[len(f)]

    def even_at(f: Tensor, tr: list[Track], t: float) -> Tensor:
        if len(f) not in made:
            made[len(f)] = renderer(plan.mode, f, tr, layered(f, tr, plan.mode)[0])
        return made[len(f)](t, math.floor(t))

    if plan.mode == 'layers':
        out['flips'] = evaluate.flips(frames, tracks, split)
        out['held pairs, upper bound'] = evaluate.held_pairs(frames, tracks, predictor('layers', tracks, split))
    out['identity'] = evaluate.identity(frames, tracks, renderer(plan.mode, frames, tracks, split))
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
    if 'made up' in results:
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
    e = commands.add_parser('evaluate', help='every score of the chosen mode on a shot folder')
    e.add_argument('shot')
    e.add_argument('--fps', default=str(io.FPS_OUT))
    e.add_argument('--mode', default='auto', choices=('auto', *MODES))
    a = commands.add_parser('all', help='convert every shot folder under work/shots')
    a.add_argument('--fps', default=str(io.FPS_OUT))
    s = commands.add_parser('synth', help='score the converter on a synthetic shot against its truth')
    s.add_argument('scene')
    s.add_argument('--size', default='270x480')
    s.add_argument('--frames', type=int, default=24)
    args = parser.parse_args(argv)

    if args.command == 'convert':
        summary, folder = convert(args.shot, Fraction(args.fps), args.what, args.mode, args.first, args.count)
        print(line(summary))
        print(folder)
    elif args.command == 'evaluate':
        frames = io.load_shot(args.shot, _device())
        results = scores(frames, tracks_.estimate(frames), args.mode, Fraction(args.fps))
        _report(io.run_folder(Path(args.shot).name, 'evaluate', {'mode': args.mode, 'fps': args.fps}), results)
    elif args.command == 'all':
        lines = []
        for shot in sorted(p for p in (io.ROOT / 'work' / 'shots').iterdir() if p.is_dir() and not p.is_symlink()):
            try:
                summary, folder = convert(shot, Fraction(args.fps), 'all')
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
