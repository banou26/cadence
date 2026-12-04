"""The reference's side of the tab's own analysis (analysis1 spec 7, "what the tool writes"), from a snapshot of ONE commit
of the reference (never the working tree), on the card, through ../run under the memory cap. Nothing it writes goes in
git but the small constants file.

  analysis.py cuts <snapshot src> <commit> <out dir> <set> <video> <first>:<count> [<first>:<count> ...]
  analysis.py scan <run folder> <out dir> <name>
  analysis.py constants <snapshot src> <commit> <out json>
  analysis.py rejudge <snapshot src> <commit> <out dir> <name>
  analysis.py sheet <snapshot src> <video> <out jpg> <frame>[:<label>] [...]

cuts: for each range, episode.cuts run on the range alone as episode.shots runs it (episode.decode, the card), every
small frame as `_small` made it (uint16, 3 x 270 x 480, `small.u16`), every frame's luma as `_luma` made it (float32, 135
x 240, `luma.f32`), the surface of every consecutive pair's phase correlation (`surface.f32`, pair n - 1, n at n - 1),
the block scores of every consecutive pair's offered shifts (`scores.f32`), every pair's `Pair` with, for a consecutive
pair, its peaks, offered shifts and the `offset` of its scores (`pairs.jsonl`), every frame's textured blocks
(`frames.jsonl`), and every call the host's rules made of a measurement, with its frames and its answer (`calls.jsonl`:
_judge, _alone, _motion, _share, _layout, _cells, _overlay): what a port of the host's rules is replayed against. Three
whole frames a range (`full-<n>.u16`) and, for four frames, `_two` and the four `_zoomed` maps (`units/`). Into
<out dir>/cuts/<set>-<first>/.

scan: a whole run's scan.npz as it is, made readable: every pair's numbers (`pairs.json`, NaN as null), each frame's rich
share, the frames whose luma it kept and that luma (half precision, `lumas.f16`), and the run's cut list. Into
<out dir>/cuts/scan-<name>/.

constants: the snapshot's constants of the cut scan by name, the arrays its arithmetic takes from torch on the card (the
luma weights, the Hann windows, the zoom grids) and cases of CPython's set order (`_overlay` takes the first of a set's
maxima), for web/tests/golden/cuts-constants.json.

rejudge: every pair of a scan (made by `scan` above) that the detector called and whose two frames' lumas the run kept,
judged again by the reference itself on those half precision lumas (`_judge` against the frame it was judged
against, `_motion`): what a port fed the same lumas must give (`rejudged.json` beside the scan).

sheet: for each frame named, the four frames n - 2 .. n + 1 of the reference's own decode side by side, each labelled with
its number (and the label given), one row a frame: what a cut that differs is looked at with.

Masks are written as hex of their bits, row major over the 16 x 30 block grid, bit i in byte i >> 3 at bit i & 7.
"""
import json
import math
import random
import sys
import weakref
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NAMES = ['SMALL', 'BLOCK', 'PEAKS', 'TOP', 'FAR', 'FLAT', 'MATCH', 'CUT', 'TELLS', 'AROUND', 'ZOOMS', 'TWO', 'GOES', 'BEFORE',
         'REACH', 'MOVES', 'CELLS', 'CODES', 'LAID', 'TRAIL', 'STEADY', 'HITS', 'COVER', 'HOLD', 'CALM', 'STAYS', 'LUMA']


def load(src: str):
    sys.path.insert(0, src)
    import cadence
    from cadence import episode
    assert cadence.__file__.startswith(src), cadence.__file__
    return episode


def hexmask(t) -> str:
    bits = t.flatten().to('cpu').numpy().astype(np.uint8)
    return np.packbits(bits, bitorder='little').tobytes().hex()


def num(v):
    if v is None:
        return None
    if isinstance(v, tuple):
        return [num(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def pairdict(p) -> dict:
    return {k: num(v) for k, v in p._asdict().items()}


def peaks_and_surface(ep, a, b):
    """episode._peaks (41e39a5: the peaks and their tops), line for line, with its surface: the copy is held to the
    original's answer on every call."""
    h, w = a.shape
    win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
    fa, fb = torch.fft.rfft2((a - a.mean()) * win), torch.fft.rfft2((b - b.mean()) * win)
    cross = fb * fa.conj()
    r = torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w))
    top = r == F.max_pool2d(r[None, None], 5, 1, 2)[0, 0]
    at = torch.where(top, r, -1.0).flatten().topk(ep.PEAKS).indices
    d = torch.arange(-2, 3, device=a.device)
    near = r[((at // w)[:, None, None] + d[:, None]) % h, ((at % w)[:, None, None] + d) % w] >= ep.TOP * r.flatten()[at, None, None]
    peaks, tops = [], []
    for i, block in zip(at.tolist(), near.tolist()):
        dy, dx = (i // w + h // 2) % h - h // 2, (i % w + w // 2) % w - w // 2
        if max(abs(dy), abs(dx)) <= ep.FAR:
            peaks.append((dy, dx))
            tops += [(dy + u - 2, dx + v - 2) for u, row in enumerate(block) for v, on in enumerate(row) if on]
    return (peaks, tops), r


def cuts(src: str, commit: str, out: str, name: str, video: str, ranges: list[str]) -> None:
    ep = load(src)
    orig = {k: getattr(ep, k) for k in ('_small', '_luma', '_judge', '_alone', '_motion', '_share', '_layout', '_cells',
                                        '_overlay', '_peaks', '_scores')}
    for spec in ranges:
        first, count = (int(x) for x in spec.split(':'))
        folder = Path(out) / 'cuts' / f'{name}-{first}'
        (folder / 'units').mkdir(parents=True, exist_ok=True)
        files = {k: open(folder / f'{k}', 'wb') for k in ('small.u16', 'luma.f32', 'surface.f32', 'scores.f32')}
        calls = open(folder / 'calls.jsonl', 'w')
        state = {'n': -1, 'scored': -1, 'peaked': -1, 'scores': 0}
        ids: dict[int, tuple[int, weakref.ref]] = {}
        index: dict[int, dict] = {}
        units = {0, count // 3, 2 * count // 3, count - 1}
        fulls = {0, count // 2, count - 1}

        def keep(t, n):
            ids[id(t)] = (n, weakref.ref(t))

        def idx(t):
            v = ids.get(id(t))
            return v[0] if v is not None and v[1]() is t else None

        def log(fn, **kw):
            calls.write(json.dumps({'fn': fn, 'n': state['n'], **kw}) + '\n')

        def small(frame):
            s = orig['_small'](frame)
            state['n'] += 1
            n = state['n']
            keep(s, n)
            files['small.u16'].write(s.cpu().numpy().astype(np.uint16).tobytes())
            if n in fulls:
                (folder / f'full-{n}.u16').write_bytes(frame.cpu().numpy().astype(np.uint16).tobytes())
            return s

        def luma(s):
            y = orig['_luma'](s)
            n = state['n']
            keep(y, n)
            files['luma.f32'].write(y.float().cpu().numpy().astype(np.float32).tobytes())
            index[n] = {'n': n, 'own': hexmask(ep._textured(y))}
            if n in units:
                (folder / 'units' / f'two-{n}.f32').write_bytes(ep._two(y).cpu().numpy().astype(np.float32).tobytes())
                for j, scale in enumerate(ep.ZOOMS):
                    (folder / 'units' / f'zoomed-{n}-{j}.f32').write_bytes(ep._zoomed(y, scale).cpu().numpy().astype(np.float32).tobytes())
            return y

        def peaks(a, b):
            got = orig['_peaks'](a, b)
            n = state['n']
            if idx(a) == n - 1 and idx(b) == n and state['peaked'] < n:
                mine, r = peaks_and_surface(ep, a, b)
                assert mine == got, (n, mine, got)
                state['peaked'] = n
                index.setdefault(n, {})['peaks'] = [list(q) for q in got[0]]
                index.setdefault(n, {})['tops'] = [list(q) for q in got[1]]
                files['surface.f32'].write(r.cpu().numpy().astype(np.float32).tobytes())
            return got

        def scores(ya, yb, offered):
            s = orig['_scores'](ya, yb, offered)
            n = state['n']
            if idx(ya) == n - 1 and idx(yb) == n and state['scored'] < n:
                state['scored'] = n
                index.setdefault(n, {})['offered'] = [list(o) for o in offered]
                index[n]['offset'] = state['scores']
                files['scores.f32'].write(s.cpu().numpy().astype(np.float32).tobytes())
                state['scores'] += s.numel()
            return s

        def judge(ya, yb, back=1):
            pair, step = orig['_judge'](ya, yb, back)
            log('judge', a=idx(ya), b=idx(yb), back=back, pair=pairdict(pair),
                step=[num(step[0]), None if step[1] is None else hexmask(step[1]), hexmask(step[2]), hexmask(step[3])])
            return pair, step

        def alone(ya, yb, scene=True):
            got = orig['_alone'](ya, yb, scene)
            log('alone', a=idx(ya), b=idx(yb), scene=None if scene is True else hexmask(scene), value=got)
            return got

        def motion(ya, yb):
            got = orig['_motion'](ya, yb)
            log('motion', a=idx(ya), b=idx(yb), x=got[0], motion=num(got[1]))
            return got

        def share(yc, yd, m):
            got = orig['_share'](yc, yd, m)
            log('share', a=idx(yc), b=idx(yd), motion=num(m), value=got)
            return got

        def layout(a, b):
            got = orig['_layout'](a, b)
            log('layout', a=idx(a), b=idx(b), value=got)
            return got

        def cells(s, scene):
            c, w = orig['_cells'](s, scene)
            log('cells', a=idx(s), scene=hexmask(scene), colours=c.flatten().cpu().tolist(), weights=hexmask(w))
            return c, w

        def overlay(trail):
            got = orig['_overlay'](trail)
            # the candidates in the order CPython's set iterates them, and their counts: what `max` walked
            near = lambda p, q: p is not None and max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= 1
            order = list({s[0] for s in trail if s[0] is not None})
            log('overlay', shifts=[num(s[0]) for s in trail], order=[list(q) for q in order],
                counts=[sum(near(s[0], q) for s in trail) for q in order], mask=None if got is None else hexmask(got))
            return got

        for k, f in (('_small', small), ('_luma', luma), ('_peaks', peaks), ('_scores', scores), ('_judge', judge),
                     ('_alone', alone), ('_motion', motion), ('_share', share), ('_layout', layout), ('_cells', cells),
                     ('_overlay', overlay)):
            setattr(ep, k, f)
        source = ep.probe(video, 0, 1e6)._replace(first=first, count=count)
        found = ep.Scan([], [], [], [], {})
        seen = 0
        for _frame, _cut in ep.cuts(ep.decode(source, None), found, 'cuda'):
            seen += 1
        for k, f in orig.items():
            setattr(ep, k, f)
        assert seen == count, (seen, count)
        with open(folder / 'pairs.jsonl', 'w') as p:
            for n, pair in enumerate(found.pairs, 1):
                p.write(json.dumps({'n': n, **pairdict(pair), **{k: v for k, v in index.get(n, {}).items() if k in ('offered', 'offset', 'peaks', 'tops')}}) + '\n')
        with open(folder / 'frames.jsonl', 'w') as fr:
            for n in range(count):
                fr.write(json.dumps({'n': n, 'rich': found.rich[n], 'own': index[n]['own']}) + '\n')
        for f in files.values():
            f.close()
        calls.close()
        meta = {'video': video, 'first': first, 'count': count, 'commit': commit, 'cuts': found.cuts,
                'fulls': sorted(fulls), 'units': sorted(units), 'torch': torch.__version__, 'python': sys.version}
        (folder / 'range.json').write_text(json.dumps(meta, indent=1) + '\n')
        print(f'{name}-{first}: {count} frames, {len(found.cuts)} cuts', flush=True)


def scan(run: str, out: str, name: str) -> None:
    folder = Path(out) / 'cuts' / f'scan-{name}'
    folder.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(run) / 'scan.npz')
    shots = json.loads((Path(run) / 'shots.json').read_text())
    rows = [[None if math.isnan(v) else float(v) for v in row] for row in z['pairs'].tolist()]
    bounds = {k: float(z[k]) for k in ('TELLS', 'CUT', 'GOES', 'BEFORE', 'LAID', 'CALM', 'STAYS')}
    (folder / 'pairs.json').write_text(json.dumps({'columns': [str(c) for c in z['columns']], 'rows': rows,
                                                   'rich': z['rich'].tolist(), 'frames': z['frames'].tolist(),
                                                   'bounds': bounds, 'cuts': [c['frame'] for c in shots['cuts']],
                                                   'run': str(run)}) + '\n')
    (folder / 'lumas.f16').write_bytes(np.ascontiguousarray(z['lumas'], np.float16).tobytes())
    print(f'scan-{name}: {len(rows)} pairs, {len(z["frames"])} lumas', flush=True)


def constants(src: str, commit: str, out: str) -> None:
    ep = load(src)
    values = {k: getattr(ep, k) for k in NAMES}
    dev = 'cuda'
    weights = (torch.tensor(ep.LUMA, device=dev).view(3, 1, 1) / 65535).flatten().tolist()
    hann = {str(n): torch.hann_window(n, periodic=False, device=dev).tolist() for n in (135, 240)}
    grids = {}
    for scale in ep.ZOOMS:
        rows, cols = (torch.linspace(-1, 1, k, device=dev) * math.exp(scale) for k in (135, 240))
        grids[repr(scale)] = {'rows': rows.tolist(), 'cols': cols.tolist(), 'exp': float(np.float32(math.exp(scale)))}
    rng = random.Random(7)
    sets = []
    for _ in range(400):
        k = rng.randint(1, 12)
        span = rng.choice([2, 5, 40])
        items = [(rng.randint(-span, span), rng.randint(-span, span)) for _ in range(k)]
        sets.append({'items': [list(i) for i in items], 'order': [list(q) for q in {i for i in items}]})
    doc = {'commit': commit, 'python': sys.version, 'torch': torch.__version__, 'values': values,
           'flat2': float(np.float32(ep.FLAT ** 2)), 'match': float(np.float32(ep.MATCH)), 'weights': weights,
           'hann': hann, 'grids': grids, 'sets': sets}
    Path(out).write_text(json.dumps(doc) + '\n')
    print(f'constants of {commit}: {len(values)} values, {len(sets)} sets', flush=True)


def rejudge(src: str, commit: str, out: str, name: str) -> None:
    ep = load(src)
    folder = Path(out) / 'cuts' / f'scan-{name}'
    doc = json.loads((folder / 'pairs.json').read_text())
    col = {c: i for i, c in enumerate(doc['columns'])}
    lumas = np.frombuffer((folder / 'lumas.f16').read_bytes(), np.float16).reshape(-1, 135, 240)
    at = {f: i for i, f in enumerate(doc['frames'])}
    rows = []
    for n, r in enumerate(doc['rows'], 1):
        if r[col['x']] is None:
            continue
        back = int(r[col['back']])
        a = n - back
        if a not in at or n not in at:
            continue
        ya, yb = (torch.from_numpy(lumas[at[f]].astype(np.float32)).to('cuda') for f in (a, n))
        pair, _ = ep._judge(ya, yb, back)
        x, motion = ep._motion(ya, yb)
        rows.append({'n': n, 'back': back, 'tells': pair.tells, 'unexplained': pair.unexplained, 'led': pair.led,
                     'lead': num(pair.lead), 'x': x, 'motion': num(motion)})
    (folder / 'rejudged.json').write_text(json.dumps({'commit': commit, 'rows': rows}) + '\n')
    print(f'scan-{name}: {len(rows)} pairs judged again', flush=True)


def sheet(src: str, video: str, out: str, frames: list[str]) -> None:
    import cv2
    ep = load(src)
    rows = []
    for spec in frames:
        n, _, label = spec.partition(':')
        n = int(n)
        source = ep.probe(video, 0, 1e6)._replace(first=max(n - 2, 0), count=4)
        tiles = []
        for k, frame in enumerate(ep.decode(source, None)):
            im = (frame.float() * (255 / 65535)).round().clamp(0, 255).byte().permute(1, 2, 0).numpy()[..., ::-1]
            im = cv2.resize(np.ascontiguousarray(im), (480, 270), interpolation=cv2.INTER_AREA)
            text = f'{source.first + k}' + (f' {label}' if k == n - source.first and label else '')
            for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(im, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick)
            tiles.append(im)
        rows.append(np.concatenate(tiles + [np.zeros_like(tiles[0])] * (4 - len(tiles)), 1))
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'{out}: {len(rows)} rows', flush=True)


if __name__ == '__main__':
    command, *rest = sys.argv[1:]
    if command == 'cuts':
        cuts(rest[0], rest[1], rest[2], rest[3], rest[4], rest[5:])
    elif command == 'scan':
        scan(*rest)
    elif command == 'constants':
        constants(*rest)
    elif command == 'rejudge':
        rejudge(*rest)
    elif command == 'sheet':
        sheet(rest[0], rest[1], rest[2], rest[3:])
    else:
        raise SystemExit(__doc__)
