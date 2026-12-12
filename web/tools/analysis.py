"""The reference's side of the tab's own analysis (analysis1 spec 7, "what the tool writes"), from a snapshot of ONE commit
of the reference (never the working tree), on the card, through ../run under the memory cap. Nothing it writes goes in
git but the small constants file.

  analysis.py cuts <snapshot src> <commit> <out dir> <set> <video> <first>:<count> [<first>:<count> ...]
  analysis.py scan <run folder> <out dir> <name>
  analysis.py constants <snapshot src> <commit> <out json>
  analysis.py rejudge <snapshot src> <commit> <out dir> <name>
  analysis.py sheet <snapshot src> <video> <out jpg> <frame>[:<label>] [...]
  analysis.py link <snapshot src> <commit> <out dir> <run folder> [--survey] <shot>[:<first>-<last>] [...] | attempts
  analysis.py tracks <snapshot src> <commit> <out dir> <link golden dir> <run folder> <case name> [...]
  analysis.py spread <snapshot src> <commit> <out dir> <tracks golden dir> <case name> [...]
  analysis.py order <snapshot src> <commit> <out dir> <run folder> <shot>[:<first>-<last>] [...]
  analysis.py holds <snapshot src> <run folder> <how many shots with a call>
  analysis.py gate <snapshot src> <commit> <out dir> <run folder> [--subset <file>] [--red reason|cut] <shot>[:<first>-<last>] [...] | attempts
  analysis.py policy <snapshot src> <commit> <out dir> <run folder> [--name <name>] [policy flags] <shot>[:<first>-<last>] [...] | attempts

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

link (link1, slice 3): per shot of a run (by the run's number, its frames checked when given; `attempts`: every shot the
run gave a moved attempt), its luma made a frame at a time as tracks._levels makes it, tracks.candidates line for line,
then tracks._chains, _follow, _merge, _owned and _rigid as copies that record every number they read and decide, each
copy held to the original's answer. Into <out dir>/link/<run>-<first>/: `luma.f16` (every frame, full resolution),
`arrays.f32` (every decisive map and region, by offset in floats) and `case.json`: tau, stepped, the stride, strict, the
pairs' candidates (models, matrices in doubles, supports and their counts of 518,400 points, the decisive maps), the seeds
in order, every follow with every step (the expected motion, ones, the tolerances, each candidate's distance, the
candidate chosen, the region the vote read, the vote's four numbers with its seven sums and their counts of points in the
region, _speeds, the snap back's _explains, the state, the region kept), the chains kept and after the merge, every
_agree, every _carry (region in, matrix, region out), and each merged chain's support and _owned over its states with
its counts, and _rigid. With --survey, one line a shot of what the chains hold (no arrays) into <out dir>/survey-<run>.jsonl.

tracks (link2, slice 4): per golden shot of `link` (<link golden dir>/<run>-<first>: its candidates, its float16 luma),
the shot decoded again for its float32 luma (`_luma` frame by frame, held to the float16 luma and to `_luma` of a stack),
then tracks.estimate run UNCHANGED on those candidates with every function the tracks call wrapped (its inputs and
answer recorded in order: _measure, _refined, _holds, _judge, _vote, _search, _carry, _decisive, _misses, _redrawn,
_zoomed, _alike, _kept, _project, and the least squares of _solve) and the locals of _motions, _solve, _search, _redrawn,
_zoomed, _alike and estimate read as each returns. Into <out dir>/link/<case>/: `luma.f32` (every frame), `tracks.f32`
(every region and cell map, by offset in floats) and `tracks.json` (the events in order, the tracks returned, the run's
own record of the shot); `tracks-constants.json` beside.

spread (link3, slice 4): per golden shot of `tracks` (<tracks golden dir>/<case>: link1's case.json, link2's luma.f32 and
tracks.json), tracks.estimate run UNCHANGED (no tracer) four times on those candidates and that float32 luma, `_measure`'s
jobs chunked as the reference chunks them (4), as it does again, one job at a time (1) and in chunks of two (2): its own
spread when only the chunking changes (the chosen points of `_align` are a chunk's union). Into
<out dir>/link/<case>/spread.json: each arm's tracks (model, support, held frames), whether the first arm is the tool's
recorded tracks to the bit (the tracer changes nothing) and the second the first's (the same on two runs), and per track
the largest corner distance (the largest of the 8 corner coordinates, px) of arms 1 and 2 from arm 4: `spread`, the
largest, is what the tab's tracks are allowed beyond 0.05 px on a shot where it is over 0.01 (the lead's decision of
2026-12-05), and the same of a frame's step (`step spread`); null when the arms' tracks differ in count, model or held
frames. (wire2) Per track also the same a frame (`frames apart`) and a step (`each step apart`), the largest over arms 1
and 2; and every `_holds` of the first arm into holds.json (its pair, its region by offset into holds.f32, its matrix,
its answer): the tracks' held rule held to the reference on the card (the arms' tracks as they were: the tracer returns
the original's answer).

order (order1, slice 5): per shot of a run (by its number, its frames checked when given), its frames decoded as the run
decoded them (on the card, uint16), tracks.candidates and tracks.estimate run UNCHANGED, then cli._order with cli.shares
UNCHANGED twice: once plain, once with layers.noise and layers.evidence wrapped (each original called and its answer
returned; tau's eight pairs made again beside it and held to it, every sampled frame's evidence counted, its two
neighbours' parts made again by _pair and the lighting's cells held to _pair's): the plain and the traced order, reason
and shares must be equal (the tracer changes nothing), and the run's record must be met (the reach, every track's brief,
the reason). Into <out dir>/order/<run>-<first>/: `case.json` (the tracks' models, supports, speeds and which moves, the
lead, tau with its eight pairs (the step, whether a translation, the pixels inside, the count every 7th, the rank, the
30th percentile), each other track's frames apart and sampled, every sampled frame's evidence (its counts, the front's
mean, per neighbour the steps and counts and the lighting's cells), the shares, the share, whether it lies within 0.05%
of 0.5% (`near`: not held to a side), the order and its reason, the run's own record, the checks), `tracks.f64` (every
track's matrices, in order), `frames.u16` (the frames tau and the evidence read, `kept`, H x W x 3 each) and
`fronts.bits` (each sampled frame's front, by its `mask` offset, bit i of the row-major frame in byte i >> 3 at bit i & 7).

gate (rows1, slice 6 step 1): per moved attempt of a run (by its number, its frames checked when given; `attempts`: every
shot whose first reason ends `one moving image`), its frames decoded as the run decoded them and its tracks made again
(tracks.candidates and tracks.estimate UNCHANGED; it stops when their briefs are not the run's), then cli._attempt
UNCHANGED as 'auto' calls it for 'moved' (check on, one piece, the run's instants, no sink): its reason, with choose's
words around it, must be the run's `why` and its mode the run's (it stops otherwise), and a converted shot's `made up` and
`moved` the run's to the bit. While it runs, evaluate's _share, _patch, _follows, _holds, dragged and made_up are wrapped
(each original called and its answer returned, the wrappers taken off after each attempt): per output every mask it
judged (`bad`, `apart`, `repetition`, `ghost`, `stuck` as _share reads them; `carried`, `torn`, `bad`, `ghost`, `stuck`,
`border` as _patch reads them) as its count and the SHA-256 of the bool H x W as bytes, row major, with the window
maxima and the running (dragged, judged); per change of source frame each moving track's `_follows` masks (strict, may,
lone); each `_holds` mask; each `dragged` call's answer, made again with its tiles kept and held to it. When the stop
fired, evaluate.made_up is called again with no stop on the same frames, tracks and instants: the stopped rows must be
the unstopped rows up to the first that crosses a patch bound, to the bit, and the stopped outputs' masks the first of the
unstopped ones (it stops otherwise). --red makes one check fail on purpose (`reason`: the run's reason changed; `cut`:
the stopped rows one short). Into <out dir>/gate/<run>-<shot>/: `case.json` (the instants, tau, the tracks' briefs, the
lead, every row of made_up with every key, stopped and, when the stop fired, unstopped (floats also as float.hex under
`hex`), the scores of both, the stop row's index, the running (dragged, judged) after each row, problem's words, the
reason, choose's `why`, the run's record, the outputs' masks, `follows`, `holds`, `drags` and the checks), `tracks.f64`
(every track's matrices, in order) and `drag.f32` (every `dragged` call's tiles, 20 floats a tile, by `offset`); for a
shot named in the --subset file (by <run>-<shot>) also `frames.u16` (every frame, H x W x 3) and `masks.bits.gz` (for
about 30 outputs, `masks.outputs`, the masks `bad`, `ghost`, `apart`, `stuck`, `torn`, `carried`, bit i of the row-major frame in byte i >> 3 at bit i & 7, the
unstopped attempt's when the stop fired). `gate-constants.json` beside: the bounds and constants the rows are judged by.
A shot whose case.json is there already is passed over. At a reference with a policy (`cli.Policy`, 12 Dec 2026)
cli._attempt is asked under TODAY (main's gate to the bit), and the keys the policy adds to made_up's scores
(`POLICY_KEYS`: under TODAY `held`, always empty) are left out of the case, so the case is the one made before.

policy (land-ge, 12 Dec 2026; a reference with `cli.Policy` only): per moved attempt of a run (as `gate` picks them), the
shot decoded and its tracks made as `gate` makes them, then cli.choose UNCHANGED as the episode calls it ('auto', the
run's instants, episode.LONGEST) under the policy of the flags (`cli.policy_arguments`: no flag is DEFAULT, `--today`
TODAY; any other needs `--name`), with `levels` (every edge reading at every depth whatever the policy: it changes no
output and no verdict), every written output hashed. Into <out dir>/gate/<run>-<shot>/policy-<name>.json, beside
`case.json`: the policy (its name and every field), the instants, and
- `level-free`: the shot's noise `tau` (codes, as the seam reads it; None when no fill piece was read); every output's
  row as moved, shown or held (made_up's rows, a held one with its `why`; floats also as float.hex under `hex`), in
  time order (the rows are made_up's own, but their running `torn twice` and `carried lasting` count the outputs
  SHOWN under the policy that ran, and the rows stop where a check at `shot` stops the attempt: those two keys and
  where the rows end are that policy's, not level-free); per output
  between and at whole instants, its edge reading (`bare`: the bare block's most pixels in a 15 px square, their count,
  the block's depth, and the deepest bare pixel of the whole output, `deepest`; `pieces`: every fill piece's frame m,
  side 0 to 3 for left, right, top, bottom, start along the seam, depth, reading in px, None where it reads nothing,
  and mismatch at no shift in codes); and every change of source frame judged, [m, judged, taken back] (`changes`,
  where the policy holds an output for some check; None otherwise). These are the attempt the decision ends on: with
  `dragged` at 'skip' and the shot over the share taken back, the second attempt's.
- `decision`, THE REAL RUN's: the mode, choose's `why` (every reason line), each held output (its instant, whether
  that instant is whole, its words), whether the second attempt was made (`local`), whether the shot fell back and the
  fallback's words, every attempt's mode and output count, and per output of the attempt written (the last) its
  instant and the SHA-256 of its 16 bit picture as `frames.u16` lays a frame out (H x W x 3, little endian).
A shot whose policy-<name>.json is there already is passed over.

Masks are written as hex of their bits, row major over the 16 x 30 block grid, bit i in byte i >> 3 at bit i & 7.
"""
import contextlib
import gzip
import hashlib
import itertools
import json
import math
import random
import sys
import time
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


# link (link1, slice 3: the chains). The reference's tracks._chains, _follow, _merge, _owned and _rigid copied line for
# line with every number they read and decide recorded, each copy held to the original's answer (the chains after the
# merge, every state, pick and region to the bit; every vote, _explains and _owned value).

def m9(m) -> list[float]:
    return [float(v) for v in np.asarray(m, dtype=np.float64).reshape(-1)]


class Blobs:
    """float32 arrays appended to one file (none in a survey), each named by its offset in floats; a tensor stored once."""

    def __init__(self, path):
        self.f, self.at, self.ids, self.alive = (open(path, 'wb') if path else None), 0, {}, []

    @staticmethod
    def key(t):
        # a view (pairs[q].decisive[k] is a new tensor each time) is known by where its data lies
        return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype), t.device.type)

    def put(self, t) -> int:
        if self.key(t) in self.ids:
            return self.ids[self.key(t)]
        x = t.detach().to('cpu', torch.float32).contiguous().numpy()
        at = self.at
        if self.f:
            self.f.write(x.astype('<f4').tobytes())
        self.at += x.size
        self.ids[self.key(t)] = at
        self.alive.append(t)
        if t.dim() == 3:
            # its slices too, each a region of its own
            for k in range(t.shape[0]):
                self.ids[self.key(t[k])] = at + k * t.shape[1] * t.shape[2]
        return at


def link_recorder(T, blobs: Blobs, parts: bool):
    """What the copies call in place of _vote, _explains, _carry and _owned: the original's answer, recorded with its
    inputs, and (`parts`) the sums and counts it is made of, made again here and held to it."""
    rec = {'carries': []}

    def vote(a, b, region, m, tau, base=None):
        got = T._vote(a, b, region, m, tau, base)
        out = {'region': blobs.put(region), 'm': m9(m), 'base': None if base is None else m9(base), 'vote': got}
        if parts:
            r, shown, valid = T._readings(a, b, torch.stack([torch.eye(3, dtype=torch.float64) if base is None else base, m]))
            weight = T._spread_cells(T._card(region, a.device), r.shape[-2:], T.CELL)
            told = weight * T._told(shown[0, 3] - shown[1, 3], tau) * valid[1] * valid[0]
            e = ((r <= tau) & valid).float()
            either, x = told * torch.maximum(e[0], e[1]), a[0, 0, ::2, ::2].float()
            closer = ((x - shown[0, 2]).abs() <= (x - shown[1, 2]).abs()).float()
            terms = [told, told * e[0], told * e[1], either * closer, either,
                     weight * valid[1] * (shown[1, 1] - shown[1, 0] > 2 * tau), weight]
            sums = torch.stack([t.sum() for t in terms]).tolist()
            t_, b_, o_, n_, ei_, s_, ar_ = sums
            again = [b_ / max(t_, 1e-9), o_ / max(t_, 1e-9), n_ / ei_ if ei_ else 1.0, s_ / max(ar_, 1e-9)]
            assert again == got, (again, got)
            out |= {'sums': sums, 'counts': [int((t > 0).sum()) for t in terms]}
        return got, out

    def explains(lum, q, region, ms, tau):
        got = T._explains(lum, q, region, ms, tau)
        out = {'region': blobs.put(region), 'ms': [m9(m) for m in ms], 'values': got.tolist()}
        if parts:
            eye = torch.eye(3, dtype=torch.float64)[None]
            r, shown, valid = T._readings(lum[q:q + 1], lum[q + 1:q + 2], torch.cat([eye, ms]))
            told = T._spread_cells(T._card(region, lum.device), r.shape[-2:], T.CELL) * T._told(shown[:1, 3] - shown[1:, 3], tau)
            told = told * valid[1:] * valid[:1]
            hit = told * ((r[1:] <= tau) & valid[1:])
            assert torch.equal(hit.sum((1, 2)) / told.sum((1, 2)).clamp(min=1e-9), got)
            out |= {'sums': [told.sum((1, 2)).tolist(), hit.sum((1, 2)).tolist()],
                    'counts': [(told > 0).sum((1, 2)).tolist(), (hit > 0).sum((1, 2)).tolist()]}
        return got, out

    def carry(region, m, enter=0.0):
        got = T._carry(region, m, enter)
        rec['carries'].append({'in': blobs.put(region), 'm': m9(m), 'out': blobs.put(got)})
        return got

    def owned(lum, pairs, chain, q, others, tau, size):
        got = T._owned(lum, pairs, chain, q, others, tau, size)
        state = chain.states[q]
        own = pairs[q].matrices[chain.picks[q]] if state == T.MOVE else T._motion(
            T._fit({p: T._shift(pairs[p].matrices[k], size) for p, k in chain.picks.items()}, q)[0], size)
        out = {'q': q, 'state': state, 'own': m9(own), 'others': [m9(o) for o in others], 'value': got}
        if parts:
            r, shown, valid = T._readings(lum[q:q + 1], lum[q + 1:q + 2], torch.stack([own, pairs[q].matrices[0]] + others))
            told = ((shown[0, 3] - shown[1, 3]).abs() > 2 * tau) & valid[0] & valid[1]
            e = (r <= tau) & valid
            mine, claimed = (e[1], e[2:].any(0)) if state == T.HOLD else (e[0], e[1:].any(0))
            num_, den_ = int((told & mine).sum()), int((told & (mine | ~claimed)).sum())
            # an integer tensor's true division: f32 operands, one rounding
            assert float(np.float32(num_) / np.float32(max(den_, 1))) == got, (num_, den_, got)
            out |= {'counts': [num_, den_]}
        return got, out

    return rec, vote, explains, carry, owned


def follow_traced(T, lum, pairs, p0, k0, used, tau, size, strict, R, gap=4, still=8):
    """tracks._follow line for line, every step recorded."""
    rec, vote_, explains_, carry, _ = R
    steps, ends = [], {}
    eye, moves = torch.eye(3, dtype=torch.float64), {p0: T._shift(pairs[p0].matrices[k0], size)}
    states, picks, regions = {p0: T.MOVE}, {p0: k0}, {p0: pairs[p0].decisive[k0]}
    least = max(1.0, 0.1 * float(pairs[p0].decisive[k0].sum()))
    for step in (1, -1):
        region = carry(pairs[p0].decisive[k0], pairs[p0].matrices[k0]) if step == 1 else pairs[p0].decisive[k0]
        q, misses, last = p0 + step, 0, p0
        broke = False
        while 0 <= q < len(pairs) and misses < gap and abs(q - last) <= still and float(region.sum()) > least:
            ev = {'q': q, 'step': step, 'sum': float(region.sum())}
            (expected, ones), nearest = T._fit(moves, q, states), moves[min(moves, key=lambda p: abs(p - q))]
            tol, wide = 1 + 0.05 * np.abs(expected).max(), 2 + np.abs(expected).max()
            seen = region if step == 1 else carry(region, torch.linalg.inv(T._motion(expected, size)))
            off = {c: np.abs(T._shift(pairs[q].matrices[c], size) - expected).max()
                   for c in range(1, len(pairs[q].matrices)) if (q, c) not in used}
            ev |= {'expected': expected.tolist(), 'ones': bool(ones), 'nearest': nearest.tolist(), 'tol': float(tol),
                   'wide': float(wide), 'off': {str(c): float(v) for c, v in off.items()}, 'speeds': []}
            first = sorted(off, key=off.get)[:1]
            cands = []
            for c in first:
                if off[c] < (tol if ones or strict else wide):
                    cands.append(c)
                elif strict:
                    s, sev = speeds_traced(T, lum, q, seen, pairs[q].matrices[c], expected, nearest, tol, tau, size, vote_)
                    ev['speeds'].append({'c': c, **sev})
                    if s:
                        cands.append(c)
            m = pairs[q].matrices[cands[0]] if cands else T._motion(expected, size)
            vote, vev = vote_(lum[q:q + 1], lum[q + 1:q + 2], seen, m, tau)
            ev |= {'cands': cands, 'seen': blobs_of(R).put(seen), 'v': vev}
            held = vote[2] >= 0.5 and vote[0] >= 0.75
            if held:
                states[q], motion, misses = T.HOLD, eye, 0
            elif cands and vote[1] >= 0.5:
                states[q], picks[q], motion, misses, last = T.MOVE, cands[0], m, 0, q
                moves[q] = T._shift(motion, size)
            else:
                back = [c for c in range(1, len(pairs[q].matrices))
                        if T._shift(pairs[q].matrices[c], size) @ expected < -0.5 * expected @ expected]
                ev['back'] = back
                if back:
                    ex, eev = explains_(lum, q, seen, pairs[q].matrices[back], tau)
                    ev['explains'] = eev
                    if ex.max() >= max(0.5, vote[1]):
                        ev['state'] = 'snap back'
                        steps.append(ev)
                        broke = True
                        break
                states[q], motion = T.REDRAW, T._motion(expected, size)
                misses += 1
            ev['state'] = states[q]
            if step == -1:
                region = carry(region, torch.linalg.inv(motion))
            if q in picks:
                region = torch.maximum(region * 0.9, pairs[q].decisive[picks[q]])
            regions[q] = region
            ev['region'] = blobs_of(R).put(region)
            if step == 1:
                region = carry(region, motion)
            steps.append(ev)
            q += step
        why = ('snap back' if broke else 'edge' if not 0 <= q < len(pairs) else 'redraws' if misses >= gap
               else 'still' if abs(q - last) > still else 'sliver')
        ends['forward' if step == 1 else 'backward'] = {'q': q, 'why': why}
    for down, edge in ((True, len(pairs) - 1), (False, 0)):
        cut = sorted(states, reverse=down)[:[states[q] for q in sorted(states, reverse=down)].index(T.MOVE)]
        for q in cut if cut and (cut[0] != edge or any(states[q] != T.REDRAW for q in cut)) else []:
            del states[q]
    return T.Chain(dict(sorted(states.items())), picks, regions), {'p0': p0, 'k0': k0, 'least': least, 'steps': steps, 'ends': ends}


def blobs_of(R):
    return R[0]['blobs']


def speeds_traced(T, lum, q, region, m, expected, nearest, tol, tau, size, vote_):
    """tracks._speeds line for line: its answer and what decided it."""
    d = T._shift(m, tuple(lum.shape[-2:]))
    along = d @ nearest / max(nearest @ nearest, 1e-9)
    across = np.abs(d - along * nearest).max()
    ev = {'along': float(along), 'across': float(across)}
    if along < 0.25 or across >= tol:
        return False, ev
    v, vev = vote_(lum[q:q + 1], lum[q + 1:q + 2], region, m, tau, T._motion(expected, tuple(lum.shape[-2:])))
    got = v[2] < 1 / 3 and v[3] >= 0.1
    assert got == T._speeds(lum, q, region, m, expected, nearest, tol, tau)
    return got, ev | {'v': vev, 'result': bool(got)}


def chain_dict(chain, blobs: Blobs) -> dict:
    return {'states': {str(q): s for q, s in chain.states.items()}, 'picks': {str(q): int(k) for q, k in chain.picks.items()},
            'regions': {str(q): blobs.put(r) for q, r in chain.regions.items()}}


def chains_traced(T, lum, pairs, tau, size, strict, R, moves_=None):
    """tracks._chains and _merge line for line: the seeds in order, every follow, the chains kept, every _agree."""
    moves_ = T.CHAIN if moves_ is None else moves_
    used, out, follows = set(), [], []
    order = sorted(((float(s), p, k) for p, pr in enumerate(pairs) for k, s in enumerate(pr.support)
                    if k and float(s) >= T.SEED), reverse=True)
    for _, p, k in order:
        if (p, k) in used:
            follows.append({'p0': p, 'k0': k, 'used': True})
            continue
        chain, ev = follow_traced(T, lum, pairs, p, k, used, tau, size, strict, R)
        if R[0]['check']:
            assert_chain(T, chain, T._follow(lum, pairs, p, k, used, tau, size, strict))
        used.add((p, k))
        ok = len(chain.picks) >= moves_ and len(chain.picks) > list(chain.states.values()).count(T.REDRAW)
        if ok:
            used.update(chain.picks.items())
            out.append(chain)
        follows.append(ev | {'kept': ok, 'chain': chain_dict(chain, blobs_of(R))})
    agrees = []
    merged = list(out)
    for i in range(len(merged) - 1, -1, -1):
        for j in range(len(merged) - 1, i, -1):
            a = T._agree(merged[i], merged[j], pairs, size)
            agrees.append({'i': i, 'j': j, 'agree': bool(a)})
            if a:
                merged[i] = T._join(merged[i], merged.pop(j))
    return out, merged, {'seeds': [[p, k, s] for s, p, k in order], 'follows': follows, 'agrees': agrees}


def assert_chain(T, a, b):
    assert a.states == b.states and a.picks == b.picks, (a.states, b.states, a.picks, b.picks)
    assert a.regions.keys() == b.regions.keys() and all(torch.equal(a.regions[q], b.regions[q]) for q in a.regions)


def link_luma(episode, T, summary: dict, a: int, b: int):
    """The shot's luma at full (float16) and half resolution as tracks._levels makes them, a frame at a time (the shot's
    frames are never held whole: 360 of them are 4.5 GB)."""
    source = episode.probe(summary['video'], summary['start'], summary['duration'])
    full = [T._levels(frame[None])[0] for frame in episode.decode(source._replace(first=source.first + a, count=b - a + 1), 'cuda')]
    assert len(full) == b - a + 1, (len(full), a, b)
    full = torch.cat(full)
    return full, torch.cat([F.avg_pool2d(full[i:i + 16].float(), 2) for i in range(0, len(full), 16)])


def link(src: str, commit: str, out: str, run: str, shots: list[str], survey: bool) -> None:
    """See the module's head: `link`."""
    sys.path.insert(0, src)
    import cadence
    from cadence import episode
    from cadence import tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    name = Path(run).name[:4]
    import inspect
    default = lambda fn, arg: inspect.signature(fn).parameters[arg].default
    constants = {'commit': commit, 'CELL': T.CELL, 'SEED': T.SEED, 'CHAIN': T.CHAIN, 'SUPPORT': T.SUPPORT,
                 'GAP': default(T._follow, 'gap'), 'STILL': default(T._follow, 'still'), 'AGREE_GAP': default(T._agree, 'gap'),
                 'RATIO': default(T._rigid, 'ratio'), 'FIT_MOST': default(T._fit, 'most'), 'MOVES': default(T._chains, 'moves')}
    (Path(out) / 'link-constants.json').write_text(json.dumps(constants, indent=1) + '\n')
    if shots == ['attempts']:
        shots = [str(s['shot']) for s in summary['shots'] if s['why'] and s['why'][0].endswith('one moving image')]
    lines = open(Path(out) / f'survey-{name}.jsonl', 'a') if survey else None
    for spec in shots:
        number, _, want = spec.partition(':')
        s = summary['shots'][int(number)]
        a, b = s['frames']
        if want:
            assert want == f'{a}-{b}', (spec, a, b)
        folder = Path(out) / 'link' / f'{name}-{a}'
        t0 = time.time()
        full, half = link_luma(episode, T, summary, a, b)
        link_shot(T, commit, Path(run).name, s, full, half, folder, lines, t0)
        del full, half
        torch.cuda.empty_cache()


def link_shot(T, commit: str, run: str, s: dict, full, half, folder: Path, lines, t0: float) -> None:
    """One shot of `link` from its luma (full, half as tracks._levels makes them): a case into `folder`, or with
    `lines` (a survey) its line."""
    survey = lines is not None
    name, (a, b) = run[:4], s['frames']
    if True:
        if not survey:
            folder.mkdir(parents=True, exist_ok=True)
        size = tuple(full.shape[-2:])
        # tracks.candidates on the luma made above, line for line
        tau, stepped = T._noise(full, half, size)
        stride = 1 if stepped else max(x for x in T.STRIDES if x == 1 or (len(full) - 1) // x >= T.COARSE)
        low = half[::stride]
        pairs = T._pairs(full[::stride], low, T._seeds(low[:-1], low[1:], size), tau)
        lum = full[::stride]
        strict = stride == 1 and not stepped
        blobs = Blobs(None if survey else folder / 'arrays.f32')
        decisive = [blobs.put(p.decisive) for p in pairs]
        rec, vote_, explains_, carry, owned = link_recorder(T, blobs, not survey)
        rec['blobs'], rec['check'] = blobs, not survey
        R = (rec, vote_, explains_, carry, owned)
        kept, merged, trace = chains_traced(T, lum, pairs, tau, size, strict, R)
        if not survey:
            ref = T._chains(lum, pairs, tau, size, strict)
            assert len(ref) == len(merged), (len(ref), len(merged))
            for x, y in zip(merged, ref):
                assert_chain(T, x, y)
        # what estimate asks of each chain after the merge before it is solved: its support, and _rigid on its steps
        rigid = []
        for chain in merged:
            others = [[pairs[q].matrices[c.picks[q]] for c in merged if c is not chain and q in c.picks] for q in range(len(pairs))]
            shares = [owned(lum, pairs, chain, q, others[q], tau, size) for q in chain.states]
            held = [x for (x, _), q in zip(shares, chain.states) if chain.states[q] == T.HOLD]
            steps = [x for (x, _), q in zip(shares, chain.states) if chain.states[q] != T.HOLD]
            is_rigid = not held or float(np.median(steps)) >= 0.8 * float(np.median(held))
            assert is_rigid == T._rigid(lum, pairs, chain, others, tau, size)
            rigid.append({'support': T._support(pairs, chain.picks), 'rigid': bool(is_rigid), 'owned': [o for _, o in shares]})
        seconds = time.time() - t0
        states = [list(c.states.values()) for c in merged]
        runs_ = [max((len(list(g)) for k, g in itertools.groupby(st) if k == T.REDRAW), default=0) for st in states]
        feature = {
            'run': name, 'shot': s['shot'], 'frames': [a, b], 'n': len(full), 'mode': s.get('mode'), 'tracks': s.get('tracks', []),
            'tau': tau, 'stepped': bool(stepped), 'stride': stride, 'strict': strict, 'pairs': len(pairs),
            'follows': sum(1 for f in trace['follows'] if 'steps' in f), 'kept': len(kept), 'merged': len(merged),
            'joins': len(kept) - len(merged), 'redraw run': max(runs_, default=0),
            'snap backs': sum(1 for f in trace['follows'] if any(st.get('state') == 'snap back' for st in f.get('steps', []))),
            'snap backs kept': sum(1 for f in trace['follows'] if f.get('kept') and any(st.get('state') == 'snap back' for st in f['steps'])),
            'similar picks': sum(1 for c in merged for q, k in c.picks.items() if pairs[q].models[k] == 'similarity'),
            'chains': [{'first': min(c.states), 'last': max(c.states), 'moves': len(c.picks),
                        'redraws': list(c.states.values()).count(T.REDRAW), 'holds': list(c.states.values()).count(T.HOLD),
                        **rg} for c, rg in zip(merged, rigid)],
            'speeds': sum(len(st['speeds']) for f in trace['follows'] for st in f.get('steps', [])),
            'seconds': round(seconds, 1),
        }
        for c in feature['chains']:
            c.pop('owned')
        if survey:
            lines.write(json.dumps(feature) + '\n')
            lines.flush()
        else:
            # every frame of the shot (the tab's own scout reads them all); the chains read every stride-th
            with open(folder / 'luma.f16', 'wb') as f:
                for frame in full:
                    f.write(frame.cpu().numpy().astype('<f2').tobytes())
            case = {
                'commit': commit, 'run': run, 'shot': s['shot'], 'frames': [a, b], 'n': len(full), 'size': list(size),
                'tau': tau, 'tauhex': float.hex(tau), 'stepped': bool(stepped), 'stride': stride, 'strict': strict,
                'linked': len(lum),
                'pairs': [{'a': q * stride, 'b': (q + 1) * stride, 'models': list(p.models), 'matrices': [m9(m) for m in p.matrices],
                           'supports': [float(x) for x in p.support], 'counts': [round(float(x) * 518400) for x in p.support],
                           'decisive': decisive[q]} for q, p in enumerate(pairs)],
                **trace,
                'kept': [chain_dict(c, blobs) for c in kept], 'merged': [chain_dict(c, blobs) for c in merged], 'rigid': rigid,
                'carries': rec['carries'], 'feature': feature,
            }
            (folder / 'case.json').write_text(json.dumps(case))
            blobs.f.close()
        print(json.dumps({k: feature[k] for k in ('run', 'shot', 'frames', 'n', 'stride', 'stepped', 'follows', 'kept', 'merged',
                                                   'redraw run', 'snap backs', 'seconds')}), flush=True)
        del lum, pairs, kept, merged, blobs, rec, R



# tracks (link2, slice 4: the tracks). tracks.estimate run unchanged on a golden shot of `link` (its candidates and
# luma as link1's case holds them), every function the tracks call wrapped to record its inputs and answer, and the
# locals of _motions, _solve, _search, _redrawn, _zoomed, _alike and estimate read as each returns (sys.settrace): what
# a port fed the same inputs must give, stage by stage.

class Frames:
    """What estimate reads of `frames`: its length, size and device, and each frame (its index here: _measure's luma is
    made by `_luma` of a stack of frames, patched to give the shot's float32 luma as `_luma` made it frame by frame)."""

    def __init__(self, n: int, size, device):
        self.n, self.shape, self.device = n, (n, 3, *size), device

    def __len__(self):
        return self.n

    def __getitem__(self, q):
        assert isinstance(q, int) and 0 <= q < self.n, q
        return torch.tensor(q)


def tracks_luma(episode, T, summary: dict, a: int, b: int, want_f16: Path):
    """The shot's float32 luma a frame at a time as `_luma` makes it (on the host), held to link1's float16 luma (its
    half) and, on the first four frames, to `_luma` of their stack."""
    source = episode.probe(summary['video'], summary['start'], summary['duration'])
    out, stack = [], []
    f16 = np.memmap(want_f16, dtype='<f2', mode='r')
    for k, frame in enumerate(episode.decode(source._replace(first=source.first + a, count=b - a + 1), 'cuda')):
        y = T._luma(frame[None])
        size = y.shape[-2:]
        assert np.array_equal(y.half().cpu().numpy().reshape(-1).view('<u2'), np.asarray(f16[k * size[0] * size[1]:(k + 1) * size[0] * size[1]]).view('<u2')), k
        if k < 4:
            stack.append(frame)
        if k == 3:
            assert torch.equal(T._luma(torch.stack(stack)), torch.cat([o.cuda() for o in out] + [y])), 'the luma of a stack'
            stack = []
        out.append(y.cpu())
    assert len(out) == b - a + 1, (len(out), a, b)
    return out


def tracks_trace(T, blobs: Blobs, lum32, full):
    """Wrappers on the tracks' functions and a tracer of the locals: (install, remove, events, locals)."""
    events, saved, frames_seen = [], {}, {}
    state = {'phase': 'chains'}

    def rid(t):
        return None if t is None else blobs.put(t)

    def frame_of(a):
        # a slice of `full` (a frame of the shot): its index
        return (a.data_ptr() - full.data_ptr()) // (a.shape[-1] * a.shape[-2] * a.element_size())

    def mat(m):
        return None if m is None else m9(m.cpu() if hasattr(m, 'cpu') else m)

    def wrap(name, record):
        orig = getattr(T, name)
        saved[name] = orig

        def w(*a, **k):
            if state['phase'] != 'tracks':
                return orig(*a, **k)
            ev = {'fn': name}
            events.append(ev)
            got = orig(*a, **k)
            ev |= record(got, *a, **k)
            return got
        setattr(T, name, w)

    def chains_wrap():
        orig = T._chains
        saved['_chains'] = orig

        def w(*a, **k):
            state['phase'] = 'chains'
            out = orig(*a, **k)
            state['phase'] = 'tracks'
            return out
        T._chains = w

    def luma(x):
        if x.dtype == torch.int64:
            return torch.cat([lum32[int(i)] for i in x.tolist()]).cuda()
        return saved['_luma'](x)

    def install():
        saved['_luma'] = T._luma
        T._luma = luma
        chains_wrap()
        wrap('_measure', lambda got, frames, qs, init, regions, model, tau, chunk=4, span=None:
             {'qs': list(qs), 'span': span, 'init': [mat(m) for m in init], 'regions': [rid(r) for r in regions], 'model': model,
              'out': [mat(m) for m in got]})
        wrap('_refined', lambda got, lum, q, region, m, model, tau: {'q': q, 'region': rid(region), 'm': mat(m), 'model': model, 'out': mat(got)})
        wrap('_holds', lambda got, full, q, region, m, tau: {'q': q, 'region': rid(region), 'm': mat(m), 'out': got})
        wrap('_judge', lambda got, lum, q, region, m, expected, seen, tau, size:
             {'q': q, 'region': rid(region), 'm': mat(m), 'expected': [float(v) for v in expected], 'seen': seen, 'out': got})
        wrap('_vote', lambda got, a, b, region, m, tau, base=None: {'q': frame_of(a), 'region': rid(region), 'm': mat(m), 'base': mat(base), 'out': got})
        wrap('_search', lambda got, full, a, b, start, region, others, model, tau, least=2000:
             {'a': a, 'b': b, 'start': mat(start), 'region': rid(region), 'others': [mat_list(o) for o in others], 'model': model,
              'out': None if got is None else {'shift': [float(v) for v in got[0]], 'cells': rid(got[1])}})
        wrap('_carry', lambda got, region, m, enter=0.0: {'in': rid(region), 'm': mat(m), 'enter': enter, 'out': rid(got)})
        wrap('_decisive', lambda got, r, shown, valid, energy, tau: {'k': int(r.shape[0]), 'q': state.get('readings', (None, None))[0],
                                                                   'ms': state.get('readings', (None, None))[1],
                                                                   'first': rid(F.avg_pool2d(got[:1].float(), T.CELL)[0])})
        saved['_readings'] = T._readings

        def readings(a, b, ms):
            # the last reading's frame and matrices, for the _decisive that follows it (no event of its own)
            if state['phase'] == 'tracks':
                state['readings'] = (frame_of(a), [m9(m) for m in ms.cpu()])
            return saved['_readings'](a, b, ms)
        T._readings = readings
        wrap('_misses', lambda got, track: {'out': got})
        wrap('_redrawn', lambda got, full, matrices, states, regions, tau, most=16: {'out': got})
        wrap('_zoomed', lambda got, full, matrices, states, regions, tau, most=8: {'out': got})
        wrap('_alike', lambda got, a, b, size: {'out': bool(got)})
        wrap('_kept', lambda got, frames, full, chain, pairs, tau, stride, done:
             {'chain': chain_dict(chain, blobs), 'done': len(done), 'out': got is not None})
        wrap('_project', lambda got, m, model, size: {'m': mat(torch.from_numpy(np.asarray(m))), 'model': model, 'out': mat(torch.from_numpy(got))})
        saved['lstsq'] = np.linalg.lstsq

        def lstsq(a_, b_, rcond=None):
            got = saved['lstsq'](a_, b_, rcond=rcond)
            if state['phase'] == 'tracks' and a_.shape[1] != 4:
                events.append({'fn': 'lstsq', 'shape': list(a_.shape), 'x': [float(v) for v in got[0]]})
            return got
        np.linalg.lstsq = lstsq
        sys.settrace(tracer)

    def mat_list(o):
        return blobs.put(torch.as_tensor(o).to(torch.float64).reshape(-1, 9).to(torch.float32)) if False else [m9(m) for m in o]

    def remove():
        sys.settrace(None)
        for k, v in saved.items():
            if k == 'lstsq':
                np.linalg.lstsq = v
            else:
                setattr(T, k, v)

    wanted = {'_motions', '_solve', '_search', '_redrawn', '_zoomed', '_alike', 'estimate'}
    code_ids = {getattr(T, n).__code__: n for n in wanted}

    def tracer(frame, event, arg):
        if event != 'call' or frame.f_code not in code_ids:
            return None

        def local(f, ev, a):
            if ev == 'return':
                events.append({'fn': code_ids[f.f_code] + ' locals', 'locals': dict(f.f_locals), 'returned': a})
            return local
        return local

    return install, remove, events


def plain(x, blobs: Blobs):
    """A local of the reference as JSON: tensors of 135 x 240 cells as blobs, matrices as 9 numbers, arrays as lists."""
    if isinstance(x, torch.Tensor):
        if tuple(x.shape) == (135, 240):
            return {'blob': blobs.put(x)}
        if tuple(x.shape) == (3, 3):
            return m9(x)
        if x.numel() <= 4096:
            return x.cpu().double().tolist()
        return {'shape': list(x.shape)}
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 200000 else {'shape': list(x.shape)}
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {'dict': [[plain(k, blobs), plain(v, blobs)] for k, v in x.items()]}
    if isinstance(x, (list, tuple)):
        return [plain(v, blobs) for v in x]
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    if hasattr(x, '_asdict'):
        return {type(x).__name__: {k: plain(v, blobs) for k, v in x._asdict().items()}}
    return repr(type(x))


LOCALS = {
    '_motions': ['model', 'coarse', 'marks', 'kept', 'span', 'first', 'last', 'steps', 'spread', 'states', 'regions', 'moves',
                 'shares', 'every', 'wide', 'inferred'],
    '_solve': ['count', 'run', 'measured', 'todo', 'runs_', 'guess', 'x', 'model', 'states'],
    '_search': ['ys', 'reach', 'best', 'found', 'agree', 'cells', 's', 'm'],
    '_redrawn': ['qs', 'shares'],
    '_zoomed': ['qs', 'out'],
    '_alike': ['moves', 'sa', 'sb'],
    'estimate': ['held', 'identity'],
}


def tracks(src: str, commit: str, out: str, link_dir: str, run: str, names: list[str]) -> None:
    """See the module's head: `tracks`."""
    sys.path.insert(0, src)
    import cadence
    from cadence import episode
    from cadence import tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    import inspect
    default = lambda fn, arg: inspect.signature(fn).parameters[arg].default
    constants = {'commit': commit, 'REST': T.REST, 'EQUAL': T.EQUAL, 'CELL': T.CELL, 'SUPPORT': T.SUPPORT, 'POINTS': T.POINTS,
                 'MISSES': T.MISSES, 'PRIOR': T.PRIOR, 'REDRAWN': T.REDRAWN, 'ZOOMED': T.ZOOMED, 'CHAIN': T.CHAIN,
                 'BASELINES': list(default(T._solve, 'baselines')), 'SEARCH_LEAST': default(T._search, 'least'),
                 'REDRAWN_MOST': default(T._redrawn, 'most'), 'ZOOMED_MOST': default(T._zoomed, 'most'),
                 'MEASURE_CHUNK': default(T._measure, 'chunk')}
    (Path(out) / 'tracks-constants.json').write_text(json.dumps(constants, indent=1) + '\n')
    for name in names:
        t0 = time.time()
        here = Path(link_dir) / name
        case = json.loads((here / 'case.json').read_text())
        a, b = case['frames']
        s = next(x for x in summary['shots'] if x['frames'] == [a, b])
        folder = Path(out) / 'link' / name
        folder.mkdir(parents=True, exist_ok=True)
        lum32 = tracks_luma(episode, T, summary, a, b, here / 'luma.f16')
        size = tuple(lum32[0].shape[-2:])
        with open(folder / 'luma.f32', 'wb') as f:
            for y in lum32:
                f.write(y.numpy().astype('<f4').tobytes())
        arrays = np.fromfile(here / 'arrays.f32', dtype='<f4')
        cells = size[0] // 8 * (size[1] // 8)
        pairs = [T.Pair(torch.tensor(p['matrices'], dtype=torch.float64).reshape(-1, 3, 3), list(p['models']),
                        torch.tensor(p['supports'], dtype=torch.float32),
                        torch.from_numpy(arrays[p['decisive']:p['decisive'] + len(p['models']) * cells].reshape(-1, size[0] // 8, size[1] // 8).copy()))
                 for p in case['pairs']]
        assert all(float(np.float32(x)) == x for p in case['pairs'] for x in p['supports'])
        full = torch.cat([y.half() for y in lum32]).cuda()
        first = T.Candidates(full, case['tau'], case['stepped'], case['stride'], pairs)
        blobs = Blobs(folder / 'tracks.f32')
        install, remove, events = tracks_trace(T, blobs, lum32, full)
        install()
        try:
            got = T.estimate(Frames(len(lum32), size, torch.device('cuda')), first)
        finally:
            remove()
        # the chains estimate made: link1's merged chains
        chains = T._chains(full[::case['stride']], pairs, case['tau'], size, case['stride'] == 1 and not case['stepped'])
        assert [json.dumps([c.states, {str(q): k for q, k in c.picks.items()}]) for c in chains] == \
               [json.dumps([{int(q): v for q, v in m['states'].items()}, m['picks']]) for m in case['merged']], 'the chains are not link1\'s'
        # the locals asked, as JSON
        trace = []
        for ev in events:
            if ev['fn'].endswith(' locals'):
                fn = ev['fn'][:-7]
                loc = {k: plain(ev['locals'][k], blobs) for k in LOCALS[fn] if k in ev['locals']}
                if fn == '_search' and 'cost' in ev['locals'] and 'grid' in ev['locals']:
                    L = ev['locals']
                    loc['costs'] = torch.cat([L['cost'](x) for x in L['grid'].split(512)]).tolist()
                    loc['grid'] = L['grid'].tolist()
                    loc['free'] = len(L['ys'])
                    loc.pop('ys', None)
                if fn == '_search' and 'ys' in loc:
                    loc['free'] = len(ev['locals']['ys'])
                    loc.pop('ys')
                trace.append({'fn': ev['fn'], 'locals': loc, 'returned': plain(ev['returned'], blobs) if fn in ('_redrawn', '_zoomed', '_alike') else None})
            else:
                trace.append(ev)
        result = [{'model': t.model, 'support': t.support, 'matrices': [m9(m) for m in t.matrices.cpu()]} for t in got]
        brief = [{'model': t.model, 'support': t.support, 'holds': len(T.runs(t)), 'last': m9(t.matrices[-1].cpu())} for t in got]
        doc = {'commit': commit, 'run': Path(run).name, 'shot': s['shot'], 'frames': [a, b], 'n': len(lum32), 'tau': case['tau'],
               'stride': case['stride'], 'mode': s.get('mode'), 'why': s.get('why'), 'run tracks': s.get('tracks'),
               'tracks': result, 'events': trace, 'seconds': round(time.time() - t0, 1)}
        (folder / 'tracks.json').write_text(json.dumps(doc))
        blobs.f.close()
        kept = [e for e in events if e['fn'] == '_kept']
        print(json.dumps({'name': name, 'tracks': [(x['model'], round(x['support'], 5), x['holds']) for x in brief],
                          'kept calls': [e['out'] for e in kept], 'alike': [e['out'] for e in events if e['fn'] == '_alike'],
                          'events': len(trace), 'seconds': doc['seconds']}), flush=True)
        del full, lum32, pairs, first, got, events, trace, blobs
        torch.cuda.empty_cache()


def spread(src: str, commit: str, out: str, gold: str, names: list[str]) -> None:
    """See the module's head: `spread`."""
    sys.path.insert(0, src)
    import cadence
    from cadence import tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    corners = np.array([[0, 0], [1919, 0], [0, 1079], [1919, 1079]], float)

    def shift(m):
        p = np.c_[corners, np.ones(4)] @ np.asarray(m, float).reshape(3, 3).T
        return (p[:, :2] / p[:, 2:] - corners).reshape(-1)

    def held(ms):
        return [bool(np.array_equal(ms[n], ms[n + 1])) for n in range(len(ms) - 1)]

    measure, luma, holds0 = T._measure, T._luma, T._holds
    for name in names:
        t0 = time.time()
        here = Path(gold) / name
        case = json.loads((here / 'case.json').read_text())
        doc = json.loads((here / 'tracks.json').read_text())
        n = doc['n']
        lum = np.fromfile(here / 'luma.f32', dtype='<f4').reshape(n, 1, 1, 1080, 1920)
        lum32 = [torch.from_numpy(lum[k].copy()) for k in range(n)]
        arrays = np.fromfile(here / 'arrays.f32', dtype='<f4')
        cells = 135 * 240
        pairs = [T.Pair(torch.tensor(p['matrices'], dtype=torch.float64).reshape(-1, 3, 3), list(p['models']),
                        torch.tensor(p['supports'], dtype=torch.float32),
                        torch.from_numpy(arrays[p['decisive']:p['decisive'] + len(p['models']) * cells].reshape(-1, 135, 240).copy()))
                 for p in case['pairs']]
        full = torch.cat([y.half() for y in lum32]).cuda()
        first = T.Candidates(full, case['tau'], case['stepped'], case['stride'], pairs)
        arms = {}
        folder = Path(out) / 'link' / name
        folder.mkdir(parents=True, exist_ok=True)
        # (wire2, T1) every _holds of the first arm: its pair, region (holds.f32), matrix and answer
        blobs, hev = Blobs(folder / 'holds.f32'), []

        def traced_holds(full_, q, region, m, tau):
            got = holds0(full_, q, region, m, tau)
            hev.append({'q': int(q), 'region': blobs.put(region), 'm': m9(m), 'out': float(got)})
            return got
        T._luma = lambda x: torch.cat([lum32[int(i)] for i in x.tolist()]).cuda() if x.dtype == torch.int64 else luma(x)
        try:
            for arm, chunk in (('4', 4), ('4 again', 4), ('1', 1), ('2', 2)):
                T._measure = lambda *a, chunk_=chunk, **k: measure(*a, **(k | {'chunk': chunk_}))
                T._holds = traced_holds if arm == '4' else holds0
                got = T.estimate(Frames(n, (1080, 1920), torch.device('cuda')), first)
                arms[arm] = [(t.model, t.support, t.matrices.cpu().numpy()) for t in got]
        finally:
            T._measure, T._luma, T._holds = measure, luma, holds0
            blobs.f.close()
        base = arms['4']
        recorded = [np.array(t['matrices'], dtype=np.float64).reshape(-1, 3, 3) for t in doc['tracks']]
        same = lambda a, b: len(a) == len(b) and all(x[0] == y[0] and x[1] == y[1] and np.array_equal(x[2], y[2]) for x, y in zip(a, b))
        alike = lambda a, b: len(a) == len(b) and all(x[0] == y[0] and held(x[2]) == held(y[2]) for x, y in zip(a, b))
        tracks = []
        for i, (model, support, ms) in enumerate(base):
            apart = {arm: float(max(np.abs(shift(a) - shift(b)).max() for a, b in zip(ms, arms[arm][i][2])))
                     for arm in ('1', '2') if alike(base, arms[arm])}
            steps = lambda xs: np.diff(np.stack([shift(m) for m in xs]), axis=0) if len(xs) > 1 else np.zeros((1, 8))
            step = {arm: float(np.abs(steps(ms) - steps(arms[arm][i][2])).max()) for arm in ('1', '2') if alike(base, arms[arm])}
            # (wire2, T5) the same a frame (its matrices) and a step, the largest over the arms
            both = [arm for arm in ('1', '2') if alike(base, arms[arm])]
            frames_apart = [max([0.0] + [float(np.abs(shift(ms[k]) - shift(arms[arm][i][2][k])).max()) for arm in both]) for k in range(len(ms))]
            steps_each = [max([0.0] + [float(np.abs(steps(ms)[k] - steps(arms[arm][i][2])[k]).max()) for arm in both]) for k in range(max(1, len(ms) - 1))]
            tracks.append({'model': model, 'support': support, 'held': sum(held(ms)), 'apart': apart, 'steps apart': step,
                           'frames apart': frames_apart if len(both) == 2 else None, 'each step apart': steps_each if len(both) == 2 else None})
        whole = all(alike(base, arms[a]) for a in ('1', '2'))
        result = {
            'commit': commit, 'case': name, 'n': n, 'stride': case['stride'],
            'tracer changes nothing': len(base) == len(recorded) and all(x[0] == t['model'] and x[1] == t['support'] and np.array_equal(x[2], r)
                                                                       for x, t, r in zip(base, doc['tracks'], recorded)),
            'same on two runs': same(base, arms['4 again']),
            'arms alike': {a: alike(base, arms[a]) for a in ('1', '2')},
            'arms': {a: [{'model': m, 'support': sup, 'held': sum(held(ms))} for m, sup, ms in v] for a, v in arms.items()},
            'tracks': tracks,
            'spread': max([0.0] + [x for t in tracks for x in t['apart'].values()]) if whole else None,
            'step spread': max([0.0] + [x for t in tracks for x in t['steps apart'].values()]) if whole else None,
            'seconds': round(time.time() - t0, 1)}
        (folder / 'spread.json').write_text(json.dumps(result, indent=1) + '\n')
        (folder / 'holds.json').write_text(json.dumps({'commit': commit, 'case': name, 'holds': hev}) + '\n')
        print(json.dumps({k: result[k] for k in ('case', 'tracer changes nothing', 'same on two runs', 'arms alike', 'spread', 'step spread', 'seconds')}), flush=True)
        del full, lum32, lum, pairs, first, arms
        torch.cuda.empty_cache()


def order(src: str, commit: str, out: str, run: str, shots: list[str]) -> None:
    """See the module's head: `order`."""
    sys.path.insert(0, src)
    import cadence
    from cadence import cli, episode, geometry as G, layers as L, tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    constants = {'commit': commit, 'SLOW': cli.SLOW, 'SPAN': cli.SPAN, 'IDENTITY': cli.evaluate.IDENTITY,
                 'SAMPLE': cli.evaluate.SAMPLE, 'CELL': L.CELL, 'WINDOW': L.WINDOW, 'OFF': L.OFF, 'DRAWN': L.DRAWN,
                 'LOBES': G.LOBES}
    (Path(out) / 'order-constants.json').write_text(json.dumps(constants, indent=1) + '\n')
    noise0, evidence0 = L.noise, L.evidence
    for spec in shots:
        number, _, want = spec.partition(':')
        s = summary['shots'][int(number)]
        a, b = s['frames']
        if want:
            assert want == f'{a}-{b}', (spec, a, b)
        t0 = time.time()
        name = f'{Path(run).name[:4]}-{a}'
        folder = Path(out) / 'order' / name
        folder.mkdir(parents=True, exist_ok=True)
        source = episode.probe(summary['video'], summary['start'], summary['duration'])
        frames = None
        for k, frame in enumerate(episode.decode(source._replace(first=source.first + a, count=b - a + 1), 'cuda')):
            if frames is None:
                frames = torch.empty((b - a + 1, *frame.shape), dtype=frame.dtype, device=frame.device)
            frames[k] = frame
        assert frames is not None and k == b - a, (k, a, b)
        size = tuple(frames.shape[-2:])
        first = T.candidates(frames)
        bound = T.reach(first)
        found = T.estimate(frames, first)
        del first
        brief = [episode._brief(t) for t in found]
        # untraced: the order and the shares as the run made them
        plain = cli._order(found, lambda: cli.shares(frames, found), 'auto', size)
        plain_shares = cli.shares(frames, found)
        # traced: tau's pairs and every sampled frame's evidence, the originals called and their answers kept
        lead = cli._lead(found)
        index = {id(t): i for i, t in enumerate(found)}
        noises, picks = [], []
        bits = open(folder / 'fronts.bits', 'wb')

        def noise(frames_, track, pairs=8):
            got = noise0(frames_, track, pairs)
            low = []
            for n in torch.linspace(0, len(frames_) - 2, pairs).long().tolist():
                step = track.matrices[n + 1] @ G.inv(track.matrices[n])
                moved, inside = G.warp(L.to_float(frames_[n + 1]), step)
                d = (moved - L.to_float(frames_[n])).abs().amax(0)[inside][::7]
                k = int(0.3 * len(d)) + 1
                low.append(float(d.kthvalue(k).values))
                r = (step / step[2, 2]).cpu()
                noises.append({'n': n, 'step': m9(step.cpu()), 'translation': G.is_translation(r), 'inside': int(inside.sum()),
                               'count': len(d), 'k': k, 'low': low[-1]})
            again = float(np.clip(3.6 * float(np.median(low)), 3 / 255, 8 / 255))
            assert again == got, (again, got)
            noises.append({'tau': got, 'track': index[id(track)]})
            return got

        def evidence(frames_, back, n, thr, front=None):
            ev = evidence0(frames_, back, n, thr, front)
            a_ = L.to_float(frames_[n])
            eye = torch.eye(3, dtype=torch.float64, device=a_.device)
            alone = front is not None and len(T.runs(front)) > 1
            sides = []
            for m in (n - 1, n + 1):
                c = L.to_float(frames_[m])
                bstep, fstep = L._step(back, n, m), eye if front is None else L._step(front, n, m)
                rb, rf, apart, inside, off, kept = L._pair(a_, c, bstep, fstep, thr, alone)
                # the lighting's cells as _pair makes them (made again here, held to _pair's rb)
                behind, inside_b = G.warp(c, bstep)
                ahead, inside_f = G.warp(c, fstep)
                rough_b, _ = G.interval_residual(a_, c, bstep)
                rough_f, _ = G.interval_residual(a_, c, fstep)
                nearer = torch.where((rough_f < rough_b)[None], ahead, behind)
                cells = L.lighting(nearer - a_, (torch.minimum(rough_b, rough_f) < 4 * thr) & inside_b & inside_f)
                lit = a_ + L.field(cells, size)
                _, lo_b, hi_b = L._range(c, bstep, size)
                assert torch.equal((F.relu(lo_b - lit) + F.relu(lit - hi_b)).amax(0), rb), 'the lighting made again'
                sides.append({'m': m, 'back': m9(bstep.cpu()), 'front': m9(fstep.cpu()), 'inside': int(inside.sum()),
                              'tells': int(((apart > 2 * thr) & inside).sum()), 'rb': int((rb < thr).sum()), 'rf': int((rf < thr).sum()),
                              'proven': int(((apart > 2 * thr) & inside & (rf < thr) & (rb >= thr)).sum()),
                              'follows': int(((apart > 2 * thr) & inside & (rb < thr) & (rf >= thr)).sum()), 'off': int(off.sum()),
                              'cells': cells.cpu().numpy().astype('<f4').reshape(-1).tolist()})
            picks.append({'n': n, 'back': index[id(back)], 'front': None if front is None else index[id(front)], 'thr': thr,
                          'alone': alone, 'count': int(ev.front.sum()), 'mean': float(ev.front.float().mean()),
                          'back count': int(ev.back.sum()), 'once': int(ev.once.sum()), 'either': int(ev.either.sum()),
                          'lost': int(ev.lost.sum()), 'mask': bits.tell(), 'sides': sides})
            bits.write(np.packbits(ev.front.flatten().cpu().numpy().astype(np.uint8), bitorder='little').tobytes())
            return ev
        L.noise, L.evidence = noise, evidence
        try:
            traced_shares = cli.shares(frames, found)
            traced = cli._order(found, lambda: traced_shares, 'auto', size)
        finally:
            L.noise, L.evidence = noise0, evidence0
            bits.close()
        corners = G.corners(size, frames.device)
        step = lambda track, n: track.matrices[n + 1] @ G.inv(track.matrices[n])
        others = []
        for i, t in enumerate(found):
            if lead is None or t is lead:
                continue
            apart = [n for n in range(1, len(frames) - 1) if (G.apply(step(lead, n), corners) - G.apply(step(t, n), corners)).norm(dim=-1).max() >= 1]
            sampled = apart[::max(1, len(apart) // cli.evaluate.SAMPLE)][:cli.evaluate.SAMPLE]
            others.append({'track': i, 'apart': apart, 'picks': sampled, 'share': traced_shares[i],
                           'seen': [p['mean'] for p in picks if p['front'] == i]})
        speeds = [cli._speed(t, size) if cli.render.moves(t) else None for t in found]
        kept = sorted({x for e in noises if 'n' in e for x in (e['n'], e['n'] + 1)} | {x for p in picks for x in (p['n'] - 1, p['n'], p['n'] + 1)})
        with open(folder / 'frames.u16', 'wb') as f:
            for q in kept:
                f.write(frames[q].permute(1, 2, 0).contiguous().cpu().numpy().astype('<u2').tobytes())
        with open(folder / 'tracks.f64', 'wb') as f:
            for t in found:
                f.write(t.matrices.cpu().numpy().astype('<f8').tobytes())
        share = max([x['share'] for x in others], default=0.0)
        doc = {'commit': commit, 'run': Path(run).name, 'shot': s['shot'], 'frames': [a, b], 'n': len(frames), 'size': list(size),
               'reach': bound, 'tracks': [{'model': t.model, 'support': t.support, 'moves': cli.render.moves(t), 'speed': speeds[i]}
                                          for i, t in enumerate(found)],
               'lead': None if lead is None else index[id(lead)], 'tau': next((e['tau'] for e in noises if 'tau' in e), None),
               'noise': noises, 'others': others, 'picks': picks, 'shares': traced_shares, 'share': share,
               'near': abs(share - cli.evaluate.IDENTITY) <= 0.0005, 'order': traced[0], 'reason': traced[1], 'kept': kept,
               'run': {'mode': s.get('mode'), 'why': s.get('why'), 'tracks': s.get('tracks'), 'candidates allow': s.get('candidates allow')},
               'checks': {'reach': round(bound, 5) == s.get('candidates allow'), 'tracks': brief == s.get('tracks'),
                          'reason': traced[1] == (s.get('why') or [None])[0], 'tracer changes nothing': plain == traced and plain_shares == traced_shares},
               'seconds': round(time.time() - t0, 1)}
        (folder / 'case.json').write_text(json.dumps(doc) + '\n')
        print(json.dumps({'name': name, 'n': len(frames), 'order': traced[0], 'reason': traced[1], 'tau': doc['tau'], 'share': share,
                          'near': doc['near'], 'checks': doc['checks'], 'kept': len(kept), 'seconds': doc['seconds']}), flush=True)
        del frames, found, picks
        torch.cuda.empty_cache()


GATE_SHARES = ('bad', 'apart', 'repetition', 'ghost', 'stuck')
GATE_PATCHES = ('carried', 'torn', 'bad', 'ghost', 'stuck', 'border')
GATE_KEPT = ('bad', 'ghost', 'apart', 'stuck', 'torn', 'carried')
SWITCHED_OFF = 'layers are switched off: the held drawing is not tried under layers'
# what a reference with a policy adds to made_up's scores (`held` is there under TODAY too, always empty)
POLICY_KEYS = ('held', 'held why', 'held rows', 'changes', 'as moved', 'edges', 'tau', 'fell back', 'local')


def hexed(d: dict) -> dict:
    """`d` as JSON with its floats exact: every float (in lists too) also as float.hex under 'hex'."""
    out, bits = {}, {}
    for k, v in d.items():
        if isinstance(v, bool) or v is None or isinstance(v, (int, str)):
            out[k] = v
        elif isinstance(v, float):
            out[k], bits[k] = v, v.hex()
        elif isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
            out[k] = list(v)
            if any(isinstance(x, float) for x in v):
                bits[k] = [float(x).hex() for x in v]
        elif isinstance(v, dict):
            out[k] = hexed(v)
        else:
            raise TypeError((k, type(v)))
    return out | ({'hex': bits} if bits else {})


class GateLog:
    """What one call of evaluate.made_up read, in order: per output its masks (count, SHA-256 of the bool H x W as
    bytes, row major), its window maxima and the running (dragged, judged); per change of source frame the `_follows`
    masks; per `_holds` its mask; per `dragged` call its answer and its tiles (into `tiles`, float32)."""
    zero: dict = {}

    def __init__(self, keep: bool):
        self.outputs, self.follows, self.holds, self.drags, self.tiles, self.keep, self.bits = [], [], [], [], [], keep, []
        self.drag = [0, 0]

    def digest(self, mask, name: str | None = None):
        assert mask.dtype == torch.bool and mask.dim() == 2, (mask.dtype, mask.shape)
        count = int(mask.sum())
        if count == 0:
            if mask.shape not in GateLog.zero:
                GateLog.zero[mask.shape] = hashlib.sha256(bytes(mask.numel())).hexdigest()
            return count, GateLog.zero[mask.shape], None
        a = mask.contiguous().to('cpu', torch.uint8).numpy()
        return count, hashlib.sha256(a.tobytes()).hexdigest(), a

    def output(self, t: float) -> None:
        self.outputs.append({'t': t, 'masks': {}, 'shares': [], 'patches': [], 'drag': list(self.drag)})
        if self.keep:
            self.bits.append({})

    def mask(self, kind: str, mask, value) -> None:
        o = self.outputs[-1]
        k = len(o[kind])
        whole = o['t'] == math.floor(o['t'])
        names = GATE_SHARES if kind == 'shares' else GATE_PATCHES
        assert k < (1 if whole and kind == 'shares' else 0 if whole else len(names)), (o['t'], kind, k)
        name = names[k]
        o[kind].append(value)
        count, sha, a = self.digest(mask)
        if name in o['masks']:
            assert o['masks'][name] == [count, sha], (o['t'], name)
        else:
            o['masks'][name] = [count, sha]
            if self.keep and name in GATE_KEPT and a is not None:
                self.bits[-1][name] = np.packbits(a.reshape(-1), bitorder='little')


def gate_tiles(E, before, here, after, tau):
    """`evaluate.dragged` made again with its tiles kept: per tile the PEAKS tops, their `there`, x, y, whether judged and
    dragged, the tile's `textured` and the largest of `across` (float32, 20 a tile)."""
    if min(here.shape[-2:]) < E.TILE:
        return 0, 0, None
    a, b, c = E._tiles(before), E._tiles(here), E._tiles(after)
    within, across = E._surfaces(a, b), E._surfaces(b, c)
    tops, index = torch.where(within == E._pool(within, 2), within, -1.0).flatten(1).topk(E.PEAKS)
    x, y = (index % E.TILE + E.TILE // 2) % E.TILE - E.TILE // 2, (index // E.TILE + E.TILE // 2) % E.TILE - E.TILE // 2
    there = E._pool(across, 1).flatten(1).gather(1, index)
    textured = (b.abs() > 2 * tau).float().mean((1, 2)) >= E.TEXTURED
    judged = textured[:, None] & (torch.maximum(x.abs(), y.abs()) >= 1) & (tops >= E.PEAK)
    top = across.flatten(1).amax(1, keepdim=True)
    bad = judged & (there / top < 0.5 * tops / tops[:, :1])
    table = torch.cat([tops, there, x.float(), y.float(), judged.float(), bad.float(), textured[:, None].float(), top], 1)
    return int(bad.sum()), int(judged.sum()), table.to('cpu', torch.float32).numpy()


def gate(src: str, commit: str, out: str, run: str, shots: list[str], subset: set[str], red: str | None) -> None:
    """See the module's head: `gate`."""
    sys.path.insert(0, src)
    import cadence
    from cadence import cli, episode, evaluate as E, tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    import record as R
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    constants = {'commit': commit, **{k: getattr(cli, k) for k in ('BLOB', 'TORN', 'TORN_ONCE', 'CARRIED', 'DRAGGED', 'JUDGED',
                                                                    'WHOLE', 'SLOW', 'BORDER', 'HELD_BACK')},
                 **{k: getattr(E, k) for k in ('IDENTITY', 'PERSIST', 'WINDOW', 'REACH', 'CARRY', 'NEAR', 'ALONE', 'TILE',
                                               'PEAKS', 'PEAK', 'TEXTURED')},
                 'NEAR hex': float(E.NEAR).hex(), 'shares': list(GATE_SHARES), 'patches': list(GATE_PATCHES),
                 'kept': list(GATE_KEPT), 'tile': ['tops'] * 3 + ['there'] * 3 + ['x'] * 3 + ['y'] * 3 + ['judged'] * 3
                 + ['dragged'] * 3 + ['textured', 'across']}
    (Path(out) / 'gate-constants.json').write_text(json.dumps(constants, indent=1) + '\n')
    if shots == ['attempts']:
        shots = [str(s['shot']) for s in summary['shots'] if s['why'] and s['why'][0].endswith('one moving image')]
    timeline = R.instants_of(episode, summary)
    # a reference with a policy (cli.Policy, 12 Dec 2026) is asked as it was before: TODAY, and its case keeps main's keys
    today = {'policy': cli.TODAY} if hasattr(cli, 'TODAY') else {}
    share0, patch0, follows0, holds0, dragged0, made0 = E._share, E._patch, E._follows, E._holds, E.dragged, E.made_up
    state: dict = {}

    def share(mask):
        v = share0(mask)
        state['log'].mask('shares', mask, v.hex())
        return v

    def patch(mask):
        v = patch0(mask)
        state['log'].mask('patches', mask, v)
        return v

    def follows(frames, tracks, n, tau):
        got = follows0(frames, tracks, n, tau)
        log = state['log']
        log.follows.append({'n': n, 'tracks': {str(i): {kind: list(log.digest(d[i])[:2]) for kind, d in zip(('strict', 'may', 'lone'), got)
                                                         if i in d} for i in sorted(set(got[0]) | set(got[1]) | set(got[2]))}})
        return got

    def holds(frames, track, n, tau, others=()):
        got = holds0(frames, track, n, tau, others)
        state['log'].holds.append({'n': n, 'others': len(others), 'mask': list(state['log'].digest(got)[:2])})
        return got

    def dragged(before, here, after, tau):
        got = dragged0(before, here, after, tau)
        bad, judged, table = gate_tiles(E, before, here, after, tau)
        assert (bad, judged) == got, ((bad, judged), got)
        log = state['log']
        log.drags.append({'output': len(log.outputs) - 1, 'dragged': got[0], 'judged': got[1],
                          'tiles': 0 if table is None else len(table), 'offset': sum(len(x) for x in log.tiles) * 20})
        if table is not None:
            log.tiles.append(table)
        log.drag = [log.drag[0] + got[0], log.drag[1] + got[1]]
        log.outputs[-1]['drag'] = list(log.drag)
        return got

    def made_up(frames, tracks, at, classes=None, instants=None, out=None, still=None, stop=None, front=None, warped=None,
                **policy):
        state['args'] = (frames, tracks, classes, instants, still, front)

        def at_(t, *rest):
            state['log'].output(t)
            return at(t, *rest)
        return made0(frames, tracks, at_, classes, instants, out, still, stop, front, warped, **policy)

    for spec in shots:
        number, _, want = spec.partition(':')
        s = summary['shots'][int(number)]
        assert s['shot'] == int(number), (s['shot'], number)
        a, b = s['frames']
        if want:
            assert want == f'{a}-{b}', (spec, a, b)
        name = f'{Path(run).name[:4]}-{s["shot"]}'
        folder = Path(out) / 'gate' / name
        keep = name in subset
        if (folder / 'case.json').exists() and (not keep or (folder / 'masks.bits.gz').exists()):
            print(json.dumps({'name': name, 'done before': True}), flush=True)
            continue
        assert s['why'] and s['why'][0].endswith('one moving image'), (name, s['why'])
        folder.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        frames = R.shot_frames(episode, summary, a, b)
        found = T.estimate(frames, T.candidates(frames))
        briefs = [episode._brief(t) for t in found]
        if briefs != s['tracks']:
            print(json.dumps({'name': name, 'run': s['tracks'], 'now': briefs}), flush=True)
            sys.exit(f'{name}: the briefs of the tracks made now are not the run\'s')
        own = [t - a for t in timeline[int(number)][1]]
        count, size, lead = len(frames), list(frames.shape[-2:]), cli._lead(found)
        clock = dict.fromkeys(('layers', 'render', 'score', 'write'), 0.0)
        E._share, E._patch, E._follows, E._holds, E.dragged, E.made_up = share, patch, follows, holds, dragged, made_up
        try:
            state['log'] = stopped_log = GateLog(keep)
            kind, made, split, wrong = cli._attempt(frames, found, 'moved', own, None, cli.pieces(count), True, clock,
                                                    **today)
            unstopped_log = unstopped = None
            rows = made['frames']
            fired = bool(rows) and bool(cli._patch(rows[-1], False))
            if fired:
                sub, tr, classes, drawn, still, front = state['args']
                assert classes is None and still is None and front is None
                state['log'] = unstopped_log = GateLog(keep)
                warped = {}
                unstopped = E.made_up(sub, tr, cli.renderer('moved', sub, tr, None, warped), None, drawn, None, None, None, None, warped)
        finally:
            E._share, E._patch, E._follows, E._holds, E.dragged, E.made_up = share0, patch0, follows0, holds0, dragged0, made0
        tau = E.noise(frames, found)
        why = [s['why'][0]] + ([wrong] if wrong else []) + ([SWITCHED_OFF] if wrong and made['carried lasting'] > cli.CARRIED else [])
        expected = list(s['why'])
        if red == 'reason' and len(expected) > 1:
            expected[1] += ' (red)'
        mode = 'repeat' if wrong else 'moved'
        if why != expected or kind != 'moved' or mode != s.get('mode'):
            print(json.dumps({'name': name, 'run': s['why'], 'expected': expected, 'now': why, 'mode': s.get('mode')}), flush=True)
            sys.exit(f'{name}: the reason made now is not the run\'s')
        bits = lambda r: json.dumps(hexed(r), sort_keys=True)
        stop = len(rows) - 1 if fired else None
        if fired:
            urows = unstopped['frames']
            cut = rows[:-1] if red == 'cut' else rows
            first = next((k for k, r in enumerate(urows) if cli._patch(r, False)), None)
            if first != len(cut) - 1 or [bits(r) for r in cut] != [bits(r) for r in urows[:len(cut)]]:
                print(json.dumps({'name': name, 'stopped rows': len(cut), 'first crossing': first}), flush=True)
                sys.exit(f'{name}: the stopped rows are not the first unstopped rows to the bit')
            n_out = len(stopped_log.outputs)
            same = lambda x, y: json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
            assert same(stopped_log.outputs, unstopped_log.outputs[:n_out]), f'{name}: masks of the stopped outputs'
            assert same(stopped_log.follows, unstopped_log.follows[:len(stopped_log.follows)]), f'{name}: follows'
            assert same(stopped_log.holds, unstopped_log.holds[:len(stopped_log.holds)]), f'{name}: holds'
            assert same(stopped_log.drags, unstopped_log.drags[:len(stopped_log.drags)]), f'{name}: drags'
        log = unstopped_log or stopped_log
        rows_out = [o for o in log.outputs if o['t'] != math.floor(o['t'])]
        full = unstopped['frames'] if fired else rows
        assert len(rows_out) == len(full) and all(o['t'] == r['t'] for o, r in zip(rows_out, full)), name
        if mode == 'moved':
            assert made['made up'] == s['made up'] and made['moved'] == s['moved'], (name, made['made up'], s['made up'])
        scores = lambda m: hexed({k: v for k, v in m.items() if k not in ('frames', *POLICY_KEYS)})
        with open(folder / 'tracks.f64', 'wb') as f:
            for t in found:
                f.write(t.matrices.cpu().numpy().astype('<f8').tobytes())
        with open(folder / 'drag.f32', 'wb') as f:
            for table in log.tiles:
                f.write(table.astype('<f4').tobytes())
        if keep:
            with open(folder / 'frames.u16', 'wb') as f:
                for frame in frames:
                    f.write(R.hwc(frame))
            index = [k for k, o in enumerate(log.outputs) if o['t'] != math.floor(o['t'])]
            weight = lambda k: sum(log.outputs[k]['masks'].get(n, [0])[0] for n in ('bad', 'ghost', 'stuck', 'torn', 'carried'))
            chosen = set(index[:2] + index[-2:])
            if fired:
                chosen.add(index[stop])
            chosen |= set(sorted(index, key=lambda k: -weight(k))[:12])
            chosen |= set(sorted(index, key=lambda k: -log.outputs[k]['masks']['apart'][0])[:4])
            rest = [k for k in index if k not in chosen]
            chosen |= set(rest[::max(1, len(rest) // max(1, 30 - len(chosen)))][:max(0, 30 - len(chosen))])
            chosen = sorted(chosen)
            empty = np.zeros(size[0] * size[1] // 8, dtype=np.uint8)
            with gzip.open(folder / 'masks.bits.gz.part', 'wb') as f:
                for k in chosen:
                    for n in GATE_KEPT:
                        f.write(log.bits[k].get(n, empty).tobytes())
        doc = {'commit': commit, 'run': Path(run).name, 'shot': s['shot'], 'frames': [a, b], 'count': count, 'size': size,
               'instants': own, 'instants hex': [t.hex() for t in own], 'tau': tau, 'tau hex': tau.hex(),
               'tracks': [{'model': t.model, 'support': t.support, 'moves': cli.render.moves(t), 'brief': briefs[i]} for i, t in enumerate(found)],
               'lead': None if lead is None else next(i for i, t in enumerate(found) if t is lead),
               'rows': [hexed(r) for r in rows], 'scores': scores(made), 'stop': stop,
               'unstopped': None if not fired else {'rows': [hexed(r) for r in unstopped['frames']], 'scores': scores(unstopped),
                                                    'problem': cli.problem(unstopped)},
               'drag': [o['drag'] for o in log.outputs if o['t'] != math.floor(o['t'])],
               'problem': cli.problem(made), 'reason': wrong, 'why': why, 'mode': mode,
               'run record': {'mode': s.get('mode'), 'why': s['why'], 'made up': s.get('made up'), 'moved': s.get('moved')},
               'outputs': log.outputs, 'follows': log.follows, 'holds': log.holds, 'drags': log.drags,
               'stopped outputs': len(stopped_log.outputs),
               'masks': None if not keep else {'outputs': chosen, 'order': list(GATE_KEPT), 'bytes': size[0] * size[1] // 8},
               'checks': {'briefs': True, 'reason': True, 'prefix': True if fired else None, 'masks prefix': True if fired else None,
                          'run scores': True if mode == 'moved' else None, 'dragged made again': True},
               'seconds': round(time.time() - t0, 1)}
        (folder / 'case.json.part').write_text(json.dumps(doc) + '\n')
        if keep:
            (folder / 'masks.bits.gz.part').rename(folder / 'masks.bits.gz')
        (folder / 'case.json.part').rename(folder / 'case.json')
        print(json.dumps({'name': name, 'count': count, 'outputs': len(log.outputs), 'mode': mode, 'reason': wrong, 'stop': stop,
                          'rows': len(rows), 'unstopped rows': None if not fired else len(unstopped['frames']),
                          'tiles': sum(len(x) for x in log.tiles), 'kept': keep, 'seconds': doc['seconds'],
                          'gpu GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
        del frames, found, made, unstopped, stopped_log, unstopped_log, log
        torch.cuda.empty_cache()


def policy_case(src: str, commit: str, out: str, run: str, argv: list[str]) -> None:
    """See the module's head: `policy`."""
    import argparse
    import dataclasses
    sys.path.insert(0, src)
    import cadence
    from cadence import cli, episode, io, render, tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    import record as R
    parser = argparse.ArgumentParser(prog='analysis.py policy')
    parser.add_argument('--name')
    cli.policy_arguments(parser)
    args, shots = parser.parse_known_args(argv)
    policy = cli.policy_of(args)
    name = args.name or {cli.DEFAULT: 'default', cli.TODAY: 'today'}.get(policy)
    if name is None:
        sys.exit('a policy other than DEFAULT or TODAY needs --name')
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    if shots == ['attempts']:
        shots = [str(s['shot']) for s in summary['shots'] if s['why'] and s['why'][0].endswith('one moving image')]
    timeline = R.instants_of(episode, summary)
    bare0, attempt0, reads, last = cli._bare, cli._attempt, [], {}

    def bare(mask):
        # the deepest bare pixel of the whole output beside the block's depth `_bare` gives (review-ge's point 8)
        got = bare0(mask)
        rows, cols = torch.where(mask)
        h, w = mask.shape
        deepest = int((torch.minimum(torch.minimum(rows, h - 1 - rows), torch.minimum(cols, w - 1 - cols)) + 1).max()) if len(rows) else 0
        reads[-1].append(deepest)
        return got

    def attempt(*a, **k):
        # the made of the attempt with its rows (`choose` keeps a ruled out attempt's without them, in `tried`)
        reads.append([])
        got = attempt0(*a, **k)
        last['made'] = got[1]
        return got
    for spec in shots:
        number, _, want = spec.partition(':')
        s = summary['shots'][int(number)]
        assert s['shot'] == int(number), (s['shot'], number)
        a, b = s['frames']
        if want:
            assert want == f'{a}-{b}', (spec, a, b)
        case = f'{Path(run).name[:4]}-{s["shot"]}'
        folder = Path(out) / 'gate' / case
        if (folder / f'policy-{name}.json').exists():
            print(json.dumps({'name': case, 'done before': True}), flush=True)
            continue
        assert s['why'] and s['why'][0].endswith('one moving image'), (case, s['why'])
        folder.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        frames = R.shot_frames(episode, summary, a, b)
        found = T.estimate(frames, T.candidates(frames))
        briefs = [episode._brief(t) for t in found]
        if briefs != s['tracks']:
            print(json.dumps({'name': case, 'run': s['tracks'], 'now': briefs}), flush=True)
            sys.exit(f"{case}: the briefs of the tracks made now are not the run's")
        own = [t - a for t in timeline[int(number)][1]]
        written = []

        def sink(mode):
            items = []
            written.append((mode, items))

            @contextlib.contextmanager
            def opened():
                def feed(t, image):
                    items.append([t, hashlib.sha256(R.hwc(io.to_u16(image))).hexdigest()])
                    return image
                yield feed
            return opened()
        reads.clear()
        last.clear()
        cli._bare, cli._attempt = bare, attempt
        try:
            plan = cli.choose(frames, found, 'auto', own, sink, episode.LONGEST, policy=policy, levels=True)
        finally:
            cli._bare, cli._attempt = bare0, attempt0
        made = last.get('made')
        assert made is not None and (plan.mode != 'moved' or made is plan.made), (case, plan.mode, plan.why)
        edges = made.get('edges', {})
        deepest = reads[-1] if reads else []
        assert len(deepest) == len(edges), (case, len(deepest), len(edges))
        held = dict(zip(made['held'], made.get('held why', [])))
        rows = sorted(made['frames'] + made.get('held rows', []), key=lambda r: r['t'])
        why = next((w for w in reversed(plan.why) if w.startswith('moved ruled out: ')), None)
        doc = {'commit': commit, 'run': Path(run).name, 'shot': s['shot'], 'frames': [a, b], 'count': len(frames),
               'policy': {'name': name, **dataclasses.asdict(policy)},
               'instants': own, 'instants hex': [t.hex() for t in own],
               'level-free': {
                   'tau': made.get('tau'), 'rows': [hexed(r) for r in rows],
                   'edges': [{'t': float(t), 'bare': {'most': e[0][0], 'count': e[0][1], 'depth': e[0][2], 'deepest': d},
                              'pieces': [dict(zip(('m', 'side', 'start', 'depth', 'reading', 'mismatch'), q)) for q in e[1]]}
                             for (t, e), d in zip(edges.items(), deepest)],
                   'changes': made.get('changes')},
               'decision': {
                   'mode': plan.mode, 'why': plan.why,
                   'held': [{'t': t, 'whole': t == math.floor(t), 'why': w} for t, w in held.items()],
                   'local': bool(made.get('local')), 'fell back': bool(made.get('fell back')),
                   'fallback': why.removeprefix('moved ruled out: ') if made.get('fell back') else None,
                   'attempts': [[m, len(x)] for m, x in written],
                   'written': [{'t': t, 'sha256': h} for t, h in written[-1][1]]},
               'seconds': round(time.time() - t0, 1)}
        (folder / f'policy-{name}.json.part').write_text(json.dumps(doc) + '\n')
        (folder / f'policy-{name}.json.part').rename(folder / f'policy-{name}.json')
        print(json.dumps({'name': case, 'mode': plan.mode, 'held': len(held), 'local': doc['decision']['local'],
                          'fell back': doc['decision']['fell back'], 'outputs': len(written[-1][1]),
                          'seconds': doc['seconds'], 'gpu GiB': round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
        del frames, found, plan, made, rows, written
        torch.cuda.empty_cache()


def holds_survey(src: str, run: str, limit: int) -> None:
    """(wire2, T1) Every linked shot of a run (its candidates allow 0.5% or more, at most 360 frames), its frames decoded
    as the run decoded them, candidates and estimate run unchanged, the calls of tracks._holds counted (the tracer
    returns the original's answer); one line a shot. The first `limit` shots with a call end it."""
    sys.path.insert(0, src)
    import cadence
    from cadence import episode, tracks as T
    assert cadence.__file__.startswith(src), cadence.__file__
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads((Path(run) / 'shots.json').read_text())
    holds0, found = T._holds, 0
    for s in summary['shots']:
        a, b = s['frames']
        if b - a + 1 > 360 or b - a + 1 <= 3 or (s.get('candidates allow') or 0) < 0.005:
            continue
        calls = []
        T._holds = lambda *x, **k: calls.append(1) or holds0(*x, **k)
        try:
            source = episode.probe(summary['video'], summary['start'], summary['duration'])
            frames = None
            for k, frame in enumerate(episode.decode(source._replace(first=source.first + a, count=b - a + 1), 'cuda')):
                if frames is None:
                    frames = torch.empty((b - a + 1, *frame.shape), dtype=frame.dtype, device=frame.device)
                frames[k] = frame
            T.estimate(frames, T.candidates(frames))
        finally:
            T._holds = holds0
        print(json.dumps({'shot': s['shot'], 'frames': [a, b], 'holds': len(calls), 'mode': s.get('mode')}), flush=True)
        del frames
        torch.cuda.empty_cache()
        found += bool(calls)
        if found >= limit:
            break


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
    elif command == 'tracks':
        tracks(rest[0], rest[1], rest[2], rest[3], rest[4], rest[5:])
    elif command == 'spread':
        spread(rest[0], rest[1], rest[2], rest[3], rest[4:])
    elif command == 'order':
        order(rest[0], rest[1], rest[2], rest[3], rest[4:])
    elif command == 'gate':
        subset, red = set(), None
        if '--subset' in rest:
            k = rest.index('--subset')
            subset = set(Path(rest[k + 1]).read_text().split())
            rest = rest[:k] + rest[k + 2:]
        if '--red' in rest:
            k = rest.index('--red')
            red = rest[k + 1]
            rest = rest[:k] + rest[k + 2:]
        gate(rest[0], rest[1], rest[2], rest[3], rest[4:], subset, red)
    elif command == 'policy':
        policy_case(rest[0], rest[1], rest[2], rest[3], rest[4:])
    elif command == 'holds':
        holds_survey(rest[0], rest[1], int(rest[2]))
    elif command == 'link':
        survey = '--survey' in rest
        rest = [x for x in rest if x != '--survey']
        link(rest[0], rest[1], rest[2], rest[3], rest[4:], survey)
    else:
        raise SystemExit(__doc__)
