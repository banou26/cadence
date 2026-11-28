"""The reference's side of the scout's golden cases and verdict table, from a snapshot of the reference (never the
working tree), on the card, through ../run under the memory cap.

  golden.py table <shots.json> <snapshot src> <verifier log.jsonl> <out.jsonl> [--from <shot>]
  golden.py case <shots.json> <snapshot src> <verifier log.jsonl> <out dir> <shot> [<shot>...]
  golden.py time <shots.json> <snapshot src> <verifier log.jsonl> <out.json> <shot> [<shot>...]
  golden.py seeds | smoke | seedtable | constants ...   the seeds' cases: SEEDS_DOC below

table: one JSON line a shot, every shot of the run's shots.json: its kind as the run decided it, and the seed-free
first stage the tab ports, as numbers the tab must give again: the luma still test (spec 3.2: episode.still with the
luma for the three channels; its eight 30th percentiles, its threshold, the count of points outside on every consecutive
pair), the threshold picks of tracks._noise with m4 (the count of points the identity leaves over 4 codes), whether the
shot is free (every m4 at most 5184 of 518400: no seed can move a pick, so tau is 8/3 codes and the shot does not
step), and the bound B (out/agents/carbon1/stopbound/proof.txt) on every linked pair: at 8/3 codes and the shot's own
stride when free, else at the reference's tau and stride from the verifier's log. Counts are integers; thresholds are
given as the float32 the card compares with.

case: for each shot, its luma (`full`, float16, one file a frame), the half resolution luma of its first frame, the
identity's residual r0 of its first pick (float32), and the same numbers as a table line, in <out dir>/<shot>/.

time: the reference's own time for what the scout replaces, per shot, frames already on the card: episode.still (three
channels), tracks.candidates and tracks.reach, and the luma still test; torch.cuda.synchronize() around each, one
warm-up, best of three, with the card's other compute processes listed before and after.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EYE = torch.eye(3, dtype=torch.float64)
POINTS = 540 * 960


def load(src: str):
    sys.path.insert(0, src)
    import cadence
    from cadence import episode, geometry, tracks
    assert cadence.__file__.startswith(src), cadence.__file__
    return episode, geometry, tracks


def kind(shot: dict) -> str:
    why = (shot.get('why') or [''])[0]
    a, b = shot['frames']
    if b == a:
        return 'one frame'
    if why.startswith('nothing moves'):
        return 'still'
    if why.startswith('no moving track can carry'):
        return 'stopped'
    if why.startswith('no moving track was found'):
        return 'none'
    if why.startswith('no moving track carries'):
        return 'under'
    if shot.get('mode') in ('moved', 'layers'):
        return 'converted'
    if 'tracks' in shot:
        return 'refused'
    return 'passed: ' + why[:60]


def first_stage(tracks, geometry, full: torch.Tensor, ref: dict | None, keep: bool = False) -> dict:
    n = len(full)
    f32 = lambda x: float(np.float32(x))
    out: dict = {'n': n}
    if n < 2:
        return out
    picks8 = torch.linspace(0, n - 2, 8).long().tolist()
    low = []
    for k in picks8:
        d = (full[k + 1].float() - full[k].float()).abs().flatten()[::7]
        low.append(float(d.kthvalue(int(0.3 * len(d)) + 1).values))
    tau_s = float(np.clip(3.6 * float(np.median(low)), 3 / 255, 8 / 255))
    counts = []
    for k in range(n - 1):
        r, _ = geometry.interval_residual(full[k].float(), full[k + 1].float(), EYE)
        counts.append(int((r > tau_s).sum()))
    still = all(float((torch.tensor(c, dtype=torch.float32) / (1080 * 1920))) <= tracks.SUPPORT for c in counts)
    out |= {'still lows': low, 'still pairs': picks8, 'still tau': tau_s, 'still tau f32': f32(tau_s), 'still counts': counts,
            'luma still': still}
    starts = np.unique(np.linspace(0, max(n - 3, 0), 12).round().astype(int))
    picks = sorted({int(p) for q in starts for p in (q, q + 1) if p < n - 1})
    m4, r0s = [], {}
    for p in picks:
        r0 = tracks._readings(full[p:p + 1], full[p + 1:p + 2], EYE[None])[0][0]
        m4.append(int((~(r0 <= 4 / 255)).sum()))
        if keep and not r0s:
            r0s[p] = r0
    free = all(float(torch.tensor(c, dtype=torch.float32) / POINTS) < tracks.MOVES for c in m4)
    out |= {'picks': picks, 'm4': m4, 'free': free}
    if free:
        tau, stride, source = 8 / 3 / 255, max(s for s in tracks.STRIDES if s == 1 or (n - 1) // s >= tracks.COARSE), 'free'
    elif ref:
        tau, stride, source = ref['tau'], ref['stride'], 'reference'
    else:
        return out | {'r0': r0s} if keep else out
    lum = full[::stride]
    least = tracks._energy(torch.zeros(1, tracks.CELL, tracks.CELL, device=full.device), tau)[0, 0, 0]
    b = []
    for p in range(len(lum) - 1):
        r0 = tracks._readings(lum[p:p + 1], lum[p + 1:p + 2], EYE[None])[0][0]
        b.append(int((~(r0 <= tau) | (tracks._energy(r0[None], tau)[0] > 2 * least)).sum()))
    mean = math.fsum(float(torch.tensor(c, dtype=torch.float32) / POINTS) for c in b) / len(b)
    out |= {'B tau': tau, 'B tau f32': f32(tau), 'B tau2 f32': f32(tau * tau), 'B source': source, 'stride': stride,
            'B': b, 'B mean': mean}
    return out | {'r0': r0s} if keep else out


def main():
    mode, shots_json, src, log = sys.argv[1:5]
    episode, geometry, tracks = load(src)
    summary = json.loads(Path(shots_json).read_text())
    refs = {r['shot']: r for r in map(json.loads, Path(log).read_text().splitlines())}
    shots = summary['shots']
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    if mode == 'table':
        out = Path(sys.argv[5])
        start = int(sys.argv[sys.argv.index('--from') + 1]) if '--from' in sys.argv else 0
        todo = [s for s in shots if s['shot'] >= start]
        first = todo[0]['frames'][0]
        source = episode.probe(summary['video'], 0, summary['duration'])
        source = source._replace(first=source.first + first, count=todo[-1]['frames'][1] - first + 1)
        frames = episode.decode(source, 'cuda')
        with open(out, 'a') as f:
            at = first
            for s in todo:
                a, b = s['frames']
                full = []
                while at <= b:
                    frame = next(frames)
                    if at >= a:
                        full.append(tracks._levels(frame[None])[0])
                    at += 1
                row = {'shot': s['shot'], 'frames': [a, b], 'kind': kind(s), 'candidates allow': s.get('candidates allow')}
                if len(full) <= 360:
                    row |= first_stage(tracks, geometry, torch.cat(full), refs.get(s['shot']))
                else:
                    row['n'] = len(full)
                f.write(json.dumps(row) + '\n')
                f.flush()
                print(s['shot'], row['kind'], row['n'], row.get('luma still'), row.get('free'), row.get('B mean'), flush=True)
                del full
    elif mode == 'time':
        import subprocess
        import time
        out = Path(sys.argv[5])

        def jobs():
            q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'], capture_output=True, text=True).stdout
            found = []
            for line in q.strip().splitlines():
                pid = line.split(',')[0].strip()
                try:
                    args = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
                except OSError:
                    continue
                if any(k in args for k in ('python', 'ffmpeg', '.exe')) and int(pid) != os.getpid():
                    found.append(args[:90])
            return found

        import os
        results = {}
        for number in map(int, sys.argv[6:]):
            s = next(x for x in shots if x['shot'] == number)
            a, b = s['frames']
            source = episode.probe(summary['video'], 0, summary['duration'])
            source = source._replace(first=source.first + a, count=b - a + 1)
            frames = torch.stack(list(episode.decode(source, 'cuda')))

            def clocked(fn):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                value = fn()
                torch.cuda.synchronize()
                return time.perf_counter() - t0, value

            parts = {
                'episode.still': lambda: episode.still(frames),
                'candidates and reach': lambda: tracks.reach(tracks.candidates(frames)),
                'the seed-free scout in torch (luma, still test, picks, bound)': lambda: first_stage(tracks, geometry, tracks._levels(frames)[0], None),
            }
            row = {'shot': number, 'n': len(frames), 'jobs before': jobs()}
            for name, fn in parts.items():
                clocked(fn)
                runs = [clocked(fn)[0] for _ in range(3)]
                row[name] = {'best s': min(runs), 'runs s': runs}
            row['jobs after'] = jobs()
            results[number] = row
            print(json.dumps(row), flush=True)
            del frames
            torch.cuda.empty_cache()
        out.write_text(json.dumps(results, indent=1))
    elif mode == 'case':
        out = Path(sys.argv[5])
        for number in map(int, sys.argv[6:]):
            s = next(x for x in shots if x['shot'] == number)
            a, b = s['frames']
            source = episode.probe(summary['video'], 0, summary['duration'])
            source = source._replace(first=source.first + a, count=b - a + 1)
            full = torch.cat([tracks._levels(frame[None])[0] for frame in episode.decode(source, 'cuda')])
            folder = out / str(number)
            folder.mkdir(parents=True, exist_ok=True)
            for i, frame in enumerate(full):
                frame.cpu().numpy().astype('<f2').tofile(folder / f'full-{i}.f16')
            F.avg_pool2d(full[:1].float(), 2)[0, 0].cpu().numpy().astype('<f4').tofile(folder / 'half-0.f32')
            row = {'shot': number, 'frames': [a, b], 'kind': kind(s)} | first_stage(tracks, geometry, full, refs.get(number), keep=True)
            for p, r0 in row.pop('r0', {}).items():
                r0.cpu().numpy().astype('<f4').tofile(folder / f'r0-{p}.f32')
                row['r0 pick'] = p
            (folder / 'case.json').write_text(json.dumps(row | {'commit': (Path(src).parent / 'COMMIT').read_text().strip()}))
            print(number, row['kind'], row['n'], row.get('luma still'), row.get('free'), row.get('B mean'), flush=True)


# ---- the seeds: decision level for golden shots, every intermediate of smoke pairs, a table, the constants ----

SEEDS_DOC = """
  golden.py seeds <shots.json> <snapshot src> <out dir> [--luma <dir>] <shot> [<shot>...]
  golden.py smoke <shots.json> <snapshot src> <out dir> <shot>:<pair>[,<pair>...] [...]
  golden.py seedtable <shots.json> <snapshot src> <verdicts.json> <out.jsonl> [--served <video>] [--from <shot>] [--shots a,b,...]
  golden.py constants <snapshot src> <seeds dir> <out.json>

seeds: per shot, under <out dir>/seeds/<shot>/: its luma (full-<k>.f16, unless --luma names stored tab luma, read from
<dir>/<shot>/<k>.f16), and case.json, the decision level of tracks.candidates and tracks.reach: tau, stepped, the stride,
every pick of _noise (its seeds, its first gain, moves, the rounds of the threshold with the count of `ok`, the two order
statistics and the quantile), every linked pair (its 64 slots with the next top of each window, the 41 peaks of the
scale search, the best, the start and the zoom after each refinement, its seeds, each pass's cover steps, pruning
supports and refined matrices, its final candidates and supports as counts, its bound B at tau), the refinements' unions
and strides, the reach. decisive-<pair>.u8 holds the final decisive count of each cell (K x 135 x 240). The dump runs the
snapshot untouched first and asserts that its recording copies give the same Candidates to the bit.
smoke: as seeds, and for the named pairs (indices of linked pairs) every intermediate the tab's tests read: half and
quarter of both frames, their high passes, the 3 x 3 mean of frame b, the 24 correlation surfaces as the card made them
and in float64, the 41 moved maps and the 41 surfaces of the scale search, and the refinements step by step.
seedtable: one line a shot that reaches the seeds: tau, stepped, the stride, the pairs, the reach, and per pair its
largest moving support (a count). --served feeds the luma of the Y plane as the dev server serves it (ffmpeg, gray10le,
host.lumaTable(10)).
constants: the 41 scales, the six Hann windows as the card makes them, the windows, the first stage's constants, and
100 cases of _dedupe from the seeds dumps.
"""


def f32bits(x: float) -> int:
    return int(np.array(x, dtype='<f4').view('<u4'))


def counts(shares) -> list[int]:
    return [int(round(float(s) * POINTS)) for s in shares]


def m9(m) -> list[float]:
    return [float(v) for v in np.asarray(m, dtype=np.float64).reshape(-1)]


def recording(tracks, geometry, smoke: set[int] | None = None):
    """Copies of the snapshot's first stage functions that record what they compute: the same operations in the same
    order, so the same bits (main() asserts it). `smoke` names linked pairs whose intermediates are kept as arrays."""
    rec: dict = {'translations': [], 'zooms': [], 'align': [], 'cover': [], 'decisive': [], 'noise': None, 'arrays': {},
                 'phase': 'noise', 'pair': 0}
    orig = {n: getattr(tracks, n) for n in ('_peaks', '_translations', '_zooms', '_align', '_cover', '_decisive', '_noise')}
    F_ = F

    def surface(a, b, dtype):
        h, w = a.shape[-2:]
        win = torch.hann_window(h, periodic=False, device=a.device)[:, None] * torch.hann_window(w, periodic=False, device=a.device)
        xa, xb = (a - a.mean((-2, -1), keepdim=True)) * win, (b - b.mean((-2, -1), keepdim=True)) * win
        fa, fb = torch.fft.rfft2(xa.to(dtype)), torch.fft.rfft2(xb.to(dtype))
        cross = fb * fa.conj()
        return torch.fft.irfft2(cross / (cross.abs() + 1e-12), s=(h, w)).float()

    def next_top(r, count):
        top = r == F_.max_pool2d(F_.pad(r[:, None], (2, 2, 2, 2), mode='circular'), 5, 1)[:, 0]
        heights, _ = torch.where(top, r, -1.0).flatten(1).topk(count + 1)
        return heights[:, -1].tolist()

    def smoke_index(i):
        """The linked pair index of row i of the batch now in _seeds, when it is a smoke pair."""
        if smoke is None or rec['phase'] != 'pairs':
            return None
        q = rec['pair'] + i
        return q if q in smoke else None

    def translations(a, b):
        ha, hb, windows = tracks._highpass(a)[:, 0], tracks._highpass(b)[:, 0], tracks._windows(*a.shape[-2:])
        found, nexts = [], []
        for w_, (rows, cols, count, _) in enumerate(windows):
            s, h = tracks._peaks(ha[:, rows, cols], hb[:, rows, cols], count)
            found.append(torch.cat([s, h[..., None]], -1))
            r = surface(ha[:, rows, cols], hb[:, rows, cols], torch.float32)
            nexts.append(next_top(r, count))
            for i in range(len(a)):
                q = smoke_index(i)
                if q is not None:
                    rec['arrays'][f'r32-{q}-{w_}'] = r[i].cpu().numpy()
                    rec['arrays'][f'r64-{q}-{w_}'] = surface(ha[i:i + 1, rows, cols], hb[i:i + 1, rows, cols], torch.float64)[0].cpu().numpy()
        found = torch.cat(found, 1)
        least = [x for *_, count, x in windows for _ in range(count)]
        out = [[(2 * dx, 2 * dy, v) for (dx, dy, v), x in zip(row, least) if v >= x] for row in found.tolist()]
        for i, row in enumerate(found.tolist()):
            rec['translations'].append({'slots': row, 'next': [n[i] for n in nexts]})
            q = smoke_index(i)
            if q is not None:
                for name, x in (('half-a', a[i, 0]), ('half-b', b[i, 0]), ('high-a', ha[i]), ('high-b', hb[i])):
                    rec['arrays'][f'{name}-{q}'] = x.cpu().numpy()
        return out

    def zooms(a, b, scale=2 / 255):
        qa, qb = F_.avg_pool2d(a, 2), F_.avg_pool2d(b, 2)
        ha, hb = tracks._highpass(qa), tracks._highpass(qb)
        c = ((qa.shape[-1] - 1) / 2, (qa.shape[-2] - 1) / 2)
        scales = [math.exp(0.01 * k) for k in range(-tracks.SCALES, tracks.SCALES + 1)]
        zs = tracks._card(torch.stack([geometry.about(geometry.similarity(k, 0, 0, 0), *c) for k in scales]), qa.device)
        init, rows = [], []
        for i in range(len(a)):
            moved, _ = tracks._sample(hb[i:i + 1].expand(len(scales), -1, -1, -1), zs)
            shifts, heights = tracks._peaks(ha[i:i + 1, 0], moved[:, 0], 1)
            best = heights[:, 0].argmax().view(1)
            m = zs[best][0].clone()
            m[:2, 2] += m[:2, :2] @ shifts[best, 0][0].double()
            init.append(m)
            rows.append({'scale': torch.cat([shifts[:, 0], heights], -1).tolist(), 'best': int(best), 'start': m9(m.cpu())})
            q = smoke_index(i)
            if q is not None:
                rec['arrays'][f'quarter-a-{q}'] = qa[i, 0].cpu().numpy()
                rec['arrays'][f'quarter-b-{q}'] = qb[i, 0].cpu().numpy()
                rec['arrays'][f'qhigh-a-{q}'] = ha[i, 0].cpu().numpy()
                rec['arrays'][f'qhigh-b-{q}'] = hb[i, 0].cpu().numpy()
                rec['arrays'][f'moved-{q}'] = moved[:, 0].cpu().numpy()
                rec['arrays'][f'zr32-{q}'] = surface(ha[i:i + 1, 0], moved[:, 0], torch.float32).cpu().numpy()
                rec['arrays'][f'zr64-{q}'] = surface(ha[i:i + 1, 0], moved[:, 0], torch.float64).cpu().numpy()
        rec['zoom stage'] = 'Q'
        found = tracks._align(qa, qb, torch.stack(init), torch.ones_like(qa), 'similarity', scale)
        rec['zoom stage'] = 'H'
        found = tracks._align(a, b, tracks._finer(found), torch.ones_like(a), 'similarity', scale)
        rec['zoom stage'] = None
        out = list(tracks._finer(found).cpu())
        for i, row in enumerate(rows):
            row['zoom'] = m9(out[i])
            rec['zooms'].append(row)
        return out

    def align(a, b, m, weight, model, scale, iters=10):
        (h, w), s = a.shape[-2:], max(a.shape[-2:]) / 2
        stack = torch.cat([b, F_.pad(b[..., 2:] - b[..., :-2], (1, 1)) / 2, F_.pad(b[..., 2:, :] - b[..., :-2, :], (0, 0, 1, 1)) / 2], 1)
        union = (weight.flatten(1) > 0.05).any(0).nonzero()[:, 0]
        at = union[::max(1, len(union) // tracks.POINTS)]
        ys, xs = (at // w).float(), (at % w).float()
        a, weight = a.flatten(1)[:, at], weight.flatten(1)[:, at]
        m = tracks._card(m.to(torch.float64), a.device).clone()
        entry = {'stage': rec.get('zoom stage') or rec['phase'], 'model': model, 'scale': scale, 'size': [h, w], 'jobs': len(m),
                 'union': len(union), 'k': max(1, len(union) // tracks.POINTS), 'points': len(at), 'in': [m9(x) for x in m.cpu()]}
        steps = []
        offset = torch.zeros(len(m), 1, device=a.device)
        for it in range(iters):
            c = scale * 8 ** (1 - it / max(iters - 1, 1))
            mf = m.float()[:, :, :, None]
            d = mf[:, 2, 0] * xs + mf[:, 2, 1] * ys + mf[:, 2, 2]
            sx = (mf[:, 0, 0] * xs + mf[:, 0, 1] * ys + mf[:, 0, 2]) / d
            sy = (mf[:, 1, 0] * xs + mf[:, 1, 1] * ys + mf[:, 1, 2]) / d
            grid = torch.stack([sx * 2 / (w - 1) - 1, sy * 2 / (h - 1) - 1], -1)[:, None]
            bw, bx, by = F_.grid_sample(stack, grid, mode='bicubic', align_corners=True, padding_mode='border')[:, :, 0].unbind(1)
            valid = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
            r = bw + offset - a
            wt = valid * weight / (1 + (r / c) ** 2) ** 2
            xn, yn = (sx - (w - 1) / 2) / s, (sy - (h - 1) / 2) / s
            zoom = [bx * xn + by * yn, by * xn - bx * yn] if model == 'similarity' else []
            jac = torch.stack([bx, by] + zoom + [torch.ones_like(bx)], 1)
            wj = jac * wt[:, None]
            hess = (wj @ jac.transpose(1, 2)).double()
            grad = (wj @ r[:, :, None]).double()
            eye = torch.eye(hess.shape[-1], dtype=hess.dtype, device=hess.device)
            hess = hess + eye * (1e-6 * hess.diagonal(0, 1, 2).mean(-1)[:, None, None] + 1e-12)
            step = -torch.linalg.solve_ex(hess, grad)[0][..., 0]
            m = tracks._update(step[:, :-1], model, (h, w)) @ m
            offset = offset + step[:, -1:].float()
            if rec.get('steps'):
                one = {'m': [m9(x) for x in m.cpu()]}
                if it == 0:
                    pick = torch.linspace(0, len(at) - 1, min(1000, len(at))).long()
                    one |= {'hess': hess.cpu().tolist(), 'grad': grad[..., 0].cpu().tolist(), 'at': at[pick].tolist(),
                            'sx': sx[:, pick].cpu().tolist(), 'sy': sy[:, pick].cpu().tolist(), 'bw': bw[:, pick].cpu().tolist(),
                            'bx': bx[:, pick].cpu().tolist(), 'by': by[:, pick].cpu().tolist()}
                steps.append(one)
        entry['out'] = [m9(x) for x in m.cpu()]
        if steps:
            entry['steps'] = steps
        rec['align'].append(entry)
        return m

    def cover(e, least=tracks.LEAST):
        keep = orig['_cover'](e, least)
        if least == tracks.LEAST:
            covered, steps = e[0].clone(), []
            for _ in range(len(e) - 1):
                gain = (e & ~covered).sum((1, 2))
                best = int(gain.argmax(0))
                steps.append([best, int(gain[best])])
                covered |= e[best]
            rec['cover'].append({'into': len(e), 'steps': steps, 'keep': keep})
        return keep

    def decisive(r, shown, valid, energy, tau):
        d = orig['_decisive'](r, shown, valid, energy, tau)
        rec['decisive'].append([int(x) for x in d.sum((1, 2)).tolist()])
        return d

    def noise(lum, half, size, count=12):
        starts = np.unique(np.linspace(0, max(len(lum) - 3, 0), count).round().astype(int))
        picks = sorted({p for q in starts for p in (q, q + 1) if p < len(lum) - 1})
        moves, rs, info = {}, [], {}
        n0 = len(rec['zooms'])
        for p, (ms, models) in zip(picks, tracks._seeds(half[picks], half[[p + 1 for p in picks]], size)):
            r, _, valid = tracks._readings(lum[p:p + 1], lum[p + 1:p + 2], ms)
            r = torch.where(valid, r, 1.0)
            moves[p] = len(tracks._cover(r <= 4 / 255, tracks.MOVES)) > 1
            e = r <= 4 / 255
            gain = int((e[1:] & ~e[0]).sum((1, 2)).max()) if len(e) > 1 else 0
            info[p] = {'seeds': [[k, m9(m)] for k, m in zip(models, ms.cpu())], 'gain': gain, 'moves': moves[p]}
            if moves[p] and not torch.equal(lum[p], lum[p + 1]):
                rs.append((p, r.gather(0, tracks._cells(r).argmin(0, keepdim=True))[0]))
        seeded = {'translations': rec['translations'][:], 'zooms': rec['zooms'][n0:]}
        rec['translations'].clear()
        del rec['zooms'][n0:]
        tau, rounds = 8 / 3 / 255, []
        for _ in range(2):
            per, rows = [], {}
            for p, r in rs:
                ok = -F_.max_pool2d(-(r <= 3 * tau)[None, None].float(), 5, 1, 2)[0, 0] > 0.5
                if ok.any():
                    values = r[ok]
                    q = float(values.quantile(0.995))
                    n = len(values)
                    rank = float(np.float32(0.995)) * (n - 1)
                    lo, hi = math.floor(rank), math.ceil(rank)
                    ordered = values.sort().values
                    rows[p] = {'ok': n, 'lo': lo, 'hi': hi, 'vlo': f32bits(float(ordered[lo])), 'vhi': f32bits(float(ordered[hi])),
                               'q': f32bits(q)}
                    per.append(q)
                else:
                    rows[p] = {'ok': 0}
                    per.append(3 * tau)
            tau = float(np.median(per)) if per else tau
            rounds.append({'per': rows, 'tau': tau})
        out = max(tau, 0.25 / 255), sum(moves[q] != moves.get(q + 1, moves[q]) for q in starts) >= 3
        rec['noise'] = {'starts': [int(q) for q in starts], 'picks': [int(p) for p in picks], 'info': {int(p): v for p, v in info.items()},
                        'rounds': [{'per': {int(p): v for p, v in r['per'].items()}, 'tau': r['tau']} for r in rounds], 'seeded': seeded}
        rec['phase'] = 'pairs'
        return out

    def install():
        tracks._translations, tracks._zooms, tracks._align = translations, zooms, align
        tracks._cover, tracks._decisive, tracks._noise = cover, decisive, noise

    def restore():
        for n, fn in orig.items():
            setattr(tracks, n, fn)

    return rec, install, restore


def same_candidates(x, y) -> list[str]:
    """Where two Candidates differ, to the bit."""
    out = [k for k in ('tau', 'stepped', 'stride') if getattr(x, k) != getattr(y, k)]
    if len(x.pairs) != len(y.pairs):
        return out + ['pairs']
    for q, (p, o) in enumerate(zip(x.pairs, y.pairs)):
        if p.models != o.models or not torch.equal(p.matrices, o.matrices) or not torch.equal(p.support, o.support) or not torch.equal(p.decisive, o.decisive):
            out.append(f'pair {q}')
    return out


def shot_luma(episode, tracks, summary, shot: dict, luma_dir: str | None):
    a, b = shot['frames']
    if luma_dir:
        frames = [torch.from_numpy(np.fromfile(Path(luma_dir) / str(shot['shot']) / f'{k}.f16', dtype='<f2').reshape(1, 1, 1080, 1920))
                  for k in range(b - a + 1)]
        return torch.cat(frames).cuda()
    source = episode.probe(summary['video'], 0, summary['duration'])
    source = source._replace(first=source.first + a, count=b - a + 1)
    return torch.cat([tracks._levels(frame[None])[0] for frame in episode.decode(source, 'cuda')])


def served_luma(video: str, first: int, n: int) -> torch.Tensor:
    """The luma of frames first .. first + n - 1 as the page builds it from the Y plane the dev server serves
    (vite.config.ts: ffmpeg, gray10le, seeked as episode.decode seeks), through host.lumaTable(10)."""
    import subprocess
    t = max(0.0, (first - 0.5) * 1001 / 24000)
    y = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-threads', '4', '-ss', f'{t:.6f}', '-i', video, '-map', '0:v:0',
                        '-frames:v', str(n), '-fps_mode', 'passthrough', '-enc_time_base', 'demux', '-vf', 'extractplanes=y',
                        '-f', 'rawvideo', '-pix_fmt', 'gray10le', '-'], capture_output=True, check=True).stdout
    codes = np.frombuffer(y, dtype='<u2').reshape(n, 1, 1080, 1920)
    table = (65283 / 65535 * (np.arange(1024, dtype=np.float64) - 64) / 876).astype(np.float16)
    return torch.from_numpy(table[codes]).cuda()


def seeds_case(tracks, geometry, full: torch.Tensor, smoke: set[int] | None = None) -> tuple[dict, dict]:
    """The decision level of the first stage on `full` (N, 1, H, W) half precision luma, and the arrays of `smoke`."""
    luma = tracks._luma
    tracks._luma = lambda frames: frames.float()
    try:
        plain = tracks.candidates(full)
        rec, install, restore = recording(tracks, geometry, smoke)
        install()
        try:
            rec['steps'] = bool(smoke)
            first = candidates_recorded(tracks, full, rec)
        finally:
            restore()
    finally:
        tracks._luma = luma
    differ = same_candidates(plain, first)
    assert not differ, f'the recording copies differ from the snapshot: {differ}'
    reach = tracks.reach(first)
    lum = first.full[::first.stride]
    least = tracks._energy(torch.zeros(1, tracks.CELL, tracks.CELL, device=full.device), first.tau)[0, 0, 0]
    bounds = []
    for p in range(len(lum) - 1):
        r0 = tracks._readings(lum[p:p + 1], lum[p + 1:p + 2], EYE[None])[0][0]
        bounds.append(int((~(r0 <= first.tau) | (tracks._energy(r0[None], first.tau)[0] > 2 * least)).sum()))
    pairs = rebuild_pairs(rec, first)
    for q, p in enumerate(pairs):
        p['B'] = bounds[q]
    noise = rec['noise']
    picks = []
    for p in noise['picks']:
        info = noise['info'][p]
        picks.append({'p': p, **info})
    case = {
        'n': len(full), 'tau': repr(first.tau), 'tau f32': f32bits(first.tau), 'stepped': first.stepped, 'stride': first.stride,
        'starts': noise['starts'], 'picks': picks, 'rounds': [{'tau': repr(r['tau']), 'per': {str(k): v for k, v in r['per'].items()}} for r in noise['rounds']],
        'seeded picks': noise['seeded'], 'pairs': pairs, 'chunks': rec['chunks'], 'reach': repr(reach), 'allows': reach,
        'zoom align': [a for a in rec['align'] if a['stage'] in ('Q', 'H')],
    }
    arrays = dict(rec['arrays'])
    for q, p in enumerate(first.pairs):
        arrays[f'decisive-{q}'] = (p.decisive.numpy() * 16).round().astype(np.uint8)
    return case, arrays


def candidates_recorded(tracks, full, rec):
    """tracks.candidates with the pair index of each _seeds batch known to the recorder (for the smoke arrays)."""
    size = tuple(full.shape[-2:])
    fullq, half = tracks._levels(full)
    tau, stepped = tracks._noise(fullq, half, size)
    stride = 1 if stepped else max(s for s in tracks.STRIDES if s == 1 or (len(full) - 1) // s >= tracks.COARSE)
    low = half[::stride]
    seeds_ = []
    a, b = low[:-1], low[1:]
    for i in range(0, len(a), 16):
        rec['pair'] = i
        seeds_ += tracks._seeds(a[i:i + 16], b[i:i + 16], size)
    rec['pair'] = 0
    rec['seeds'] = seeds_
    n_align = len(rec['align'])
    n_cover, n_dec = len(rec['cover']), len(rec['decisive'])
    rec['phase'] = 'pairs refine'
    pairs = tracks._pairs(fullq[::stride], low, seeds_, tau)
    rec['pairs align'] = rec['align'][n_align:]
    rec['pairs cover'] = rec['cover'][n_cover:]
    rec['pairs decisive'] = rec['decisive'][n_dec:]
    return tracks.Candidates(fullq, tau, stepped, stride, pairs)


def rebuild_pairs(rec, first) -> list[dict]:
    """Each linked pair's seeds and passes from the calls recorded, in the order _pairs makes them."""
    seeds_, out = rec['seeds'], []
    for q, (ms, models) in enumerate(seeds_):
        t, z = rec['translations'][q], rec['zooms'][q]
        out.append({'a': q * first.stride, 'b': (q + 1) * first.stride, 'slots': t['slots'], 'next': t['next'], 'scale': z['scale'],
                    'best': z['best'], 'start': z['start'], 'zoom': z['zoom'],
                    'seeds': [[k, m9(m)] for k, m in zip(models, ms.cpu())], 'passes': []})
    covers, decs, aligns = iter(rec['pairs cover']), iter(rec['pairs decisive']), iter(rec['pairs align'])
    chunks = []
    for first_ in range(0, len(seeds_), 8):
        todo = [[list(models), [m9(m) for m in ms.cpu()]] for ms, models in seeds_[first_:first_ + 8]]
        for it in range(3):
            jobs = []
            for i, item in enumerate(todo):
                models, ms = item
                c = next(covers)
                keep = c['keep']
                models, ms = [models[k] for k in keep], [ms[k] for k in keep]
                prunes = []
                while True:
                    support = next(decs)
                    prunes.append(support)
                    weakest = min(range(1, len(support)), key=support.__getitem__, default=0)
                    if not weakest or float(np.float32(support[weakest] / POINTS)) >= 0.002:
                        break
                    models, ms = [m for k, m in enumerate(models) if k != weakest], [m for k, m in enumerate(ms) if k != weakest]
                item[:] = [models, ms]
                out[first_ + i]['passes'].append({'into': c['into'], 'cover': c['steps'], 'keep': keep, 'prunes': prunes, 'models': models[:]})
                jobs += [(i, k) for k in range(1, len(models))]
            if it == 2:
                break
            for model in ('translation', 'similarity'):
                these = [(i, k) for i, k in jobs if todo[i][0][k] == model]
                if not these:
                    continue
                call = next(aligns)
                assert call['model'] == model and call['jobs'] == len(these), (call['model'], model, call['jobs'], len(these))
                chunks.append({'first': first_, 'pass': it, 'model': model, 'union': call['union'], 'k': call['k'],
                               'jobs': [[first_ + i, k] for i, k in these]} | ({'steps': call['steps']} if 'steps' in call else {}))
                for (i, k), m in zip(these, call['out']):
                    full = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]]) @ np.array(m).reshape(3, 3) @ np.linalg.inv([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]])
                    todo[i][1][k] = m9(full)
                    out[first_ + i]['passes'][-1].setdefault('refined', {})[str(k)] = m9(full)
    rec['chunks'] = chunks
    for q, p in enumerate(first.pairs):
        out[q]['final'] = {'models': list(p.models), 'matrices': [m9(m) for m in p.matrices], 'supports': counts(p.support.tolist())}
        assert out[q]['passes'][-1]['models'] == list(p.models), (q, out[q]['passes'][-1]['models'], p.models)
    return out


def write_case(folder: Path, case: dict, arrays: dict, full: torch.Tensor | None, commit: str):
    folder.mkdir(parents=True, exist_ok=True)
    if full is not None:
        for k, frame in enumerate(full):
            target = folder / f'full-{k}.f16'
            if not target.exists():
                frame.cpu().numpy().astype('<f2').tofile(target)
    files = {}
    for name, x in arrays.items():
        x = np.ascontiguousarray(x)
        suffix = {np.dtype('float32'): 'f32', np.dtype('uint8'): 'u8', np.dtype('float16'): 'f16'}[x.dtype]
        path = folder / f'{name}.{suffix}'
        x.astype(x.dtype.newbyteorder('<')).tofile(path)
        files[name] = {'file': path.name, 'shape': list(x.shape), 'type': suffix}
    (folder / 'case.json').write_text(json.dumps(case | {'arrays': files, 'commit': commit}))


def seeds_main(argv: list[str]):
    mode = argv[0]
    if mode == 'constants':
        return constants_main(argv[1:])
    if mode == 'seedtable':
        return seedtable_main(argv[1:])
    shots_json, src = argv[1], argv[2]
    out = Path(argv[3])
    rest = argv[4:]
    luma_dir = None
    if '--luma' in rest:
        i = rest.index('--luma')
        luma_dir = rest[i + 1]
        rest = rest[:i] + rest[i + 2:]
    episode, geometry, tracks = load(src)
    commit = (Path(src).parent / 'COMMIT').read_text().strip()
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads(Path(shots_json).read_text())
    shots = {s['shot']: s for s in summary['shots']}
    for arg in rest:
        number, _, named = arg.partition(':')
        smoke = {int(q) for q in named.split(',')} if mode == 'smoke' and named else None
        s = shots[int(number)]
        full = shot_luma(episode, tracks, summary, s, luma_dir)
        case, arrays = seeds_case(tracks, geometry, full, smoke)
        if smoke:
            for q in sorted(smoke):
                pair = case['pairs'][q]
                lum = full[pair['b']].float()
                arrays[f'mean3-{q}'] = F.avg_pool2d(lum[None], 3, 1, 1, count_include_pad=False)[0, 0].cpu().numpy()
        case |= {'shot': s['shot'], 'frames': s['frames'], 'kind': kind(s), 'candidates allow': s.get('candidates allow'),
                 'luma': 'tab' if luma_dir else 'reference', 'smoke': sorted(smoke) if smoke else []}
        folder = out / ('tab' if luma_dir else 'seeds') / str(s['shot'])
        write_case(folder, case, arrays, None if luma_dir else full, commit)
        print(s['shot'], case['kind'], case['n'], 'tau', float(case['tau']) * 255, 'stride', case['stride'], 'stepped', case['stepped'],
              'reach', case['allows'], 'pairs', len(case['pairs']), flush=True)
        del full, case, arrays
        torch.cuda.empty_cache()


def reaches_seeds(r: dict) -> bool:
    """Whether the tab's seed-free scout sends a shot of verdicts.json on to the seeds (not short, passed, still or bound)."""
    if r['n'] <= 3 or r['n'] > 360 or r.get('lumaStill'):
        return False
    return not (r.get('Bsource') == 'free' and r['m4max'] <= 5080 and r['Bmean'] < 0.0045)


def seedtable_main(argv: list[str]):
    shots_json, src, verdicts_json, out_path = argv[:4]
    served = argv[argv.index('--served') + 1] if '--served' in argv else None
    start = int(argv[argv.index('--from') + 1]) if '--from' in argv else 0
    chosen = {int(x) for x in argv[argv.index('--shots') + 1].split(',')} if '--shots' in argv else None
    episode, geometry, tracks = load(src)
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    summary = json.loads(Path(shots_json).read_text())
    rows = {r['shot']: r for r in json.loads(Path(verdicts_json).read_text())['shots']}
    out = Path(out_path)
    done = {json.loads(line)['shot'] for line in out.read_text().splitlines()} if out.exists() else set()
    # the shot's own luma is made by the reference's _luma; only then is luma fed as frames whose luma is themselves
    own, fed = tracks._luma, lambda frames: frames.float()
    for s in summary['shots']:
        r = rows[s['shot']]
        if s['shot'] < start or s['shot'] in done or not reaches_seeds(r) or (chosen is not None and s['shot'] not in chosen):
            continue
        a, b = s['frames']
        tracks._luma = own
        full = served_luma(served, a, b - a + 1) if served else shot_luma(episode, tracks, summary, s, None)
        tracks._luma = fed
        first = tracks.candidates(full)
        reach = tracks.reach(first)
        lum = first.full[::first.stride]
        least = tracks._energy(torch.zeros(1, tracks.CELL, tracks.CELL, device=full.device), first.tau)[0, 0, 0]
        bounds = []
        for p in range(len(lum) - 1):
            r0 = tracks._readings(lum[p:p + 1], lum[p + 1:p + 2], EYE[None])[0][0]
            bounds.append(int((~(r0 <= first.tau) | (tracks._energy(r0[None], first.tau)[0] > 2 * least)).sum()))
        best = [max(counts(p.support[1:].tolist())) if len(p.support) > 1 else 0 for p in first.pairs]
        row = {'shot': s['shot'], 'n': len(full), 'kind': r['kind'], 'luma': 'served' if served else 'reference', 'tau': repr(first.tau),
               'stepped': first.stepped, 'stride': first.stride, 'pairs': len(first.pairs), 'B': bounds,
               'skipped': sum(c < 1037 for c in bounds), 'reach': repr(reach), 'best': best}
        with open(out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(s['shot'], r['kind'], len(full), f'{reach:.5f}', r.get('reach'), flush=True)
        del full, first
        torch.cuda.empty_cache()


def constants_main(argv: list[str]):
    src, seeds_dir, out_path = argv[:3]
    episode, geometry, tracks = load(src)
    lengths = [960, 540, 480, 270, 240, 135]
    hann = {str(n): torch.hann_window(n, periodic=False, device='cuda').cpu().numpy().view('<u4').tolist() for n in lengths}
    gen = torch.Generator(device='cuda').manual_seed(20261126)
    quantiles = []
    for n in sorted({1, 2, 3, 7, 200, 201, 1000, 4097, 65536, 131802, 518400} | {int(x) for x in np.geomspace(5, 518400, 29)}):
        x = torch.rand(n, generator=gen, device='cuda') * 0.03
        q = float(x.quantile(0.995))
        rank = float(np.float32(0.995)) * (n - 1)
        o = x.sort().values
        lo, hi = math.floor(rank), math.ceil(rank)
        quantiles.append({'n': n, 'lo': lo, 'hi': hi, 'vlo': f32bits(float(o[lo])), 'vhi': f32bits(float(o[hi])), 'q': f32bits(q)})
    dedupe = []
    for case_file in sorted(Path(seeds_dir).glob('*/case.json')):
        case = json.loads(case_file.read_text())
        for p in case['pairs']:
            least = [x for *_, count, x in tracks._windows(540, 960) for _ in range(count)]
            # float32 values written short (the test rounds them back to float32): the shortest repr that round-trips
            found = [[i, *(float(str(np.float32(v))) for v in slot)] for i, slot in enumerate(p['slots']) if slot[2] >= least[i]]
            dedupe.append({'shot': case['shot'], 'pair': p['a'], 'found': found, 'zoom': p['zoom'], 'seeds': p['seeds']})
    step = max(1, len(dedupe) // 100)
    windows = [[w[0].start or 0, w[0].stop or 540, w[1].start or 0, w[1].stop or 960, w[2], w[3]] for w in tracks._windows(540, 960)]
    out = {
        'about': 'the first stage constants of the reference (tools/golden.py constants), from the snapshot ' + (Path(src).parent / 'COMMIT').read_text().strip(),
        'scales': [repr(math.exp(0.01 * k)) for k in range(-tracks.SCALES, tracks.SCALES + 1)],
        'hann': hann, 'windows': windows,
        'tracks': {k: getattr(tracks, k) for k in ('CELL', 'LEAST', 'MOVES', 'POINTS', 'SCALES', 'COARSE', 'CHAIN')} | {'STRIDES': list(tracks.STRIDES)},
        'quantiles': quantiles, 'dedupe': dedupe[::step][:100],
    }
    Path(out_path).write_text(json.dumps(out))
    print('constants:', len(out['quantiles']), 'quantile lists,', len(out['dedupe']), 'dedupe cases of', len(dedupe))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] in ('seeds', 'smoke', 'seedtable', 'constants'):
        seeds_main(sys.argv[1:])
    else:
        main()
