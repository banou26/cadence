"""The reference's side of the scout's golden cases and verdict table, from a snapshot of the reference (never the
working tree), on the card, through ../run under the memory cap.

  golden.py table <shots.json> <snapshot src> <verifier log.jsonl> <out.jsonl> [--from <shot>]
  golden.py case <shots.json> <snapshot src> <verifier log.jsonl> <out dir> <shot> [<shot>...]
  golden.py time <shots.json> <snapshot src> <verifier log.jsonl> <out.json> <shot> [<shot>...]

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


if __name__ == '__main__':
    main()
