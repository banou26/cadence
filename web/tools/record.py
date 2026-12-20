"""The reference's side of the tab's first pictures (render1): records of what the tracker and the gate decided, and the
golden cases of moved shots, from a snapshot of the reference (never the working tree), on the card, through ../run under
the memory cap. The specification is out/agents/render1/spec.md, section 8.

  record.py record <shots.json> <snapshot src> <out.json> --commit <hash> [--regate | --readings <dir>]
  record.py pack <policy-default.json | dir | -> [...]
  record.py case <record.json> <shots.json> <snapshot src> <out dir> <set> <shot> [<shot>...] [--fill neighbour|own]
  record.py constants <snapshot src> <out dir> <constants.json> <record.json>

record: the record (spec 3.2) of a run: its shots, their frames and verdicts as the run decided them; `first` and
`outputs` made again with episode._instants over the run's cut list (their sum must be the run's). For each moved shot
its frames by episode.decode, tracks.candidates, tracks.estimate, evaluate.noise and cli._lead. The tool proves it made
the run's tracks again: episode._brief of each must equal the run's, else it stops with both printed. With --regate a
moved shot is judged again by cli.choose in 'auto' on the tracks made now (a reference whose decode or gate changed
since the run), and its verdict is the gate's now; the briefs then and now are printed and kept beside the record.
Since 11 Dec (held1) the record also keeps the policy of the run (run.json's `settings.policy`) and, per moved shot, the
outputs its policy held (shots.json's `held` and `held why`, `cli.held_of`): each as {k, t, why}, k its output's index
in the shot, found by its instant to the bit; with --regate the gate's now, under cli.DEFAULT, the policy the record
then names (a run of before 11 Dec too).

record --readings <dir> (flags1 F1, 12 Dec): the record also carries the readings every page value decides on (web/src/
record/index.ts: `attempts`, `moved.readings`, `tried`), for a run whose policy is DEFAULT (run.json; any other is
refused in one line: one that changes the pictures, `fill` neighbour or `ends` true, gets no readings at all). Its
attempts are the files <dir>/gate/<run number>-<shot>/policy-default.json (tools/analysis.py `policy`), which must be
exactly the shots whose first reason ends `one moving image`; `attempts` is their count. Before any frame is decoded
each file is held to the run: its run, shot, frames, count, commit (`--commit`), policy (DEFAULT, the run's), instants
(the record's, to the bit) and its DECISION (mode, choose's why, fell back; every held instant with its words, on any
attempt whose shots.json entry keeps `held`, a refused one too) equal to shots.json's; else it stops with both printed. Then every attempt is tracked as a moved shot is (a shot
the policy refused too): its briefs must be the run's (shots.json keeps them for every attempt) and its noise times 255
the file's `tau` within 1e-9 codes where the file has one. A moved shot gets `moved.readings`, a refused one `tried`
{tau, tracks, lead, readings}; the readings are `packed`'s.

pack: each policy file's readings as `record --readings` writes them, one JSON line {"name", "readings"} a file (a
folder: its */policy-default.json; `-`: one file on standard input). No torch: what tests/readings.ts `packed` is held to.

case: one golden shot a <shot> (by the run's number) in <out dir>/<set>/<shot>/: its tracks from the RECORD, never
tracked again (evaluate.noise on them must give the record's tau to the bit); the outputs by cli.choose in 'moved' (the
mode asked for under cli.TODAY), and every output made a second time by the lines of spec section 1 (`mirror`), which
gives the border's map. The two must be equal to the bit on every output. With --fill own both keep the frame's edge
for thin strips. The mirror checks its map against render.at's takes. Each output's own mask has bits 0 to 3 for the
left, right, top and bottom sides respectively. With --fill own, bare gives the reference's maximum window count,
total count and block depth. Files, little endian, pictures row major with R G B interleaved:
frames.u16 (N x H x W x 3), case.json, matrices.f64 (per output, per track sample(track, t), then per reading its
matrix), stands.u8 (a byte a reading), taps.f32 (16 a output: the lead's row and column weights, zeros where an axis
is whole or the lead is not a translation), and for the outputs stored whole out/<k>.u16, out/<k>.map.gz (1 missing,
2 bad, 4 ghost, 8 fits), out/<k>.from.gz (int8 m - n of the frame that filled a pixel, 127 none, -128 frame n shows it)
and, for two of them, out/<k>.moved.f32 and out/<k>.image.f32 (the picture of 1.2 before the fill, render.at's).

constants: to_float.f32 (the 65,536 float32 values of io.to_float on the card) into <out dir>, and the render's
constants with three matrices of a record and their bits into <constants.json>.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path

# before torch: the long shots pass the tool's 7.5 GiB by fragmentation alone without it (rows1: 1901-288; f1-repair:
# 1911-47, 356 frames, 6.86 GiB allocated, 0.46 reserved and free, in tracks.candidates). The allocator only: no value
# changes.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
try:
    import numpy as np
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:
    # the packing and the files' checks need neither: plain python3 runs them (record_test.py, `pack`)
    if __name__ == '__main__' and sys.argv[1:2] != ['pack']:
        raise

H, W = 1080, 1920
# cli.BARE, cli.OFF, seam.SEEN (src/gate/policy.ts has them too): a bare block over BARE pixels, a piece reading over
# OFF px with its mismatch over SEEN times tau can flag at some depth; nothing else ever can (flags1 design A2)
BARE, OFF, SEEN = 15, 1.0, 1.0
COUNTS = ('made up', 'moved', 'blob', 'stuck blob', 'torn blob', 'carried blob', 'border blob')


def packed(doc: dict) -> dict:
    """An attempt's readings (web/src/record/index.ts `Readings`) from its policy file's level-free part: per output in
    order its counts COUNTS (0 at a whole instant), then its bare block [most, count, depth] when most is over BARE (else
    0) and its pieces [side, depth, reading, mismatch] that read over OFF px with a mismatch over SEEN tau, both only
    when one of them is there; the changes as the file has them ([] for None). Stops when a row is not at an instant
    between source frames, an instant between them has none, or an edge or a row is at no instant or read twice."""
    lf, name = doc['level-free'], f'{doc["run"][:4]}-{doc["shot"]}'
    tau = lf['tau'] or 0.0
    ts = doc['instants']
    rows = {r['t']: r for r in lf['rows']}
    edges = {e['t']: e for e in lf['edges']}
    between = {t for t in ts if t != math.floor(t)}
    if len(rows) != len(lf['rows']) or len(edges) != len(lf['edges']):
        sys.exit(f'{name}: an instant is read twice in its policy file')
    if set(rows) != between or not set(edges) <= set(ts):
        sys.exit(f'{name}: its policy file has a row or an edge at no instant, or an instant between frames with no row')
    outputs = []
    for t in ts:
        row, e = rows.get(t), edges.get(t)
        counts = [row[k] for k in COUNTS] if row else 0
        bare = [e['bare']['most'], e['bare']['count'], e['bare']['depth']] if e and e['bare']['most'] > BARE else 0
        pieces = [[q['side'], q['depth'], q['reading'], q['mismatch']] for q in (e['pieces'] if e else [])
                  if q['reading'] is not None and q['reading'] > OFF and q['mismatch'] > SEEN * tau]
        outputs.append([counts, bare, pieces] if bare or pieces else [counts])
    return {'tau': lf['tau'], 'outputs': outputs, 'changes': lf['changes'] or []}


def attempted(summary: dict) -> list[dict]:
    """The run's moved attempts, as analysis.py `gate` and `policy` pick them: the shots whose first reason ends `one
    moving image` (converted or refused)."""
    return [s for s in summary['shots'] if s['why'] and s['why'][0].endswith('one moving image')]


def refusal(policy: dict | None, default: dict) -> str | None:
    """Why a run gets no readings (one line), or None: it has no policy (a run of before 11 Dec), its policy changes the
    pictures away from those the readings were measured on (the neighbours' fill, the end hold), or it is not DEFAULT
    (the files' decisions are DEFAULT's: held to the run's shots.json, they would differ)."""
    if policy is None:
        return 'the run has no policy (made before 11 Dec): --readings is for a run with one'
    if policy.get('fill') != 'own' or policy.get('ends') is not False:
        return ("the run's policy changes the pictures (the neighbours' fill or the end hold): its record plays its own "
                'policy only, with no readings')
    if policy != default:
        return "the run's policy is not DEFAULT, and the policy files' decisions are DEFAULT's: not built"
    return None


def readings_files(root: str, run: str, summary: dict) -> dict[int, dict]:
    """The policy files of a run's attempts by shot: <root>/gate/<run number>-<shot>/policy-default.json, exactly one an
    attempt; a file of a shot not attempted or an attempt with no file stops it."""
    files = sorted((Path(root) / 'gate').glob(f'{run[:4]}-*/policy-default.json'))
    return files_of({int(f.parent.name.split('-')[1]): json.loads(f.read_text()) for f in files}, run, summary)


def files_of(docs: dict[int, dict], run: str, summary: dict) -> dict[int, dict]:
    want = {s['shot'] for s in attempted(summary)}
    stray = [s['shot'] for s in summary['shots'] if s.get('mode') == 'moved' and s['shot'] not in want]
    if stray:
        sys.exit(f'--readings: run {run[:4]} moved shot {stray[0]}, which is not a moved attempt')
    if set(docs) != want:
        sys.exit(f'--readings: {len(docs)} policy files of run {run[:4]} where it has {len(want)} attempts '
                 f'(no file: {sorted(want - set(docs))[:5]}; not an attempt: {sorted(set(docs) - want)[:5]})')
    return docs


def file_differences(doc: dict, s: dict, run: str, commit: str, own: list[float], policy: dict) -> list[str]:
    """How a policy file is not of this run's shot `s` (its instants `own` in the shot's frames), at this commit, under
    this policy, with the run's decision: one line each, none when it is."""
    a, b = s['frames']
    d, mode = doc['decision'], s.get('mode', 'repeat')
    out = [f'{k}: the file {doc[k]!r}, the run {v!r}' for k, v in (('run', run), ('shot', s['shot']), ('frames', [a, b]),
                                                                   ('count', b - a + 1), ('commit', commit)) if doc[k] != v]
    mine = {k: v for k, v in doc['policy'].items() if k != 'name'}
    if doc['policy'].get('name') != 'default' or mine != policy:
        out.append(f'policy: the file {doc["policy"]!r}, the run {policy!r}')
    if doc['instants'] != own or doc['instants hex'] != [t.hex() for t in own]:
        out.append(f'instants: the file has {len(doc["instants"])}, the record {len(own)}, not the same to the bit')
    for k, here, there in (('mode', d['mode'], mode), ('why', d['why'], s['why']), ('fell back', d['fell back'], s.get('fell back'))):
        if here != there:
            out.append(f'{k}: the file {here!r}, the run {there!r}')
    if mode == 'moved' or 'held' in s:
        # a moved shot always, and every attempt whose run kept its held outputs (a refused one too: never played, but the
        # file's to agree)
        held = [[h['t'], h['why']] for h in d['held']]
        run_held = [[t, w] for t, w in zip(s.get('held', []), s.get('held why', []))]
        if held != run_held or len(s.get('held', [])) != len(s.get('held why', [])):
            out.append(f'held: the file {held!r}, the run {run_held!r}')
    return out


def tau_difference(doc: dict, got: dict | None) -> str | None:
    """How the tracks made now (`got`: the record's moved or tried, its tau evaluate.noise's, 0 to 1) are not the policy
    job's: no lead that moves, or noise times 255 not the file's `tau` within 1e-9 codes where the file has one; None
    when they are. With the briefs, all the proof a refused attempt's tracks have."""
    tau = doc['level-free']['tau']
    if got and (tau is None or abs(tau - got['tau'] * 255) <= 1e-9):
        return None
    return json.dumps({'shot': doc['shot'], 'file tau': tau, 'tau now x 255': got['tau'] * 255 if got else None})


def load(src: str):
    sys.path.insert(0, src)
    import cadence
    from cadence import cli, episode, evaluate, geometry, io, render
    from cadence import tracks as tracks_
    assert cadence.__file__.startswith(src), cadence.__file__
    return cli, episode, evaluate, geometry, io, render, tracks_


def instants_of(episode, summary: dict) -> list[tuple[int, list[float]]]:
    """Per shot of the run, its first output and its outputs' global times, as episode.shots makes them."""
    step = Fraction(summary['fps in']) / Fraction(summary['fps out'])
    out, k, shots = [], 0, summary['shots']
    for i, s in enumerate(shots):
        a, b = s['frames']
        own = episode._instants(k, step, b + 1, i == len(shots) - 1)
        out.append((k, own))
        k += len(own)
    assert k == summary['outputs'], (k, summary['outputs'])
    return out


def shot_frames(episode, summary: dict, a: int, b: int) -> torch.Tensor:
    source = episode.probe(summary['video'], summary['start'], summary['duration'])
    # filled in place: a stack of the decoded list holds the shot twice (Log Horizon's shot 484 of run 1878, 324 frames,
    # 3.8 GiB, passed the 7.5 GiB this tool allows itself)
    frames, k = None, 0
    for k, frame in enumerate(episode.decode(source._replace(first=source.first + a, count=b - a + 1), 'cuda'), 1):
        if frames is None:
            frames = torch.empty((b - a + 1, *frame.shape), dtype=frame.dtype, device=frame.device)
        frames[k - 1] = frame
    assert k == b - a + 1, (k, a, b)
    return frames


def doubles(x) -> list[float]:
    values = [float(v) for v in np.asarray(x, dtype=np.float64).reshape(-1)]
    assert all(math.isfinite(v) and float(repr(v)) == v for v in values)
    return values


def track_entry(track) -> dict:
    m = track.matrices.cpu().numpy()
    entry = {'model': track.model, 'support': float(track.support)}
    if track.model == 'identity':
        assert (m == np.eye(3)).all(), 'an identity track whose matrices are not the identity'
    else:
        entry['matrices'] = doubles(m)
    return entry


def held_entries(own: list[float], a: int, held: list[float], why: list[str], shot) -> list[dict]:
    """The record's held outputs of a moved shot (`held` and `held why` as cli.held_of gives them, instants in the
    shot's frames): each its output's index among the shot's own instants (`own`, in the range's frames, less `a`),
    found to the bit, in order and once."""
    local = [t - a for t in own]
    assert len(why) == len(held), (shot, len(held), len(why))
    out = []
    for t, words in zip(held, why):
        assert t in local, (shot, t)
        k = local.index(t)
        assert not out or k > out[-1]['k'], (shot, t)
        out.append({'k': k, 't': t, 'why': words})
    return out


def written(cli, policy) -> dict:
    """`policy` as a run of the snapshot `cli` writes it in run.json: `cli.written` where the snapshot has it (still1, 19
    Dec: the fields added after the browser's record only where they differ from DEFAULT, so a DEFAULT run writes the
    twelve it wrote before), every field (`asdict`) for an older snapshot."""
    return getattr(cli, 'written', asdict)(policy)


def default_policy(cli) -> dict:
    """The policy a DEFAULT run of the snapshot `cli` writes (`written`); {} for a snapshot with no policy (before 11
    Dec)."""
    return written(cli, cli.DEFAULT) if hasattr(cli, 'DEFAULT') else {}


def policy_document(cli, name: str, policy) -> dict:
    """The policy of a policy file (tools/analysis.py `policy`): its name, then `policy` as a run writes it."""
    return {'name': name, **written(cli, policy)}


def run_policy(run_json: Path) -> dict | None:
    """The policy the run was made under, as its run.json keeps it (`settings.policy`); None for a run of before 11 Dec."""
    if not run_json.exists():
        return None
    return json.loads(run_json.read_text()).get('settings', {}).get('policy')


def record_main(argv: list[str]):
    shots_json, src, out = argv[:3]
    commit = argv[argv.index('--commit') + 1]
    regate = '--regate' in argv
    root = argv[argv.index('--readings') + 1] if '--readings' in argv else None
    if root is not None and regate:
        sys.exit('--readings and --regate: one or the other')
    cli, episode, evaluate, geometry, io, render, tracks_ = load(src)
    summary = json.loads(Path(shots_json).read_text())
    policy = run_policy(Path(shots_json).with_name('run.json'))
    if policy and policy.get('still') == 'local' and not regate:
        sys.exit('still=local restores individual pixels. A browser record can only hold whole pictures. '
                 'Use --regate for a new decision under the default policy.')
    timeline = instants_of(episode, summary)
    files = None
    if root is not None:
        # every file held to the run before a frame is decoded (the policy files' decisions are the proof's half)
        why = refusal(policy, default_policy(cli))
        if why:
            sys.exit(f'--readings: {why}')
        from cadence import seam
        assert (cli.BARE, cli.OFF, seam.SEEN) == (BARE, OFF, SEEN), (cli.BARE, cli.OFF, seam.SEEN)
        run = Path(shots_json).parent.name
        files = readings_files(root, run, summary)
        bad = 0
        for s, (first, own) in zip(summary['shots'], timeline):
            if s['shot'] in files:
                for line in file_differences(files[s['shot']], s, run, commit, [t - s['frames'][0] for t in own], default_policy(cli)):
                    print(f'shot {s["shot"]}: {line}', flush=True)
                    bad += 1
        if bad:
            sys.exit(f'--readings: {bad} differences between the policy files and the run (above)')
        print(f'--readings: {len(files)} policy files, each of this run, commit, policy and instants, with its decision', flush=True)
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    shots, changed = [], []
    # what a stopped run of the same command made, a moved shot (with --readings, an attempt) at a time
    known = Path(out).with_suffix('.cache.jsonl')
    cache = {x[0]: (x[1], x[2]) for x in map(json.loads, known.read_text().splitlines())} if known.exists() else {}
    for s, (first, own) in zip(summary['shots'], timeline):
        a, b = s['frames']
        mode = s.get('mode', 'repeat')
        assert mode in ('moved', 'layers', 'repeat'), mode
        entry = {'frames': [a - summary['shots'][0]['frames'][0], b - summary['shots'][0]['frames'][0]],
                 'first': first, 'outputs': len(own), 'verdict': mode}
        tracked = mode == 'moved' or (files is not None and s['shot'] in files)
        if tracked and s['shot'] in cache:
            entry, done = cache[s['shot']]
            if done:
                changed.append(done)
        elif tracked:
            frames = shot_frames(episode, summary, a, b)
            found = tracks_.estimate(frames, tracks_.candidates(frames))
            briefs = [episode._brief(t) for t in found]
            if briefs != s['tracks'] and not regate:
                print(json.dumps({'shot': s['shot'], 'run': s['tracks'], 'now': briefs}), flush=True)
                sys.exit(f'shot {s["shot"]}: the tracks made now are not the run\'s')
            if regate:
                # the gate now, on the tracks made now (the run's gate and decode were older)
                plan = cli.choose(frames, found, 'auto', [t - a for t in own], None, episode.LONGEST)
                changed.append({'shot': s['shot'], 'run': s['tracks'], 'now': briefs, 'same tracks': briefs == s['tracks'],
                                'verdict now': plan.mode, 'why now': plan.why})
                print(json.dumps(changed[-1]), flush=True)
                entry['verdict'] = plan.mode
            lead = cli._lead(found)
            moved = lead and {'tau': float(evaluate.noise(frames, found)), 'tracks': [track_entry(t) for t in found],
                              'lead': next(i for i, t in enumerate(found) if t is lead)}
            if entry['verdict'] == 'moved':
                entry['moved'] = moved
            elif files is not None:
                entry['tried'] = moved
            elif moved:
                # the tracks made now, for a golden case of the moved path asked for (record.py case reads them)
                changed[-1]['tracked'] = entry | {'verdict': 'moved', 'moved': moved}
            if regate and entry['verdict'] == 'moved':
                # the outputs the gate holds now (its policy cli.DEFAULT: the run's no longer says what was made)
                now = cli.held_of(plan) if hasattr(cli, 'held_of') else {}
                if 'held' in now:
                    entry['moved']['held'] = held_entries(own, a, now['held'], now['held why'], s['shot'])
            with open(Path(out).with_suffix('.cache.jsonl'), 'a') as f:
                f.write(json.dumps([s['shot'], entry, changed[-1] if changed and changed[-1]['shot'] == s['shot'] else None]) + '\n')
            del frames, found
            torch.cuda.empty_cache()
            print(f'shot {s["shot"]} frames {a}-{b}: {entry["verdict"]}', flush=True)
        if entry['verdict'] == 'moved' and not regate and 'held' in s:
            # the outputs the run's policy held (cli.held_of): each found among the shot's own instants, to the bit
            assert s['fell back'] is False, (s['shot'], s['fell back'])
            entry['moved']['held'] = held_entries(own, a, s['held'], s['held why'], s['shot'])
        if files is not None and s['shot'] in files:
            # the file's tau is the seam's noise of the tracks the policy job made, in codes: the tracks made now give
            # it again (with the briefs, the proof a refused attempt's tracks have)
            doc, got = files[s['shot']], entry.get('moved') or entry.get('tried')
            far = tau_difference(doc, got)
            if far:
                print(far, flush=True)
                sys.exit(f'shot {s["shot"]}: the tracks made now give no lead that moves, or not the policy file\'s tau')
            got['readings'] = packed(doc)
        shots.append(entry)
    fin, fout = Fraction(summary['fps in']), Fraction(summary['fps out'])
    first = summary['shots'][0]['frames'][0]
    # the shots' frames count from the range's first frame; the record's media.first is the file's (a run of a range
    # that does not start the file: --start)
    record = {'kind': 'cadence-record', 'version': 1,
              'made': {'by': 'reference', 'commit': commit, 'run': Path(shots_json).parent.name},
              'media': {'name': Path(summary['video']).name, 'first': summary.get('first frame', 0) + first,
                        'frames': summary['shots'][-1]['frames'][1] - first + 1, 'size': [H, W]},
              'fpsIn': [fin.numerator, fin.denominator], 'fpsOut': [fout.numerator, fout.denominator], 'shots': shots}
    if regate and hasattr(cli, 'DEFAULT'):
        policy = default_policy(cli)
    if policy is not None:
        record['policy'] = policy
    if files is not None:
        # counted from the files, never from the shots written: a shot that lost its readings cannot pass for one
        # never attempted (the tab's parse holds the two equal)
        record['attempts'] = len(files)
        carried = sum(1 for s in shots if 'readings' in s.get('moved', s.get('tried', {})))
        assert carried == len(files), (carried, len(files))
    Path(out).write_text(json.dumps(record, separators=(',', ':')))
    if changed:
        Path(out).with_suffix('.changed.json').write_text(json.dumps(changed, indent=1))
    moved = [s for s in shots if s['verdict'] == 'moved']
    print(f'{out}: {len(shots)} shots, {len(moved)} moved, {len(changed)} judged again, '
          f'{sum(len(s["moved"].get("held", [])) for s in moved)} outputs held in '
          f'{sum(1 for s in moved if s["moved"].get("held"))} shots, policy {json.dumps(policy)}'
          + ('' if files is None else f', {len(files)} attempts ({sum(1 for s in shots if "tried" in s)} refused) '
             f'with readings, {Path(out).stat().st_size} bytes'), flush=True)


def tracks_of(entry: dict, n: int, Track):
    out = []
    for t in entry['moved']['tracks']:
        if t['model'] == 'identity':
            m = torch.eye(3, dtype=torch.float64).repeat(n, 1, 1)
        else:
            m = torch.tensor(t['matrices'], dtype=torch.float64).view(n, 3, 3)
        out.append(Track(m.cuda(), t['model'], (H, W), t['support']))
    return out


def hwc(image: torch.Tensor) -> bytes:
    return image.permute(1, 2, 0).contiguous().cpu().numpy().tobytes()


def check_fills(came: torch.Tensor, side: torch.Tensor, own: int, n: int, t: float, takes: list) -> None:
    """Check the mirror's source frame at every pixel against render.at's disjoint takes, including sides kept whole."""
    expected = torch.where(side < 0, -128, 127).to(came.dtype)
    for m, i, take in takes:
        assert not own & (1 << i), (t, m, i, 'a fill on a side kept whole')
        assert not (take & ((side != i) | (expected != 127))).any(), (t, m, i, 'wrong side or overlapping fills')
        expected[take] = m - n
    if not torch.equal(expected, came):
        y, x = (expected != came).nonzero()[0].tolist()
        raise AssertionError((t, x, y, int(side[y, x]), 'reference', int(expected[y, x]), 'mirror', int(came[y, x])))


def mirror(frames, tracks, lead, tau, instants, mods, own=False):
    """Every output by the lines of spec section 1 (evaluate.made_up's moved path), with the border's map."""
    cli, episode, evaluate, geometry, io, render, tracks_ = mods
    count, kept, warped = len(frames), {}, {}
    for t in instants:
        n = render.nearest(t, count)
        mask, edge, bare = 0, {}, None
        image = render.at(frames, [lead], n, t, None, warped, **({'own': True, 'edge': edge} if own else {}))
        moved = warped[(n, t, id(lead))]
        a = lead.matrices[n] @ geometry.inv(tracks_.sample(lead, t))
        missing = ~render.shows(a, (H, W), frames.device)
        came = torch.full((H, W), -128, dtype=torch.int16, device=frames.device)
        came[missing] = 127
        back = geometry.inv(tracks_.sample(lead, t))
        order = [m for m in sorted(range(count), key=lambda m: (abs(m - t), m)) if m != n and abs(m - t) <= render.FAR]
        if hasattr(render, 'RING'):
            # render._single since 72d69fd: a side at a time, a frame taken only where it shows frame n's picture along
            # that side's RING outer pixels; what only refused frames show keeps the moved frame (out/agents/
            # review-border1/browser.md). render._single's own judging, made again here for the map
            here = io.to_float(frames[n])
            sx, sy = geometry.grid(a, (H, W), frames.device)
            past = torch.stack([-sx, sx - (W - 1), -sy, sy - (H - 1)])
            side = torch.where(past.amax(0) > 1e-6, past.argmax(0), -1)
            residuals, refused = {}, set()

            def agrees(m, ring):
                if m not in residuals:
                    there = io.to_float(frames[m])[None]
                    pooled = torch.cat([-F.max_pool2d(-there, 3, 1, 1)[0], F.max_pool2d(there, 3, 1, 1)[0]])
                    bounds, inside = geometry.sample(pooled, lead.matrices[m] @ geometry.inv(lead.matrices[n]))
                    above, below = (here - bounds[3:]).clamp(min=0), (bounds[:3] - here).clamp(min=0)
                    residuals[m] = (above + below).amax(0), inside, (above - below).mean(0)
                off, inside, lift = (x[ring] for x in residuals[m])
                c = int(inside.sum())
                if int((inside & (off > render.OFF)).sum()) > render.OTHER * c or abs(float(lift[inside].sum())) > render.LEVEL * c:
                    refused.add(m)
                    return False
                return True

            left = torch.zeros((H, W), dtype=torch.bool, device=frames.device)
            R = render.RING
            for i, ring in enumerate(((slice(None), slice(0, R)), (slice(None), slice(W - R, W)), (slice(0, R),), (slice(H - R, H),))):
                open_ = side == i
                if own and open_.any() and float(past[i][open_].amax()) < render.STRIP:
                    mask |= 1 << i
                    continue
                for m in order:
                    if not open_.any():
                        break
                    shown = render.shows(lead.matrices[m] @ back, (H, W), frames.device)
                    take = open_ & shown
                    if not take.any() or not agrees(m, ring):
                        continue
                    came[take] = m - n
                    open_ = open_ & ~shown
                left |= open_
            if own:
                check_fills(came, side, mask, n, t, edge['fills'][3])
                bare = cli._bare(edge['bare'])
                edge.clear()
            fill = [[m, int((came == m - n).sum())] for m in order if int((came == m - n).sum())]
            refused = sorted(refused)
        else:
            left, fill, refused = missing.clone(), [], []
            for m in order:
                if not left.any():
                    break
                shown = render.shows(lead.matrices[m] @ back, (H, W), frames.device)
                take = left & shown
                if take.any():
                    fill.append([m, int(take.sum())])
                    came[take] = m - n
                left = left & ~shown
        readings = evaluate._readings(frames, tracks, t, tau, None, kept, None, warped)
        memo = {}
        bad = evaluate._unexplained(image, readings, memo)
        ghost = evaluate._ghost(image, readings, n, memo)
        held = torch.where((bad | ghost)[None], io.to_float(frames[n]), image)
        placed = [r for r in readings if r[3] == n] + evaluate._carried(readings, n, False)
        written = evaluate._guard(image, image, bad, held, placed, None, memo)
        # _guard's own choice, made again: where the pixel is brought to the nearest reading's range
        off, lo, hi = evaluate._nearest(image, placed, memo)
        near = image.clamp(lo, hi)
        told = (off == 0).float()[None, None]
        around = (F.avg_pool2d(image[None] * told, 3, 1, 1) / F.avg_pool2d(told, 3, 1, 1))[0]
        fits = bad & (off <= evaluate.NEAR) & ((near - around).abs().amax(0) < (held - around).abs().amax(0))
        assert torch.equal(torch.where(fits, near, held), written)
        yield {'t': t, 'n': n, 'image': image, 'moved': moved, 'written': written, 'missing': missing, 'unfilled': left,
               'came': came, 'own': mask, 'bare': bare, 'fill': fill, 'refused': refused, 'bad': bad, 'ghost': ghost, 'fits': fits, 'a': a}


def codes(written: torch.Tensor, display: torch.Tensor) -> torch.Tensor:
    return torch.round((written * display).clamp(0, 1) * 255).to(torch.uint8)


def case_options(argv: list[str]) -> tuple[list[int], str]:
    """The requested shots and how to fill a thin strip. Existing commands keep the neighbours' fill."""
    parser = argparse.ArgumentParser(prog='record.py case', allow_abbrev=False)
    parser.add_argument('shots', type=int, nargs='+')
    parser.add_argument('--fill', choices=['neighbour', 'own'], default='neighbour')
    args = parser.parse_args(argv)
    return args.shots, args.fill


def case_main(argv: list[str]):
    record_json, shots_json, src, out_dir, name = argv[:5]
    numbers, fill = case_options(argv[5:])
    mods = load(src)
    cli, episode, evaluate, geometry, io, render, tracks_ = mods
    if fill == 'own' and not hasattr(render, 'STRIP'):
        sys.exit("This snapshot does not support the frame's own edge.")
    policy = [replace(cli.TODAY, fill=fill)] if hasattr(cli, 'TODAY') else []
    from cadence.model import Track
    torch.cuda.set_per_process_memory_fraction(7.5 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    record = json.loads(Path(record_json).read_text())
    summary = json.loads(Path(shots_json).read_text())
    timeline = instants_of(episode, summary)
    first_frame = summary['shots'][0]['frames'][0]
    display = torch.tensor(65535 / io.WHITE, dtype=torch.float32, device='cuda')
    eye = torch.eye(3, dtype=torch.float64, device='cuda')
    for number in numbers:
        i = next(i for i, s in enumerate(summary['shots']) if s['shot'] == number)
        s, (k0, own_global) = summary['shots'][i], timeline[i]
        a, b = s['frames']
        entry = next(e for e in record['shots'] if e['frames'] == [a - first_frame, b - first_frame])
        if entry['verdict'] != 'moved':
            # a shot the gate no longer moves (the reference changed since the run): its tracks made now, moved as asked
            side = json.loads(Path(record_json).with_suffix('.changed.json').read_text())
            entry = next(c['tracked'] for c in side if c['shot'] == number)
        assert entry['verdict'] == 'moved' and entry['first'] == k0 and entry['outputs'] == len(own_global), entry['frames']
        folder = Path(out_dir) / name / str(number)
        (folder / 'out').mkdir(parents=True, exist_ok=True)
        frames = shot_frames(episode, summary, a, b)
        count = len(frames)
        with open(folder / 'frames.u16', 'wb') as f:
            for frame in frames:
                f.write(hwc(frame))
        tracks = tracks_of(entry, count, Track)
        tau = evaluate.noise(frames, tracks)
        assert tau == entry['moved']['tau'], (tau, entry['moved']['tau'])
        lead = tracks[entry['moved']['lead']]
        assert cli._lead(tracks) is lead
        instants = [t - a for t in own_global]
        general = lambda r: not geometry.is_translation(torch.tensor(r).view(3, 3))

        # pass 1: the mirror's counts and hashes, the matrices, the taps
        rows, mats, stands, taps = [], [], [], []
        for k, o in enumerate(mirror(frames, tracks, lead, tau, instants, mods, own=fill == 'own')):
            t, n = o['t'], o['n']
            now = list(dict.fromkeys(evaluate._brackets(t, count)))
            r = (o['a'] / o['a'][2, 2]).cpu()
            row = {'k': k, 't': t, 'thex': float(t).hex(), 'n': n, 'other': next((m for m in now if m != n), None),
                   'r': doubles(r), 'translation': geometry.is_translation(r)}
            tap = np.zeros(16, np.float32)
            if row['translation']:
                for j, (axis, d) in enumerate((('y', float(r[1, 2])), ('x', float(r[0, 2])))):
                    base = math.floor(d + 1e-7)
                    frac = max(d - base, 0.0)
                    row[axis] = {'d': d, 'base': base, 'frac': frac, 'whole': frac < 1e-7}
                    if frac >= 1e-7:
                        w = geometry._taps(geometry.up(torch.tensor(frac, dtype=torch.float64), 'cuda')).to(torch.float32)
                        tap[8 * j:8 * j + 8] = w.cpu().numpy()
            taps.append(tap)
            backs = [geometry.inv(tracks_.sample(tr, t)) for tr in tracks]
            mats += [tracks_.sample(tr, t).cpu().numpy() for tr in tracks]
            for m in now:
                for j, tr in enumerate(tracks):
                    am = tr.matrices[m] @ backs[j]
                    mats.append(am.cpu().numpy())
                    stands.append(int(bool(torch.allclose(am, eye, atol=1e-6))))
            u16 = io.to_u16(o['written'])
            far = int(((o['came'] != -128) & (o['came'] != 127) & ~torch.isin(o['came'] + n, torch.tensor(now, device='cuda'))).sum())
            row |= {'own': o['own'], 'fill': o['fill'], 'refused': o['refused'], 'missing': int(o['missing'].sum()), 'unfilled': int(o['unfilled'].sum()),
                    'bad': int(o['bad'].sum()), 'ghost': int(o['ghost'].sum()), 'fits': int(o['fits'].sum()),
                    'changed': int((o['written'] != o['image']).any(0).sum()), 'far': far,
                    'guarded': int((o['bad'] | o['ghost']).sum()),
                    'u16': hashlib.sha256(hwc(u16)).hexdigest(),
                    'codes': hashlib.sha256(hwc(codes(o['written'], display))).hexdigest()}
            if o['bare'] is not None:
                row['bare'] = o['bare']
            # the proof of spec 1.5: no pixel frame n shows is bad, a ghost or changed
            assert not ((o['bad'] | o['ghost']) & ~o['missing']).any(), (number, k)
            rows.append(row)
        zoom = any(general(r['r']) for r in rows)
        stored = {0, 1, len(rows) - 2, len(rows) - 1} | set(range(0, len(rows), 4 if zoom else 16))
        stored |= {r['k'] for r in sorted((r for r in rows if r['changed']), key=lambda r: -r['changed'])[:12]}
        stored |= {r['k'] for r in sorted((r for r in rows if r['far']), key=lambda r: -r['far'])[:4]}
        stored = sorted(x for x in stored if 0 <= x < len(rows))
        between = next((k for k in stored if rows[k]['t'] != math.floor(rows[k]['t'])), None)
        guarded = next((k for k in stored if rows[k]['guarded']), None)
        floats = {x for x in (between, guarded) if x is not None}

        # pass 2: the outputs stored whole, from the mirror again
        for k, o in enumerate(mirror(frames, tracks, lead, tau, instants, mods, own=fill == 'own')):
            if k not in stored:
                continue
            u16 = io.to_u16(o['written'])
            assert hashlib.sha256(hwc(u16)).hexdigest() == rows[k]['u16']
            assert o['own'] == rows[k]['own'] and o['bare'] == rows[k].get('bare'), (number, k)
            (folder / 'out' / f'{k}.u16').write_bytes(hwc(u16))
            flags = (o['missing'].to(torch.uint8) | (o['bad'].to(torch.uint8) << 1) | (o['ghost'].to(torch.uint8) << 2)
                     | (o['fits'].to(torch.uint8) << 3))
            (folder / 'out' / f'{k}.map.gz').write_bytes(gzip.compress(flags.cpu().numpy().tobytes(), 6))
            (folder / 'out' / f'{k}.from.gz').write_bytes(gzip.compress(o['came'].to(torch.int8).cpu().numpy().tobytes(), 6))
            if k in floats:
                (folder / 'out' / f'{k}.moved.f32').write_bytes(hwc(o['moved']))
                (folder / 'out' / f'{k}.image.f32').write_bytes(hwc(o['image']))

        # pass 3: the reference's own outputs, by cli.choose in the mode asked for, equal to the mirror's
        sunk = []

        @contextmanager
        def sink(mode):
            assert mode == 'moved', mode

            def feed(t, image):
                sunk.append(hashlib.sha256(hwc(io.to_u16(image))).hexdigest())
                return image
            yield feed
        plan = cli.choose(frames, tracks, 'moved', instants, sink, episode.LONGEST, *policy)
        assert plan.mode == 'moved', plan.mode
        assert len(sunk) == len(rows), (number, len(sunk), len(rows))
        for k, (actual, row) in enumerate(zip(sunk, rows)):
            assert actual == row['u16'], (number, k, fill, actual, row['u16'])
        equal = len(sunk)

        np.concatenate([m.reshape(-1) for m in mats]).astype('<f8').tofile(folder / 'matrices.f64')
        np.array(stands, np.uint8).tofile(folder / 'stands.u8')
        np.stack(taps).astype('<f4').tofile(folder / 'taps.f32')
        case = {'set': name, 'shot': number, 'frames': [a, b], 'count': count, 'record': entry, 'fill': fill,
                'tau': tau, 'tauhex': float(tau).hex(), 'zoom': zoom, 'stored': stored, 'floats': sorted(floats),
                'readings': [len(dict.fromkeys(evaluate._brackets(r['t'], count))) * len(tracks) for r in rows],
                'mirror equal': equal, 'outputs': rows}
        (folder / 'case.json').write_text(json.dumps(case, indent=None, separators=(',', ':')))
        print(f'{name} {number}: {count} frames, {len(rows)} outputs, mirror equal on {equal}, stored {len(stored)}, '
              f'guard pixels {sum(r["guarded"] for r in rows)} in {sum(1 for r in rows if r["guarded"])} outputs, '
              f'far {sum(r["far"] for r in rows)}, zoom {zoom}', flush=True)
        del frames, tracks
        torch.cuda.empty_cache()


def constants_main(argv: list[str]):
    src, out_dir, out_json, record_json = argv[:4]
    cli, episode, evaluate, geometry, io, render, tracks_ = load(src)
    table = io.to_float(torch.arange(65536, dtype=torch.int32, device='cuda').to(torch.uint16))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    table.cpu().numpy().astype('<f4').tofile(Path(out_dir) / 'to_float.f32')
    f32 = lambda x: int(np.array(x, np.float32).view(np.uint32))
    record = json.loads(Path(record_json).read_text())
    picked = []
    for s in record['shots']:
        for t in (s.get('moved') or {}).get('tracks', []):
            if 'matrices' in t and len(picked) < 3:
                values = np.array(t['matrices'][9:18], '<f8')
                picked.append({'frames': s['frames'], 'model': t['model'], 'matrix': values.tolist(),
                               'hex': values.tobytes().hex()})
    constants = {'about': 'render1: the reference\'s render constants (tools/record.py constants)',
                 'FAR': render.FAR, 'REST': tracks_.REST, 'EQUAL': tracks_.EQUAL, 'LOBES': geometry.LOBES,
                 'NEAR': evaluate.NEAR, 'WHITE': io.WHITE, 'gain f32': f32(io.WHITE / 65535),
                 'display f32': f32(65535 / io.WHITE), 'near f32': f32(evaluate.NEAR),
                 'to_float sha256': hashlib.sha256(table.cpu().numpy().astype('<f4').tobytes()).hexdigest(),
                 'matrices': picked}
    Path(out_json).write_text(json.dumps(constants, indent=1))
    print(json.dumps(constants, indent=1))


def pack_main(argv: list[str]):
    for arg in argv:
        paths = ['-'] if arg == '-' else sorted(Path(arg).glob('*/policy-default.json')) if Path(arg).is_dir() else [Path(arg)]
        for p in paths:
            doc = json.loads(sys.stdin.read() if p == '-' else p.read_text())
            print(json.dumps({'name': f'{doc["run"][:4]}-{doc["shot"]}', 'readings': packed(doc)}, separators=(',', ':')))


if __name__ == '__main__':
    mode = sys.argv[1]
    {'record': record_main, 'pack': pack_main, 'case': case_main, 'constants': constants_main}[mode](sys.argv[2:])
