import collections
import gc
import json
import weakref
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cadence import cli, evaluate, geometry, io, render
from cadence import layers as layers_
from cadence import tracks as tracks_
from cadence.io import save_png, to_u16
from cadence.model import Layer
from test_evaluate import SIZE, canopy, held_back, held_for, held_shape, layered, pan, shot, still, striped, torn_edge


def probe(path, entries):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
                          f'stream={entries}', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)['streams'][0]


def decoded(path, size, depth=16):
    fmt, dtype = ('rgb48le', '<u2') if depth == 16 else ('rgb24', 'u1')
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', fmt, '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype).reshape(-1, *size, 3)


def luma(rgb):
    return rgb @ np.array([0.2126, 0.7152, 0.0722])


def folder_of(frames, path):
    for n, frame in enumerate(frames):
        save_png(path / f'f{n:05d}.png', frame)
    return path


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(io, 'ROOT', tmp_path)

    def call(*argv):
        cli.main(list(argv))
        out = capsys.readouterr().out.strip().splitlines()
        return out[:-1], Path(out[-1])
    return call


def panning(monkeypatch, speed=-4.0, count=9):
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f)), pan(speed * (count - 1) / (len(f) - 1), len(f))])


def test_convert_moves_a_one_track_shot_and_writes_every_file(tmp_path, monkeypatch, run, device):
    frames = to_u16(shot(pan(-4.0, 9), device))
    panning(monkeypatch)
    split = []
    monkeypatch.setattr(layers_, 'split', lambda f, tr: split.append(len(f)))
    lines, out = run('convert', str(folder_of(frames, tmp_path / 'shot')), '--lossless')
    assert split == []
    assert sorted(p.name for p in out.iterdir()) == [
        'run.json', 'shot-59.94-side-by-side.mp4', 'shot-59.94.mkv', 'shot-59.94.mp4', 'summary.json', 'tracks.json']
    assert probe(out / 'shot-59.94.mkv', 'codec_name,nb_read_frames') == {'codec_name': 'ffv1', 'nb_read_frames': '23'}
    assert probe(out / 'shot-59.94-side-by-side.mp4', 'width,nb_read_frames') == {
        'width': 2 * SIZE[1] + cli.DIVIDER, 'nb_read_frames': '23'}
    written = decoded(out / 'shot-59.94.mkv', SIZE)
    both = decoded(out / 'shot-59.94-side-by-side.mp4', (SIZE[0], 2 * SIZE[1] + cli.DIVIDER), 8).astype(float)
    track = pan(-4.0, 9)
    for k in (1, 3, 4):
        t = render.times(9)[k]
        expected = to_u16(render.single(frames, track, t)).permute(1, 2, 0).cpu().numpy()
        assert np.array_equal(written[k], expected)
        plain, moved = luma(frames[math.floor(t)].permute(1, 2, 0).cpu().numpy() / 257), luma(expected / 257)
        left, right = luma(both[k, :, :SIZE[1]]), luma(both[k, :, SIZE[1] + cli.DIVIDER:])
        far = lambda a, b: abs(a - b)[24:].mean()
        assert far(left, plain) < 0.5 * far(left, moved) and far(right, moved) < 0.5 * far(right, plain)
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['mode'] == 'moved' and summary['converted'] and 'under 0.5%' in summary['why'][0]
    assert 0.3 < summary['moved'] == summary['scores']['made up']['moved']
    assert summary['scores']['made up']['made up'] < 0.001 and 'classes' not in summary['scores']['made up']
    assert lines[0].startswith('shot: moved, moved ') and 'controls: whole t 0.00%, repetition 0.00%' in lines[0]
    assert json.loads((out / 'tracks.json').read_text())[1]['runs'][:2] == [[0, 0], [1, 1]]


def test_a_conversion_that_changes_next_to_nothing_is_not_made(tmp_path, monkeypatch, run, device):
    shot_folder = str(folder_of(to_u16(shot(pan(-4.0, 9), device)), tmp_path / 'pan'))
    panning(monkeypatch)
    made_up = evaluate.made_up
    assert json.loads((run('convert', shot_folder)[1] / 'summary.json').read_text())['mode'] == 'moved'
    monkeypatch.setattr(evaluate, 'made_up', lambda *a, **k: made_up(*a, **k) | {'moved': 0.002})
    summary = json.loads((run('convert', shot_folder)[1] / 'summary.json').read_text())
    assert summary['mode'] == 'repeat' and 'nothing to gain' in summary['why'][-1] and '0.20%' in summary['why'][-1]
    assert json.loads((run('convert', shot_folder, '--mode', 'moved')[1] / 'summary.json').read_text())['mode'] == 'moved'


def test_a_move_under_half_a_pixel_a_frame_is_not_converted(tmp_path, monkeypatch, run, device):
    slow = str(folder_of(to_u16(shot(pan(-0.3, 12), device)), tmp_path / 'slow'))
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f)), pan(-0.3, len(f))])
    summary = json.loads((run('convert', slow)[1] / 'summary.json').read_text())
    assert summary['mode'] == 'repeat' and '0.30 px a frame' in summary['why'][0]
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f)), pan(-0.6, len(f))])
    quick = str(folder_of(to_u16(shot(pan(-0.6, 12), device)), tmp_path / 'quick'))
    assert json.loads((run('convert', quick)[1] / 'summary.json').read_text())['mode'] == 'moved'
    # a burst inside a slow shot is a move: its fastest second counts, not its mean
    burst = torch.cat([torch.zeros(10), torch.linspace(0, 40, 9), torch.full((11,), 40.0)]) / torch.arange(30).clamp(min=1)
    moves = pan(-1.0, 30).matrices.clone()
    moves[:, 0, 2] = moves[:, 0, 2] * burst.to(moves)
    track = pan(-1.0, 30)._replace(matrices=moves)
    assert cli._speed(track, SIZE) > 4 and cli._speed(pan(-0.3, 30), SIZE) == pytest.approx(0.3, abs=0.01)


def test_the_side_by_side_is_labelled_on_both_halves(tmp_path, monkeypatch, run, device):
    frames = to_u16(0.4 * torch.ones(6, 3, 64, 160, device=device))
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f))])
    _, out = run('convert', str(folder_of(frames, tmp_path / 'grey')))
    assert not list(out.glob('*.mkv'))
    first = decoded(out / 'grey-59.94-side-by-side.mp4', (64, 2 * 160 + cli.DIVIDER), 8)[0].max(-1)
    assert (first[:, 160:160 + cli.DIVIDER] > 240).all()
    for half in (first[:, :160], first[:, 160 + cli.DIVIDER:]):
        assert (half[:20, :80] > 240).sum() > 20 and (half[:20, :80] < 20).sum() > 20
        assert (abs(half[30:].astype(int) - 102) <= 3).all()
    mark = cli.caption('grey | layers | 59.94 fps', (1080, 1920))
    rows, cols = (mark > 0).nonzero(as_tuple=True)
    assert set(mark.unique().tolist()) == {0, 1, 2} and rows.max() < 80 and cols.min() < 40
    assert cli.rate(io.FPS_OUT) == '59.94' and cli.rate(io.FPS_OUT * 2) == '119.88' and cli.rate(60) == '60'


def test_a_shot_with_no_moving_track_is_reported_as_not_converted(tmp_path, monkeypatch, run, device):
    frames = to_u16(shot(pan(-4.0, 6), device))
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f), 1.0)])
    lines, out = run('convert', str(folder_of(frames, tmp_path / 'still')), '--lossless')
    assert lines == ['still: NOT CONVERTED, plain repetition only (no moving track was found)']
    written = decoded(out / 'still-59.94.mkv', SIZE)
    for k, t in enumerate(render.times(6)):
        assert np.array_equal(written[k], frames[render.nearest(t, 6)].permute(1, 2, 0).cpu().numpy())


def test_auto_takes_the_layers_and_falls_back_when_they_make_up_the_strip(layers_on, tmp_path, monkeypatch, run, device):
    case = layered(9, device)
    folder = folder_of(case.frames, tmp_path / 'held')
    monkeypatch.setattr(tracks_, 'estimate', lambda f: case.tracks)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    lines, out = run('convert', str(folder))
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['mode'] == 'layers' and summary['why'][0].endswith('% of the frame holds still over one moving track')
    assert summary['scores']['flips']['flips'] == 0 and summary['scores']['made up']['classes']['strip'] < 0.02
    assert lines[0].startswith('held: layers, moved ') and 'grey strip 100.0%' in lines[0] and 'flips 0.00%' in lines[0]

    def holed(n):
        back, front = case.layers(n)
        return [back._replace(colour=back.colour * front.transmission), front]

    monkeypatch.setattr(layers_, 'split', lambda f, tr: holed)
    lines, out = run('convert', str(folder))
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['mode'] == 'repeat' and summary['why'][1].startswith('layers ruled out: made up strip 100.00% over')
    assert len(summary['why']) == 2 and list(summary['tried']) == ['layers']
    assert summary['tried']['layers']['classes']['strip'] == 1 and 'moved' not in summary['tried']
    assert lines[0].startswith('held: NOT CONVERTED, plain repetition only (') and 'layers ruled out' in lines[0]
    assert 'flips' not in summary['scores']
    assert probe(out / 'held-59.94.mp4', 'nb_read_frames')['nb_read_frames'] == '23'

    lines, _ = run('convert', str(folder), '--mode', 'layers')
    assert lines[0].startswith('held: layers, ') and 'fell back' not in lines[0]


def test_an_encoder_that_stops_raises_and_the_others_still_end(monkeypatch, tmp_path):
    waited = []

    def drain(q):
        while (frame := q.get(timeout=5)) is not None:
            yield frame

    def encode(frames, path, fps, *how):
        for k, _ in enumerate(frames):
            if path.name == 'a.mp4' and k == 1:
                raise OSError('disk full')
        waited.append(path.name)

    monkeypatch.setattr(cli, '_drain', drain)
    monkeypatch.setattr(io, 'encode', encode)
    with pytest.raises(OSError, match='disk full'):
        with cli.encoders([(tmp_path / 'a.mp4', False), (tmp_path / 'b.mp4', False)], io.FPS_OUT) as send:
            for _ in range(20):
                send([torch.zeros(3, 2, 2)] * 2)
    assert waited == ['b.mp4']


def two_speeds(device):
    half = SIZE[1] // 2
    return to_u16(torch.cat([shot(pan(-4.0, 9), device)[..., :half], shot(pan(2.5, 9), device)[..., half:]], -1))


def test_a_moving_track_that_carries_too_little_of_the_frame_is_not_converted(layers_on, monkeypatch, device):
    """Fast tracks all just under `evaluate.IDENTITY` are repeated before what holds still is measured (`shares`), so a
    shot whose candidates allow no more is repeated whatever they link (`episode`); a track at it is tried."""
    case = layered(9, device)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    weak = lambda support: [case.tracks[0], case.tracks[1]._replace(support=support)]
    under, shares = math.nextafter(evaluate.IDENTITY, 0), cli.shares
    monkeypatch.setattr(cli, 'shares', lambda f, tr: pytest.fail('what holds still was measured on a repeated shot'))
    plan = cli.choose(case.frames, weak(under) + [pan(8.0, 9, under)])
    assert plan.mode == 'repeat' and plan.why == ['no moving track carries 0.5% of the frame (at most 0.50%)']
    monkeypatch.setattr(cli, 'shares', shares)
    assert cli.choose(case.frames, weak(evaluate.IDENTITY)).mode == 'layers'
    assert cli.choose(case.frames, weak(0.003), 'layers').mode == 'layers'


def test_a_singular_track_matrix_still_raises(device):
    """Inverses no longer read back whether a matrix was singular (`geometry.inv`), so a singular track matrix must be
    found where the matrices are read on the host: the shot then still raises, and the episode repeats it saying so."""
    case = layered(9, device)
    tracks = [t._replace(matrices=t.matrices.to(device)) for t in case.tracks]
    tracks[1].matrices[-1, 1] = 0.0
    with pytest.raises((np.linalg.LinAlgError, torch.linalg.LinAlgError)):
        cli.choose(case.frames, tracks)


def test_one_frame_that_reads_as_held_does_not_make_a_pan_a_layered_shot(monkeypatch, device):
    frames = to_u16(shot(pan(-4.0, 12), device))
    tracks = [pan(-4.0, 12, 0.4), still(12)]
    held, real = iter([0.04] + [0.0002] * 20), layers_.evidence

    def evidence(f, lead, n, thr, other=None):  # without `other`, the carried score's proof: the pan's own
        if other is None:
            return real(f, lead, n, thr)
        front = torch.zeros(10000)
        front[:round(next(held) * 10000)] = 1
        return SimpleNamespace(front=front.bool())

    monkeypatch.setattr(layers_, 'evidence', evidence)
    assert cli.shares(frames, tracks) == [1.0, pytest.approx(0.0002)]
    assert cli.choose(frames, tracks).mode == 'moved'


def test_a_shot_with_a_second_moving_track_is_never_moved_as_one_image(layers_on, tmp_path, monkeypatch, run, device):
    frames = two_speeds(device)
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [pan(-4.0, len(f), 0.4), pan(2.5, len(f), 0.1), still(len(f))])
    asked = []
    monkeypatch.setattr(cli, 'layered', lambda f, tr, mode: asked.append(mode) or (None, None))
    lines, out = run('convert', str(folder_of(frames, tmp_path / 'planes')))
    summary = json.loads((out / 'summary.json').read_text())
    assert asked == ['layers'] and summary['mode'] == 'repeat'
    assert 'moves on a track of its own' in summary['why'][0]
    assert summary['why'][1:] == ['layers do not apply to this shot']
    assert lines[0].startswith('planes: NOT CONVERTED')


def test_planes_are_tried_only_when_asked_for(tmp_path, monkeypatch, run, device):
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [pan(-4.0, len(f), 0.4), pan(2.5, len(f), 0.1), still(len(f))])
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    solved = []
    frames = two_speeds(device)
    right = torch.zeros(1, *SIZE, device=device)
    right[..., SIZE[1] // 2:] = 1

    def halves(n):
        f = io.to_float(frames[n])
        return [Layer(0, f * (1 - right), torch.zeros_like(f)), Layer(1, f * right, (1 - right).expand_as(f))]

    monkeypatch.setattr(cli.planes_, 'solve', lambda f, tr: solved.append(len(tr)))
    monkeypatch.setattr(cli.planes_, 'layers', lambda f, tr, planes: halves)
    folder = str(folder_of(frames, tmp_path / 'forest'))
    assert json.loads((run('convert', folder)[1] / 'summary.json').read_text())['mode'] == 'repeat' and solved == []
    drawn, at = [], render.at
    monkeypatch.setattr(render, 'at', lambda f, tr, n, t, *rest: drawn.append(t) or at(f, tr, n, t, *rest))
    lines, out = run('convert', folder, '--mode', 'planes')
    summary = json.loads((out / 'summary.json').read_text())
    assert solved == [3] and summary['mode'] == 'planes' and summary['why'] == ['planes was asked for']  # 2 moving, 1 still
    assert max(drawn) == len(frames) - 1  # between planes the picture holds still past the shot's last frame
    assert 'classes' not in summary['scores']['made up']
    assert lines[0].startswith('forest: planes, moved ')


def test_a_mode_that_drags_is_ruled_out_only_on_enough_motions():
    made = {'made up': 0.0, 'dragged': 0.2, 'judged': 400, 'blob': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 0,
            'carried blob': 0, 'carried lasting': 0, 'border blob': 0, 'held back twice': 0.0}
    assert 'taken back' in cli.problem(made)
    assert cli.problem(made | {'judged': 10}) is None
    assert cli.problem(made | {'dragged': 0.05}) is None
    assert cli.problem(made | {'classes': {'edge': 0.0, 'strip': 0.0}}) is None
    assert 'patch of 150 made up pixels' in cli.problem(made | {'dragged': 0.0, 'blob': 150})
    assert 'patch' in cli.problem(made | {'dragged': 0.0, 'blob': 150})
    assert cli.problem(made | {'classes': {'edge': 0.0, 'strip': 0.0}, 'blob': 150}) is None
    assert 'held in place' in cli.problem(made | {'dragged': 0.0, 'stuck blob': 150})
    assert 'held in place' in cli.problem(made | {'classes': {'edge': 0.0, 'strip': 0.0}, 'stuck blob': 150})
    layered_ = made | {'dragged': 0.0, 'classes': {'edge': 0.0, 'strip': 0.0}}
    assert cli.problem(layered_ | {'torn twice': cli.TORN}) is None
    # in one output only: a speck is not seen, an 8 x 8 piece is (the reference's 23238-23242: 101, NOT FIT)
    assert cli.problem(layered_ | {'torn blob': cli.TORN_ONCE}) is None
    assert cli.problem(layered_ | {'torn blob': cli.TORN_ONCE + 1}).endswith(f'of one output, over {cli.TORN_ONCE}')
    assert f'a tear of {cli.TORN + 1} pixels' in cli.problem(layered_ | {'torn twice': cli.TORN + 1})
    assert cli.problem(layered_ | {'torn twice': cli.TORN + 1}).endswith(f'over {cli.TORN}')
    # a held drawing carried with the picture or with a moving layer rules out either
    assert cli.problem(made | {'dragged': 0.0, 'carried lasting': cli.CARRIED}) is None
    assert cli.problem(made | {'dragged': 0.0, 'carried lasting': cli.CARRIED + 1}).startswith('a drawing of 51 pixels')
    assert cli.problem(made | {'dragged': 0.0, 'carried blob': 225}) is None  # over one pair of frames only
    assert cli.problem(layered_ | {'carried lasting': cli.CARRIED}) is None
    assert cli.problem(layered_ | {'carried lasting': cli.CARRIED + 1}).startswith('a drawing of 51 pixels moved though')
    assert cli.problem(layered_ | {'border blob': cli.BORDER}) is None
    assert cli.problem(layered_ | {'border blob': cli.BORDER + 1}).startswith("a moving drawing torn at the frame's edge")
    # backdrop held with the drawings is read under them only (Log Horizon 30865)
    assert cli.problem(layered_ | {'held back twice': cli.HELD_BACK}) is None
    assert cli.problem(layered_ | {'held back twice': 0.006}).startswith('0.60% of the frame held with the drawings')
    assert cli.problem(made | {'dragged': 0.0, 'held back twice': 0.006}) is None


def test_an_asked_mode_is_kept(tmp_path, monkeypatch, run, device):
    frames = to_u16(shot(pan(-4.0, 9), device))
    panning(monkeypatch)
    lines, out = run('convert', str(folder_of(frames, tmp_path / 'shot')), '--mode', 'repeat', '--what', 'asked')
    assert out.name.endswith('-shot-asked') and lines[0].startswith('shot: NOT CONVERTED') and 'repeat was asked for' in lines[0]
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    _, out = run('convert', str(tmp_path / 'shot'), '--mode', 'layers')
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['mode'] == 'moved' and summary['why'] == ['layers was asked for', 'layers do not apply to this shot']


def test_pieces_cover_every_frame_once_and_stay_short():
    assert cli.pieces(30) == cli.pieces(30, 40) == [cli.Piece(0, 29, (0, 29))]
    plan = cli.pieces(300, longest=40, overlap=4)
    cores = [p.core for p in plan]
    assert len(plan) == 10 and cores[0][0] == 0 and cores[-1][1] == 299
    assert all(b[0] == a[1] + 1 for a, b in zip(cores, cores[1:]))
    assert all(p.last - p.first < 40 and (p.first, p.last) == (max(p.core[0] - 4, 0), min(p.core[1] + 4, 299)) for p in plan)


def pieced(case, made, fails=()):
    """`layers.split` for the pieces of `case`: each piece gets the case's own layers, found by its first frame, or
    None when that frame is in `fails`."""
    def split(f, tr):
        first = next(k for k in range(len(case.frames)) if torch.equal(case.frames[k], f[0]))
        made.append(first)
        return None if first in fails else lambda n, without=frozenset(): case.layers(first + n)
    return split


def recorder():
    """A `choose` sink that keeps the mode and the outputs of every attempt."""
    attempts = []

    @contextmanager
    def sink(mode):
        attempts.append((mode, []))
        yield lambda t, image: attempts[-1][1].append((t, image)) or image
    return sink, attempts


def test_a_patch_bound_stops_the_attempt_at_the_instant_it_is_crossed_and_a_share_bound_does_not(layers_on, monkeypatch, device):
    case = layered(9, device)
    grabbed = torch.zeros(SIZE, dtype=torch.bool, device=device)
    grabbed[2:18, 4:24] = True

    def greedy(n):  # backdrop held with the drawing: a stuck patch
        back, front = case.layers(n)
        held = lambda x, v: torch.where(grabbed, v, x)
        return [back, front._replace(colour=held(front.colour, io.to_float(case.frames[n])), transmission=held(front.transmission, 0.0))]

    def holed(n):  # the strip left a hole: a share bound
        back, front = case.layers(n)
        return [back._replace(colour=back.colour * front.transmission), front]

    def garbled(n):  # a made up patch on the held drawing, no bound under held drawings, and the edge share over its own
        back, front = case.layers(n)
        return [back, front._replace(colour=torch.where(front.transmission < 0.5, 1 - front.colour, front.colour))]

    for split, rule, stops in ((greedy, 'held in place', True), (holed, 'made up strip', False), (garbled, 'made up edge', False)):
        full = evaluate.made_up(case.frames, case.tracks, lambda t: render.at(case.frames, case.tracks, render.nearest(t, 9), t, split),
                                evaluate.layer_classes(9, case.tracks, split))
        crossed = [r['t'] for r in full['frames'] if cli._patch(r, True)][:1]
        assert rule in cli.problem(full) and bool(crossed) == stops and (split is not garbled or full['blob'] > cli.BLOB)
        monkeypatch.setattr(layers_, 'split', lambda f, tr: split)
        sink, attempts = recorder()
        plan = cli.choose(case.frames, case.tracks, 'auto', None, sink)
        assert plan.mode == 'repeat' and rule in plan.why[1] and [m for m, _ in attempts] == ['layers', 'repeat']
        written = [t for t in render.times(9) if t <= (crossed or [9])[0]]
        assert [t for t, _ in attempts[0][1]] == written and (len(written) < 9) == stops


def test_the_score_is_told_what_each_frame_holds_in_front_of_the_backdrop(layers_on, monkeypatch, device):
    case = layered(9, device)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    made_up, fronts = evaluate.made_up, []
    monkeypatch.setattr(evaluate, 'made_up', lambda *a, **k: fronts.append(k['front']) or made_up(*a, **k))
    assert cli.choose(case.frames, case.tracks, 'auto').mode == 'layers' and len(fronts) == 1
    assert all(torch.equal(fronts[0](n).colour, case.layers(n)[-1].colour) for n in range(9))


def test_a_frames_layers_are_made_once_though_the_render_reads_them_again_frames_away(monkeypatch, device):
    case = layered(16, device)
    shake = (torch.rand(16, generator=torch.Generator().manual_seed(4)) - 0.5).tolist()  # border rows far frames show
    back = case.tracks[1]._replace(matrices=torch.stack([geometry.translation(-5.3 * n, y, device) for n, y in enumerate(shake)]))
    made = collections.Counter()
    monkeypatch.setattr(layers_, 'split', lambda f, tr: lambda n, without=frozenset(): made.update([n]) or case.layers(n))
    runs = []
    for kept in (cli.KEPT, 4, 0):
        monkeypatch.setattr(cli, 'KEPT', kept)
        made.clear()
        sink, attempts = recorder()
        plan = cli.choose(case.frames, [case.tracks[0], back], 'layers', None, sink)
        runs.append((max(made.values()), len(made), plan.made, attempts[0][1]))
    assert runs[0][:2] == (1, 16) and 1 < runs[1][0] < runs[2][0]  # made once; again with the layers' own few kept
    for _, _, made_up, outputs in runs[1:]:
        assert made_up == runs[0][2] and [t for t, _ in outputs] == [t for t, _ in runs[0][3]] == render.times(16)
        assert all(torch.equal(a, b) for (_, a), (_, b) in zip(outputs, runs[0][3]))


def test_a_mode_ruled_out_lets_go_of_its_layers_before_the_next_is_tried(layers_on, monkeypatch, device):
    case, made, alive = layered(9, device), [], []

    def split(f, tr):
        def holed(n, without=frozenset()):  # the strip left a hole: layers are ruled out
            back, front = case.layers(n)
            return [back._replace(colour=back.colour * front.transmission), front]
        made.append(weakref.ref(holed))
        return holed

    def repeat(*args):
        gc.collect()
        alive.append(made[0]() is not None)

    monkeypatch.setattr(layers_, 'split', split)
    monkeypatch.setattr(cli, 'repeat', repeat)
    assert cli.choose(case.frames, case.tracks, 'auto', None, recorder()[0]).mode == 'repeat'
    assert alive == [False]


def test_a_long_shot_keeps_one_mode_across_its_pieces(layers_on, monkeypatch, device):
    case = layered(30, device)
    made = []
    monkeypatch.setattr(layers_, 'split', pieced(case, made))
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink, longest=16)
    assert plan.mode == 'layers' and [m for m, _ in attempts] == ['layers'] and made == [0, 4, 11, 18]
    assert [t for t, _ in attempts[0][1]] == render.times(30)
    whole, together = recorder()
    assert cli.choose(case.frames, case.tracks, 'auto', None, whole).mode == 'layers'
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(attempts[0][1], together[0][1], strict=True))

    frames = to_u16(shot(pan(-4.0, 30), device))
    sizes = []
    renderer = cli.renderer
    monkeypatch.setattr(cli, 'renderer', lambda mode, f, *rest: sizes.append((mode, len(f))) or renderer(mode, f, *rest))
    assert cli.choose(frames, [still(30), pan(-4.0, 30)], 'auto', None, None, longest=16).mode == 'moved'
    assert sizes == [('moved', 30)]


def test_a_failing_piece_turns_the_whole_shot_into_repetition_and_says_so(layers_on, monkeypatch, device):
    case = layered(30, device)

    def holed(n):
        back, front = case.layers(n)
        return [back._replace(colour=back.colour * front.transmission) if n >= 15 else back, front]

    made = []
    monkeypatch.setattr(layers_, 'split', pieced(case._replace(layers=holed), made))
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink, longest=16)
    assert plan.mode == 'repeat' and plan.made is None and made == [0, 4, 11]
    assert plan.why[1].startswith('layers ruled out on frames 11-25: made up strip 100.00% over')
    assert len(plan.why) == 2 and plan.tried['layers']['classes']['strip'] == 1
    assert [m for m, _ in attempts] == ['layers', 'repeat'] and len(attempts[0][1]) < len(render.times(30))
    assert [t for t, _ in attempts[1][1]] == render.times(30)
    assert all(torch.equal(image, io.to_float(case.frames[render.nearest(t, 30)])) for t, image in attempts[1][1])

    made.clear()
    solved = []
    monkeypatch.setattr(layers_, 'split', pieced(case, made, fails={11}))
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.2, 1.0, 0.2])
    monkeypatch.setattr(cli.planes_, 'solve', lambda f, tr: solved.append(len(tr)))

    def planar(f, tr, planes):  # the planes are given the backdrop, the other pan and the still track, in that order
        first = next(k for k in range(len(case.frames)) if torch.equal(case.frames[k], f[0]))

        def layers(n):
            back, front = case.layers(first + n)
            return [back._replace(track=0), front._replace(track=2)]
        return layers

    monkeypatch.setattr(cli.planes_, 'layers', planar)
    tracks = [*case.tracks, pan(-1.0, 30, 0.1)]
    plan = cli.choose(case.frames, tracks, 'auto', None, None, longest=16)
    assert plan.mode == 'repeat' and plan.why[1:] == ['layers do not apply to frames 11-25'] and made == [0, 4, 11]
    sink, attempts = recorder()
    assert cli.choose(case.frames, tracks, 'planes', None, sink, longest=16).mode == 'planes'
    assert solved == [3] and [m for m, _ in attempts] == ['planes']  # planes take the whole shot


def test_evaluate_scores_the_chosen_mode_next_to_its_controls(layers_on, tmp_path, monkeypatch, run, device):
    case = layered(12, device, redrawn={4, 5})
    folder = folder_of(case.frames, tmp_path / 'held')
    monkeypatch.setattr(tracks_, 'estimate', lambda f: case.tracks if len(f) == 12 else [still(len(f), 0.2), pan(-10.6, len(f), 0.8)])
    made, withheld = [], []

    def split(f, tr):
        made.append(len(f))
        stride = 2 if len(tr[1].matrices) > 1 and float(tr[1].matrices[1, 0, 2]) < -8 else 1

        def layers_of(k, without=frozenset()):
            withheld.append((k, without))
            return case.layers(stride * k)
        return layers_of

    monkeypatch.setattr(layers_, 'split', split)
    lines, out = run('evaluate', str(folder))
    results = json.loads((out / 'scores.json').read_text())
    assert list(results) == ['mode', 'why', 'tried', 'made up', 'flips', 'held pairs, upper bound', 'identity', 'dropped frames',
                             'dropped frames, repetition', 'held pairs', 'held pairs, repetition']
    identity = results['identity']['total']
    assert results['mode'] == 'layers' and identity['over12'] == 0 and identity['over4'] < 0.001 * identity['pixels']
    share = lambda s: s['total']['over4'] / max(s['total']['pixels'], 1)
    causal = results['held pairs']
    scored = sorted(p['pair'] for part in ('held', 'redraw') for p in causal[part]['pairs'])
    assert causal['kind'] == 'causal' and len(scored) == 8 and [p['pair'] for p in causal['redraw']['pairs']] == [3]
    assert made[:2] == [12, 6] and sorted(made[2:]) == [n + 1 for n in scored]
    later = [w for _, w in withheld if w]
    assert len(later) >= 11 and all(w == frozenset(range(min(w), 12)) and min(w) > k for k, w in withheld if w)
    assert share(results['held pairs']['held']) < 0.02 < 0.5 < share(results['held pairs, repetition']['held'])
    assert results['held pairs, upper bound']['kind'].startswith('upper bound')
    assert share(results['dropped frames']) < 0.05 < 0.5 < share(results['dropped frames, repetition'])
    assert max(f['over4'] / f['pixels'] for f in results['dropped frames']['frames']) < 0.02
    text = '\n'.join(lines)
    assert 'made up ' in text and 'grey strip 100.0%' in text and 'held pairs, held (7)' in text
    assert 'held pairs, repetition, redraw (2)' in text


def test_all_converts_every_shot_folder_that_is_not_a_link(tmp_path, monkeypatch, capsys, device):
    shots = tmp_path / 'work' / 'shots'
    frames = to_u16(shot(pan(-4.0, 6), device))
    for name in ('b', 'a'):
        folder_of(frames, shots / name)
    (shots / 'c').symlink_to(shots / 'a')
    (shots / 'd').mkdir()
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    panning(monkeypatch, count=6)
    cli.main(['all'])
    out = capsys.readouterr().out.strip().splitlines()
    assert [l.split(':')[0] for l in out[-3:]] == ['a', 'b', 'd']
    assert out[-3].startswith('a: moved, moved') and out[-1].startswith('d: FAILED, FileNotFoundError')
    assert len([p for p in (tmp_path / 'out').iterdir() if p.name.endswith('-all')]) == 2


def test_cli_scores_a_synthetic_shot(tmp_path, monkeypatch, capsys, device):
    from cadence import synth
    truth = synth.make('pan', (54, 96), 6, 0, device)
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(tracks_, 'estimate', lambda f: truth.tracks)
    cli.main(['synth', 'pan', '--size', '54x96', '--frames', '6'])
    out = Path(capsys.readouterr().out.strip().splitlines()[-1])
    results = json.loads((out / 'scores.json').read_text())
    assert set(results) == {'true layers', 'true tracks, no layers', 'converter', 'repetition'}
    assert results['converter']['total']['psnr'] > results['repetition']['total']['psnr'] + 10
    assert len(results['converter']['frames']) == len(truth.truth) == 13


def test_a_tear_that_one_frame_proves_rules_the_layers_out_and_says_so(layers_on, monkeypatch, device):
    """ep-a38's wagon: paint about a travelling outline held at its source place, which the stuck patch cannot see
    (flat cloth is told by one neighbour only), is refused from 5 x 5 pixels on; 4 x 4 or nothing held is kept."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.2, 1.0])
    plans = {}
    for held in ((0, 0), (4, 4), (5, 5), (12, 40)):
        case = canopy(device, held)
        monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
        plans[held] = cli.choose(case.frames, case.tracks)
    assert plans[0, 0].mode == plans[4, 4].mode == 'layers'
    assert (plans[0, 0].made['torn twice'], plans[4, 4].made['torn twice']) == (0, 16)
    for held, score, where in (((5, 5), 'torn twice', f'two outputs within {evaluate.PERSIST} frames, over 16'),
                               ((12, 40), 'torn blob', f'one output, over {cli.TORN_ONCE}')):
        tried = plans[held].tried['layers']
        assert plans[held].mode == 'repeat' and tried[score] > 16 and tried['stuck blob'] <= cli.BLOB
        assert plans[held].why[1] == (f'layers ruled out: a tear of {tried[score]} pixels held in place though a '
                                      f'frame shows them moving and nothing near them holds, in a {evaluate.WINDOW} px '
                                      f'window of {where}')
    assert plans[12, 40].tried['layers']['torn blob'] > cli.TORN_ONCE >= plans[5, 5].tried['layers']['torn blob']


def test_a_held_drawing_carried_with_the_picture_rules_moved_out_and_layers_are_tried(layers_on, monkeypatch, device):
    """Log Horizon 757: a held rock, 0.29% of the frame by the median of what is proven to hold, was moved as one
    image and carried up to 33 px with the ground. Held still over a pan of 20 px a frame, a drawing of 0.2% of the
    frame now rules moved out at the first output of the second pair that carries it; layers are tried next (DESIGN 4.1: moved only with
    nothing decisive on the identity), and where they do not apply the shot is repetition with both reasons."""
    case = held_shape(device, (240, 540), (16, 17), count=9, step=99)
    assert cli.shares(case.frames, case.tracks)[0] < evaluate.IDENTITY
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink)
    moved = plan.tried['moved']
    assert plan.mode == 'repeat' and [m for m, _ in attempts] == ['moved', 'repeat']
    assert plan.why[1:] == [f'moved ruled out: a drawing of {moved["carried lasting"]} pixels moved though the frames '
                            f'show it holding still, in a {evaluate.WINDOW} px window, over {cli.CARRIED} in two frame '
                            f'pairs or more',
                            'layers do not apply to this shot']
    assert moved['made up'] == moved['blob'] == moved['stuck blob'] == moved['torn blob'] == 0
    assert [t for t, _ in attempts[0][1]] == render.times(9)[:5]  # stopped at frame 2's first in-between output
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    plan = cli.choose(case.frames, case.tracks)
    assert plan.mode == 'layers' and list(plan.tried) == ['moved', 'layers'] and plan.made['carried blob'] <= 1

    def behind(n, without=frozenset()):  # the drawing taken for backdrop: carried with it, refused (Log Horizon 300)
        back, front = case.layers(n)
        clear = torch.ones_like(front.transmission)
        return [back._replace(colour=io.to_float(case.frames[n])), front._replace(colour=0 * clear, transmission=clear)]
    monkeypatch.setattr(layers_, 'split', lambda f, tr: behind)
    plan = cli.choose(case.frames, case.tracks)
    lasting = plan.tried['layers']['carried lasting']
    assert plan.mode == 'repeat' and lasting > cli.CARRIED
    assert plan.why[-1] == (f'layers ruled out: a drawing of {lasting} pixels moved though the frames show it holding '
                            f'still, in a {evaluate.WINDOW} px window, over {cli.CARRIED} in two frame pairs or more')


def test_paint_that_rides_a_track_of_its_own_is_not_a_carried_drawing(layers_on, monkeypatch, device):
    """s1-day-pan read 132 carried under layers on soft trees and clouds that ride a second track, proven held
    against her own track alone. Stripes sliding by their own period a frame on a track of their own read held under
    the lead's proof; moved rightly by their layer, the shot is converted."""
    case = striped(device)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    plan = cli.choose(case.frames, case.tracks)
    assert plan.mode == 'layers' and plan.made['carried lasting'] <= 16


def test_a_held_piece_just_over_the_carried_bound_is_refused(monkeypatch, device):
    """A held textured block of 7 x 7 pixels carried whole reads 49 and is moved; 7 x 8 reads 56 and is not."""
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    plans = {hw: cli.choose(*held_shape(device, shape=hw, step=99, right=84.5)[:2]) for hw in ((7, 7), (7, 8))}
    assert plans[7, 7].mode == 'moved' and plans[7, 7].made['carried blob'] == 49
    assert plans[7, 8].mode == 'repeat' and plans[7, 8].tried['moved']['carried blob'] == 56


def test_a_drawing_held_over_one_pair_is_moved_and_over_two_it_is_not(monkeypatch, device):
    """Log Horizon 12204 to 12393, an aerial pan of 190 frames, was refused for its first frame alone (a banner that one
    pair proves held, redrawn every frame). A drawing shown in two frames is carried in their outputs over the bound
    and the shot is moved; shown in three it holds over two pairs and the shot is repetition."""
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    plans = {s: cli.choose(*held_for(device, s, (240, 540), (16, 17), 9)[:2]) for s in ((3, 4), (3, 4, 5))}
    assert plans[3, 4].mode == 'moved' and plans[3, 4].made['carried blob'] > cli.CARRIED
    assert plans[3, 4, 5].mode == 'repeat' and plans[3, 4, 5].why[1].endswith('in two frame pairs or more')


def test_a_drawing_torn_at_the_frames_edge_refuses_layers(layers_on, monkeypatch, device):
    """s1-day-pan was kept with her border rows held across the frame beside every redraw (outputs 34 to 79): a
    drawing on a track of its own whose rows at the frame's edge no frame of it shows is refused; held, it converts."""
    plans = {}
    for step in (99, 2):
        case = torn_edge(device, step)
        monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
        plans[step] = cli.choose(case.frames, case.tracks)
    assert plans[99].mode == 'layers' and plans[99].made['border blob'] == 0
    edge = plans[2].tried['layers']['border blob']
    assert plans[2].mode == 'repeat' and edge > cli.BORDER
    assert plans[2].why[-1] == (f"layers ruled out: a moving drawing torn at the frame's edge: {edge} pixels in the "
                                f"rows its track brings in that the other frame does not show, in a {evaluate.WINDOW} "
                                f"px window, over {cli.BORDER}")


def test_backdrop_held_with_the_drawings_refuses_layers_and_says_so(layers_on, monkeypatch, device):
    """Log Horizon 30865 was kept with camouflaged creatures that ride the backdrop's zoom held whole with the drawings
    (0.78% of the frame in two outputs in a row, not seen at normal size; every fit layered shot looked at 0.37% or
    less; the damage the looks saw there, its refocused forest, is hardly marked). A
    block of a backdrop sliding under the torn and stuck patches' reach, held in front, is refused over HELD_BACK of the
    frame in two outputs in a row; a smaller one is kept."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.2, 1.0])
    plans = {}
    for rows in (6, 32):
        case = held_back(device, block=(slice(8, 8 + rows), slice(20, 30)))
        monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
        plans[rows] = cli.choose(case.frames, case.tracks)
    assert plans[6].mode == 'layers' and 0 < plans[6].made['held back twice'] <= cli.HELD_BACK
    held = plans[32].tried['layers']['held back twice']
    assert plans[32].mode == 'repeat' and held > cli.HELD_BACK
    assert plans[32].why[1] == (f'layers ruled out: {held:.2%} of the frame held with the drawings though its own frame '
                                f'shows it moving with the backdrop, in two outputs in a row, over {cli.HELD_BACK:.1%}')


def test_with_layers_switched_off_a_shot_that_holds_still_in_part_plays_as_the_original(monkeypatch, device):
    """The owner's rule of 7 Dec 2026: no layers are made, nothing is tried, and the reason keeps the share."""
    case = layered(9, device)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: pytest.fail('layers were made though they are switched off'))
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink)
    assert plan.mode == 'repeat' and plan.tried == {} and plan.made is None and len(plan.why) == 1
    assert [m for m, _ in attempts] == ['repeat'] and [t for t, _ in attempts[0][1]] == render.times(9)
    assert all(torch.equal(image, io.to_float(case.frames[render.nearest(t, 9)])) for t, image in attempts[0][1])
    monkeypatch.setattr(cli, 'AUTO_LAYERS', True)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: case.layers)
    on = cli.choose(case.frames, case.tracks)
    assert on.mode == 'layers' and on.why[0].endswith('% of the frame holds still over one moving track')
    assert plan.why == [f'layers are switched off: {on.why[0]}']  # web/tools/oracle.ts reads the kind by its last words


def test_with_layers_switched_off_a_carried_drawing_ends_moved_in_repetition(monkeypatch, device):
    case = held_shape(device, (240, 540), (16, 17), count=9, step=99)
    monkeypatch.setattr(layers_, 'split', lambda f, tr: pytest.fail('layers were made though they are switched off'))
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink)
    assert plan.mode == 'repeat' and list(plan.tried) == ['moved'] and [m for m, _ in attempts] == ['moved', 'repeat']
    # web/tools/oracle.ts reads a refused moved attempt by these two reasons
    assert plan.why[0].endswith(': one moving image') and plan.why[1].startswith('moved ruled out: a drawing of ')
    assert plan.why[2:] == ['layers are switched off: the held drawing is not tried under layers']


def test_with_layers_switched_off_asked_layers_are_still_made(monkeypatch, device):
    case, made = layered(9, device), []
    monkeypatch.setattr(layers_, 'split', lambda f, tr: made.append(len(f)) or case.layers)
    assert cli.choose(case.frames, case.tracks).mode == 'repeat' and made == []
    plan = cli.choose(case.frames, case.tracks, 'layers')
    assert plan.mode == 'layers' and plan.why == ['layers was asked for'] and made == [9]


def test_with_layers_switched_off_a_one_image_shot_is_moved_as_before(monkeypatch, device):
    frames, tracks = to_u16(shot(pan(-4.0, 9), device)), [still(9), pan(-4.0, 9)]
    monkeypatch.setattr(layers_, 'split', lambda f, tr: pytest.fail('layers were made for a one image shot'))
    plans = {}
    for on in (False, True):
        monkeypatch.setattr(cli, 'AUTO_LAYERS', on)
        sink, attempts = recorder()
        plans[on] = cli.choose(frames, tracks, 'auto', None, sink), attempts
    (off, written), (on, before) = plans[False], plans[True]
    assert off.mode == on.mode == 'moved' and off.why == on.why and off.made == on.made
    assert [m for m, _ in written] == ['moved'] and len(written[0][1]) == len(render.times(9))
    assert all(t == u and torch.equal(a, b) for (t, a), (u, b) in zip(written[0][1], before[0][1], strict=True))
