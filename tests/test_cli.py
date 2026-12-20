import collections
import gc
import json
import weakref
import math
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cadence import cli, episode, evaluate, geometry, io, render, seam
from cadence import layers as layers_
from cadence import tracks as tracks_
from cadence.io import save_png, to_u16
from cadence.model import Layer
from test_evaluate import SIZE, canopy, held_back, held_for, held_shape, layered, pan, shot, glide_back, still, striped, torn_edge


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
        expected = to_u16(render.single(frames, track, t, own=True)).permute(1, 2, 0).cpu().numpy()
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
    # the record says which policy made it, and what the moved attempt held
    assert summary['policy'] == cli.written(cli.DEFAULT) and (summary['held'], summary['fell back']) == ([], False)


def test_the_summary_says_the_policy_the_outputs_held_and_the_fallback(tmp_path, monkeypatch, run, device):
    shot_folder = str(folder_of(to_u16(shot(pan(-4.0, 9), device)), tmp_path / 'pan'))
    panning(monkeypatch)
    today = json.loads((run('convert', shot_folder, '--today')[1] / 'summary.json').read_text())
    assert today['mode'] == 'moved' and today['policy'] == cli.written(cli.TODAY) and today['held'] == []
    # the edge from 1 px holds the outputs past the last frame (the track goes on there): with no share left, the
    # shot falls back, and the record keeps what it held
    flags = ['--edge-depth', '1', '--held-share', '0']
    fell = json.loads((run('convert', shot_folder, *flags)[1] / 'summary.json').read_text())
    assert fell['mode'] == 'repeat' and fell['fell back'] and fell['held'] == [t for t in render.times(9) if t > 8]
    assert fell['why'][-1] == 'moved ruled out: 2 of its 18 outputs between source frames held, over 0%'
    assert all('that no frame of the shot shows' in w for w in fell['held why'])
    assert fell['policy'] == cli.written(replace(cli.DEFAULT, edge_deep=1, held_share=0.0))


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


# the checks of before `still` refuse the shot: `still` reads a drawing held over a pan too, and these tests are of
# the others
SHOT = cli.Policy(**dict.fromkeys(cli.CHECKS, 'shot') | {'still': 'keep'})
KEEP = cli.Policy(**dict.fromkeys(cli.CHECKS, 'keep'))
# the five gate checks refuse the shot, the edge is not read for a verdict (as TODAY): with the track going on past
# its end knots, a fast synthetic pan's outputs past its end frames show a block no frame shows
GATE = replace(SHOT, edge='keep')


def off_of(made, deep):
    """The largest seam reading of the outputs `made` shows (`made['edges']`), at `deep` px or more, as `cli.edge`
    counts it, or None."""
    held = set(made['held'])
    reads = [q[4] for t, (bare, pieces) in made['edges'].items() if t not in held for q in pieces
             if q[3] >= deep and q[4] is not None and q[5] > seam.SEEN * made['tau']]
    return max(reads, default=None)


def bare_of(made):
    """The largest bare block of the outputs `made` shows."""
    held = set(made['held'])
    return max((tuple(b) for t, (b, _) in made['edges'].items() if t not in held), default=(0, 0, 0))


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
    monkeypatch.setattr(cli, 'DEFAULT', GATE)  # the refusal, when the checks refuse the shot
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
    monkeypatch.setattr(cli, 'DEFAULT', GATE)  # the refusal, when the checks refuse the shot
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    plans = {hw: cli.choose(*held_shape(device, shape=hw, step=99, right=84.5)[:2]) for hw in ((7, 7), (7, 8))}
    assert plans[7, 7].mode == 'moved' and plans[7, 7].made['carried blob'] == 49
    assert plans[7, 8].mode == 'repeat' and plans[7, 8].tried['moved']['carried blob'] == 56


def test_a_drawing_held_over_one_pair_is_moved_and_over_two_it_is_not(monkeypatch, device):
    """Log Horizon 12204 to 12393, an aerial pan of 190 frames, was refused for its first frame alone (a banner that one
    pair proves held, redrawn every frame). A drawing shown in two frames is carried in their outputs over the bound
    and the shot is moved; shown in three it holds over two pairs and the shot is repetition."""
    monkeypatch.setattr(cli, 'DEFAULT', GATE)  # the refusal, when the checks refuse the shot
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
    monkeypatch.setattr(cli, 'DEFAULT', GATE)  # the refusal, when the checks refuse the shot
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


def staggered(off, device, count=9):
    """A pan of 6 px a frame whose odd frames show the picture `off` px lower than the track places it: at the edge
    the even frames are filled 2.4 px deep from a picture `off` px aside."""
    track = pan(-6.0, count)
    frames = [shot(track._replace(matrices=track.matrices[n:n + 1] @ geometry.translation(0, -off * (n % 2))),
                   device)[0] for n in range(count)]
    return to_u16(torch.stack(frames)), [still(count), track]


def test_with_the_edge_set_to_shot_a_moved_shot_filled_at_its_edge_off_the_frame_it_continues_plays_as_the_original(
        monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    edge = replace(SHOT, edge_deep=3, ends=True)  # past its end knots the track holds: only the fills are read
    frames, tracks = staggered(2.0, device)
    sink, attempts = recorder()
    plan = cli.choose(frames, tracks, 'auto', None, sink, policy=edge)
    assert plan.mode == 'repeat' and 'px off the frame it continues at the seam' in plan.why[-1]
    assert [m for m, _ in attempts] == ['moved', 'repeat'] and len(attempts[0][1]) < len(render.times(9))
    asked = cli.choose(frames, tracks, 'moved', policy=edge)
    assert asked.mode == 'moved' and abs(off_of(asked.made, 3) - 2.0) < 0.25 and off_of(asked.made, 4) is None
    straight = cli.choose(*staggered(0.0, device), 'auto', policy=edge)
    # a fill that continues the picture reads nothing: its seam is within the noise
    assert straight.mode == 'moved' and off_of(straight.made, 1) is None and bare_of(straight.made) == (0, 0, 0)
    # a fill shallower than the edge's depth is shown; a reading under OFF is no break
    assert cli.choose(frames, tracks, 'auto', policy=replace(edge, edge_deep=4)).mode == 'moved'
    monkeypatch.setattr(cli, 'OFF', 2.5)
    assert cli.choose(frames, tracks, 'auto', policy=edge).mode == 'moved'


def test_with_the_edge_set_to_shot_a_moved_shot_with_a_block_no_frame_shows_plays_as_the_original(device):
    edge = replace(SHOT, edge_deep=1, ends=True)  # past its end knots the track holds: only the slant is read
    level = pan(-6.0, 9)
    slant = level._replace(matrices=level.matrices.clone())
    slant.matrices[:, 1, 2] = 9.0 * torch.arange(9, dtype=torch.float64)
    plans = {}
    for name, track in (('level', level), ('slant', slant)):
        frames, tracks = to_u16(shot(track, device)), [still(9), track]
        sink, attempts = recorder()
        plans[name] = (cli.choose(frames, tracks, 'auto', None, sink, policy=edge), attempts,
                       cli.choose(frames, tracks, 'moved', policy=edge))
    (kept, _, _), (refused, attempts, asked) = plans['level'], plans['slant']
    assert kept.mode == 'moved' and bare_of(kept.made) == (0, 0, 0)
    assert refused.mode == 'repeat' and 'that no frame of the shot shows, in one output' in refused.why[-1]
    assert [m for m, _ in attempts] == ['moved', 'repeat'] and len(attempts[0][1]) < len(render.times(9))
    assert asked.mode == 'moved' and bare_of(asked.made)[0] > cli.BARE


def test_the_edge_flags_an_output_only_for_a_block_or_a_fill_off_its_frame_from_the_edge_depth_on():
    row, block = torch.zeros(60, 80, dtype=torch.bool), torch.zeros(60, 80, dtype=torch.bool)
    row[-1] = True
    block[:4, :4] = True
    assert cli._bare(row) == (15, 80, 0) and cli.edge(cli._bare(row), [], 3.0, 1) is None
    assert cli._bare(block) == (16, 16, 4) and '16 pixels in a 15 px square' in cli.edge(cli._bare(block), [], 3.0, 4)
    assert cli.edge(cli._bare(block), [], 3.0, 5) is None
    piece = lambda depth, px, miss: [5, 2, 64, depth, px, miss]
    assert cli.edge((0, 0, 0), [piece(3, 1.0, 9.0)], 3.0, 3) is None
    assert 'top edge, 3 px deep, sits 1.1 px off' in cli.edge((0, 0, 0), [piece(3, 1.05, 9.0)], 3.0, 3)
    # the term: a seam within the shot's noise shows no break
    assert cli.edge((0, 0, 0), [piece(3, 1.05, 2.9)], 3.0, 3) is None


def test_at_the_owners_level_a_strip_under_eight_px_is_shown_however_far_off_and_from_eight_held():
    """The owner, 11 Dec 2026 22:48: a strip of a few rows at an edge is barely noticeable; the lead's level holds an
    output at the edge only from 8 px deep (DEFAULT)."""
    piece = lambda depth: [5, 3, 64, depth, 19.5, 40.0]
    assert cli.DEFAULT.edge == 'skip' and cli.DEFAULT.edge_deep == 8
    assert cli.edge((0, 0, 0), [piece(7)], 3.0, cli.DEFAULT.edge_deep) is None
    assert '8 px deep, sits 19.5 px off' in cli.edge((0, 0, 0), [piece(8)], 3.0, cli.DEFAULT.edge_deep)
    assert cli.edge((225, 400, 7), [], 3.0, cli.DEFAULT.edge_deep) is None
    assert '(400 in all, 8 px deep)' in cli.edge((225, 400, 8), [], 3.0, cli.DEFAULT.edge_deep)


def test_at_the_owners_level_a_shallow_fill_off_its_frame_stays_moved(monkeypatch, device):
    """The fill 2.4 px deep that sits 2 px off is held at depth 1 to 3 and shown at the default depth, 8."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    deep = cli.choose(frames, tracks, levels=True)
    assert deep.mode == 'moved' and deep.made['held'] == [] and off_of(deep.made, 3) > cli.OFF
    # without `levels` only the pieces at the policy's depth are read: none here
    assert all(pieces == [] for _, pieces in cli.choose(frames, tracks).made['edges'].values())
    shallow = cli.choose(frames, tracks, policy=replace(cli.DEFAULT, edge_deep=3, ends=True))
    assert shallow.made['held'] and all('px off the frame it continues' in w for w in shallow.made['held why'])


def written_of(frames, tracks, mode='auto', policy=None):
    sink, attempts = recorder()
    plan = cli.choose(frames, tracks, mode, None, sink, policy=policy)
    return plan, attempts


# the track held at its end knots: the outputs past the shot's end frames are those frames, and only the fills
# between frames are read
EDGE3 = replace(cli.DEFAULT, edge_deep=3, ends=True)


def test_an_output_whose_edge_is_off_its_frame_is_held_as_its_source_frame_and_the_rest_converted(monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    plan, attempts = written_of(frames, tracks, policy=EDGE3)
    times = render.times(9)
    assert plan.mode == 'moved' and [m for m, _ in attempts] == ['moved'] and len(attempts[0][1]) == len(times)
    held = set(plan.made['held'])
    assert held and len(held) == len(plan.made['held why']) and len(held) < len(times) // 2
    assert all('px off the frame it continues' in why for why in plan.made['held why'])
    for t, image in attempts[0][1]:
        n = render.nearest(t, 9)
        if t in held:
            # the source frame to the bit, at an instant between frames
            assert t != math.floor(t) and torch.equal(to_u16(image), frames[n])
        else:
            assert torch.equal(image, render.at(frames, [tracks[1]], n, t, ends=True, own=True))
    # only outputs whose fill reads off are held: those of even frames, filled from the odd frames set aside
    assert all(render.nearest(t, 9) % 2 == 0 for t in held)
    # the scores are those of the outputs shown converted: no row of a held one
    assert not held & {r['t'] for r in plan.made['frames']}
    # an asked mode holds alike, and a straight pan holds nothing
    asked = cli.choose(frames, tracks, 'moved', policy=EDGE3)
    assert asked.mode == 'moved' and asked.made['held'] == plan.made['held']
    straight = cli.choose(*staggered(0.0, device), 'auto', policy=EDGE3)
    assert straight.mode == 'moved' and straight.made['held'] == []


def test_an_output_with_a_block_no_frame_shows_is_held(device):
    slant = pan(-6.0, 9)
    slant = slant._replace(matrices=slant.matrices.clone())
    slant.matrices[:, 1, 2] = 9.0 * torch.arange(9, dtype=torch.float64)
    frames, tracks = to_u16(shot(slant, device)), [still(9), slant]
    plan, attempts = written_of(frames, tracks, policy=replace(cli.DEFAULT, edge_deep=1, ends=True))
    held = set(plan.made['held'])
    assert plan.mode == 'moved' and held and all('that no frame of the shot shows' in w for w in plan.made['held why'])
    assert all(torch.equal(to_u16(image), frames[render.nearest(t, 9)]) for t, image in attempts[0][1] if t in held)
    assert bare_of(plan.made)[0] <= cli.BARE


def test_a_shot_that_holds_too_much_plays_as_the_original_by_the_fallback(monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    held = len(cli.choose(frames, tracks, 'auto', policy=EDGE3).made['held'])
    between = len([t for t in render.times(9) if t != math.floor(t)])
    for bounds, words in (({'held_share': (held - 1) / between}, 'outputs between source frames held, over'),
                          ({'held_run': 0, 'held_share': 1.0}, 'outputs in a row show a source frame as it stands, over 0')):
        plan = cli.choose(frames, tracks, 'auto', policy=replace(EDGE3, **bounds))
        assert plan.mode == 'repeat' and words in plan.why[-1], bounds
    assert cli.choose(frames, tracks, 'auto', policy=replace(EDGE3, held_share=held / between)).mode == 'moved'
    share = replace(EDGE3, held_share=0.6)
    # the outputs between source frames alone: 1.0 is at a whole instant
    assert cli._fallback([1.0, 1.4, 1.8], [1.0, 1.4, 1.8, 2.2, 3.4], share) is None
    assert cli._fallback([1.0, 1.4, 1.8, 3.4], [1.0, 1.4, 1.8, 2.2, 3.4], share) == (
        '3 of its 4 outputs between source frames held, over 60%')
    run = replace(EDGE3, held_run=1, held_share=1.0)
    assert '2 outputs in a row show' in cli._fallback([1.4, 1.8, 3.4], [1.0, 1.4, 1.8, 2.2, 3.4], run)
    # an output at a whole instant between held ones shows a source frame too: the pan stops for 4 outputs
    assert '4 outputs in a row show' in cli._fallback([1.4, 1.8, 2.2], [1.0, 1.4, 1.8, 2.0, 2.2, 2.6], run)


def test_a_carried_drawing_is_held_output_by_output_and_the_shot_converts(monkeypatch, device):
    """A held drawing in frames 3 to 5, under the gate that holds: each output that carries it over CARRIED is its source
    frame, the rest of the shot plays moved as it is written without the gate, to the bit. (Held all along, as Log
    Horizon 757's rock, every output between frames is held and the shot is the original: the fallback.) Past the
    last frame the track goes on (DEFAULT), and the outputs there show a block no frame shows: held by the edge."""
    monkeypatch.setattr(layers_, 'split', lambda f, tr: pytest.fail('layers were made though they are switched off'))
    whole = cli.choose(*held_shape(device, (240, 540), (16, 17), count=9, step=99)[:2])
    assert whole.mode == 'repeat' and whole.why[-1] == 'moved ruled out: 18 of its 18 outputs between source frames held, over 50%'
    why = dict(zip(whole.tried['moved']['held'], whole.tried['moved']['held why']))
    assert [t for t, w in why.items() if w.startswith('a drawing of ')] == [
        t for t in render.times(9) if 0 < t < 8 and t != math.floor(t)]
    assert all('that no frame of the shot shows' in w for t, w in why.items() if t > 8)
    case = held_for(device, (3, 4, 5), (240, 540), (16, 17), 9)
    sink, attempts = recorder()
    plan = cli.choose(case.frames, case.tracks, 'auto', None, sink)
    times = render.times(9)
    assert plan.mode == 'moved' and [m for m, _ in attempts] == ['moved'] and [t for t, _ in attempts[0][1]] == times
    why = dict(zip(plan.made['held'], plan.made['held why']))
    held = [t for t, w in why.items() if w.startswith('a drawing of ')]
    assert held and all(why[t].endswith(f'window of this output, over {cli.CARRIED}') for t in held)
    assert all(t > 8 and 'that no frame of the shot shows' in w for t, w in why.items() if t not in held)
    assert all(r['carried blob'] > cli.CARRIED for r in plan.made['held rows'] if r['t'] in held)
    assert all(r['carried blob'] <= cli.CARRIED for r in plan.made['frames']) and plan.made['carried lasting'] <= cli.CARRIED
    free_sink, free = recorder()
    whole = cli.choose(case.frames, case.tracks, 'moved', None, free_sink, policy=replace(cli.DEFAULT, carried='keep'))
    assert [r['t'] for r in whole.made['frames'] if r['carried blob'] > cli.CARRIED] == held
    for (t, image), (u, before) in zip(attempts[0][1], free[0][1], strict=True):
        assert t == u
        assert torch.equal(to_u16(image), case.frames[render.nearest(t, 9)]) if t in why else torch.equal(image, before)


def test_a_drawing_carried_over_one_pair_or_two_is_held_and_the_shot_moved(monkeypatch, device):
    """Log Horizon 12204's banner, one pair: a hold costs an output, not the shot, so the gate holds it as it holds two."""
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    for shown in ((3, 4), (3, 4, 5)):
        plan = cli.choose(*held_for(device, shown, (240, 540), (16, 17), 9)[:2])
        frames = {render.nearest(t, 9) for t, w in zip(plan.made['held'], plan.made['held why']) if w.startswith('a drawing')}
        assert plan.mode == 'moved' and plan.made['held'] and frames <= set(shown), shown


def test_the_gate_holds_one_output_for_each_bound_it_crosses_alone():
    row = {'blob': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 0, 'carried blob': 0, 'border blob': 0}
    assert cli._held(row) is None
    for key, bound, words in (('blob', cli.BLOB, 'made up pixels'), ('stuck blob', cli.BLOB, 'held in place though'),
                              ('torn blob', cli.TORN_ONCE, 'nothing near them holds'),
                              ('torn twice', cli.TORN, f'one shown within {evaluate.PERSIST} frames'),
                              ('carried blob', cli.CARRIED, 'holding still'), ('border blob', cli.BORDER, "frame's edge")):
        assert cli._held(row | {key: bound}) is None, key
        assert words in cli._held(row | {key: bound + 1}) and f'over {bound}' in cli._held(row | {key: bound + 1}), key
    # a tear under TORN_ONCE in one output alone is not seen: it is shown
    assert cli._held(row | {'torn blob': cli.TORN_ONCE}) is None


def test_a_change_of_frame_is_read_alone_from_drag_judged_motions_on():
    assert cli._taken(9, 9) is None and cli._taken(1, 10) is None and cli._taken(5, 50) is None
    assert cli._taken(2, 10) == '2 of the 10 motions at this change of frame are taken back by the next frame, over 10%'
    made = {'made up': 0.0, 'dragged': 0.2, 'judged': 400, 'blob': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 0,
            'carried blob': 0, 'carried lasting': 0, 'border blob': 0, 'held back twice': 0.0,
            'as moved': {'made up': 0.0, 'moved': 0.1, 'rows': 10}}
    assert 'taken back' in cli.problem(made) and cli.problem(made, cli.DEFAULT) is None
    # holding, the share made up is that of every output as moved, not of those written
    assert cli.problem(made | {'made up': 0.02}, cli.DEFAULT) is None
    assert 'made up 2.00%' in cli.problem(made | {'as moved': {'made up': 0.02, 'moved': 0.1, 'rows': 10}}, cli.DEFAULT)


def test_a_shot_whose_frame_is_taken_back_converts_with_the_outputs_around_it_held(monkeypatch, device):
    """Refused today for the share of its motions taken back, the shot converts with the outputs of the frames on
    either side of each change taken back held."""
    monkeypatch.setattr(cli, 'WHOLE', 1.0)  # the frame glided too far makes up a share: not this test's
    made, at = glide_back(device)
    count = len(made.frames)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    plan = cli.choose(made.frames, made.tracks)
    assert plan.mode == 'moved' and plan.made['dragged'] > cli.DRAGGED and plan.made['judged'] >= cli.JUDGED
    assert plan.made['local']  # made again: the first attempt read the share over the bound
    flagged = {m for m, judged, bad in plan.made['changes'] if cli._taken(bad, judged)}
    want = [t for t in render.times(count) if t != math.floor(t)
            and {render.nearest(t, count) - 1, render.nearest(t, count)} & flagged]
    why = dict(zip(plan.made['held'], plan.made['held why']))
    # an output a bound of its own holds keeps that reason (frame 5's glide makes up paint too)
    assert 5 in flagged and set(want) <= set(why) and all(cli._held(r) for r in plan.made['held rows'] if r['t'] not in want)
    assert {why[t] for t in want} - {r['why'] for r in plan.made['held rows'] if cli._held(r)} == {
        w for m, j, b in plan.made['changes'] if (w := cli._taken(b, j))}
    refused = cli.choose(made.frames, made.tracks, policy=SHOT)
    whole = cli.choose(made.frames, made.tracks, 'moved', policy=SHOT).made
    # refused for its first patch; its share taken back would refuse it alone
    assert refused.mode == 'repeat' and whole['dragged'] > cli.DRAGGED and whole['judged'] >= cli.JUDGED


def test_the_second_attempt_reads_the_edge_for_a_measurement_as_the_first_does(monkeypatch, device):
    """With the edge kept, `levels` reads every edge in the attempt made again too (analysis.py reads them there)."""
    monkeypatch.setattr(cli, 'WHOLE', 1.0)
    made, at = glide_back(device)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    kept = replace(cli.DEFAULT, edge='keep')
    measured, plain = (cli.choose(made.frames, made.tracks, policy=kept, levels=levels) for levels in (True, False))
    assert measured.made['local'] and 'edges' in measured.made
    assert plain.made['local'] and 'edges' not in plain.made


def test_a_change_beside_a_held_output_is_still_judged(monkeypatch, device):
    """Re-zero 7241 under H: the outputs held at the edge sat next to every change, and with the triple started again
    after a hold no motion was judged (231 of 231 taken back today, 0 judged). A hold changes what is written, not
    what is read: every change is judged on the outputs as moved."""
    made, at = glide_back(device)
    count = len(made.frames)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    free = evaluate.made_up(made.frames, made.tracks, at)
    # the last in-between output of every frame held, as an edge reading would
    late = {t for t in render.times(count) if t != math.floor(t) and render.nearest(t + 0.4, count) != render.nearest(t, count)}
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'edge' if row['t'] in late else None)
    plan = cli.choose(made.frames, made.tracks, 'moved')
    assert late <= set(plan.made['held']) and (plan.made['dragged'], plan.made['judged']) == (free['dragged'], free['judged'])


def test_nothing_to_gain_reads_the_outputs_as_written(monkeypatch, device):
    """A pan whose in-between outputs inside the shot are all held shows only its end outputs, its end frames: what is
    written is the original, and the shot is the original (nothing to gain), though as moved it moves. (The track held
    at its end knots, so the end outputs are the end frames; the fallback off: what it holds is not this test's.)"""
    frames, tracks = to_u16(shot(pan(-6.0, 9), device)), [still(9), pan(-6.0, 9)]
    policy = replace(cli.DEFAULT, ends=True, held_share=1.0)
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'held' if 0 < row['t'] < 8 else None)
    plan = cli.choose(frames, tracks, policy=policy)
    tried = plan.tried['moved']
    assert plan.mode == 'repeat' and plan.why[-1].endswith('nothing to gain')
    assert tried['moved'] < evaluate.IDENTITY < tried['as moved']['moved']
    # every in-between output held: no row is shown, and the shot changes nothing
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'held')
    plan = cli.choose(frames, tracks, policy=policy)
    every = [t for t in render.times(9) if t != math.floor(t)]
    assert plan.mode == 'repeat' and plan.why[-1].endswith('nothing to gain') and plan.tried['moved']['held'] == every


def test_the_share_made_up_reads_the_outputs_as_moved(monkeypatch, device):
    """Outputs that make up a large share of the frame are held, but the share of the shot as moved stays over WHOLE:
    a track that is wrong across the shot is not hidden by holding the outputs that show it most."""
    track = pan(-6.0, 9)
    frames, tracks = to_u16(shot(track, device)), [still(9), track]

    def noisy(t):
        image = render.single(frames, track, t)
        if t != math.floor(t) and render.nearest(t, 9) in (3, 4, 5):
            image = image.clone()
            image[:, 10:50, 20:60] = 1 - image[:, 10:50, 20:60]
        return image
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: noisy)
    plan = cli.choose(frames, tracks)
    tried = plan.tried['moved']
    assert plan.mode == 'repeat' and plan.why[-1].startswith('moved ruled out: made up ')
    assert tried['held'] and tried['made up'] < cli.WHOLE < tried['as moved']['made up']


def test_a_shot_under_the_share_dragged_keeps_its_changes_unless_every_shot_is_read_locally(monkeypatch, device):
    """One frame glided too far in a long pan: the change it makes is taken back, but the shot's share is under the
    bound, as in the shots converted today: it is written as today; with `drag_everywhere` its outputs are held."""
    monkeypatch.setattr(cli, 'WHOLE', 1.0)  # the frame glided too far makes up a share: not this test's
    made, at = glide_back(device, wrong=20, count=60)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    sink, attempts = recorder()
    plan = cli.choose(made.frames, made.tracks, 'auto', None, sink)
    taken = [w for m, j, b in plan.made['changes'] if (w := cli._taken(b, j))]
    assert plan.mode == 'moved' and taken and plan.made['dragged'] <= cli.DRAGGED and not plan.made.get('local')
    assert [m for m, _ in attempts] == ['moved'] and not set(taken) & set(plan.made['held why'])
    strict = cli.choose(made.frames, made.tracks, policy=replace(cli.DEFAULT, drag_everywhere=True))
    assert strict.mode == 'moved' and set(taken) <= set(strict.made['held why'])


def test_a_strip_under_a_pixel_and_a_half_off_its_frame_is_its_own_edge_and_not_held(monkeypatch, device):
    """A pan of 1.2 px a frame whose odd frames sit 3 px lower: under H alone each in-between output takes its strip
    from the frame set aside and is held at DEEP 1; with P the strip is the moved frame's own edge, nothing is held."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    track = pan(-1.2, 9)
    frames = to_u16(torch.stack([shot(track._replace(matrices=track.matrices[n:n + 1] @ geometry.translation(0, -3.0 * (n % 2))),
                                      device)[0] for n in range(9)]))
    plan, attempts = written_of(frames, [still(9), track], policy=replace(cli.DEFAULT, edge_deep=1))
    assert plan.mode == 'moved' and plan.made['held'] == []
    for t, image in attempts[0][1]:
        n = render.nearest(t, 9)
        a = track.matrices[n] @ torch.linalg.inv(tracks_.sample(track, t))
        moved = geometry.warp(io.to_float(frames[n]), a)[0].clamp(0, 1)
        assert torch.equal(image, moved) or t == math.floor(t), t


def test_one_check_refuses_the_shot_and_the_others_hold(monkeypatch, device):
    """Mixed values: the frame glided too far makes up a patch over BLOB and is taken back. With blob 'shot' the
    attempt stops at the first output over BLOB, as the gate did; with blob 'skip' those outputs are held and the shot
    converts; with every check 'keep' nothing is held."""
    monkeypatch.setattr(cli, 'WHOLE', 1.0)  # the frame glided too far makes up a share: not this test's
    made, at = glide_back(device)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    free = evaluate.made_up(made.frames, made.tracks, at)
    first = next(r['t'] for r in free['frames'] if r['blob'] > cli.BLOB)
    sink, attempts = recorder()
    refused = cli.choose(made.frames, made.tracks, 'auto', None, sink, policy=replace(cli.DEFAULT, blob='shot'))
    assert refused.mode == 'repeat' and refused.why[1].startswith('moved ruled out: a patch of ')
    assert 'made up pixels' in refused.why[1] and [m for m, _ in attempts] == ['moved', 'repeat']
    assert attempts[0][1][-1][0] == first
    skip = cli.choose(made.frames, made.tracks)
    assert skip.mode == 'moved' and first in skip.made['held']
    keep = cli.choose(made.frames, made.tracks, policy=KEEP)
    assert keep.mode == 'moved' and keep.made['held'] == [] and keep.made['blob'] > cli.BLOB


def test_the_policy_of_the_command_line():
    p = cli.Policy.of()
    assert p == cli.DEFAULT and p.edge == 'skip' and p.edge_deep == 8 and p.fill == 'own' and not p.ends
    assert p.held_share == 0.5
    every = cli.Policy.of('shot', ['edge=keep'], edge_fill='neighbour', end_hold='off', held_share=1.0)
    assert every == cli.TODAY and not cli.TODAY.skips()
    one = cli.Policy.of(None, ['dragged=shot', 'carried=keep'], edge_depth=5, held_share=0.5)
    assert (one.dragged, one.carried, one.blob, one.edge_deep, one.held_share) == ('shot', 'keep', 'skip', 5, 0.5)
    with pytest.raises(ValueError):
        cli.Policy.of(None, ['blur=skip'])
    with pytest.raises(ValueError):
        cli.Policy.of(None, ['blob=hold'])
    parser = __import__('argparse').ArgumentParser()
    cli.policy_arguments(parser)
    assert cli.policy_of(parser.parse_args(['--today'])) == cli.TODAY
    flags = ['--faults', 'keep', '--fault', 'edge=skip', '--edge-depth', '12']
    assert cli.policy_of(parser.parse_args(flags)) == replace(KEEP, edge='skip', edge_deep=12)


def test_today_keeps_the_gate_of_before_the_holds(device):
    """TODAY reads no edge for a verdict, holds nothing, takes the strip from the neighbours and lets the track go on
    past its knots: the end outputs move on, as the reference's did (that it is main to the bit is shown by hold1's
    runs against main's code; here, what can be held without it)."""
    track = pan(-6.0, 9)
    frames, tracks = to_u16(shot(track, device)), [still(9), track]
    sink, attempts = recorder()
    plan = cli.choose(frames, tracks, 'auto', None, sink, policy=cli.TODAY)
    assert plan.mode == 'moved' and plan.made['held'] == [] and 'as moved' not in plan.made
    for t, image in attempts[0][1]:
        assert torch.equal(image, render.at(frames, [track], render.nearest(t, 9), t))
    end = render.times(9)[-1]
    assert not torch.equal(render.at(frames, [track], 8, end), render.at(frames, [track], 8, end, ends=True))


def test_with_the_motions_taken_back_set_to_shot_the_share_refuses_the_shot(monkeypatch, device):
    """dragged 'shot', the rest skip: the frame glided too far is held for its patches, but the share of the motions
    taken back over the whole shot refuses it, as the gate did."""
    made, at = glide_back(device)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    monkeypatch.setattr(cli, 'WHOLE', 1.0)  # the frame glided too far makes up a share: not this test's
    plan = cli.choose(made.frames, made.tracks, policy=replace(cli.DEFAULT, dragged='shot'))
    assert plan.mode == 'repeat' and plan.why[1].endswith('of the motions are taken back by the next frame, over 10%')
    assert plan.tried['moved']['held'] and not plan.tried['moved'].get('local')


def test_the_default_lets_the_track_go_on_past_its_end_knots_and_the_flag_holds_it(device):
    """The lead's decision of 12 Dec 2026: held at its end knots, 1903-477 (converted before) is lost and four shots
    main converts are refused (hold1's res/ends.md, review-hp): the hold is off by default, `--end-hold on` asks it.
    Going on, a pan's outputs past its last frame show what no frame shows: the edge holds them from its depth."""
    assert not cli.DEFAULT.ends and not cli.TODAY.ends
    assert cli.Policy.of(end_hold='on').ends and not cli.Policy.of(end_hold='off').ends
    track = pan(-6.0, 9)
    frames, tracks = to_u16(shot(track, device)), [still(9), track]
    held = lambda policy: cli.choose(frames, tracks, policy=policy).made['held']
    assert held(cli.DEFAULT) == [] and held(replace(cli.DEFAULT, edge_deep=1, ends=True)) == []
    assert held(replace(cli.DEFAULT, edge_deep=1)) == [t for t in render.times(9) if t > 8]


def test_the_fallback_counts_the_outputs_between_source_frames_only():
    """1901-479: the edge holds its outputs at 0.0 and 2.0 (a stepped track) and 16 of its 32 between source frames:
    not over half of those, so it converts; counted over every output (18 of 40) it would not."""
    instants = [k * 0.4 for k in range(-1, 39)]
    between = [t for t in instants if t != math.floor(t)]
    assert len(instants) == 40 and len(between) == 32
    held, half = [0.0, 2.0] + between[:16], replace(cli.DEFAULT, held_share=0.5)
    assert cli._fallback(held, instants, half) is None
    assert cli._fallback(held + between[16:17], instants, half) == (
        '17 of its 32 outputs between source frames held, over 50%')
    # an output held at a whole instant counts in neither number, and TODAY never falls back
    assert cli._fallback(between[:16] + [t for t in instants if t == math.floor(t)], instants, half) is None
    assert cli._fallback(between, instants, cli.TODAY) is None
    assert cli.DEFAULT.held_share == 0.5 and cli.TODAY.held_share == 1.0


def test_where_the_edge_at_shot_and_the_fallback_both_fire_the_words_are_the_edges(monkeypatch, device):
    """THE ORDER (the code's): the edge at 'shot' is asked before the fallback. Every output held by a stand-in check
    and the edge flagged from its 13th reading on: the fallback at 0 would rule the shot out on the outputs held by
    then, but the edge's words are said and the shot does not fall back."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    bare, calls = cli._bare, []
    monkeypatch.setattr(cli, '_bare', lambda mask: (225, 400, 20) if len(calls.append(1) or calls) > 12 else bare(mask))
    monkeypatch.setattr(cli, '_held', lambda row, policy=None: 'held for the test')
    policy = replace(cli.DEFAULT, edge='shot', held_share=0.0, ends=True)
    plan = cli.choose(frames, tracks, 'auto', policy=policy)
    made = plan.tried['moved']
    assert plan.mode == 'repeat' and 'that no frame of the shot shows, in one output' in plan.why[-1]
    assert cli._fallback(made['held'], render.times(9), policy) is not None and not made.get('fell back')


@pytest.mark.parametrize('flags', [['--fault', 'blob'], ['--fault', 'Blob=skip'], ['--fault', 'blob=SKIP'],
                                   ['--fault', 'blur=skip'], ['--edge-depth', '0'], ['--edge-depth', 'deep'],
                                   ['--held-share', '-0.1'], ['--held-share', '2'], ['--held-share', 'nan']])
def test_a_bad_value_of_a_policy_flag_is_the_command_lines_usage_error(flags, capsys):
    """review-ge: `--fault` and `--edge-depth` ended in a bare ValueError, and `--held-share -0.1` sent every moved shot
    back to the original."""
    for argv in (['convert', 'shot'] + flags, ['video.mkv'] + flags):
        with pytest.raises(SystemExit) as stop:
            (cli.main if argv[0] == 'convert' else episode.main)(argv)
        err = capsys.readouterr().err
        assert stop.value.code == 2 and 'usage:' in err and f'argument {flags[0]}' in err, err
    with pytest.raises(ValueError):
        replace(cli.DEFAULT, held_share=-0.1)


# each check's keys in a row, and in a whole attempt's scores, over their bounds
OVER = {'blob': {'blob': cli.BLOB + 1}, 'stuck': {'stuck blob': cli.BLOB + 1},
        'torn': {'torn blob': cli.TORN_ONCE + 1, 'torn twice': cli.TORN + 1, 'border blob': cli.BORDER + 1},
        'carried': {'carried blob': cli.CARRIED + 1},
        'still': {'pinned blob': cli.STILL + 1, 'pinned': cli.STILL + 9, 'pinned carry': 1.6}}
LASTING = {'carried': {'carried lasting': cli.CARRIED + 1}}
WORDS = {'blob': 'made up pixels', 'stuck': 'held in place though the frames show them moving', 'torn': 'tear',
         'carried': 'moved though the frames show it holding still', 'still': 'read in place on screen'}
CLEAN = {'blob': 0, 'stuck blob': 0, 'torn blob': 0, 'torn twice': 0, 'carried blob': 0, 'carried lasting': 0,
         'border blob': 0, 'held back twice': 0.0}


@pytest.mark.parametrize('check', ['blob', 'stuck', 'torn', 'carried', 'still'])
def test_each_check_set_alone_holds_or_refuses_by_its_own_value(check):
    """review-ge's mutants: a check read by another's value (blob held by stuck's, carried lasting refusing by torn's)
    survived every test that set all the checks alike."""
    alone = lambda value, rest: cli.Policy(**dict.fromkeys(cli.CHECKS, rest) | {check: value})
    row = CLEAN | OVER[check]
    assert WORDS[check] in cli._held(row, alone('skip', 'keep'))
    assert cli._held(row, alone('keep', 'skip')) is None and cli._held(row, alone('shot', 'skip')) is None
    for other in set(OVER) - {check}:
        assert cli._held(CLEAN | OVER[other], alone('skip', 'keep')) is None, other
    made = CLEAN | OVER[check] | LASTING.get(check, {})
    assert WORDS[check] in cli._patch(made, False, alone('shot', 'keep'))
    assert cli._patch(made, False, alone('keep', 'shot')) is None and cli._patch(made, False, alone('skip', 'shot')) is None
    for other in set(OVER) - {check}:
        assert cli._patch(CLEAN | OVER[other] | LASTING.get(other, {}), False, alone('shot', 'keep')) is None, other


def test_the_still_check_holds_and_refuses_over_its_bound_not_at_it():
    """`pinned blob` OVER `cli.STILL` (16), as every bound of the gate: at 16 nothing, at 17 a hold and a refusal."""
    skip, shot = replace(cli.DEFAULT, still='skip'), replace(cli.DEFAULT, still='shot')
    at = CLEAN | OVER['still'] | {'pinned blob': cli.STILL}
    assert cli._held(at, skip) is None and cli._patch(at, False, shot) is None
    over = at | {'pinned blob': cli.STILL + 1}
    assert WORDS['still'] in cli._held(over, skip) and WORDS['still'] in cli._patch(over, False, shot)


def test_carried_set_to_shot_refuses_by_carried_lasting_whatever_torn_is():
    made = CLEAN | {'carried lasting': cli.CARRIED + 1}
    for torn in cli.ACTS:
        assert 'in two frame pairs or more' in cli._patch(made, False, replace(KEEP, carried='shot', torn=torn)), torn
    assert cli._patch(made, False, replace(SHOT, carried='keep')) is None


@pytest.mark.parametrize('value', ['keep', 'skip'])
def test_the_edge_set_alone_holds_by_its_own_value(value, monkeypatch, device):
    """review-ge's third mutant: the edge at 'keep' still held while another check skipped."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    alone = replace(cli.DEFAULT if value == 'keep' else KEEP, edge=value, edge_deep=3)
    plan = cli.choose(frames, tracks, 'auto', policy=alone)
    edged = [w for w in plan.made['held why'] if 'px off the frame it continues' in w or 'that no frame of the shot shows' in w]
    assert plan.mode == 'moved' and bool(edged) == (value == 'skip')
    assert value == 'keep' or len(edged) == len(plan.made['held'])


@pytest.mark.parametrize('value', ['keep', 'skip'])
def test_the_motions_taken_back_set_alone_hold_by_their_own_value(value, monkeypatch, device):
    monkeypatch.setattr(cli, 'WHOLE', 1.0)  # the frame glided too far makes up a share: not this test's
    made, at = glide_back(device)
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: at)
    alone = replace(cli.DEFAULT if value == 'keep' else KEEP, dragged=value)
    plan = cli.choose(made.frames, made.tracks, policy=alone)
    taken = {w for m, j, b in plan.made['changes'] if (w := cli._taken(b, j))}
    assert plan.mode == 'moved' and taken and plan.made['dragged'] > cli.DRAGGED
    assert bool(plan.made.get('local')) == (value == 'skip') and bool(taken & set(plan.made['held why'])) == (value == 'skip')


def test_with_the_edge_kept_the_edge_is_not_read_unless_a_measurement_asks(monkeypatch, device):
    """The lead's decision of 12 Dec 2026: a check at 'keep' costs nothing in a conversion (TODAY read the seam whatever
    the policy: up to 1.54 times main's seconds on 1904-390). `levels` reads every edge whatever the policy and changes
    no output and no verdict."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = staggered(2.0, device)
    plain, read = [], []
    seams, calls = seam.Seam, []
    monkeypatch.setattr(seam, 'Seam', lambda *a, **k: calls.append(1) or seams(*a, **k))
    for policy in (cli.TODAY, replace(cli.DEFAULT, edge='keep')):
        for levels, into in ((False, plain), (True, read)):
            calls.clear()
            plan, attempts = written_of(frames, tracks, policy=policy) if not levels else (
                cli.choose(frames, tracks, policy=policy, levels=True), None)
            assert ('edges' in plan.made) == levels and bool(calls) == levels, (policy, levels)
            into.append((plan.mode, plan.why, plan.made['held']))
    assert plain == read
    measured = cli.choose(frames, tracks, policy=EDGE3, levels=True)
    assert measured.made['held'] == cli.choose(frames, tracks, policy=EDGE3).made['held'] != []


def test_the_edge_reads_the_depth_of_the_bare_block_not_of_the_deepest_bare_pixel():
    """review-ge: the level of 8 px is the lead's for a BLOCK of bare pixels; a lone sliver deeper than the block, which
    no 15 px square holds over BARE of, does not make the block deep."""
    mask = torch.zeros(60, 120, dtype=torch.bool)
    mask[-2:, :40] = True  # a block 2 px deep: 30 in a square
    mask[:10, 100] = True  # a sliver 10 px deep at the top: 10 in a square
    assert cli._bare(mask) == (30, 90, 2)
    assert cli.edge(cli._bare(mask), [], 3.0, 2) is not None and cli.edge(cli._bare(mask), [], 3.0, 3) is None
    mask[:10, 101:103] = True  # 30 in a square: now a block 10 px deep
    assert cli._bare(mask) == (30, 110, 10) and '10 px deep' in cli.edge(cli._bare(mask), [], 3.0, 8)


def test_a_square_of_exactly_bare_pixels_makes_no_block_deep():
    """Over BARE, not BARE: a sliver of exactly BARE pixels, deeper than the block and away from it, is no block."""
    mask = torch.zeros(60, 120, dtype=torch.bool)
    mask[-2:, :40] = True
    mask[:cli.BARE, 100] = True
    assert cli._bare(mask) == (30, 80 + cli.BARE, 2)


def test_evaluate_and_all_take_the_policy_flags_and_scores_render_with_the_policy(tmp_path, monkeypatch, device):
    asked = []
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(io, 'load_shot', lambda *a: torch.zeros(1))
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [])
    monkeypatch.setattr(cli, 'scores', lambda *a, policy=None, **k: asked.append(policy) or {'mode': 'repeat', 'why': []})
    cli.main(['evaluate', 'shot', '--today', '--fault', 'blob=skip'])
    assert asked == [replace(cli.TODAY, blob='skip')]
    run = json.loads(next((tmp_path / 'out').glob('*-evaluate/run.json')).read_text())
    assert run['settings']['policy'] == cli.written(replace(cli.TODAY, blob='skip'))
    (tmp_path / 'work' / 'shots' / 'a').mkdir(parents=True)
    monkeypatch.setattr(cli, 'convert', lambda shot, fps, what, policy=None: asked.append(policy) or (
        {'shot': 'a', 'mode': 'repeat', 'why': ['x']}, tmp_path))
    cli.main(['all', '--faults', 'keep'])
    assert asked[-1] == KEEP
    # the scores' renders are the plan's: a moved shot with the policy's fill and end hold
    monkeypatch.undo()
    track = pan(-6.0, 9)
    frames, tracks = to_u16(shot(track, device)), [still(9), track]
    drawn, renderer = [], cli.renderer
    monkeypatch.setattr(cli, 'renderer', lambda *a, **k: drawn.append(k.get('policy', a[5] if len(a) > 5 else None))
                        or renderer(*a, **k))
    monkeypatch.setattr(evaluate, 'dropped', lambda *a, **k: {})
    monkeypatch.setattr(evaluate, 'held_pairs', lambda *a, **k: {})
    monkeypatch.setattr(evaluate, 'identity', lambda frames, tracks, at: at(2.4))
    policy = replace(cli.DEFAULT, ends=True)
    out = cli.scores(frames, tracks, policy=policy)
    assert out['mode'] == 'moved' and drawn[-1] == policy
    assert torch.equal(out['identity'], render.at(frames, [track], 2, 2.4, ends=True, own=True))


def captioned(device, **rest):
    """`test_pinned.caption`: a still caption over clouds panning left 4 px a frame, 12 frames."""
    from test_pinned import caption
    tracks, frames = caption(device, **rest)
    return frames, tracks


def test_the_still_check_holds_the_outputs_that_carry_a_still_caption_and_skip_changes_nothing_else(monkeypatch, device):
    """A still caption over a pan: with `still` at 'skip' the outputs that carry it 1.6 px are held (written as their
    source frame), with words that say what, how many pixels and how far; those 0.8 px off and the whole instants are
    not; every other output is the default's to the bit. `carried` holds none of them (under its 3 px floor). Past the
    last frame the track goes on (`ends` False): 11.6 is frame 11 moved 2 px, held too; before frame 0, with the
    episode's instants, -0.4 is frame 0 moved 1.6 px, held."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device)
    skip = replace(cli.DEFAULT, still='skip')
    plan, attempts = written_of(frames, tracks, policy=skip)
    base, plain = written_of(frames, tracks)
    near = lambda t: round(abs(t - round(t)), 6)
    carrying = [t for t in render.times(12) if near(t) == 0.4]
    assert carrying[-1] == 11.6
    assert plan.mode == base.mode == 'moved' and plan.made['held'] == carrying and base.made['held'] == []
    assert all(w.startswith('a part read in place on screen (within a pixel a frame, over 6 source frames or more) '
                            f'carried {2.0 if t == 11.6 else 1.6} px with the picture: ')
               and w.endswith('in a 15 px window of this output, over 16') for t, w in zip(plan.made['held'], plan.made['held why']))
    for (t, image), (u, other) in zip(attempts[-1][1], plain[-1][1]):
        assert t == u and torch.equal(image, io.to_float(frames[render.nearest(t, 12)]) if t in carrying else other)
    from test_pinned import episode_instants
    instants = episode_instants(12, -0.4)
    episode_plan = cli.choose(frames, tracks, 'auto', instants, policy=skip)
    assert instants[0] == -0.4 and episode_plan.made['held'] == [t for t in instants if near(t) == 0.4]


def test_the_still_check_at_shot_refuses_the_shot_and_its_holds_count_in_the_fallback(monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device)
    shot_ = cli.choose(frames, tracks, policy=replace(cli.DEFAULT, still='shot'))
    assert shot_.mode == 'repeat' and shot_.why[1].startswith('moved ruled out: a part read in place on screen (within '
                                                              'a pixel a frame, over 6 source frames or more) carried ')
    assert shot_.why[1].endswith('pixels in a 15 px window, over 16')
    between = [t for t in render.times(12) if t != math.floor(t)]
    held = cli.choose(frames, tracks, policy=replace(cli.DEFAULT, still='skip')).made['held']
    fell = cli.choose(frames, tracks, policy=replace(cli.DEFAULT, still='skip', held_share=len(held) / len(between) - 0.01))
    assert fell.mode == 'repeat' and fell.tried['moved']['fell back']
    assert fell.why[-1] == f'moved ruled out: {len(held)} of its {len(between)} outputs between source frames held, over ' \
                           f'{len(held) / len(between) - 0.01:.0%}'


def test_at_the_default_the_still_part_is_not_read_and_no_row_or_record_gains_a_field(monkeypatch, device):
    """THE DEFAULT IS TODAY'S TO THE BIT: `still` 'keep' and the share apart at `evaluate.IDENTITY`, the reading is never
    made, no row and no score gains a field, and the policy a run writes is the one it wrote before the two flags."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device)
    made = []
    reader = cli.pinned.Reader
    monkeypatch.setattr(cli.pinned, 'Reader', lambda *a, **k: made.append(1) or reader(*a, **k))
    for policy in (cli.DEFAULT, cli.TODAY, replace(cli.DEFAULT, still='keep', carried='shot')):
        plan = cli.choose(frames, tracks, policy=policy)
        rows = plan.made['frames'] + plan.made.get('held rows', [])
        assert not made and not any(k.startswith('pinned') for r in rows for k in r) and 'pinned blob' not in plan.made
    assert (cli.DEFAULT.still, cli.TODAY.still, cli.DEFAULT.apart_share) == ('keep', 'keep', evaluate.IDENTITY)
    browser = ['edge', 'blob', 'stuck', 'torn', 'carried', 'dragged', 'edge_deep', 'fill', 'ends', 'held_share', 'held_run',
               'drag_everywhere']
    assert list(cli.written(cli.DEFAULT)) == list(cli.written(cli.TODAY)) == browser
    asked = replace(cli.DEFAULT, still='skip', apart_share=0.03)
    assert cli.written(asked) == asdict(asked) and cli.written(replace(asked, still='keep'))['apart_share'] == 0.03
    cli.choose(frames, tracks, policy=replace(cli.DEFAULT, still='skip'))
    assert made == [1]


def test_the_share_apart_moves_only_the_bound_of_one_moving_image(monkeypatch, device):
    """`apart_share` is the share under which 'auto' moves a shot as one image (`_order`), and only that: the lead's
    support under `evaluate.IDENTITY` still repeats the shot, and the words say the bound asked."""
    frames, tracks = captioned(device)
    size = tuple(frames.shape[-2:])
    two = lambda: [0.02, 1.0]
    assert cli._order(tracks, two, 'auto', size) == (
        ['repeat'], 'layers are switched off: 2.00% of the frame holds still over one moving track')
    assert cli._order(tracks, two, 'auto', size, 0.03) == (
        ['moved', 'repeat'], '2.00% of the frame holds still, under 3%: one moving image')
    # the bound said as asked: 1.2% would say 1.20% is under it
    assert cli._order(tracks, lambda: [0.012, 1.0], 'auto', size, 0.0125)[1] == (
        '1.20% of the frame holds still, under 1.25%: one moving image')
    assert cli._order(tracks, lambda: [0.001, 1.0], 'auto', size)[1] == (
        '0.10% of the frame holds still, under 0.5%: one moving image')
    weak = [tracks[0], tracks[1]._replace(support=0.004)]
    assert cli._order(weak, two, 'auto', size, 0.03) == (
        ['repeat'], 'no moving track carries 0.5% of the frame (at most 0.40%)')
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.02, 1.0])
    assert cli.choose(frames, tracks).mode == 'repeat'
    plan = cli.choose(frames, tracks, policy=replace(cli.DEFAULT, apart_share=0.03))
    assert plan.mode == 'moved' and plan.why == ['2.00% of the frame holds still, under 3%: one moving image']


def test_the_share_apart_is_a_bound_under_which_and_the_leads_support_is_not_read_by_it(device):
    """A share exactly at `apart_share` is not under it (as at 0.5% before it was a flag), and a lead that carries 1%
    of the frame passes the support test (`evaluate.IDENTITY`, 0.5%) whatever the share apart asked, 3% here."""
    frames, tracks = captioned(device)
    size = tuple(frames.shape[-2:])
    assert cli._order(tracks, lambda: [0.03, 1.0], 'auto', size, 0.03) == (
        ['repeat'], 'layers are switched off: 3.00% of the frame holds still over one moving track')
    weak = [tracks[0], tracks[1]._replace(support=0.01)]
    assert cli._order(weak, lambda: [0.02, 1.0], 'auto', size, 0.03) == (
        ['moved', 'repeat'], '2.00% of the frame holds still, under 3%: one moving image')


def test_the_reader_is_made_with_the_end_hold_of_the_policy(monkeypatch, device):
    """The reading reads the track as the render samples it (`tracks.sample`'s `ends`, the policy's)."""
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device)
    made, reader = [], cli.pinned.Reader
    monkeypatch.setattr(cli.pinned, 'Reader', lambda *a: made.append(a[2]) or reader(*a))
    for ends in (True, False):
        cli.choose(frames, tracks, policy=replace(cli.DEFAULT, still='skip', ends=ends))
        assert made and set(made) == {ends}, ends
        made.clear()


def test_the_flags_of_the_still_check_and_the_share_apart():
    parser = __import__('argparse').ArgumentParser()
    cli.policy_arguments(parser)
    args = lambda *flags: cli.policy_of(parser.parse_args(list(flags)))
    assert args() == cli.DEFAULT
    assert args('--fault', 'still=skip', '--apart-share', '0.03') == replace(cli.DEFAULT, still='skip', apart_share=0.03)
    # `--faults` sets the six checks of before `still`, so a command line of before it gives what it gave and writes
    # what it wrote; `still` is set by its name alone
    assert args('--faults', 'skip') == cli.DEFAULT and cli.written(args('--faults', 'skip')) == cli.written(cli.DEFAULT)
    assert args('--faults', 'shot').still == 'keep' and args('--faults', 'keep') == KEEP
    assert args('--faults', 'shot', '--fault', 'still=shot').still == 'shot'
    assert cli.FAULTS == cli.CHECKS[:-1] == ('edge', 'blob', 'stuck', 'torn', 'carried', 'dragged')
    text = ' '.join(parser.format_help().split())
    faults, fault = text.split('--faults {keep,skip,shot}')[-1].split('--fault CHECK=VALUE')
    assert 'still' in faults and 'not still' in faults and 'edge, blob, stuck, torn, carried, dragged, still' in fault
    assert cli.Policy.of(apart_share=0.01).apart_share == 0.01
    with pytest.raises(ValueError):
        replace(cli.DEFAULT, apart_share=1.5)
    with pytest.raises(ValueError):
        replace(cli.DEFAULT, still='hold')


def test_only_still_can_request_a_local_repair():
    parser = __import__('argparse').ArgumentParser()
    cli.policy_arguments(parser)
    policy = cli.policy_of(parser.parse_args(['--faults', 'keep', '--fault', 'still=local']))
    assert policy.skips() and cli.written(policy)['still'] == 'local'
    assert policy == replace(KEEP, still='local')
    with pytest.raises(ValueError):
        replace(cli.DEFAULT, carried='local')
    with pytest.raises(SystemExit):
        parser.parse_args(['--fault', 'edge=local'])
    with pytest.raises(SystemExit):
        parser.parse_args(['--faults', 'local'])


def test_local_repair_is_visible_in_the_written_frames_and_the_checks(monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device, speed=1.6)
    baseline, ordinary = written_of(frames, tracks)
    plan, attempts = written_of(frames, tracks, policy=replace(cli.DEFAULT, still='local'))
    assert plan.mode == baseline.mode == 'moved'
    rows = {r['t']: r for r in plan.made['frames']}
    assert not plan.made['held']
    repaired = 0
    for (t, fixed), (u, original) in zip(attempts[-1][1], ordinary[-1][1], strict=True):
        assert t == u
        if rows.get(t, {}).get('local pixels', 0):
            repaired += 1
            assert rows[t]['pinned half blob'] <= cli.STILL
            assert rows[t]['local remaining'] <= cli.STILL
            assert not torch.equal(fixed, original)
            assert not torch.equal(fixed, io.to_float(frames[render.nearest(t, len(frames))]))
        else:
            assert torch.equal(fixed, original)
    assert repaired > 0


def test_local_repair_keeps_the_still_checks_fallback_on_larger_moves(monkeypatch, device):
    monkeypatch.setattr(cli, 'shares', lambda f, tr: [0.0, 1.0])
    frames, tracks = captioned(device, speed=4)
    policy = cli.Policy.of('keep', ['still=local'])
    plan, attempts = written_of(frames, tracks, policy=policy)
    assert plan.mode == 'moved' and plan.made['held']
    assert 4.4 in plan.made['held']
    for t, image in attempts[-1][1]:
        if t in plan.made['held']:
            assert torch.equal(image, io.to_float(frames[render.nearest(t, len(frames))]))
    strict = cli.choose(frames, tracks, policy=replace(policy, held_share=0.0))
    assert strict.mode == 'repeat' and strict.tried['moved']['fell back']


@pytest.mark.parametrize('flags', [['--fault', 'still=hold'], ['--fault', 'Still=skip'], ['--apart-share', '-0.1'],
                                   ['--apart-share', '2'], ['--apart-share', 'nan'], ['--apart-share', 'some']])
def test_a_bad_value_of_the_still_check_or_the_share_apart_is_the_command_lines_usage_error(flags, capsys):
    for argv in (['convert', 'shot'] + flags, ['video.mkv'] + flags):
        with pytest.raises(SystemExit) as stop:
            (cli.main if argv[0] == 'convert' else episode.main)(argv)
        err = capsys.readouterr().err
        assert stop.value.code == 2 and 'usage:' in err and f'argument {flags[0]}' in err, err
