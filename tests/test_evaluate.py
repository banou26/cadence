import json
import math
import subprocess
from pathlib import Path
from typing import NamedTuple

import pytest
import torch

from cadence import cli, evaluate, io, render, synth
from cadence import geometry as g
from cadence import tracks as tracks_
from cadence.io import save_png, to_u16
from cadence.model import Layer, Track

SIZE = (64, 96)


def pattern(u, v):
    gen = torch.Generator().manual_seed(3)
    freq = (torch.rand(3, 2, 2, generator=gen) - 0.5) * 0.12
    phase = torch.rand(3, 2, generator=gen) * 2 * math.pi
    return torch.stack([
        0.15 + sum(0.35 * torch.sigmoid(4 * torch.sin(2 * math.pi * (freq[c, k, 0] * u + freq[c, k, 1] * v) + phase[c, k]))
                   for k in range(2))
        for c in range(3)
    ]).float()


def pan(speed, count, support=1.0):
    return Track(torch.stack([g.translation(speed * n, 0) for n in range(count)]), 'translation', SIZE, support)


def still(count, support=0.0):
    return Track(torch.eye(3, dtype=torch.float64).expand(count, 3, 3).clone(), 'identity', SIZE, support)


def shot(track, device, grain=0.0):
    gen = torch.Generator(device=device).manual_seed(1)
    frames = []
    for m in track.matrices:
        frame = pattern(*g.grid(torch.linalg.inv(m), SIZE, device))
        frames.append(frame + grain * torch.randn(frame.shape, generator=gen, device=device))
    return torch.stack(frames)


def moved(frames, tracks):
    return lambda n: render.at(frames[:n + 1], tracks, n, n + 1)


def test_error_counts_codes_and_respects_the_mask(device):
    truth = torch.zeros(3, 2, 3, device=device)
    predicted = truth.clone()
    for (i, j), codes in {(0, 1): 5, (0, 2): 13, (1, 0): 25, (1, 1): 3}.items():
        predicted[1, i, j] = codes / 255
    e = evaluate.error(predicted, truth)
    assert (e['over4'], e['over12'], e['over24'], e['pixels']) == (3, 2, 1, 6)
    assert abs(e['mean'] - 46 / 18) < 1e-4
    assert abs(e['psnr'] - 10 * math.log10(18 / ((25 + 169 + 625 + 9) / 255 ** 2))) < 1e-3
    mask = torch.tensor([[True, False, True], [False, True, True]], device=device)
    m = evaluate.error(predicted, truth, mask)
    assert (m['over4'], m['over12'], m['over24'], m['pixels']) == (1, 1, 0, 4)
    assert evaluate.error(truth, truth)['psnr'] == 100


def test_against_truth_names_the_worst_frame(device):
    class Shot(NamedTuple):
        truth: torch.Tensor

    truth = torch.rand(5, 3, 8, 8, device=device)
    outputs = truth.clone()
    outputs[1, :, :2] += 0.1
    outputs[3, :, :5] += 0.2
    score = evaluate.against_truth(Shot(truth), list(outputs))
    assert score['worst'][:2] == [3, 1] and score['total']['over12'] == 56
    assert [f['over4'] for f in score['frames']] == [0, 16, 0, 40, 0]
    longer = torch.cat([outputs, outputs[:2] + 1])
    assert evaluate.against_truth(Shot(truth), iter(longer)) == score
    with pytest.raises(ValueError):
        evaluate.against_truth(Shot(truth), list(outputs[:4]))


def test_held_pairs_is_near_zero_for_a_moved_frame_and_bad_for_repetition(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = shot(tracks[1], device, grain=0.5 / 255)
    good = evaluate.held_pairs(frames, tracks, moved(frames, tracks))
    held = evaluate.held_pairs(frames, tracks, lambda n: frames[n])
    assert 0.5 < good['noise'] < 3 and good['judged'] > 0.9
    # frames up to n do not show the band entering at n + 1, and the identity matches part of it by chance
    assert good['total']['over4'] < 0.005 * good['total']['pixels']
    assert held['total']['over4'] > 0.5 * held['total']['pixels']
    assert held['total']['psnr'] < good['total']['psnr'] - 15


def test_held_pairs_reads_frame_n_at_m_n_times_m_next_inverse(device):
    h, w = SIZE
    zoom = Track(torch.stack([g.about(g.similarity(1.4 * 1.01 ** n, 0.2 + 0.01 * n, -12.0 * n, 0.5 * n), 0.3 * w, 0.4 * h)
                              for n in range(6)]), 'similarity', SIZE, 1.0)
    tracks = [still(6), zoom]
    frames = shot(zoom, device)
    good = evaluate.held_pairs(frames, tracks, moved(frames, tracks))
    assert good['noise'] < 1.5 and good['judged'] > 0.8
    assert good['total']['over4'] < 0.005 * good['total']['pixels']


def test_noise_is_twice_the_spread_of_a_pair_difference(device):
    tracks = [still(6), pan(-5.0, 6)]
    frames = shot(tracks[1], device, grain=2 / 255)
    assert abs(evaluate.noise(frames, tracks) * 255 - 2 * math.sqrt(2) * 2) < 0.3


def test_held_pairs_judges_only_what_the_source_shows_holding(device):
    tracks = [still(6), pan(-5.3, 6)]
    frames = shot(tracks[1], device)
    frames[:, :, 44:60, 4:24] = torch.tensor([0.9, 0.1, 0.3], device=device)[:, None, None]
    frames[3, :, 20:40, 30:50] += 0.3

    def corrupt(pair):
        def wrong(n):
            out = frames[n + 1].clone()
            if n == pair:
                out[:, 20:40, 30:50] = 0
                out[:, 44:60, 4:24] = 0
            return out
        return evaluate.held_pairs(frames, tracks, wrong)['pairs']

    base = evaluate.held_pairs(frames, tracks, lambda n: frames[n + 1])['pairs']
    assert all(p['over4'] == 0 for p in base)
    assert corrupt(1)[1]['over4'] == 400 + 320
    assert corrupt(2)[2]['over4'] == 320
    assert base[0]['judged'] - base[2]['judged'] > 0.8 * 400 / (64 * 96)
    assert evaluate.noise(frames, tracks) == 1 / 255


def test_identity_is_exact_for_layers_that_recompose_and_bad_for_layers_that_do_not(device):
    tracks = [pan(-4.0, 4), pan(2.5, 4)]
    back = shot(tracks[0], device)
    ink = torch.ones(4, 3, *SIZE, device=device)
    for n in range(4):
        ink[n, :, 20:40, 30 + 3 * n:50 + 3 * n] = 0.2
    frames = 0.1 * (1 - ink) + ink * back

    def layers(n):
        return [Layer(0, back[n], torch.zeros_like(back[n])), Layer(1, 0.1 * (1 - ink[n]), ink[n])]

    good = evaluate.identity(frames, tracks, layers)
    assert good['total']['over4'] == 0 and good['total']['psnr'] > 60 and good['moved'] == []
    bad = evaluate.identity(frames, tracks, lambda n: layers(n)[:1])
    assert bad['total']['over4'] == 4 * 400


def test_identity_lists_the_frames_a_stepped_track_moves(device):
    track = Track(torch.stack([g.translation(x, 0) for x in [0.0] * 3 + [9.0] * 3 + [18.0] * 3]), 'translation', SIZE, 1)
    frames = shot(track, device)
    score = evaluate.identity(frames, [still(9), track])
    assert score['moved'] == [2, 3, 5, 6] and score['total']['over4'] == 0
    assert [f['frame'] for f in score['frames']] == [0, 1, 4, 7, 8]
    ones = pan(-3.0, 9, support=0.9)
    assert evaluate.identity(shot(ones, device), [ones, track._replace(support=0.1)])['moved'] == []


def test_dropped_frames_score_the_interpolation(device):
    frames = shot(pan(-5.3, 9), device)

    def estimate(f):
        stride = 2 if len(f) < len(frames) else 1
        return [still(len(f)), pan(-5.3 * stride, len(f))]

    def convert_at(f, tracks, t):
        return render.at(f, tracks, math.floor(t), t)

    good = evaluate.dropped(frames, estimate, convert_at)
    held = evaluate.dropped(frames, estimate, lambda f, tracks, t: f[math.floor(t)])
    assert [s['frame'] for s in good['frames']] == [1, 3, 5, 7] and good['judged'] > 0.9
    assert good['total']['over4'] < 0.001 * good['total']['pixels']
    assert held['total']['over4'] > 0.5 * held['total']['pixels']


def test_pairs_a_stepped_track_moves_on_purpose_are_left_out(device):
    track = Track(torch.stack([g.translation(x, 0) for x in [0.0] * 3 + [9.0] * 3 + [18.0] * 3]), 'translation', SIZE, 1)
    tracks = [still(9), track]
    frames = shot(track, device)
    good = evaluate.held_pairs(frames, tracks, moved(frames, tracks))
    held = evaluate.held_pairs(frames, tracks, lambda n: frames[n])
    assert good['moved'] == [1, 2, 4, 5] and [p['pair'] for p in good['pairs']] == [0, 3, 6, 7]
    assert good['total']['over4'] <= held['total']['over4'] and good['judged'] < 0.6

    def estimate(f):
        return [still(len(f)), track._replace(matrices=track.matrices[::2] if len(f) < len(frames) else track.matrices)]

    drop = evaluate.dropped(frames, estimate, lambda f, tracks, t: render.at(f, tracks, math.floor(t), t))
    assert drop['moved'] == [3, 5] and [s['frame'] for s in drop['frames']] == [1, 7]
    assert drop['total']['over4'] == 0


def probe(path, entries):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
                          f'stream={entries}', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)['streams'][0]


def test_cli_converts_and_evaluates_a_shot_folder(tmp_path, monkeypatch, capsys, device):
    frames = to_u16(shot(pan(-4.0, 9), device))
    folder = tmp_path / 'shot'
    for n, frame in enumerate(frames):
        save_png(folder / f'f{n:05d}.png', frame)
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [still(len(f)), pan(-4.0 * (2 if len(f) == 5 else 1), len(f))],
                        raising=False)

    cli.main(['convert', str(folder), '--count', '4'])
    out = Path(capsys.readouterr().out.strip())
    assert sorted(p.name for p in out.iterdir()) == [
        'converted.mkv', 'converted.mp4', 'run.json', 'side-by-side.mp4', 'tracks.json']
    assert probe(out / 'converted.mkv', 'codec_name,nb_read_frames') == {'codec_name': 'ffv1', 'nb_read_frames': '10'}
    assert probe(out / 'side-by-side.mp4', 'width')['width'] == 2 * SIZE[1] + cli.DIVIDER
    written = json.loads((out / 'tracks.json').read_text())
    assert written[1]['runs'] == [[0, 0], [1, 1], [2, 2], [3, 3]] and written[0]['model'] == 'identity'

    cli.main(['evaluate', str(folder)])
    out = Path(capsys.readouterr().out.strip().splitlines()[-1])
    results = json.loads((out / 'scores.json').read_text())
    over4 = {name: r['total']['over4'] / r['total']['pixels'] for name, r in results.items()}
    assert over4['held pairs'] < 0.01 and over4['held pairs, repetition'] > 0.5
    assert over4['dropped frames'] < 0.01 and over4['dropped frames, repetition'] > 0.5
    assert over4['identity'] == 0
    assert all(torch.equal(a, frames[math.floor(t)]) for a, t in zip(cli.repeat(frames), render.times(9), strict=True))


def test_cli_scores_a_synthetic_shot(tmp_path, monkeypatch, capsys, device):
    truth = synth.make('pan', (54, 96), 6, 0, device)
    monkeypatch.setattr(io, 'ROOT', tmp_path)
    monkeypatch.setattr(tracks_, 'estimate', lambda f: truth.tracks, raising=False)
    cli.main(['synth', 'pan', '--size', '54x96', '--frames', '6'])
    out = Path(capsys.readouterr().out.strip().splitlines()[-1])
    results = json.loads((out / 'scores.json').read_text())
    assert set(results) == {'true layers', 'true tracks, no layers', 'converter', 'repetition'}
    assert results['converter']['total']['psnr'] > results['repetition']['total']['psnr'] + 10
    assert len(results['converter']['frames']) == len(truth.truth) == 13
