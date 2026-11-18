import json
import math
import subprocess
from fractions import Fraction

import numpy as np
import pytest
import torch

from cadence import cli, episode, io, render, synth
from cadence import layers as layers_
from cadence import planes as planes_
from cadence import tracks as tracks_
from test_evaluate import layered, pan, still

SIZE = (270, 480)
FPS = Fraction(24000, 1001)
START = 0.5
LEAD = 12
JOINS = (30, 44, 61)
FLASH = (18, 19, 20)
WHITE = 60
FADE = 6
FAST = 40


def shots(device):
    """Four shots joined by hard cuts: a pan with a flash through white, a held frame, a fast pan ending on a white
    frame (the cut after it is only seen across that frame), and a pan that fades to black."""
    a = synth.make('pan', SIZE, JOINS[0], 0, device).frames.float() / 65535
    for n, mix in zip(FLASH, (0.6, 1.0, 0.6)):
        a[n] = a[n] * (1 - mix) + mix
    b = (synth.make('pan', SIZE, 1, 1, device).frames.float() / 65535).expand(JOINS[1] - JOINS[0], -1, -1, -1)
    wide = synth.make('tilt', (SIZE[0], SIZE[1] + FAST * 16), 1, 2, device).frames[0].float() / 65535
    c = torch.stack([wide[:, :, FAST * k:FAST * k + SIZE[1]] for k in range(WHITE - JOINS[1])] + [torch.ones_like(a[0])])
    d = synth.make('follow_world', SIZE, 81 - JOINS[2], 3, device).frames.float() / 65535
    d[-FADE:] *= torch.linspace(1, 0, FADE + 1, device=device)[1:, None, None, None]
    return torch.cat([a, b, c, d])


def write_video(frames, path):
    h, w = SIZE
    chapters = path.with_suffix('.txt')
    chapters.write_text(';FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=one\n')
    video = subprocess.Popen(
        ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{w}x{h}', '-r', str(FPS),
         '-i', '-', '-f', 'lavfi', '-i', 'aevalsrc=sin(2*PI*(100*t+500*t*t)):s=48000:d=6', '-i', str(chapters),
         '-map', '0:v', '-map', '1:a', '-map_chapters', '2',
         '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p10le', '-c:v', 'libx265', '-preset', 'ultrafast',
         '-x265-params', 'log-level=error:keyint=24', '-colorspace', 'bt709', '-color_primaries', 'bt709',
         '-color_trc', 'bt709', '-c:a', 'libopus', str(path)], stdin=subprocess.PIPE)
    video.stdin.write(io.to_u16(frames).permute(0, 2, 3, 1).contiguous().cpu().numpy().astype('<u2').tobytes())
    video.stdin.close()
    assert video.wait() == 0
    return path


def sound(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:a:0', '-ac', '1', '-ar', '48000', '-f',
                          'f32le', '-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def ahead(path, video, at):
    """Milliseconds by which the sound of `path` runs ahead of the sound of `video` from `at` seconds (a chirp, so
    the correlation has one peak)."""
    out, whole = sound(path)[:96000], sound(video)
    start, slack = round(at * 48000), 4800
    c = np.correlate(whole[start - slack:start + slack + len(out)], out, 'valid')
    return (int(np.argmax(c)) - slack) / 48


def ffprobe(path, stream, entries):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', stream, '-show_entries',
                          f'stream={entries}', '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)['streams'][0]


@pytest.fixture(scope='module')
def video(tmp_path_factory, device):
    return write_video(shots(device), tmp_path_factory.mktemp('video') / 'clip.mkv')


@pytest.fixture(scope='module')
def source(video):
    return episode.probe(video, START, 10.0)


@pytest.fixture(scope='module')
def decoded(source, device):
    return torch.stack(list(episode.decode(source, None, device)))


@pytest.fixture(scope='module')
def scanned(source, device):
    return episode.scan(episode.decode(source, episode.SMALL, device))


@pytest.fixture(scope='module')
def done(video, tmp_path_factory):
    seen = []
    estimate = tracks_.estimate
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, 'ROOT', tmp_path_factory.mktemp('root'))
        patch.setattr(tracks_, 'estimate', lambda frames: seen.append(len(frames)) or estimate(frames))
        summary, folder = episode.convert(video, START, 10.0)
    return summary, folder, seen


def test_decode_starts_at_the_first_frame_after_start(video, source, decoded, device):
    whole = list(episode.decode(episode.probe(video, 0.0, 10.0), None, device))
    assert source.first == LEAD == math.ceil(START * FPS) and len(whole) == 81
    assert len(decoded) == 81 - LEAD
    assert all(torch.equal(decoded[n], whole[LEAD + n]) for n in range(len(decoded)))
    for first in (30, 44):
        part = list(episode.decode(source._replace(first=first, count=6), None, device))
        assert len(part) == 6 and all(torch.equal(f, whole[first + j]) for j, f in enumerate(part))


def test_a_file_whose_clock_starts_late_is_read_from_its_own_start(video, source, decoded, device, tmp_path):
    late = tmp_path / 'late.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-map', '0', '-c', 'copy', '-output_ts_offset', '1',
                    str(late)], check=True)
    shifted = episode.probe(late, START, 10.0)
    assert shifted[1:3] == source[1:3]
    assert all(torch.equal(a, b) for a, b in zip(episode.decode(shifted, None, device), decoded, strict=True))
    picture = tmp_path / 'picture.mp4'
    io.encode(decoded[:24], picture)
    episode._mux(picture, shifted._replace(count=24), tmp_path / 'both.mp4')
    assert abs(ahead(tmp_path / 'both.mp4', video, LEAD / FPS)) < 1


def test_the_cuts_are_found_and_nothing_else(scanned):
    assert scanned.count == 81 - LEAD
    assert scanned.cuts == [0] + [j - LEAD for j in JOINS]
    bridged = scanned.pairs[JOINS[2] - LEAD - 1]
    assert bridged.back == 2 and bridged.cut
    for n in FLASH:
        assert not scanned.pairs[n - LEAD - 1].cut and not scanned.pairs[n - LEAD].cut


def test_pieces_cover_every_frame_once_and_stay_short():
    plan = episode.pieces([0, 10, 100], 300, longest=40, overlap=4)
    cores = [p.core for p in plan]
    assert cores[0] == (0, 9) and plan[0][1:3] == (0, 9)
    assert [c[0] for c in cores[1:]] == [c[1] + 1 for c in cores[:-1]] and cores[-1][1] == 299
    for p in plan:
        assert p.last - p.first + 1 <= 40 and p.first <= p.core[0] and p.core[1] <= p.last
        assert p.first == max(p.core[0] - 4, [0, 10, 100][p.shot]) or p.core[0] in (0, 10, 100)
    assert len([p for p in plan if p.shot == 1]) == 3 and len([p for p in plan if p.shot == 2]) == 7


def test_the_video_has_every_output_frame_its_rate_and_the_sound(done, video):
    summary, folder, _ = done
    count = 81 - LEAD
    name = folder / f'clip-0000-59.94.mp4'
    picture = ffprobe(name, 'v', 'nb_read_frames,r_frame_rate,width')
    assert int(picture['nb_read_frames']) == len(render.times(count, FPS, io.FPS_OUT)) == math.ceil(count * 2.5)
    assert Fraction(picture['r_frame_rate']) == io.FPS_OUT and picture['width'] == SIZE[1]
    length = float(ffprobe(name, 'a', 'duration')['duration'])
    assert abs(length - count / FPS) < 0.03 and abs(ahead(name, video, LEAD / FPS)) < 1
    streams = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'csv=p=0',
                              str(name)], capture_output=True, text=True, check=True).stdout.split()
    assert streams == ['video', 'audio']
    side = ffprobe(folder / 'clip-0000-59.94-side-by-side.mp4', 'v', 'nb_read_frames,width')
    assert int(side['nb_read_frames']) == math.ceil(count * 2.5) and side['width'] == 2 * SIZE[1] + 2
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(folder / 'clip-0000-59.94-side-by-side.mp4'), '-frames:v',
                          '1', '-f', 'rawvideo', '-pix_fmt', 'gray', '-'], capture_output=True, check=True).stdout
    first = np.frombuffer(raw, np.uint8).reshape(SIZE[0], -1).astype(float)
    for half, text in ((first[:, :SIZE[1]], 'plain repetition'), (first[:, SIZE[1] + 2:], summary['shots'][0]['mode'])):
        mark = cli.caption(f'shot 0 | {text} | 59.94 fps', SIZE).numpy()
        assert half[mark == 2].mean() > 200 and half[mark == 1].mean() < 60
    assert [c['frame'] for c in summary['cuts']] == [j - LEAD for j in JOINS]
    assert (folder / 'shots.jpg').exists() and len(summary['shots']) == 4


def test_a_still_shot_costs_no_track_estimate(done):
    summary, _, seen = done
    held = summary['shots'][1]
    assert held['mode'] == 'repeat' and 'nothing moves' in held['pieces'][0]['why'][0]
    assert JOINS[1] - JOINS[0] not in seen and len(seen) == 3


def run(source, scanned, device, longest=episode.LONGEST):
    reports = []
    out = list(episode.outputs(source, scanned, io.FPS_OUT, device, longest, reports.append))
    return out, reports


def test_every_instant_is_drawn_from_its_nearest_frame_by_the_piece_that_holds_it(source, scanned, decoded, device,
                                                                                    monkeypatch):
    fail, calls, reports = 100, [], []

    def convert_piece(frames, fps):
        def draw(t, n):
            calls.append((len(reports), t, n, frames[n]))
            if len(calls) == fail:
                raise RuntimeError('late')
            return io.to_float(frames[n]) * 0.5
        return episode.Converted(draw, {'mode': 'spy', 'why': ['spy'], 'seconds': {}})

    monkeypatch.setattr(episode, 'convert_piece', convert_piece)
    out = list(episode.outputs(source, scanned, io.FPS_OUT, device, 16, reports.append))
    count = len(decoded)
    assert [t for t, *_ in out] == render.times(count, FPS, io.FPS_OUT)
    pieces = [r['piece'] for r in reports]
    assert len(pieces) > 4 and all(p['last'] - p['first'] < 16 for p in pieces)
    assert pieces[0]['core'][0] == 0 and pieces[-1]['core'][1] == count - 1
    assert all(b['core'][0] == a['core'][1] + 1 for a, b in zip(pieces, pieces[1:]))
    drawn = {}
    for i, local, n, frame in calls:
        p = pieces[i]
        t = local + p['first']
        assert p['core'][0] <= n + p['first'] <= p['core'][1] and p['first'] + n <= p['last']
        assert torch.equal(frame, decoded[n + p['first']])
        drawn[round(t, 6)] = n + p['first']
    stopped = round(calls[fail - 1][1] + pieces[calls[fail - 1][0]]['first'], 6)
    end = pieces[calls[fail - 1][0]]['core'][1]
    for t, image, plain, label, left in out:
        n = render.nearest(t, count)
        shot = max(s for s, c in enumerate(scanned.cuts) if c <= n)
        assert label.startswith(f'shot {shot}') and left.startswith(f'shot {shot}')
        assert torch.equal(plain, decoded[math.floor(t)])
        if stopped <= round(t, 6) and n <= end:
            assert torch.equal(image, decoded[n])
        else:
            assert drawn[round(t, 6)] == n and torch.equal(image, io.to_u16(io.to_float(decoded[n]) * 0.5))
    assert any('render failed' in why for why in reports[calls[fail - 1][0]]['why'])


def test_a_shot_that_raises_inside_the_converter_comes_out_as_repetition(source, scanned, decoded, device,
                                                                          monkeypatch):
    monkeypatch.setattr(tracks_, 'estimate', lambda frames: 1 / 0)
    out, reports = run(source, scanned, device)
    count = len(decoded)
    assert len(out) == math.ceil(count * 2.5)
    for t, image, *_ in out:
        assert torch.equal(image, decoded[render.nearest(t, count)])
    whys = [r['why'][0] for r in reports]
    assert [r['mode'] for r in reports] == ['repeat'] * 4
    assert sum('ZeroDivisionError' in why for why in whys) == 3 and 'nothing moves' in whys[1]


def test_a_piece_of_several_moving_tracks_is_converted_as_planes(monkeypatch, device):
    case = layered(9, device)
    monkeypatch.setattr(tracks_, 'estimate', lambda f: [pan(-4.0, len(f), 0.4), pan(-1.0, len(f), 0.1), still(len(f))])
    monkeypatch.setattr(layers_, 'split', lambda f, tr: None)
    solved = []
    monkeypatch.setattr(planes_, 'solve', lambda f, tr: solved.append(len(tr)))
    monkeypatch.setattr(planes_, 'layers', lambda f, tr, planes: case.layers)
    converted = episode.convert_piece(case.frames)
    assert solved == [2] and converted.info['mode'] == 'planes' and converted.draw is not None


def test_a_still_shot_is_passed_through_bit_for_bit(source, scanned, decoded, device, monkeypatch):
    monkeypatch.setattr(tracks_, 'estimate', lambda frames: pytest.fail('a still shot reached the track estimator'))
    a, b = scanned.cuts[1], scanned.cuts[2]
    out, reports = run(source._replace(first=source.first + a, count=b - a), episode.Scan([0], [], [], b - a), device)
    whole = [(t, image) for t, image, *_ in out if t == math.floor(t)]
    assert len(out) == math.ceil((b - a) * 2.5) and len(whole) == (b - a + 1) // 2
    assert all(torch.equal(image, decoded[a + int(t)]) for t, image in whole)
    assert all(torch.equal(image, decoded[a + render.nearest(t, b - a)]) for t, image, *_ in out)
    assert reports[0]['mode'] == 'repeat' and reports[0]['seconds']['total'] < 5
