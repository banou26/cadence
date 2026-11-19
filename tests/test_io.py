import json
import subprocess
import time
from fractions import Fraction

import pytest
import torch

from cadence import io


def test_png_round_trip_keeps_16_bits(tmp_path):
    frames = torch.randint(0, 65536, (3, 3, 12, 20), dtype=torch.uint16)
    for i, frame in enumerate(frames):
        io.save_png(tmp_path / f'f{i:05d}.png', frame)
    assert torch.equal(io.load_shot(tmp_path, 'cpu'), frames)
    assert torch.equal(io.load_shot(tmp_path, 'cpu', first=1, count=1), frames[1:2])


def test_float_round_trip():
    frames = torch.randint(0, 65536, (2, 3, 4, 4), dtype=torch.uint16)
    assert torch.equal(io.to_u16(io.to_float(frames)), frames)


def test_encode_writes_the_frame_count_and_rate(tmp_path):
    frames = [torch.rand(3, 32, 48) for _ in range(5)]
    io.encode(frames, tmp_path / 'a.mp4')
    io.encode(frames, tmp_path / 'a.mkv', lossless=True)
    io.encode([torch.rand(3, 256, 256) for _ in range(5)], tmp_path / 'fast.mp4', fast=True)
    for name in ('a.mp4', 'a.mkv', 'fast.mp4'):
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v', '-show_entries',
             'stream=nb_read_frames,r_frame_rate', '-of', 'json', str(tmp_path / name)],
            capture_output=True, text=True, check=True)
        stream = json.loads(probe.stdout)['streams'][0]
        rate = Fraction(stream['r_frame_rate'])
        assert stream['nb_read_frames'] == '5' and abs(rate - io.FPS_OUT) < Fraction(1, 1000)
        assert name.endswith('.mkv') or rate == io.FPS_OUT


def test_an_encoder_that_stops_taking_frames_is_stopped_and_reported(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr(io, 'STALL', 1)
    monkeypatch.setattr(io.subprocess, 'Popen', lambda command, **kw: real(['sleep', '30'], **kw))
    start = time.time()
    with pytest.raises(RuntimeError, match='stalled'):
        io.encode((torch.rand(3, 256, 256) for _ in range(40)), tmp_path / 'stuck.mp4')
    assert time.time() - start < 15


def test_an_encoder_that_is_slow_to_finish_after_the_last_frame_is_left_to_finish(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr(io, 'STALL', 1)
    monkeypatch.setattr(io.subprocess, 'Popen', lambda command, **kw: real(['sh', '-c', 'cat > /dev/null; sleep 4'], **kw))
    start = time.time()
    io.encode((torch.rand(3, 64, 64) for _ in range(5)), tmp_path / 'slow.mp4')
    assert 3.5 < time.time() - start < 30


def test_run_folders_count_up(tmp_path):
    a = io.run_folder('shot', 'first', {'k': 1}, root=tmp_path)
    b = io.run_folder('shot', 'second', root=tmp_path)
    assert a.name.startswith('001-') and b.name.startswith('002-')
    assert json.loads((a / 'run.json').read_text())['settings'] == {'k': 1}
