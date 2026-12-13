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


def test_an_encoder_slow_to_finish_after_the_last_frame_is_left_to_finish_while_it_writes(tmp_path, monkeypatch):
    real = subprocess.Popen
    slow = 'cat > /dev/null; for k in 1 2 3 4 5 6 7 8; do echo x >> "$0"; sleep 0.5; done'
    monkeypatch.setattr(io, 'STALL', 1)
    monkeypatch.setattr(io.subprocess, 'Popen', lambda command, **kw: real(['sh', '-c', slow, command[-1]], **kw))
    start = time.time()
    io.encode((torch.rand(3, 64, 64) for _ in range(5)), tmp_path / 'slow.mp4')
    assert 3.5 < time.time() - start < 30


def test_an_encoder_that_writes_nothing_once_the_last_frame_is_in_is_stopped_and_reported(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr(io, 'STALL', 1)
    monkeypatch.setattr(io.subprocess, 'Popen', lambda command, **kw: real(['sh', '-c', 'cat > /dev/null; exec sleep 30'], **kw))
    start = time.time()
    with pytest.raises(io.EncoderError, match='stalled'):
        io.encode((torch.rand(3, 64, 64) for _ in range(5)), tmp_path / 'hung.mp4')
    assert time.time() - start < 10


def test_an_interrupted_frame_source_reaps_the_encoder(tmp_path, monkeypatch):
    real, child = subprocess.Popen, []

    def open_encoder(command, **kw):
        child.append(real(['sleep', '30'], **kw))
        return child[-1]

    def interrupted():
        yield torch.zeros(384, dtype=torch.uint8)
        raise ValueError('source stopped')

    monkeypatch.setattr(io.subprocess, 'Popen', open_encoder)
    try:
        with pytest.raises(ValueError, match='source stopped'):
            io.encode(interrupted(), tmp_path / 'cut.mp4', size=(16, 16))
        assert len(child) == 1
        assert child[0].poll() is not None
        assert child[0].stdin.closed
    finally:
        for p in child:
            p.kill()
            p.wait()


@pytest.mark.parametrize('fail', ['cat > /dev/null; exit 1', 'dd bs=8192 count=1 of=/dev/null 2>/dev/null; exit 1'])
def test_retry_keeps_the_bytes_of_each_frame_when_a_source_reuses_its_buffer(tmp_path, monkeypatch, fail):
    real, commands = subprocess.Popen, []

    def fail_once(command, **kw):
        commands.append(command)
        script = fail if len(commands) == 1 else 'cat > "$0"'
        return real(['sh', '-c', script, command[-1]], **kw)

    def frames():
        frame = torch.empty(256 * 256 * 3 // 2, dtype=torch.uint8)
        for k in range(5):
            yield frame.fill_(k)

    monkeypatch.setattr(io.subprocess, 'Popen', fail_once)
    out = tmp_path / 'again.yuv'
    io.encode(frames(), out, size=(256, 256))
    assert len(commands) == 2
    assert out.read_bytes() == b''.join(bytes([k]) * (256 * 256 * 3 // 2) for k in range(5))


@pytest.mark.parametrize('extra', [0, 1])
def test_retry_is_off_after_the_last_saved_frame(tmp_path, monkeypatch, extra):
    real, calls = subprocess.Popen, []

    def refuse(command, **kw):
        calls.append(command)
        return real(['sh', '-c', 'cat > /dev/null; exit 1'], **kw)

    monkeypatch.setattr(io.subprocess, 'Popen', refuse)
    with pytest.raises(io.EncoderError):
        io.encode([torch.zeros(384, dtype=torch.uint8)] * (io.EARLY + extra), tmp_path / 'failed.yuv', size=(16, 16))
    assert len(calls) == (2 if extra == 0 else 1)


def test_fast_encoding_without_cuda_uses_software_on_the_first_attempt(tmp_path, monkeypatch):
    sessions = []

    def write(command, path, frames, early=False):
        sessions.append((command[command.index('-c:v') + 1], early, len(list(frames))))
        return True

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(io, '_pipe', write)
    io.encode([torch.zeros(384, dtype=torch.uint8)] * 4, tmp_path / 'cpu.mp4', fast=True, size=(16, 16))
    assert sessions == [('libx264', False, 4)]


@pytest.mark.parametrize('stall', [True, False])
def test_a_replayable_card_failure_writes_the_same_bytes_as_software_once(tmp_path, monkeypatch, stall):
    real, codecs = subprocess.Popen, []
    size = (256, 256)

    def images():
        frame = torch.empty(256 * 256 * 3 // 2, dtype=torch.uint8)
        for k in range(5):
            yield frame.fill_(32 + 20 * k)

    def launch(command, **kwargs):
        codec = command[command.index('-c:v') + 1]
        codecs.append(codec)
        if codec == 'h264_nvenc':
            if stall and len(codecs) == 1:
                return real(['sleep', '30'], **kwargs)
            return real(['sh', '-c', 'cat >/dev/null; echo partial > "$0"; exit 1', command[-1]], **kwargs)
        return real(command, **kwargs)

    baseline, retry = tmp_path / 'baseline.mp4', tmp_path / 'retry.mp4'
    assert io.encode(images(), baseline, size=size) is None
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(io, 'STARTUP', 0.25)
    monkeypatch.setattr(io.subprocess, 'Popen', launch)
    note = io.encode(images(), retry, fast=True, size=size)
    assert codecs == ['h264_nvenc', 'libx264']
    assert retry.name in note and 'software' in note
    assert retry.read_bytes() == baseline.read_bytes()


def test_a_card_error_past_the_saved_prefix_cannot_write_a_truncated_retry(tmp_path, monkeypatch):
    calls = []

    def write(command, path, frames, early=False):
        calls.append((command[command.index('-c:v') + 1], early, len(list(frames))))
        return False

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(io, '_pipe', write)
    frame = torch.zeros(384, dtype=torch.uint8)
    with pytest.raises(io.EncoderError):
        io.encode([frame] * (io.EARLY + 1), tmp_path / 'late.mp4', fast=True, size=(16, 16))
    assert calls == [('h264_nvenc', True, io.EARLY + 1)]
    calls.clear()
    with pytest.raises(io.EncoderError):
        io.encode([frame] * io.EARLY, tmp_path / 'early.mp4', fast=True, size=(16, 16))
    assert calls == [('h264_nvenc', True, io.EARLY), ('libx264', False, io.EARLY)]


def test_a_lossless_retry_remains_ffv1_even_if_fast_was_requested(tmp_path, monkeypatch):
    calls = []

    def write(command, path, frames, early=False):
        calls.append((command[command.index('-c:v') + 1], early, list(frames)))
        return len(calls) == 2

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(io, '_pipe', write)
    image = torch.zeros(3, 16, 16, dtype=torch.uint16)
    assert io.encode([image], tmp_path / 'exact.mkv', lossless=True, fast=True) is None
    assert calls == [('ffv1', False, [bytes(16 * 16 * 6)])] * 2


@pytest.mark.parametrize('fast,count,starts', [(True, 5, 2), (False, 5, 1), (True, io.EARLY + 1, 1)])
def test_only_the_first_replayable_card_session_has_a_shorter_wait(tmp_path, monkeypatch, fast, count, starts):
    real, children = subprocess.Popen, []

    def slow(command, **kw):
        children.append(real(['sh', '-c', 'cat > /dev/null; exec sleep 1'], **kw))
        return children[-1]

    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(io, 'STALL', 5)
    monkeypatch.setattr(io, 'STARTUP', 0.25)
    monkeypatch.setattr(io.subprocess, 'Popen', slow)
    io.encode([torch.zeros(384, dtype=torch.uint8)] * count, tmp_path / 'slow.mp4', fast=fast, size=(16, 16))
    assert len(children) == starts
    assert children[-1].returncode == 0
    if starts == 2:
        assert children[0].returncode < 0


@pytest.mark.parametrize('side', [256, 64])
@pytest.mark.parametrize('first', [['sleep', '30'], ['sh', '-c', 'exit 1']])
def test_an_encoder_that_fails_at_its_start_is_started_once_more_and_writes_what_a_first_would(tmp_path, monkeypatch,
                                                                                               side, first):
    """The card's encoder, at a session's start, now and then hangs or ends at once (the test above failed by it about
    one run in four). An ffmpeg asleep from its start or ending at once, before it takes the frames (256 x 256: a frame
    fills the pipe) or once they are in (64 x 64: all fit in it), is started once more, and the file is the one a first
    ffmpeg writes; one that fails twice is reported."""
    real, calls = subprocess.Popen, []
    frames = [torch.rand(3, side, side, generator=torch.Generator().manual_seed(k)) for k in range(5)]
    io.encode(frames, tmp_path / 'plain.mp4')
    monkeypatch.setattr(io, 'STALL', 1)

    def failing(times):
        def popen(command, **kw):
            calls.append(command)
            return real(first if len(calls) <= times else command, **kw)
        return popen
    monkeypatch.setattr(io.subprocess, 'Popen', failing(1))
    io.encode(frames, tmp_path / 'again.mp4')
    assert len(calls) == 2 and (tmp_path / 'again.mp4').read_bytes() == (tmp_path / 'plain.mp4').read_bytes()
    calls.clear()
    monkeypatch.setattr(io.subprocess, 'Popen', failing(2))
    start = time.time()
    with pytest.raises(io.EncoderError, match='stalled'):
        io.encode(frames, tmp_path / 'twice.mp4')
    assert len(calls) == 2 and time.time() - start < 15


def decoded(path, size):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, *size, 3).float()


def test_the_review_video_keeps_the_colours(tmp_path):
    colours = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.8, 0.1, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.9],
                            [0.9, 0.8, 0.1], [0.5, 0.5, 0.5], [0.2, 0.6, 0.7]])
    frame = colours.T[:, None, :].repeat_interleave(32, 2).expand(3, 64, 256) * (io.WHITE / 65535)
    for name, fast in (('slow.mp4', False), ('fast.mp4', True)):
        io.encode([frame] * 5, tmp_path / name, fast=fast)
        seen = decoded(tmp_path / name, (64, 256))[2]
        centres = seen[24:40].view(16, 8, 32, 3)[:, :, 8:24].mean((0, 2)) / 255
        assert (centres - colours).abs().max() < 2.5 / 255, name


def test_yuv420_is_what_ffmpeg_converts_to_and_dithers_without_a_bias():
    gen = torch.Generator().manual_seed(4)
    smooth = torch.nn.functional.interpolate(torch.rand(1, 3, 9, 12, generator=gen), (72, 96), mode='bicubic')[0].clamp(0, 1)
    raw = subprocess.run(
        ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '96x72', '-i', '-', '-vf',
         'scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p', '-f', 'rawvideo', '-'],
        input=io.to_u16(smooth).permute(1, 2, 0).contiguous().numpy().astype('<u2').tobytes(), capture_output=True, check=True).stdout
    theirs = torch.frombuffer(bytearray(raw), dtype=torch.uint8).float()
    ours = io.yuv420(smooth * (io.WHITE / 65535)).float()
    assert len(ours) == len(theirs) == 72 * 96 * 3 // 2
    luma, chroma = (ours - theirs)[:72 * 96].abs(), (ours - theirs)[72 * 96:].abs()
    assert luma.max() <= 2 and luma.mean() < 0.6 and chroma.max() <= 2 and chroma.mean() < 0.6
    half = io.yuv420(torch.full((3, 64, 64), (120.5 - 16) / 219 * io.WHITE / 65535))[:64 * 64].float()
    assert abs(float(half.mean()) - 120.5) < 0.02 and set(half.tolist()) == {120.0, 121.0}
    with pytest.raises(ValueError):
        io.yuv420(torch.zeros(3, 9, 8))


def test_run_folders_count_up(tmp_path):
    a = io.run_folder('shot', 'first', {'k': 1}, root=tmp_path)
    b = io.run_folder('shot', 'second', root=tmp_path)
    assert a.name.startswith('001-') and b.name.startswith('002-')
    (tmp_path / '1000-x').mkdir()   # past 999 the number has four digits: reading three of them stuck at 1000
    assert io.run_folder('shot', 'third', root=tmp_path).name.startswith('1001-')
    assert json.loads((a / 'run.json').read_text())['settings'] == {'k': 1}
