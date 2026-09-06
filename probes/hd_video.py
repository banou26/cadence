"""Streaming HD review exports with explicit RGB8 and timing verification."""
from fractions import Fraction
import hashlib
from pathlib import Path
import subprocess
import tempfile

import av
import numpy as np

from tools.playback import check_timestamps


def _file_hash(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _rate(value):
    try:
        result = value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise ValueError('video rate must be a positive rational value') from error
    if result <= 0 or result.numerator > 2**31 - 1:
        raise ValueError('video rate must have a positive MP4-compatible timescale')
    return result


def _decode_report(path, rate, shape=None):
    """Decode one frame at a time, retaining timestamps and a running pixel hash."""
    digest, times = hashlib.sha256(), []
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError('review video must contain exactly one video stream')
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        dimensions = (stream.height, stream.width, 3)
        if shape is not None and dimensions != shape:
            raise ValueError('decoded video dimensions differ from the supplied frames')
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError('decoded video frame lacks a presentation timestamp')
            pixels = frame.to_ndarray(format='bgr24')
            if pixels.shape != dimensions:
                raise ValueError('decoded video frame dimensions changed')
            digest.update(memoryview(np.ascontiguousarray(pixels)).cast('B'))
            times.append(frame.pts * frame.time_base)
        timing = check_timestamps(times, rate, Fraction(0))
        if times[0] != 0:
            raise ValueError('review video must start at timestamp zero')
        if Fraction(stream.average_rate) != rate:
            raise ValueError('decoded average rate differs from the requested rate')
        metadata = dict(width=stream.width, height=stream.height, frames=len(times),
                        rate=str(rate), time_base=str(stream.time_base),
                        codec=stream.codec_context.name,
                        pixel_format=stream.codec_context.format.name)
    return dict(**metadata, timing=timing, decoded_pixel_sha256=digest.hexdigest(),
                file_sha256=_file_hash(path), bytes=Path(path).stat().st_size)


class CheckedVideo:
    """Write uint8 BGR frames without retaining a video-sized frame list.

    ``shape`` is (height, width) or (height, width, 3). Normal context-manager
    exit calls ``finish()`` automatically; its successful report is available as
    ``report`` afterward. ``finish()`` is idempotent. Calling ``write`` without a
    context is supported, but the caller must finish or abort the writer.

    Every successful export is decoded and matched to the exact supplied RGB8
    pixels and rational timestamps. This makes no claim about RGB16 preservation,
    scene reconstruction, unknown pixels, or playback speed on another machine.
    Failed exports may leave a partial owned output file, never a success report.
    """

    def __init__(self, path, shape, rate=60, *, expected_frames=None):
        self.path = Path(path)
        dimensions = tuple(shape)
        if len(dimensions) == 2:
            dimensions += (3,)
        if (len(dimensions) != 3 or dimensions[-1] != 3
                or any(not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
                       or value < 1 for value in dimensions)):
            raise ValueError('video shape must be positive (H,W) or (H,W,3)')
        if (expected_frames is not None and
                (not isinstance(expected_frames, (int, np.integer)) or isinstance(expected_frames, (bool, np.bool_))
                 or expected_frames < 1)):
            raise ValueError('expected_frames must be a positive integer when supplied')
        if self.path.exists():
            raise FileExistsError(f'video output already exists: {self.path}')
        self.shape = tuple(map(int, dimensions))
        self.rate = _rate(rate)
        self.expected_frames = int(expected_frames) if expected_frames is not None else None
        self.report = None
        self.frame_count = 0
        self._digest = hashlib.sha256()
        self._process = None
        self._stderr = None
        self._failed = False
        self._entered = False
        self._command = None

    def __enter__(self):
        if self._entered or self._failed or self.report is not None:
            raise RuntimeError('video context cannot be re-entered')
        self._entered = True
        return self

    def __exit__(self, kind, error, traceback):
        if kind is not None:
            self.abort()
        else:
            self.finish()
        return False

    def _start(self):
        if self.path.exists():
            raise FileExistsError(f'video output already exists: {self.path}')
        self.path.parent.mkdir(parents=True, exist_ok=True)
        h, w = self.shape[:2]
        self._command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-f', 'rawvideo',
            '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-r', str(self.rate), '-i', '-',
            '-an', '-c:v', 'libx264rgb', '-qp', '0', '-preset', 'ultrafast',
            '-tune', 'fastdecode', '-threads', '2', '-color_range', 'pc',
            '-movflags', '+faststart', '-video_track_timescale', str(self.rate.numerator), str(self.path)]
        self._stderr = tempfile.TemporaryFile()
        self._process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stderr=self._stderr)

    def write(self, frame):
        """Stream exactly one matching uint8 BGR frame; reject implicit conversion."""
        if self._failed or self.report is not None:
            raise RuntimeError('cannot write to a finished or failed video')
        try:
            frame = np.asarray(frame)
            if frame.dtype != np.uint8 or frame.shape != self.shape:
                raise ValueError('video frame must match the declared uint8 BGR shape')
            if self.expected_frames is not None and self.frame_count >= self.expected_frames:
                raise ValueError('video received more than its declared frame count')
            if self._process is None:
                self._start()
            raw = memoryview(np.ascontiguousarray(frame)).cast('B')
            written = self._process.stdin.write(raw)
            if written != len(raw):
                raise RuntimeError('video encoder accepted only part of a frame')
            self._digest.update(raw)
            self.frame_count += 1
        except BaseException:
            self.abort()
            raise

    def abort(self):
        """Reap an unfinished encoder after failure, without claiming a valid output."""
        if self.report is not None:
            return
        self._failed = True
        if self._process is not None:
            if self._process.poll() is None:
                self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            try:
                if self._process.stdin is not None and not self._process.stdin.closed:
                    self._process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        if self._stderr is not None and not self._stderr.closed:
            self._stderr.close()

    def finish(self):
        """Close, decode-verify, and return a JSON-safe report; successful calls are idempotent."""
        if self.report is not None:
            return self.report
        if self._failed:
            raise RuntimeError('cannot finish a failed or aborted video')
        try:
            if not self.frame_count:
                raise ValueError('cannot export an empty video')
            self._process.stdin.close()
            returncode = self._process.wait(timeout=120)
            self._stderr.seek(0)
            message = self._stderr.read().decode('utf-8', errors='replace').strip()
            self._stderr.close()
            if returncode:
                raise RuntimeError(f'video encoder failed with status {returncode}: {message}')
            if self.expected_frames is not None and self.frame_count != self.expected_frames:
                raise ValueError('video frame count differs from expected_frames')
            decoded = _decode_report(self.path, self.rate, self.shape)
            if decoded['frames'] != self.frame_count:
                raise ValueError('decoded video frame count differs from supplied frames')
            if decoded['decoded_pixel_sha256'] != self._digest.hexdigest():
                raise ValueError('decoded RGB8 pixels differ from supplied frames')
            self.report = dict(path=str(self.path), **decoded,
                input_pixel_sha256=self._digest.hexdigest(), decoded_pixels_exact=True,
                precision='lossless relative to supplied RGB8, not an RGB16 archive',
                encoder_command=self._command)
            return self.report
        except BaseException:
            self.abort()
            raise


def compatible_preview(source, target):
    """Create a new lossy YUV420 review copy, preserving source rate and frame count.

    The source is not modified. Both videos are decoded for exact time-grid and
    count comparison; pixel hashes document the distinct decoded representations,
    without claiming that YUV420 pixels equal the RGB8 source.
    """
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or target.exists():
        raise FileExistsError('preview target must be a new file, separate from its source')
    with av.open(str(source)) as container:
        if len(container.streams.video) != 1:
            raise ValueError('preview source must contain exactly one video stream')
        stream = container.streams.video[0]
        rate = _rate(stream.average_rate)
        shape = (stream.height, stream.width, 3)
        if shape[0] % 2 or shape[1] % 2:
            raise ValueError('YUV420 preview requires even source dimensions; no implicit crop or resize')
    original = _decode_report(source, rate, shape)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source), '-map', '0:v:0',
               '-an', '-c:v', 'libx264', '-crf', '14', '-preset', 'fast', '-tune', 'fastdecode',
               '-pix_fmt', 'yuv420p', '-threads', '2', '-fps_mode', 'passthrough',
               '-movflags', '+faststart', '-video_track_timescale', str(rate.numerator), str(target)]
    subprocess.run(command, check=True, capture_output=True)
    decoded = _decode_report(target, rate, shape)
    if decoded['frames'] != original['frames']:
        raise ValueError('preview changed the source frame count')
    if decoded['timing'] != original['timing']:
        raise ValueError('preview changed the source timing')
    return dict(path=str(target), source=str(source), source_file_sha256=original['file_sha256'],
                source_decoded_pixel_sha256=original['decoded_pixel_sha256'], **decoded,
                frame_count_preserved=True, timing_preserved=True, decoded_pixels_exact=False,
                precision='lossy RGB8-to-YUV420 compatibility copy; inspect the RGB8 export for exact pixels',
                encoder_command=command)
