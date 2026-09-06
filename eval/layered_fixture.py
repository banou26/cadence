#!/usr/bin/env python3
"""Independent ground truth for continuous cameras and discrete anime drawings.

Run ``./py eval/layered_fixture.py work/layered-fixture`` to save source PNGs,
reference arrays, a contact sheet, and scores for ordinary interpolation baselines.
The fixture uses known compositing geometry, not any Cadence decomposition code.
Images are uint16 BGR; time is measured in input-frame units, starting at zero.
"""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cadence.io import save16  # noqa: E402


@dataclass(frozen=True)
class FixtureConfig:
    """Scene settings; noise affects inputs only and never clean ground truth.

    ``camera`` is translation or similarity. Grain sigma is in 8-bit levels;
    jpeg_quality optionally adds an actual 8-bit JPEG round trip after grain.
    The modest default dimensions are intended for repeatable CPU experiments.
    """

    width: int = 320
    height: int = 192
    nframes: int = 18
    source_fps: float = 24.0
    output_fps: float = 60.0
    camera: str = "translation"
    noise_sigma: float = 1.2
    jpeg_quality: int | None = None
    seed: int = 17


@dataclass
class TruthFrame:
    """Clean composite and evaluation regions at one exact continuous time.

    Alpha arrays are float32 in [0, 1]. Other masks are boolean. The drawing
    change mask marks pixels affected by adopting the next input's drawing
    early, including both its vacated and newly occupied regions.
    """

    image: np.ndarray
    background: np.ndarray
    foreground_alpha: np.ndarray
    world_alpha: np.ndarray
    screen_alpha: np.ndarray
    background_mask: np.ndarray
    foreground_mask: np.ndarray
    boundary_mask: np.ndarray
    pose_change_mask: np.ndarray


def _u16(levels):
    return np.clip(np.rint(levels * 257.0), 0, 65535).astype(np.uint16)


def _levels(image):
    image = np.asarray(image)
    if image.dtype == np.uint16:
        return image.astype(np.float32) / 257.0
    return image.astype(np.float32)


def _homogeneous(matrix):
    return np.vstack([matrix, [0, 0, 1]])


class LayeredFixture:
    """Deterministic source sequence with two independently held drawing layers.

    A textured background and a world-held figure follow the same continuous
    camera. A second figure stays in screen space between its own redraws.
    Their overlap supplies known occlusion boundaries and newly exposed strips.
    ``source_frames`` includes optional noise; ``render(t)`` is always clean.
    No generated truth image is available to an interpolation implementation
    unless its caller deliberately passes it in.
    """

    def __init__(self, config=None):
        self.config = config or FixtureConfig()
        c = self.config
        if c.width < 96 or c.height < 64 or c.nframes < 2:
            raise ValueError("fixture needs at least 96x64 pixels and two frames")
        if c.camera not in ("translation", "similarity"):
            raise ValueError("camera must be translation or similarity")
        if c.source_fps <= 0 or c.output_fps <= 0 or c.noise_sigma < 0:
            raise ValueError("frame rates must be positive and noise nonnegative")
        if c.jpeg_quality is not None and not 1 <= c.jpeg_quality <= 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        self.width, self.height = c.width, c.height
        self.source_times = np.arange(c.nframes, dtype=np.float64)
        count = int(math.floor((c.nframes - 1) * c.output_fps / c.source_fps)) + 1
        self.output_times = np.arange(count, dtype=np.float64) * c.source_fps / c.output_fps
        self._pad = int(math.ceil(4 * c.nframes * c.width / 320)) + 64
        self._painting = self._make_background()
        self._sprites = {
            (kind, pose): self._make_sprite(kind, pose)
            for kind in ("world", "screen") for pose in range(4)
        }
        self._truth_cache = {}
        self.source_frames = np.stack([
            self._add_noise(self.render(float(i)).image, i) for i in range(c.nframes)
        ])

    def camera_matrix(self, time):
        """Return a 2x3 affine mapping first-frame world coordinates to screen.

        This is diagnostic ground truth, never an inferred estimate. Calling
        algorithms should omit it when measuring blind camera recovery.
        """
        t = self._time(time)
        scale = self.width / 320.0
        dx = (3.05 * t + 0.012 * t * t) * scale
        dy = (-0.24 * t + 0.30 * math.sin(t / 4)) * scale
        if self.config.camera == "similarity":
            matrix = cv2.getRotationMatrix2D(
                (self.width / 2, self.height / 2), 0.11 * t, 1 + 0.0018 * t)
        else:
            matrix = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float64)
        matrix[:, 2] += (dx, dy)
        return matrix

    def sprite_asset(self, kind, pose):
        """Return independent copies of an existing premultiplied sprite asset.

        This exposes artwork only, not this fixture's placement or timing rules.
        Values are float32 BGR on 0..255 and alpha on 0..1.
        """
        if kind not in ('world', 'screen') or not isinstance(pose, int) or not 0 <= pose < 4:
            raise ValueError('sprite kind and pose must identify an existing asset')
        pixels, alpha = self._sprites[kind, pose]
        return pixels.astype(np.float32, copy=True), alpha.astype(np.float32, copy=True)

    def render(self, time):
        """Render clean ground truth at a source-frame time in [0, nframes-1].

        Redraws occur exactly at integer source times. A drawing on twos is
        selected by floor(t / 2), and a drawing on threes by floor(t / 3).
        Geometry never blends one pose into another.
        """
        t = self._time(time)
        key = round(t, 10)
        if key in self._truth_cache:
            return self._truth_cache[key]
        composite, background, world, screen = self._composite(t, t)
        alpha = screen + world * (1 - screen)
        visible_world = world * (1 - screen)
        fg = (alpha > 0.999).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        foreground_mask = cv2.erode(fg, kernel).astype(bool)
        background_mask = ~cv2.dilate((alpha > 0.001).astype(np.uint8), kernel).astype(bool)
        boundary = np.zeros((self.height, self.width), np.uint8)
        for layer_alpha in (visible_world, screen):
            support = (layer_alpha > 0.05).astype(np.uint8)
            boundary |= cv2.morphologyEx(support, cv2.MORPH_GRADIENT, kernel)
        next_time = min(math.floor(t + 1e-9) + 1, self.config.nframes - 1)
        next_pose, _, _, _ = self._composite(t, float(next_time))
        changed = np.max(np.abs(next_pose - composite), axis=2) > 1.0
        changed = cv2.dilate(changed.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        result = TruthFrame(
            image=_u16(composite), background=_u16(background),
            foreground_alpha=alpha, world_alpha=world, screen_alpha=screen,
            background_mask=background_mask, foreground_mask=foreground_mask,
            boundary_mask=boundary.astype(bool), pose_change_mask=changed)
        self._truth_cache[key] = result
        return result

    def ground_truth(self, times=None):
        """Return stacked clean uint16 BGR composites for the requested times."""
        times = self.output_times if times is None else times
        return np.stack([self.render(float(t)).image for t in times])

    def observable_background_mask(self, time):
        """Mark output pixels whose painting was unobscured in any source frame.

        The mask is geometric ground truth, independent of inferred masks. It
        separates photographed background from fractional-time disocclusions
        that the input sequence never revealed. Bilinear support must be clean.
        """
        target = _homogeneous(self.camera_matrix(time))
        observed = np.zeros((self.height, self.width), bool)
        for i in range(self.config.nframes):
            alpha = self.render(float(i)).foreground_alpha
            clear = cv2.erode((alpha < 0.001).astype(np.uint8), np.ones((3, 3), np.uint8))
            matrix = (target @ np.linalg.inv(_homogeneous(self.camera_matrix(i))))[:2]
            remapped = cv2.warpAffine(clear.astype(np.float32), matrix,
                                      (self.width, self.height), flags=cv2.INTER_LINEAR)
            observed |= remapped > 0.999
        return observed

    def _time(self, time):
        value = float(time)
        if not math.isfinite(value) or value < -1e-8 or value > self.config.nframes - 1 + 1e-8:
            raise ValueError("time is outside the source sequence")
        return min(max(value, 0.0), self.config.nframes - 1.0)

    def _make_background(self):
        rng = np.random.default_rng(self.config.seed)
        h, w = self.height + 2 * self._pad, self.width + 2 * self._pad
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        base = np.stack([
            134 + 21 * np.sin(xx / 47) + 14 * np.cos(yy / 33),
            143 + 19 * np.cos(xx / 71) + 15 * np.sin(yy / 29),
            113 + 18 * np.sin(xx / 53 + yy / 59),
        ], axis=2)
        texture = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.8)
        base += texture[:, :, None] * 11
        for _ in range(110):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            rw, rh = int(rng.integers(6, 56)), int(rng.integers(5, 34))
            color = tuple(float(v) for v in rng.integers(55, 205, 3))
            cv2.rectangle(base, (x, y), (x + rw, y + rh), color, -1)
            cv2.rectangle(base, (x, y), (x + rw, y + rh), (59, 65, 52), 1)
        for y in range(self._pad + self.height // 2, h, 21):
            cv2.line(base, (0, y), (w - 1, y - 7), (90, 102, 78), 1)
        return np.clip(base, 0, 255).astype(np.float32)

    def _make_sprite(self, kind, pose):
        size, ss = 128, 3
        color = np.zeros((size * ss, size * ss, 3), np.uint8)
        alpha = np.zeros((size * ss, size * ss), np.uint8)
        ink = (28, 28, 36)

        def polygon(points, fill):
            points = (np.asarray(points) * ss).astype(np.int32)
            cv2.fillPoly(color, [points], fill)
            cv2.polylines(color, [points], True, ink, 2 * ss)
            cv2.fillPoly(alpha, [points], 255)
            cv2.polylines(alpha, [points], True, 255, 2 * ss)

        def ellipse(center, axes, fill, angle=0):
            center, axes = tuple(int(v * ss) for v in center), tuple(int(v * ss) for v in axes)
            cv2.ellipse(color, center, axes, angle, 0, 360, fill, -1)
            cv2.ellipse(color, center, axes, angle, 0, 360, ink, 2 * ss)
            cv2.ellipse(alpha, center, axes, angle, 0, 360, 255, -1)
            cv2.ellipse(alpha, center, axes, angle, 0, 360, 255, 2 * ss)

        def line(points, fill, width):
            points = (np.asarray(points) * ss).astype(np.int32)
            cv2.polylines(color, [points], False, ink, (width + 2) * ss)
            cv2.polylines(color, [points], False, fill, width * ss)
            cv2.polylines(alpha, [points], False, 255, (width + 2) * ss)

        swing = (-12, 8, 16, -5)[pose]
        if kind == "world":
            skin, cloth = (148, 194, 230), (179, 102, 56)
            line([(52, 83), (47 + swing // 3, 104), (38 + swing, 117)], (73, 65, 58), 5)
            line([(71, 83), (77 - swing // 3, 104), (83 - swing, 117)], (73, 65, 58), 5)
            line([(47, 50), (29, 65 + swing // 2), (18 + swing // 2, 50 + swing)], skin, 4)
            line([(76, 51), (91, 60 - swing), (108, 40 - swing)], skin, 4)
            line([(105, 19 - swing), (109, 96 - swing)], (190, 209, 224), 1)
            polygon([(49, 45), (74, 45), (81, 83), (43, 83)], cloth)
            polygon([(49, 52), (68, 61), (75, 82), (45, 82)], (141, 79, 46))
            ellipse((62, 28), (17, 20), skin)
            polygon([(45, 26), (46, 10), (59, 6), (78, 12), (79, 24), (68, 16), (60, 28), (56, 18)], (49, 58, 68))
            for ex in (56, 69):
                cv2.line(color, (ex * ss, (29 + pose % 2) * ss),
                         ((ex + 2) * ss, 31 * ss), ink, ss)
            cv2.line(color, (59 * ss, 39 * ss), ((65 + pose % 2) * ss, (38 + pose % 2) * ss), ink, ss)
        else:
            skin, cloth = (140, 168, 119), (91, 72, 176)
            line([(49, 85), (41 + swing // 3, 108), (35 + swing // 2, 115)], skin, 5)
            line([(73, 85), (80 - swing // 4, 111), (91 - swing // 2, 116)], skin, 5)
            line([(44, 55), (27, 47 - swing // 2), (19, 26 + swing)], skin, 3)
            line([(79, 54), (95, 58 + swing // 2), (112, 40 + swing)], skin, 3)
            polygon([(48, 44), (76, 44), (85, 85), (41, 85)], cloth)
            ellipse((62, 29), (23, 19), skin)
            polygon([(42, 19), (32 - pose, 3), (53, 13)], skin)
            polygon([(72, 13), (92 + pose, 5), (83, 27)], skin)
            for ex in (52, 69):
                ellipse((ex, 27), (4, 5 if pose % 2 == 0 else 2), (223, 226, 215))
            cv2.line(color, (55 * ss, 39 * ss), (70 * ss, (38 + pose % 3) * ss), ink, ss)
            polygon([(57, 38), (60, 43), (63, 38)], (229, 234, 233))
        a = cv2.resize(alpha.astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_AREA)
        premultiplied = cv2.resize(color.astype(np.float32) * (alpha[:, :, None] / 255.0),
                                   (size, size), interpolation=cv2.INTER_AREA)
        return premultiplied, a

    def _layer(self, kind, time, drawing_time):
        cadence = 2 if kind == "world" else 3
        drawing = int(math.floor((drawing_time + 1e-9) / cadence))
        premultiplied, alpha = self._sprites[kind, drawing % 4]
        scale = self.height / 192.0 * (0.83 if kind == "world" else 0.89)
        cx = self.width * (0.43 if kind == "world" else 0.69)
        cy = self.height * (0.65 if kind == "world" else 0.67)
        if kind == "screen":
            cx -= 0.7 * drawing * self.width / 320.0
        placement = np.array([[scale, 0, cx - 64 * scale],
                              [0, scale, cy - 64 * scale], [0, 0, 1]], dtype=np.float64)
        if kind == "world":
            placement = _homogeneous(self.camera_matrix(time)) @ placement
        args = dict(M=placement[:2], dsize=(self.width, self.height), flags=cv2.INTER_LINEAR)
        pixels = cv2.warpAffine(premultiplied, **args)
        a = cv2.warpAffine(alpha, **args)
        return pixels, a

    def _composite(self, time, drawing_time):
        matrix = self.camera_matrix(time).copy()
        matrix[:, 2] -= matrix[:, :2] @ np.array([self._pad, self._pad])
        background = cv2.warpAffine(self._painting, matrix, (self.width, self.height),
                                    flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        world_color, world = self._layer("world", time, drawing_time)
        screen_color, screen = self._layer("screen", time, drawing_time)
        composite = background * (1 - world[:, :, None]) + world_color
        composite = composite * (1 - screen[:, :, None]) + screen_color
        return composite, background, world, screen

    def _add_noise(self, image, index):
        rng = np.random.default_rng(self.config.seed + 10007 * (index + 1))
        noisy = _levels(image)
        if self.config.noise_sigma:
            luma = rng.normal(0, self.config.noise_sigma, noisy.shape[:2])
            chroma = rng.normal(0, self.config.noise_sigma * 0.18, noisy.shape)
            noisy += luma[:, :, None] + chroma
        if self.config.jpeg_quality is not None:
            ok, encoded = cv2.imencode(".jpg", np.clip(np.rint(noisy), 0, 255).astype(np.uint8),
                                       [cv2.IMWRITE_JPEG_QUALITY, self.config.jpeg_quality])
            if not ok:
                raise IOError("could not encode fixture compression noise")
            noisy = cv2.imdecode(encoded, cv2.IMREAD_COLOR).astype(np.float32)
        return _u16(noisy)


def render_baseline(fixture, times=None, mode="hold"):
    """Return uint16 BGR outputs from hold, crossfade, or ordinary Farneback flow.

    The flow baseline uses bidirectional displacement warps and linear blending,
    without a layered model or occlusion correction. It is a sanity comparison,
    not a claim about the best contemporary learned interpolator.
    """
    if mode not in ("hold", "crossfade", "flow"):
        raise ValueError("unknown baseline")
    times = fixture.output_times if times is None else times
    result, flows = [], {}
    yy, xx = np.mgrid[:fixture.height, :fixture.width].astype(np.float32)
    for value in times:
        t = fixture._time(value)
        i = int(math.floor(t + 1e-9))
        j = min(i + 1, fixture.config.nframes - 1)
        phase = t - i
        if phase < 1e-8 or mode == "hold":
            result.append(fixture.source_frames[i].copy())
            continue
        left, right = _levels(fixture.source_frames[i]), _levels(fixture.source_frames[j])
        if mode == "flow":
            if i not in flows:
                a = cv2.cvtColor(left.astype(np.uint8), cv2.COLOR_BGR2GRAY)
                b = cv2.cvtColor(right.astype(np.uint8), cv2.COLOR_BGR2GRAY)
                options = dict(pyr_scale=0.5, levels=4, winsize=19, iterations=4,
                               poly_n=7, poly_sigma=1.5, flags=0)
                flows[i] = (cv2.calcOpticalFlowFarneback(a, b, None, **options),
                            cv2.calcOpticalFlowFarneback(b, a, None, **options))
            fwd, back = flows[i]
            left = cv2.remap(left, xx - phase * fwd[:, :, 0], yy - phase * fwd[:, :, 1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            right = cv2.remap(right, xx - (1 - phase) * back[:, :, 0],
                              yy - (1 - phase) * back[:, :, 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
        result.append(_u16((1 - phase) * left + phase * right))
    return np.stack(result)


def evaluate_outputs(fixture, frames, times=None, source_outputs=None):
    """Measure interpolation errors against geometry independent of the method.

    ``frames`` may be uint16 BGR or 8-bit-scale float32 BGR. Color MAEs are in
    8-bit levels and PSNR uses peak 255. Fractional-time metrics omit exact input
    times; source reconstruction compares to noisy inputs, not clean truth.
    ``source_outputs`` optionally supplies all reconstructed input instants.
    No threshold here declares success: regional errors remain visible beside
    repeated-frame and flow controls. Empty evaluation regions return None.
    """
    times = fixture.output_times if times is None else np.asarray(times, dtype=np.float64)
    frames = np.asarray(frames)
    if frames.shape != (len(times), fixture.height, fixture.width, 3):
        raise ValueError("output frame shape does not match times and fixture")
    if not np.isfinite(frames).all():
        raise ValueError("output contains nonfinite pixels")
    if frames.min() < 0 or frames.max() > (65535 if frames.dtype == np.uint16 else 255):
        raise ValueError("output pixels are outside their declared numeric range")
    areas = {key: [0.0, 0] for key in (
        "all", "background", "foreground", "boundary", "pose_change",
        "world_foreground", "screen_foreground", "observed_background")}
    squared_error, nvalues, source_max, source_sum, source_count = 0.0, 0, 0.0, 0.0, 0
    unknown_count, background_count = 0, 0
    valid = np.ones((fixture.height, fixture.width), bool)
    valid[:4] = valid[-4:] = False
    valid[:, :4] = valid[:, -4:] = False
    for frame, value in zip(frames, times):
        t = fixture._time(value)
        levels = _levels(frame)
        if abs(t - round(t)) < 1e-8:
            error = np.abs(levels - _levels(fixture.source_frames[int(round(t))]))
            source_max = max(source_max, float(error.max()))
            source_sum += float(error.sum(dtype=np.float64))
            source_count += error.size
            continue
        truth = fixture.render(t)
        difference = levels - _levels(truth.image)
        error = np.abs(difference).mean(axis=2)
        observed = fixture.observable_background_mask(t)
        masks = {
            "all": valid, "background": truth.background_mask,
            "foreground": truth.foreground_mask, "boundary": truth.boundary_mask,
            "pose_change": truth.pose_change_mask,
            "world_foreground": (truth.world_alpha > 0.999) & (truth.screen_alpha < 0.001),
            "screen_foreground": truth.screen_alpha > 0.999,
            "observed_background": truth.background_mask & observed,
        }
        for name, mask in masks.items():
            mask = mask & valid
            areas[name][0] += float(error[mask].sum(dtype=np.float64))
            areas[name][1] += int(mask.sum())
        squared_error += float(np.square(difference[valid]).sum(dtype=np.float64))
        nvalues += difference[valid].size
        bg = truth.background_mask & valid
        unknown_count += int((bg & ~observed).sum())
        background_count += int(bg.sum())
    if source_outputs is not None:
        source_outputs = np.asarray(source_outputs)
        if source_outputs.shape != fixture.source_frames.shape:
            raise ValueError("source_outputs must reconstruct every source frame")
        if not np.isfinite(source_outputs).all():
            raise ValueError("source_outputs contains nonfinite pixels")
        peak = 65535 if source_outputs.dtype == np.uint16 else 255
        if source_outputs.min() < 0 or source_outputs.max() > peak:
            raise ValueError("source_outputs pixels are outside their declared numeric range")
        error = np.abs(_levels(source_outputs) - _levels(fixture.source_frames))
        source_max = float(error.max())
        source_sum = float(error.sum(dtype=np.float64))
        source_count = error.size
    result = {name + "_mae": total / count if count else None
              for name, (total, count) in areas.items()}
    result["psnr_db"] = (min(99.0, 10 * math.log10(255 ** 2 / max(squared_error / nvalues, 1e-12)))
                          if nvalues else None)
    result["source_reconstruction_mae"] = source_sum / source_count if source_count else None
    result["source_reconstruction_max"] = source_max if source_count else None
    result["unobserved_background_fraction"] = unknown_count / background_count if background_count else None
    result["fractional_frames"] = int(sum(abs(float(t) - round(float(t))) >= 1e-8 for t in times))
    result["region_pixels"] = {name: count for name, (_, count) in areas.items()}
    return result


def save_contact_sheet(path, fixture, variants, times=None):
    """Save a labeled BGR contact sheet, with one row per complete output variant.

    Variants map names to stacks corresponding to ``times``. Four evenly spaced
    fractional-time examples include both unchanged and changing drawing pairs.
    """
    times = fixture.output_times if times is None else np.asarray(times)
    candidates = np.flatnonzero(np.abs(times - np.rint(times)) > 1e-8)
    if not len(candidates):
        candidates = np.arange(len(times))
    indices = candidates[np.linspace(0, len(candidates) - 1, min(4, len(candidates))).astype(int)]
    cell_h, cell_w = fixture.height + 26, fixture.width
    sheet = np.full((len(variants) * cell_h, len(indices) * cell_w, 3), 24, np.uint8)
    for row, (name, frames) in enumerate(variants.items()):
        for col, index in enumerate(indices):
            top, left = row * cell_h, col * cell_w
            sheet[top + 26:top + cell_h, left:left + cell_w] = np.clip(_levels(frames[index]), 0, 255).astype(np.uint8)
            cv2.putText(sheet, "%s  t=%.2f" % (name, times[index]), (left + 6, top + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 225, 225), 1, cv2.LINE_AA)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), sheet):
        raise IOError("cannot write contact sheet")


def main():
    """Write inspectable fixtures and independently measured baseline scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--camera", choices=("translation", "similarity"), default="translation")
    parser.add_argument("--frames", type=int, default=18)
    parser.add_argument("--noise", type=float, default=1.2)
    parser.add_argument("--jpeg-quality", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--no-flow", action="store_true")
    args = parser.parse_args()
    fixture = LayeredFixture(FixtureConfig(nframes=args.frames, camera=args.camera,
                                          noise_sigma=args.noise, jpeg_quality=args.jpeg_quality,
                                          seed=args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(fixture.source_frames):
        save16(str(args.out / "source" / ("f%05d.png" % i)), frame)
    times = fixture.output_times
    truth = fixture.ground_truth()
    variants = {"truth": truth}
    scores = {}
    for mode in (("hold", "crossfade") if args.no_flow else ("hold", "crossfade", "flow")):
        variants[mode] = render_baseline(fixture, mode=mode)
        scores[mode] = evaluate_outputs(fixture, variants[mode])
    frames = [fixture.render(t) for t in times]
    np.savez_compressed(args.out / "fixture.npz", source=fixture.source_frames, truth=truth,
                        source_times=fixture.source_times, output_times=times,
                        foreground_alpha=np.stack([f.foreground_alpha for f in frames]),
                        world_alpha=np.stack([f.world_alpha for f in frames]),
                        screen_alpha=np.stack([f.screen_alpha for f in frames]),
                        boundary_mask=np.stack([f.boundary_mask for f in frames]),
                        pose_change_mask=np.stack([f.pose_change_mask for f in frames]),
                        camera=np.stack([fixture.camera_matrix(t) for t in times]))
    save_contact_sheet(args.out / "contact-sheet.jpg", fixture, variants)
    report = {"config": asdict(fixture.config), "units": "MAE in 8-bit BGR levels",
              "source_timing": "input frames at integers; redraws apply at their exact timestamp",
              "scores": scores}
    (args.out / "scores.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
