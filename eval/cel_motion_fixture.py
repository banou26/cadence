"""Independent truth separating held cel artwork from continuous layer placement.

The oracle uses known local sprites and direct OpenCV resampling/compositing.
It never imports Cadence motion tracks or renderers. These supplied layers are
not a claim about extracting clean cels, mattes, or trajectories from footage.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from eval.layered_fixture import FixtureConfig, LayeredFixture


@dataclass(frozen=True)
class CelMotionConfig:
    """Repeatable two-character scene dimensions, rates, and optional similarity motion."""

    width: int = 512
    height: int = 288
    nframes: int = 49
    source_fps: float = 24.
    output_fps: float = 60.
    similarity: bool = False
    seed: int = 902


@dataclass
class CelMotionTruth:
    """Clean BGR pixels and independent visibility/timing masks at one continuous time."""

    image: np.ndarray
    background: np.ndarray
    layer_alpha: dict
    visible_alpha: dict
    background_mask: np.ndarray
    boundary_mask: np.ndarray
    redraw_mask: np.ndarray
    drawings: dict


class CelMotionFixture:
    """Two independently translating cels whose artwork changes on twos and threes.

    Both placements move inside an unchanged drawing exposure, including integer
    source times that repeat the same artwork. The rear cel is WORLD-relative;
    the front cel is SCREEN-relative. They cross with fixed explicit depth.
    Sparse geometry keyframes are independent of exposure start times.
    """

    def __init__(self, config=None):
        self.config = config or CelMotionConfig()
        c = self.config
        if c.width < 256 or c.height < 160 or c.nframes < 13:
            raise ValueError('fixture needs at least 256x160 pixels and thirteen source frames')
        if not all(math.isfinite(v) and v > 0 for v in (c.source_fps, c.output_fps)):
            raise ValueError('positive finite source/output rates are required')
        self.width, self.height = c.width, c.height
        self.source_times = np.arange(c.nframes, dtype=np.float64)
        count = int(math.floor((c.nframes - 1) * c.output_fps / c.source_fps)) + 1
        self.output_times = np.arange(count, dtype=np.float64) * c.source_fps / c.output_fps
        assets = LayeredFixture(FixtureConfig(nframes=2, noise_sigma=0))
        self.sprites = {name: [assets.sprite_asset(kind, pose) for pose in range(4)]
                        for name, kind in (('rear', 'world'), ('front', 'screen'))}
        self.cadences = dict(rear=2, front=3)
        self.spaces = dict(rear='world', front='screen')
        self.depth_order = ('rear', 'front')
        self.exposure_times = {name: np.arange(0, c.nframes, step, dtype=np.float64)
                               for name, step in self.cadences.items()}
        self.pose_times = np.array([0., (c.nframes - 1) * .375, c.nframes - 1.])
        scale = c.height / 288
        initial_scale = 1.1 * scale
        self.pose_parameters = {
            'rear': np.array([[.10 * c.width, .35 * c.height, 0, initial_scale],
                              [.37 * c.width, .31 * c.height, -.07, initial_scale * 1.05],
                              [.72 * c.width, .34 * c.height, .08, initial_scale * .95]]),
            'front': np.array([[.69 * c.width, .39 * c.height, 0, initial_scale],
                               [.47 * c.width, .35 * c.height, .08, initial_scale * .96],
                               [.09 * c.width, .38 * c.height, -.06, initial_scale * 1.04]])}
        if not c.similarity:
            for parameters in self.pose_parameters.values():
                parameters[:, 2] = 0
                parameters[:, 3] = initial_scale
        self.pad = max(c.width, c.height)
        self.painting = self._background_asset()
        self.source_frames = np.stack([self.render(t).image for t in self.source_times])

    def _time(self, time):
        value = float(time)
        if not math.isfinite(value) or not 0 <= value <= self.config.nframes - 1:
            raise ValueError('time lies outside the known scene')
        return value

    def camera_matrix(self, time):
        """Direct analytic world-to-screen camera translation, independent of cel placement."""
        t = self._time(time)
        matrix = np.eye(3)
        matrix[:2, 2] = [-1.5 * t * self.width / 320, .15 * t * self.height / 192]
        return matrix

    def placement(self, name, time):
        """Evaluate sparse analytic translation, angle, and log-scale parameters."""
        t = self._time(time)
        parameters = self.pose_parameters[name]
        tx = np.interp(t, self.pose_times, parameters[:, 0])
        ty = np.interp(t, self.pose_times, parameters[:, 1])
        angle = np.interp(t, self.pose_times, parameters[:, 2])
        scale = math.exp(np.interp(t, self.pose_times, np.log(parameters[:, 3])))
        cosine, sine = scale * math.cos(angle), scale * math.sin(angle)
        return np.array([[cosine, -sine, tx], [sine, cosine, ty], [0, 0, 1]], np.float64)

    def drawing_index(self, name, time):
        """Select an exposure with a half-open interval, without blending drawings."""
        t = self._time(time)
        return int(np.searchsorted(self.exposure_times[name], t, side='right') - 1) % 4

    def _background_asset(self):
        rng = np.random.default_rng(self.config.seed)
        h, w = self.height + 2 * self.pad, self.width + 2 * self.pad
        y, x = np.mgrid[:h, :w].astype(np.float32)
        painting = np.stack([116 + 18 * np.sin(x / 47) + 12 * np.cos(y / 37),
                             139 + 13 * np.cos(x / 61) + 19 * np.sin(y / 43),
                             147 + 16 * np.sin(x / 53 + y / 39)], axis=2)
        texture = cv2.GaussianBlur(rng.normal(0, 3, (h, w)).astype(np.float32), (0, 0), .8)
        painting += texture[..., None]
        for column in range(0, w, 38):
            cv2.line(painting, (column, 0), (column + 26, h - 1), (79, 99, 103), 2)
        for row in range(0, h, 33):
            cv2.line(painting, (0, row), (w - 1, row + 18), (96, 116, 125), 2)
        return np.clip(painting, 0, 255).astype(np.float32)

    def _warped_layer(self, name, time, *, placement_time=None, drawing_time=None, blend=0.):
        pose_time = time if placement_time is None else placement_time
        artwork_time = time if drawing_time is None else drawing_time
        index = self.drawing_index(name, artwork_time)
        pixels, alpha = self.sprites[name][index]
        if blend:
            later_index = self.drawing_index(name, min(math.floor(time) + 1, self.config.nframes - 1))
            next_pixels, next_alpha = self.sprites[name][later_index]
            pixels = (1 - blend) * pixels + blend * next_pixels
            alpha = (1 - blend) * alpha + blend * next_alpha
        matrix = self.placement(name, pose_time)
        if self.spaces[name] == 'world':
            matrix = self.camera_matrix(time) @ matrix
        options = dict(M=matrix[:2], dsize=(self.width, self.height), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.warpAffine(pixels, **options), cv2.warpAffine(alpha, **options)

    def composite(self, time, *, mode='truth', reverse_depth=False):
        """Render truth or intentionally wrong held-placement/drawing-blend controls.

        The old-held-placement control still interpolates the camera, isolating
        the lost independent cel motion. The drawing-blend control has correct
        geometry, isolating invented artwork in the interval before a redraw.
        """
        t = self._time(time)
        if mode not in ('truth', 'held-placement', 'drawing-blend', 'next-drawing'):
            raise ValueError('unknown fixture compositor control')
        shift = np.eye(3)
        shift[:2, 2] = -self.pad
        matrix = self.camera_matrix(t) @ shift
        background = cv2.warpAffine(self.painting, matrix[:2], (self.width, self.height),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        image, alphas = background.copy(), {}
        order = self.depth_order[::-1] if reverse_depth else self.depth_order
        for name in order:
            pixels, alpha = self._warped_layer(
                name, t, placement_time=math.floor(t) if mode == 'held-placement' else None,
                drawing_time=min(math.floor(t) + 1, self.config.nframes - 1)
                if mode == 'next-drawing' else None,
                blend=t - math.floor(t) if mode == 'drawing-blend' else 0.)
            image = pixels + image * (1 - alpha[..., None])
            alphas[name] = alpha
        return image, background, alphas

    def render(self, time):
        """Return independent clean float32 truth and visible-layer evaluation masks."""
        t = self._time(time)
        image, background, alphas = self.composite(t)
        visible = dict(front=alphas['front'], rear=alphas['rear'] * (1 - alphas['front']))
        union = 1 - (1 - alphas['front']) * (1 - alphas['rear'])
        kernel = np.ones((5, 5), np.uint8)
        background_mask = ~cv2.dilate((union > .001).astype(np.uint8), kernel).astype(bool)
        boundary = np.zeros((self.height, self.width), np.uint8)
        for alpha in visible.values():
            boundary |= cv2.morphologyEx((alpha > .01).astype(np.uint8), cv2.MORPH_GRADIENT, kernel)
        next_drawing = self.composite(t, mode='next-drawing')[0]
        redraw = np.max(np.abs(next_drawing - image), axis=2) > 1
        return CelMotionTruth(image, background, alphas, visible, background_mask,
                              boundary.astype(bool), redraw,
                              {name: self.drawing_index(name, t) for name in self.depth_order})
