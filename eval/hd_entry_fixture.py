"""Offscreen-entry variant of the frozen HD drawing scene.

Ordinary RGB recovery observations retain the original fixture contract. The
separate source-layer crop API is a clean, supplied-RGBA renderer control, not
an inverse recovery result and never input evidence for a noisy RGB fit.
"""
from dataclasses import dataclass

import numpy as np

from cadence.inverse_drawing import InverseDrawing
from eval.hd_drawing_fixture import HDDrawingCase, _readonly, make_hd_drawing_case


SOURCE_LAYER_PROVENANCE = 'supplied visible source-layer RGBA, not recovered from RGB'


@dataclass(frozen=True)
class HDEntryCase(HDDrawingCase):
    """The original artwork and exposure clock, entering from offscreen left."""

    @property
    def name(self):
        return 'native_hd_integer_entry_noise' if self.noise_sigma else 'native_hd_integer_entry_clean'

    def source_local_to_screen(self, source_id):
        """Start at x=-canonical width, preserving the original integer speed/y."""
        matrix = super().source_local_to_screen(source_id)
        step = max(1, round(self.screen_shape[1] * 22 / 1920))
        matrix[0, 2] = -self.local_shape[1] + int(source_id) * step
        return matrix

    def source_layer_crop(self, source_id):
        """Return only clean source-visible, unoccluded canonical RGBA samples.

        Output arrays retain the full canonical canvas so they share a stable
        coordinate system. Zero values outside ``supported`` are placeholders,
        not assertions of transparency. Visible transparent samples are known
        because this API supplies RGBA explicitly. The declared region outside
        the canonical canvas is transparent, hence ``outside_known=True``.

        No inverse solve or rank assessment is performed. ``information_ratio``
        is zero/not applicable, while ``observation_count`` is exactly zero or
        one and records geometric coverage only. Numerical recovery renderers
        must not treat this control as a converged full-rank inverse result.
        """
        source_id = self._source_id(source_id)
        if self.noise_sigma != 0:
            raise ValueError('source-layer RGBA crops require noise_sigma == 0; noisy RGB recovery is separate')
        matrix = self.source_local_to_screen(source_id)
        tx, ty = matrix[:2, 2].astype(int)
        h, w = self.local_shape
        sh, sw = self.screen_shape
        x0, y0, x1, y1 = max(0, tx), max(0, ty), min(sw, tx + w), min(sh, ty + h)
        supported = np.zeros(self.local_shape, bool)
        viewport_pixels, canonical_bounds = 0, None
        if x1 > x0 and y1 > y0:
            context = self.truth.layers_at(source_id / self.source_fps)
            local = np.s_[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
            supported[local] = context.occluder_alpha[y0:y1, x0:x1] == 0
            viewport_pixels = (x1 - x0) * (y1 - y0)
            canonical_bounds = [int(x0 - tx), int(y0 - ty), int(x1 - tx), int(y1 - ty)]
        identity = self.drawing_id_at_source(source_id)
        premultiplied = np.zeros((*self.local_shape, 3), np.float32)
        alpha = np.zeros(self.local_shape, np.float32)
        if supported.any():
            premultiplied[supported] = self.truth.premultiplied[identity][supported]
            alpha[supported] = self.truth.alpha[identity][supported]
        count = supported.astype(np.uint16)
        information = np.zeros(self.local_shape, np.float32)
        known_pixels = int(supported.sum())
        report = dict(
            drawing_id=identity, source_ids=[source_id], source_id=source_id,
            source_time=source_id / self.source_fps, shape=list(self.local_shape),
            screen_shape=list(self.screen_shape), local_to_screen=matrix.tolist(),
            provenance=SOURCE_LAYER_PROVENANCE,
            input_role='clean renderer-component control only; not inverse-fit observations',
            support_semantics='single-source viewport AND unoccluded geometric coverage of supplied RGBA',
            information_ratio_semantics='not applicable; no color/alpha inverse observability assessment',
            outside_known_semantics='supplied finite canonical canvas, transparent outside its bounds',
            unknown_semantics='zero placeholders inside unsupported canonical texels; never oracle-filled',
            canonical_viewport_bounds_xyxy=canonical_bounds,
            viewport_pixels=int(viewport_pixels), supported_pixels=known_pixels,
            offscreen_pixels=int(h * w - viewport_pixels),
            front_occluded_pixels=int(viewport_pixels - known_pixels),
            unsupported_pixels=int(h * w - known_pixels),
            supplied_nonzero_alpha_pixels=int(np.count_nonzero(alpha)),
            noise_policy='clean supplied layer only; noise_sigma must be zero',
            solver=dict(method='not run; RGBA supplied as a renderer control',
                        status='not_run', converged=False, iterations=0),
            global_observability=dict(status='not_assessed_supplied_rgba',
                                      scope='geometric coverage only; not an RGB inverse system'))
        return InverseDrawing(identity, _readonly(premultiplied), _readonly(alpha),
                              _readonly(supported), _readonly(count), _readonly(information),
                              True, report)


def make_hd_entry_case(*, noise_sigma=0., screen_shape=(1080, 1920), local_shape=None):
    """Create a lazy entrance case with the original HD factory arguments."""
    original = make_hd_drawing_case(noise_sigma=noise_sigma, screen_shape=screen_shape,
                                    local_shape=local_shape)
    return HDEntryCase(original.noise_sigma, original.screen_shape, original.local_shape)
