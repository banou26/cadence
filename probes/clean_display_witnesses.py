"""Construct exact native counterexamples, never uniqueness certificates.

Every retained hypothesis is a single bounded float32 paint over transparency.
A finite search that finds no pair says nothing about identifiability.
"""
from dataclasses import dataclass

import numpy as np

from probes.clean_display_envelope import _colors, _readonly


ALPHA_STEPS = 1024
COLOR_NEIGHBORS = 2


def native_paint(alpha, color, background):
    """Separate float32 operations, matching one alpha-over paint operation."""
    transmission = np.subtract(np.float32(1), alpha, dtype=np.float32)
    retained_zero = np.multiply(transmission, np.float32(0), dtype=np.float32)
    premultiplied = np.add(np.multiply(alpha, color, dtype=np.float32), retained_zero, dtype=np.float32)
    accumulated_alpha = np.add(alpha, retained_zero, dtype=np.float32)
    beta = np.subtract(np.float32(1), accumulated_alpha, dtype=np.float32)
    transmitted = np.multiply(beta, background, dtype=np.float32)
    return np.add(premultiplied, transmitted, dtype=np.float32)


@dataclass(frozen=True)
class CleanPaintWitnesses:
    background: np.ndarray
    image: np.ndarray
    clean_confirmed: bool
    clean_provenance: str
    alphas: np.ndarray
    colors: np.ndarray

    def __post_init__(self):
        background = np.asarray(self.background)
        if background.ndim != 2 or not 1 <= len(background) <= 64:
            raise ValueError('one to64 complete visible source equations required')
        background = _colors(background, (len(background), 3))
        image = _colors(self.image, background.shape)
        alphas, colors = np.asarray(self.alphas), np.asarray(self.colors)
        if (self.clean_confirmed is not True or not isinstance(self.clean_provenance, str)
                or not self.clean_provenance.strip() or alphas.dtype != np.float32
                or alphas.ndim != 1 or len(alphas) > ALPHA_STEPS+1
                or not np.isfinite(alphas).all() or np.any((alphas < 0) | (alphas > 1))
                or np.any(alphas[1:] <= alphas[:-1])):
            raise ValueError('independent clean provenance and ordered bounded float32 alphas required')
        colors = _colors(colors, (len(alphas), 3))
        for bg, observed in zip(background, image):
            prediction = native_paint(alphas[:, None], colors, bg)
            if not np.all(prediction.view(np.uint32) == observed.view(np.uint32)):
                raise ValueError('every stored paint must reproduce every raw source bit')
        for name in ('background', 'image', 'alphas', 'colors'):
            object.__setattr__(self, name, _readonly(locals()[name]))

    def query(self, background):
        background = _colors(background, (3,))
        raw = native_paint(self.alphas[:, None], self.colors, background)
        display = np.rint(np.clip(raw, 0, 255)).astype(np.uint8)
        pair = None
        if len(display) > 1:
            # Only a witnessed disagreement is conclusive. The pair is a
            # deterministic presentation choice, not a fitted output color.
            widths = np.ptp(display.astype(np.int16), axis=0)
            channel = int(np.argmax(widths))
            if widths[channel] != 0:
                pair = (int(np.argmin(display[:, channel])), int(np.argmax(display[:, channel])))
        return dict(schema='exact_single_paint_source_witnesses_v1',
            clean_provenance=self.clean_provenance, source_contract_verified=False,
            source_count=len(self.background), witnesses=len(self.alphas),
            finite_search_complete=False, coefficients_identified=False,
            native_admission=False, ambiguity_witnessed=pair is not None,
            pair=pair, raw=_readonly(raw), rgb8=_readonly(display))


def find_witnesses(background, image, *, clean_confirmed, clean_provenance):
    """Fixed source-only alpha grid and color-neighbor search, with exact replay.

    It is intentionally incomplete even within single-paint models. It neither
    assumes that observed artwork was one paint nor returns an inferred model.
    """
    background = np.asarray(background)
    if background.ndim != 2 or not 1 <= len(background) <= 64:
        raise ValueError('one to64 complete visible source equations required')
    background = _colors(background, (len(background), 3))
    image = _colors(image, background.shape)
    if (clean_confirmed is not True or not isinstance(clean_provenance, str)
            or not clean_provenance.strip()):
        raise ValueError('explicit independently declared clean observations required')
    alphas = np.arange(1, ALPHA_STEPS+1, dtype=np.float32)/np.float32(ALPHA_STEPS)
    beta = np.subtract(np.float32(1), alphas, dtype=np.float32)
    product = np.multiply(beta[:, None], background[0], dtype=np.float32)
    center = ((image[0].astype(np.float64)-product.astype(np.float64))
        /alphas[:, None].astype(np.float64)).astype(np.float32)
    neighbors = [center]
    lower, upper = center, center
    for _ in range(COLOR_NEIGHBORS):
        lower = np.nextafter(lower, np.float32(-np.inf))
        upper = np.nextafter(upper, np.float32(np.inf))
        neighbors.extend((lower, upper))
    chosen = np.zeros_like(center)
    found = np.zeros(center.shape, bool)
    for color in neighbors:
        valid = np.isfinite(color) & (color >= 0) & (color <= 255)
        for bg, observed in zip(background, image):
            prediction = native_paint(alphas[:, None], color, bg)
            valid &= prediction.view(np.uint32) == observed.view(np.uint32)
        use = valid & ~found
        chosen[use] = color[use]
        found |= valid
    keep = found.all(axis=1)
    alphas, chosen = alphas[keep], chosen[keep]
    transparent = native_paint(np.float32(0), np.zeros(3, np.float32), background)
    if np.array_equal(transparent.view(np.uint32), image.view(np.uint32)):
        alphas = np.r_[np.float32(0), alphas]
        chosen = np.concatenate((np.zeros((1, 3), np.float32), chosen))
    return CleanPaintWitnesses(background, image, clean_confirmed, clean_provenance, alphas, chosen)
