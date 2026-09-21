"""Fill unknown grain pixels from observed same-context means, and nothing else.

The estimator is `ObservedContextMeans.compose_pair`, used unchanged: both
sides are observed means, `Q + (I_held - H)`, with one float64 residual and a
single clip and cast. This module does not compute an estimate of its own. It
decides WHERE that estimate may be written, and it records why every other
pixel was refused.

Four refusals are structural rather than tuned, and none of them is a
threshold:

- A pixel already supported by the accepted result is never overwritten, so
  every accepted pixel and every original anchor survives untouched.
- Both sides must be available. There is no one-sided fill: a mean on the
  query side paired with anything other than a mean on the held side is
  refused, not substituted.
- The pixel's context group must appear in the frozen admitted set. Admission
  is supplied by the caller, decided earlier, and never derived here.
- Anything occluded, censored or outside the eligible mask stays unknown.

Every refusal keeps its own mask, so the ineligible population is explicit and
countable rather than implied by subtraction.

Public surface:
- group_keys(query, held): the per-pixel context key, the same one the
  moving-context population is grouped by.
- admitted_mask(query, held, admitted): where that key is in the frozen set.
- overlay_frame(means, original, background, translation, ...): the filled
  image, the new support, and the refusal masks.
"""
from dataclasses import dataclass

import numpy as np


REFUSALS = ('already_supported', 'occluded', 'query_unavailable', 'held_unavailable',
    'not_admitted')


@dataclass(frozen=True, slots=True)
class OverlayFrame:
    """One frame's fill decision. `image` is meaningful only inside `filled`."""
    image: np.ndarray
    filled: np.ndarray
    support: np.ndarray
    original_preserved: np.ndarray
    refusals: dict
    keys: dict

    @property
    def counts(self):
        return dict(filled=int(self.filled.sum()),
            **{name: int(mask.sum()) for name, mask in self.refusals.items()})


def group_keys(query, held):
    """Per-pixel context key: (query bits, held bits, query exterior, held exterior).

    The bits are zeroed on an exterior side because an exterior mean is the
    exact background and needs no originals, which is how the moving-context
    population forms the same key.
    """
    return np.stack((
        np.where(query.exterior, np.uint64(0), query.source_bits),
        np.where(held.exterior, np.uint64(0), held.source_bits),
        query.exterior.astype(np.uint64), held.exterior.astype(np.uint64)), axis=-1)


def admitted_mask(query, held, admitted, *, within=None):
    """Where the pixel's context key appears in the frozen admitted set.

    Only keys inside `within` are looked up, because collapsing two million
    pixels is wasted on a frame whose eligible region is small, and because a
    pixel that was never a candidate must not be able to enter the set.
    """
    keys = group_keys(query, held)
    result = np.zeros(keys.shape[:2], bool)
    region = np.ones(result.shape, bool) if within is None else within
    if not region.any() or not admitted:
        return result
    selected = keys[region]
    unique, inverse = np.unique(selected, axis=0, return_inverse=True)
    hits = np.array([(int(row[0]), int(row[1]), bool(row[2]), bool(row[3])) in admitted
        for row in unique], bool)
    result[region] = hits[inverse]
    return result


def overlay_frame(means, original, background, translation, *, unoccluded, supported, admitted,
                  eligible=None):
    """Compose one frame and decide where the composition may be written.

    `supported` is the accepted result's support mask, which is protected
    rather than consulted: a pixel already known keeps its accepted value.
    `admitted` is the frozen set of context keys. `eligible` narrows the
    candidate region further when the caller has its own restriction.
    """
    supported = np.asarray(supported)
    unoccluded = np.asarray(unoccluded)
    if supported.dtype != bool or supported.shape != means.screen_shape:
        raise ValueError('boolean accepted support of the screen shape required')
    if unoccluded.dtype != bool or unoccluded.shape != means.screen_shape:
        raise ValueError('boolean visibility of the screen shape required')
    if eligible is not None:
        eligible = np.asarray(eligible)
        if eligible.dtype != bool or eligible.shape != means.screen_shape:
            raise ValueError('boolean eligibility of the screen shape required')

    pair = means.compose_pair(original, background, translation, unoccluded=unoccluded)
    query, held = pair.query, pair.held

    candidate = ~supported & unoccluded
    if eligible is not None:
        candidate &= eligible
    admitted_here = admitted_mask(query, held, admitted, within=candidate)
    filled = candidate & pair.available & admitted_here

    # Refusals are recorded as disjoint reasons in a fixed order, so the
    # counts partition everything that was not filled rather than overlapping.
    refusals, remaining = {}, ~filled
    refusals['already_supported'] = remaining & supported
    remaining = remaining & ~refusals['already_supported']
    refusals['occluded'] = remaining & ~unoccluded
    remaining = remaining & ~refusals['occluded']
    if eligible is not None:
        refusals['ineligible'] = remaining & ~eligible
        remaining = remaining & ~refusals['ineligible']
    refusals['query_unavailable'] = remaining & ~query.available
    remaining = remaining & ~refusals['query_unavailable']
    refusals['held_unavailable'] = remaining & ~held.available
    remaining = remaining & ~refusals['held_unavailable']
    refusals['not_admitted'] = remaining

    image = np.zeros((*means.screen_shape, 3), np.float32)
    image[filled] = pair.image[filled]
    return OverlayFrame(image=image, filled=filled, support=supported | filled,
        original_preserved=pair.original_preserved & filled, refusals=refusals,
        keys=dict(query_bits=query.source_bits, held_bits=held.source_bits,
            query_exterior=query.exterior, held_exterior=held.exterior))


def filled_key_masses(frame):
    """Occurrence mass per context key actually filled, for the candidate record."""
    if not frame.filled.any():
        return {}
    keys = np.stack((
        np.where(frame.keys['query_exterior'], np.uint64(0), frame.keys['query_bits']),
        np.where(frame.keys['held_exterior'], np.uint64(0), frame.keys['held_bits']),
        frame.keys['query_exterior'].astype(np.uint64),
        frame.keys['held_exterior'].astype(np.uint64)), axis=-1)[frame.filled]
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    return {(int(row[0]), int(row[1]), bool(row[2]), bool(row[3])): int(count)
        for row, count in zip(unique, counts)}
