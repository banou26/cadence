"""Rebuild the context group keys of a moving-context population, independently.

A v3 group is keyed by which originals observed the query texel over exactly
the query background, which observed the held texel over exactly the held
background, and whether either side is certified exterior. Those two bitsets
are the whole key, and the population records a hash of each per output frame,
so a reconstruction can be checked against the pixel field rather than against
a tally that could agree for the wrong reason.

This rebuilds both bitsets from the frozen originals and the supplied query
context alone, through a different code path from the producer's, so an
implementation slip on either side shows up as a hash mismatch.

Exactness matters more than convenience here. Backgrounds are compared as
uint32 views of their float32 storage, which is what the producer does; plain
float equality would call -0.0 and 0.0 the same texel and quietly merge two
contexts that the producer keeps apart.

Public surface:
- context_bitsets(table, background, translation, unoccluded): per screen
  pixel, the set of originals matching that exact background, and whether any
  of them is censored.
- exterior_mask(inside, unoccluded, outside_known): the certified exterior.
- group_rows(query, held, visible): the eligible occurrences collapsed to
  (query bits, held bits, query exterior, held exterior) with their masses.
"""
import numpy as np

from .fable_grain_context import extent


def _uint32(values):
    """Bit pattern of a float32 RGB array, for exact context comparison."""
    values = np.ascontiguousarray(values)
    if values.dtype != np.float32 or values.shape[-1] != 3:
        raise ValueError('float32 RGB required for an exact context comparison')
    return values.view(np.uint32)


def context_bitsets(table, background, translation, *, unoccluded):
    """Which originals observed each screen pixel's texel over this background.

    Bit `source_id` is set where that original was visible at the canonical
    texel now under the screen pixel, the query is unoccluded there, and its
    stored background matches bit for bit.
    """
    background = np.asarray(background)
    unoccluded = np.asarray(unoccluded)
    screen_shape = background.shape[:2]
    if (background.ndim != 3 or background.dtype != np.float32
            or unoccluded.shape != screen_shape or unoccluded.dtype != bool):
        raise ValueError('float32 RGB background and boolean visibility required')
    if not np.isfinite(background).all() or background.min() < 0 or background.max() > 255:
        raise ValueError('bounded background required')
    bits = np.zeros(screen_shape, np.uint64)
    censored = np.zeros(screen_shape, bool)
    pair = extent(translation, table.shape, screen_shape)
    if pair is None:
        return bits, censored
    local, screen = pair
    query = _uint32(background[screen])
    for index, source_id in enumerate(table.source_ids):
        match = (table.visible[index][local] & unoccluded[screen]
            & np.all(_uint32(table.background[index][local]) == query, axis=-1))
        bits[screen] |= match.astype(np.uint64) << np.uint64(int(source_id))
        censored[screen] |= match & table.censored[index][local]
    return bits, censored


def exterior_mask(inside, unoccluded, outside_known):
    """Pixels whose background is certified exactly because nothing covers them."""
    inside, unoccluded = np.asarray(inside), np.asarray(unoccluded)
    if inside.shape != unoccluded.shape or inside.dtype != bool or unoccluded.dtype != bool:
        raise ValueError('two boolean masks of one shape required')
    if not outside_known:
        return np.zeros_like(inside)
    return ~inside & unoccluded


def available(side):
    """A side can supply a mean: certified exterior, or an uncensored context."""
    return side['exterior'] | ((side['bits'] != 0) & ~side['censored'])


def group_rows(query, held, visible):
    """Eligible occurrences collapsed to their key, with masses.

    Returns the key rows, their occurrence counts, and the unknown mask. A key
    is (query bits, held bits, query exterior, held exterior), with the bits
    zeroed on an exterior side because an exterior mean needs no originals.
    """
    unknown = ~(query['known'] & held['known'])
    eligible = unknown & visible & available(query) & available(held)
    pair = np.column_stack((
        np.where(query['exterior'], 0, query['bits'])[eligible],
        np.where(held['exterior'], 0, held['bits'])[eligible],
        query['exterior'][eligible], held['exterior'][eligible])).astype(np.uint64)
    rows, masses = np.unique(pair, axis=0, return_counts=True)
    counts = dict(unknown=int(unknown.sum()), eligible=int(eligible.sum()),
        occluded_unknown=int((unknown & ~visible).sum()),
        query_missing_context=int((unknown & visible & ~query['exterior'] & (query['bits'] == 0)).sum()),
        held_missing_context=int((unknown & visible & ~held['exterior'] & (held['bits'] == 0)).sum()),
        query_censored=int((unknown & visible & ~query['exterior'] & query['censored']).sum()),
        held_censored=int((unknown & visible & ~held['exterior'] & held['censored']).sum()))
    return rows, masses.astype(np.int64), counts, unknown


def key_of(row):
    """One key row as the hashable tuple the reconciliation compares."""
    return (int(row[0]), int(row[1]), bool(row[2]), bool(row[3]))
