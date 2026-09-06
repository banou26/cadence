"""Equivalent compiled donor-cluster bookkeeping; no model changes.

The seed, growth, duplicate and merge order match the Python reference. Final
foreground colors still use the original NumPy reductions, median and clipping.
Numba runs without fastmath; overlapping color hypotheses are not discarded.
"""
from numba import njit
import numpy as np


@njit(fastmath=False)
def _bounds(colors, lower, upper, mask):
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    lo, hi = np.full(3, -np.inf), np.full(3, np.inf)
    for index in range(len(mask)):
        if mask[index]:
            for channel in range(3):
                low[channel] = min(low[channel], colors[index, channel])
                high[channel] = max(high[channel], colors[index, channel])
                lo[channel] = max(lo[channel], lower[index, channel])
                hi[channel] = min(hi[channel], upper[index, channel])
    return low, high, lo, hi


@njit(fastmath=False)
def _valid(low, high, lower, upper, diameter):
    for channel in range(3):
        if high[channel] - low[channel] > diameter or lower[channel] > upper[channel]:
            return False
    return True


@njit(fastmath=False)
def _member_masks(colors, radii, diameter, minimum):
    n = len(colors)
    lower, upper = colors - radii, colors + radii
    seen, clusters = np.zeros((n, n), np.bool_), np.zeros((n, n), np.bool_)
    cluster_low, cluster_high = np.empty((n, 3)), np.empty((n, 3))
    cluster_lower, cluster_upper = np.empty((n, 3)), np.empty((n, 3))
    seen_count, cluster_count = 0, 0
    for seed in range(n):
        possible = np.ones(n, np.bool_)
        for index in range(n):
            for channel in range(3):
                if (abs(colors[index, channel] - colors[seed, channel]) > diameter
                        or max(lower[index, channel], lower[seed, channel])
                        > min(upper[index, channel], upper[seed, channel])):
                    possible[index] = False
                    break
        if np.sum(possible) < minimum:
            continue
        low, high, lo, hi = _bounds(colors, lower, upper, possible)
        if _valid(low, high, lo, hi, diameter):
            candidate = possible
        else:
            candidate = np.zeros(n, np.bool_)
            candidate[seed] = True
            low, high = colors[seed].copy(), colors[seed].copy()
            lo, hi = lower[seed].copy(), upper[seed].copy()
            for index in range(n):
                if index == seed or not possible[index]:
                    continue
                allowed = True
                for channel in range(3):
                    if (max(high[channel], colors[index, channel]) - min(low[channel], colors[index, channel]) > diameter
                            or max(lo[channel], lower[index, channel]) > min(hi[channel], upper[index, channel])):
                        allowed = False
                        break
                if allowed:
                    candidate[index] = True
                    for channel in range(3):
                        low[channel] = min(low[channel], colors[index, channel])
                        high[channel] = max(high[channel], colors[index, channel])
                        lo[channel] = max(lo[channel], lower[index, channel])
                        hi[channel] = min(hi[channel], upper[index, channel])
        if np.sum(candidate) < minimum:
            continue
        duplicate = False
        for prior in range(seen_count):
            same = True
            for index in range(n):
                if seen[prior, index] != candidate[index]:
                    same = False
                    break
            if same:
                duplicate = True
                break
        if duplicate:
            continue
        seen[seen_count] = candidate
        seen_count += 1
        merged = False
        for prior in range(cluster_count):
            allowed = True
            for channel in range(3):
                if (max(high[channel], cluster_high[prior, channel]) - min(low[channel], cluster_low[prior, channel]) > diameter
                        or max(lo[channel], cluster_lower[prior, channel]) > min(hi[channel], cluster_upper[prior, channel])):
                    allowed = False
                    break
            if allowed:
                clusters[prior] |= candidate
                for channel in range(3):
                    cluster_low[prior, channel] = min(cluster_low[prior, channel], low[channel])
                    cluster_high[prior, channel] = max(cluster_high[prior, channel], high[channel])
                    cluster_lower[prior, channel] = max(cluster_lower[prior, channel], lo[channel])
                    cluster_upper[prior, channel] = min(cluster_upper[prior, channel], hi[channel])
                merged = True
                break
        if not merged:
            clusters[cluster_count] = candidate
            cluster_low[cluster_count], cluster_high[cluster_count] = low, high
            cluster_lower[cluster_count], cluster_upper[cluster_count] = lo, hi
            cluster_count += 1
    return clusters[:cluster_count]


def clusters(indices, colors, radii, settings):
    """Match the frozen helper's ordered memberships and color bytes."""
    if len(indices) < settings.minimum_donors:
        return []
    values, radius = colors[indices], radii[indices]
    lower, upper = (values - radius).max(axis=0), (values + radius).min(axis=0)
    if (np.all(values.max(axis=0) - values.min(axis=0) <= settings.maximum_cluster_diameter)
            and np.all(lower <= upper)):
        memberships = [list(map(int, indices))]
    else:
        masks = _member_masks(values, radius, settings.maximum_cluster_diameter, settings.minimum_donors)
        memberships = [sorted(map(int, indices[mask])) for mask in masks]
    result = []
    for members in memberships:
        value, radius = colors[members], radii[members]
        lower, upper = (value - radius).max(axis=0), (value + radius).min(axis=0)
        result.append(dict(members=members, color=np.clip(np.median(value, axis=0),
            np.maximum(lower, 0), np.minimum(upper, 255))))
    return result


