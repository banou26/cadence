"""Isolated equivalent clustering experiment; never patches the running fitter.

Compiled loops maintain the same donor seed, greedy growth, deduplication and
first-compatible merge order. Final colors use the reference NumPy reductions,
median and clipping. No model threshold or finite hypothesis pool is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numba
from numba import njit
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.foreground_cohort import ForegroundCohortConfig, _clusters_reference as _clusters
from cadence.foreground_cohort_clustering import clusters as production_clusters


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


def optimized_clusters(indices, colors, radii, settings):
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


def check(indices, colors, radii, settings):
    expected, actual = _clusters(indices, colors, radii, settings), optimized_clusters(indices, colors, radii, settings)
    if len(expected) != len(actual):
        raise AssertionError(f'cluster count changed: {len(expected)} != {len(actual)}')
    for first, second in zip(expected, actual):
        if first['members'] != second['members'] or first['color'].tobytes() != second['color'].tobytes():
            raise AssertionError('ordered membership or NumPy color bytes changed')
    production = production_clusters(indices, colors, radii, settings)
    if len(expected) != len(production):
        raise AssertionError('production cluster count changed')
    for first, second in zip(expected, production):
        if first['members'] != second['members'] or first['color'].tobytes() != second['color'].tobytes():
            raise AssertionError('production membership or color bytes changed')
    return len(actual)


def timing(function, arguments, repetitions=3):
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function(*arguments)
        samples.append(time.perf_counter() - start)
    return dict(minimum=min(samples), median=float(np.median(samples)), samples=samples)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    core = ROOT / 'cadence/foreground_cohort.py'
    core_hash = hashlib.sha256(core.read_bytes()).hexdigest()
    settings = ForegroundCohortConfig()
    overlap = np.array([[100., 100., 100.], [104., 100., 100.], [108., 100., 100.], [112., 100., 100.]])
    start = time.perf_counter()
    check(np.arange(4), overlap, np.full_like(overlap, 4.), settings)
    cold_seconds = time.perf_counter() - start
    rng = np.random.default_rng(827144)
    checks = 1
    for size in range(1, 40):
        for kind in ('scattered', 'overlapping', 'boundary'):
            colors = (rng.uniform(0, 255, (size + 3, 3)) if kind == 'scattered' else
                      100 + rng.normal(0, 4, (size + 3, 3)))
            radii = rng.uniform(.01, 8, colors.shape)
            if kind == 'boundary':
                colors = np.rint(colors / 4) * 4
                radii[:] = 4
                colors[0, 0] = np.nextafter(colors[0, 0], np.inf)
            indices = rng.permutation(size + 3)[:size]
            check(indices, colors, radii, settings)
            checks += 1
    indices = np.arange(289)
    fixtures = dict(uniform=np.full((289, 3), 100.),
        five_colors=np.asarray([[50., 70., 90.], [100., 120., 140.], [150., 170., 180.],
                                [200., 210., 220.], [100., 100., 100.]])[indices % 5] + rng.normal(0, 1, (289, 3)),
        overlapping=100 + rng.normal(0, 4, (289, 3)))
    rows = {}
    for name, colors in fixtures.items():
        arguments = indices, colors, np.full_like(colors, 4.), settings
        clusters = check(*arguments)
        reference, optimized = timing(_clusters, arguments), timing(optimized_clusters, arguments)
        rows[name] = dict(donors=289, clusters=clusters, reference_seconds=reference,
            optimized_seconds=optimized, median_speedup=reference['median'] / optimized['median'])
        print(json.dumps(dict(case=name, **rows[name])), flush=True)
        checks += 1
    if hashlib.sha256(core.read_bytes()).hexdigest() != core_hash:
        raise RuntimeError('frozen core changed during isolated benchmark')
    (out / 'producer.py').write_bytes(Path(__file__).read_bytes())
    (out / 'reference.py').write_bytes(core.read_bytes())
    report = dict(core_sha256=core_hash, cold_compile_and_overlap_check_seconds=cold_seconds,
        equivalence_cases=checks, membership_order_and_color_bytes_identical=True,
        numpy=np.__version__, numba=numba.__version__, fastmath=False,
        running_fitter_patched=False, thresholds_changed=False, benchmark=rows,
        limitation='isolated clustering speed; does not benchmark recipient profiling or overall recovery quality')
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'work/decomposition-v8/cohort-clustering-benchmark')
    main(parser.parse_args().out)
