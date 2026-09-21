"""Exact-order moving-context collection with checked integer anchor search.

The original v1 producer remains frozen. This entrypoint reuses its source
classification and scoring, and checkpoints only completed case artifacts.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from probes import moving_context_validation as base


PROTOCOL = 'probes/moving_context_validation_fast_protocol.md'
NEW_PRODUCERS = (*base.NEW_PRODUCERS, 'probes/moving_context_validation_fast.py',
    'eval/test_moving_context_validation_fast.py', PROTOCOL)
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63)-1


def atomic_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp-'+str(time.time_ns()))
    with temporary.open('x') as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=1, allow_nan=False)+'\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@contextmanager
def output_lock(output):
    with (output/'execution.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('another collector owns this output process lock') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _coordinates(anchors):
    anchors = np.asarray(anchors)
    if anchors.dtype != np.int64 or anchors.ndim != 2 or anchors.shape[1] != 2:
        raise ValueError('int64 two-coordinate anchors required')
    return anchors


def _interval(values, low, high):
    """Compare int64 values with mathematical integer bounds without wrapping."""
    low, high = int(low), int(high)
    if low >= high or low > INT64_MAX or high <= INT64_MIN:
        return np.zeros(values.shape, bool)
    valid = np.ones(values.shape, bool)
    if low > INT64_MIN:
        valid &= values >= low
    if high <= INT64_MAX:
        valid &= values < high
    return valid


def footprint_available(known, anchors, stencil):
    known, anchors = np.asarray(known), _coordinates(anchors)
    if known.ndim != 2 or known.dtype != np.uint64:
        raise ValueError('two-dimensional uint64 certification required')
    h, w = known.shape
    valid = np.ones(len(anchors), bool)
    for sid, delta in zip(stencil.source_ids, stencil.offsets):
        dx, dy = map(int, delta)
        # Only add after proving that the mathematical result lies on screen.
        valid &= _interval(anchors[:, 0], -dx, w-dx)
        valid &= _interval(anchors[:, 1], -dy, h-dy)
        selected = np.flatnonzero(valid)
        if not len(selected):
            break
        x = anchors[selected, 0]+np.int64(dx)
        y = anchors[selected, 1]+np.int64(dy)
        valid[selected] &= (known[y, x] & (np.uint64(1) << np.uint64(sid))) != 0
    return valid


def footprint_in_band(anchors, stencil, axis, band):
    anchors = _coordinates(anchors)
    if axis not in (0, 1) or len(band) != 2:
        raise ValueError('coordinate axis and two band bounds required')
    if not len(stencil.weights):
        return np.ones(len(anchors), bool)
    return _interval(anchors[:, axis], int(band[0])-int(stencil.offsets[:, axis].min()),
        int(band[1])-int(stencil.offsets[:, axis].max()))


def select_anchors(known, translations, stencil, *, search_cap=8192, train_cap=256,
                   validation_cap=128, gap=8):
    if (any(type(v) is not int or v < 1 for v in (search_cap, train_cap, validation_cap))
            or type(gap) is not int or gap < 0):
        raise ValueError('positive integer anchor budgets and nonnegative integer gap required')
    known, translations = np.asarray(known), _coordinates(translations)
    if known.ndim != 2 or known.dtype != np.uint64 or not len(translations):
        raise ValueError('uint64 certification and nonempty integer translations required')
    spans = [int(translations[:, a].max())-int(translations[:, a].min()) for a in (0, 1)]
    axis = 1 if spans[0] >= spans[1] else 0
    dimensions = [known.shape[1], known.shape[0]]
    midpoint = dimensions[axis]//2
    bands = ((0, max(0, midpoint-gap//2)),
        (min(dimensions[axis], midpoint+(gap-gap//2)), dimensions[axis]))
    if not len(stencil.weights):
        return (np.empty((0, 2), np.int64), np.empty((0, 2), np.int64),
            dict(axis=axis, bands=bands, algebraic_cancellation=True, searched=[0, 0], found=[0, 0]))
    minimum = [int(v) for v in stencil.offsets.min(0)]
    maximum = [int(v) for v in stencil.offsets.max(0)]
    results, searched, found = [], [], []
    for (start, stop), cap in zip(bands, (train_cap, validation_cap)):
        low = [max(0, -v) for v in minimum]
        high = [min(d, d-v) for d, v in zip(dimensions, maximum)]
        low[axis] = max(low[axis], start-minimum[axis])
        high[axis] = min(high[axis], stop-maximum[axis])
        size = [max(0, hi-lo) for hi, lo in zip(high, low)]
        count = size[0]*size[1]
        if count > INT64_MAX:
            raise ValueError('anchor population exceeds int64 indexing')
        flat = (np.arange(count, dtype=np.int64) if count <= search_cap else
            np.linspace(0, count-1, search_cap, dtype=np.int64))
        anchors = (np.column_stack((flat % size[0], flat//size[0]))+np.array(low, np.int64)
            if count else np.empty((0, 2), np.int64))
        valid = anchors[footprint_available(known, anchors, stencil)]
        searched.append(len(anchors)); found.append(len(valid))
        indices = (np.arange(len(valid)) if len(valid) <= cap else
            np.linspace(0, len(valid)-1, cap, dtype=np.int64))
        results.append(valid[indices])
    return (*results, dict(axis=axis, bands=bands, algebraic_cancellation=False,
        searched=searched, found=found, unavailable_is_bounded_search_only=True))


def collect_case(task):
    """The v1 source/context loop, with explicit fast anchor calls and progress."""
    spec, directory = task
    import cv2
    from eval.regression_fixture import make_regression_case
    cv2.setNumThreads(1)
    started = time.monotonic()
    print(spec['key'], 'source/context collection started', flush=True)
    directory.mkdir(parents=True, exist_ok=False)
    case = make_regression_case(**spec['fixture_kwargs'])
    if case.source_fps != 24:
        raise ValueError('fixed original source clock required')
    facade = base.source_only(case)
    records, translations, identities, known_bits, hashes = base.source_tables(
        facade, spec['source_hashes'], spec['outside_known'])
    support = {}
    for identity, name in spec['support_files'].items():
        with np.load(name, allow_pickle=False) as archive:
            support[identity] = archive['supported'].copy()
        if support[identity].dtype != bool or support[identity].shape != case.local_shape:
            raise ValueError('canonical support shape or dtype changed')
    front = np.asarray(case.truth._occluder[1])
    if front.shape != case.screen_shape or not np.all((front == 0) | (front == 1)):
        raise ValueError('supplied binary foreground visibility required')
    visible = front == 0
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    if any(not np.array_equal(base.source_position(m), t) for m, t in zip(matrices, translations)):
        raise ValueError('query source registration differs from originals')
    groups, frames, totals, previous = [], [], Counter(), None
    held_side = None
    for index in range(121):
        sid, identity, position = base.geometry(index, matrices, identities.tolist())
        position = base.integer_position(position)
        if identity != identities[sid]:
            raise ValueError('query supplied artwork differs from held original')
        if sid != previous:
            obs = facade.source_observation(sid)
            if base.observation_hash(obs) != hashes[str(sid)]:
                raise ValueError('held original changed during context extraction')
            bits, censored = base.context_bits(records[identity], obs.background, translations[sid],
                obs.unoccluded, case.local_shape)
            k, inside, _ = base.support_mask(support[identity], translations[sid],
                case.screen_shape, front, spec['outside_known'][identity])
            held_side = dict(known=k, bits=bits, censored=censored,
                exterior=(~inside & obs.unoccluded) if spec['outside_known'][identity] else np.zeros_like(inside))
            previous = sid
        background = case.truth.background_at(index/60)
        bits, censored = base.context_bits(records[identity], background, position, visible, case.local_shape)
        k, inside, _ = base.support_mask(support[identity], position, case.screen_shape, front,
            spec['outside_known'][identity])
        query = dict(known=k, bits=bits, censored=censored,
            exterior=(~inside & visible) if spec['outside_known'][identity] else np.zeros_like(inside))
        rows, masses, counts, unknown = base.classify(query, held_side, visible)
        support_hash = base.array_sha(~unknown)
        if support_hash != spec['expected_canonical_support_hashes'][index]:
            raise ValueError('canonical support control differs')
        if spec['condition'] == 'grain' and support_hash != spec['expected_accepted_support_hashes'][index]:
            raise ValueError('grain accepted support control differs')
        totals.update(counts)
        for row, mass in zip(rows, masses):
            if any(int(row[side]) == 0 and not bool(row[side+2]) for side in (0, 1)):
                raise ValueError('absent context must not become exact cancellation')
            groups.append(dict(output_index=index, source_id=int(sid), drawing_id=identity,
                query=position.tolist(), held=translations[sid].tolist(), bits=[int(row[0]), int(row[1])],
                exterior=[bool(row[2]), bool(row[3])], occurrences=int(mass)))
        frames.append(dict(output_index=index, support_sha256=support_hash, counts=counts,
            query_bits_sha256=base.array_sha(bits), held_bits_sha256=base.array_sha(held_side['bits'])))
        if index % 12 == 0:
            print(spec['key'], 'context frame', index, 'groups', len(groups),
                'elapsed', round(time.monotonic()-started, 2), flush=True)
    del records, case, facade
    train, validation, train_ptr, validation_ptr, masks, searches = [], [], [0], [0], [], []
    for index, row in enumerate(groups):
        variants = base.stencils(translations, row['query'], row['held'], row['bits'])
        tx, vx, search = select_anchors(known_bits, translations, variants[0])
        train.append(tx); validation.append(vx)
        train_ptr.append(train_ptr[-1]+len(tx)); validation_ptr.append(validation_ptr[-1]+len(vx))
        anchors = np.concatenate((tx, vx))
        controls = []
        for stencil in variants[1:]:
            in_band = np.concatenate([footprint_in_band(a, stencil, search['axis'], band)
                for a, band in zip((tx, vx), search['bands'])])
            controls.append(footprint_available(known_bits, anchors, stencil) & in_band)
        masks.append(np.column_stack(controls))
        searches.append(search)
        if index % 100 == 0 or index+1 == len(groups):
            print(spec['key'], 'anchor group', index+1, '/', len(groups),
                'elapsed', round(time.monotonic()-started, 2), flush=True)
    arrays = base.save_arrays(directory/'geometry.npz', translations=translations, drawing_ids=identities,
        known_bits=known_bits, train_xy=np.concatenate(train) if train else np.empty((0, 2), np.int64),
        validation_xy=np.concatenate(validation) if validation else np.empty((0, 2), np.int64),
        train_ptr=np.array(train_ptr, np.int64), validation_ptr=np.array(validation_ptr, np.int64),
        control_available=np.concatenate(masks) if masks else np.empty((0, 2), bool))
    report = dict(status='all_patterns_and_anchor_geometry_frozen', key=spec['key'], policy=base.POLICY,
        source_hashes=hashes, source_roster=identities.tolist(), spec=spec,
        groups=groups, searches=searches, frames=frames, totals=dict(totals), geometry=arrays,
        supplied_query_access=['background_at', 'binary occluder alpha', 'integer registration'],
        source_patterns_select_on_null_residual_values=False,
        elapsed_seconds=time.monotonic()-started)
    base.write(directory/'population.json', report)
    item = dict(path=str((directory/'population.json').resolve()), sha256=base.sha(directory/'population.json'),
        geometry_path=str((directory/'geometry.npz').resolve()), geometry_sha256=arrays['sha256'])
    atomic_write(directory/'population-complete.json', item)
    print(spec['key'], 'population frozen', len(groups), 'groups', totals['eligible'],
        'eligible occurrences', round(report['elapsed_seconds'], 2), 'seconds', flush=True)
    return item


def completed_population(directory, spec):
    receipt = directory/'population-complete.json'
    if not receipt.exists():
        return None
    item = base.read(receipt)
    if (Path(item['path']) != directory/'population.json'
            or Path(item['geometry_path']) != directory/'geometry.npz'):
        raise ValueError('completed population escaped its case directory')
    report, _ = base._load_population(item)
    if (report['key'] != spec['key'] or report['spec'] != spec
            or report['source_hashes'] != spec['source_hashes']
            or [f['output_index'] for f in report['frames']] != list(range(121))):
        raise ValueError('completed population does not match frozen inputs')
    return item


def completed_score(item):
    directory = Path(item['path']).parent
    receipt = directory/'validation-complete.json'
    if not receipt.exists():
        return None
    scored = base.read(receipt)
    if Path(scored['path']) != directory/'validation.json':
        raise ValueError('completed score escaped its case directory')
    base.verify({scored['path']: scored['sha256']})
    report = base.read(scored['path'])
    population = base.read(item['path'])
    if (report['status'] != 'complete' or report['policy'] != base.POLICY
            or report['population'] != item or report['source_hashes'] != population['source_hashes']
            or report['all49_originals_replayed'] is not True
            or set(report['null_evidence']) != {str(i) for i in range(49)}):
        raise ValueError('completed scoring does not match frozen population')
    base.verify({str(directory/row['path']): row['sha256']
        for row in [report['contrasts'], *report['null_evidence'].values()]})
    return scored


def score_case(task):
    scored = base.score_case(task)
    atomic_write(Path(scored['path']).parent/'validation-complete.json', scored)
    return scored


def _archive_partial(paths, output, key, phase):
    paths = [path for path in paths if path.exists()]
    if not paths:
        return
    archive = output/'interrupted'/(key+'-'+phase+'-'+str(time.time_ns()))
    archive.mkdir(parents=True, exist_ok=False)
    for path in paths:
        path.rename(archive/path.name)
    print(key, 'preserved incomplete', phase, 'at', archive, flush=True)


def run(args):
    output = Path(args.out).resolve()
    if not 1 <= args.workers <= 2 or (output.exists() and not args.resume):
        raise ValueError('fresh output or explicit resume, and one or two workers required')
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        return _run_locked(args, output)


def _run_locked(args, output):
    cases, bindings = base.load_inputs(args.run, args.independent)
    bindings.update({str(base.ROOT/name): base.sha(base.ROOT/name) for name in NEW_PRODUCERS})
    started = time.monotonic()
    if (output/'inputs-frozen.json').exists():
        if not args.resume:
            raise ValueError('existing frozen output requires explicit resume')
        inputs = base.read(output/'inputs-frozen.json')
        if inputs['policy'] != base.POLICY or inputs['cases'] != cases or inputs['bindings'] != bindings:
            raise ValueError('resume source inputs or producer closure changed')
        snapshots = inputs['producer_snapshots']
        base.verify(bindings); base.verify(snapshots)
    else:
        if any(path.name != 'execution.lock' for path in output.iterdir()):
            raise ValueError('missing initial freeze in nonempty output; preserve it and use a fresh directory')
        snapshots = base.snapshot_sources(output, bindings)
        atomic_write(output/'inputs-frozen.json', dict(policy=base.POLICY, cases=cases, bindings=bindings,
            producer_snapshots=snapshots,
            source_and_producer_closure_frozen_before_context_collection=True))
    frozen = {**snapshots, str(output/'inputs-frozen.json'): base.sha(output/'inputs-frozen.json')}
    marker = output/'all-patterns-frozen.json'
    registry, pending = {}, []
    if marker.exists():
        previous = base.read(marker)
        base.verify(previous['files'])
    for key in base.CASE_KEYS:
        directory = output/key
        item = completed_population(directory, cases[key])
        if item is None:
            if marker.exists():
                raise ValueError('globally frozen population is missing its completion receipt')
            _archive_partial([directory], output, key, 'population')
            pending.append((cases[key], directory))
        else:
            registry[key] = item
            print(key, 'reusing fully verified completed population', flush=True)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        jobs = {pool.submit(collect_case, task): task[0]['key'] for task in pending}
        for future in as_completed(jobs):
            registry[jobs[future]] = future.result()
    registry = {key: registry[key] for key in base.CASE_KEYS}
    for item in registry.values():
        frozen[item['path']] = item['sha256']
        frozen[item['geometry_path']] = item['geometry_sha256']
    base.verify(bindings); base.verify(frozen)
    marker_value = dict(status='all12_source_patterns_and_geometry_frozen_before_contrasts',
        policy=base.POLICY, cases=registry, files=frozen)
    if marker.exists():
        if base.read(marker) != marker_value:
            raise ValueError('global population freeze changed during resume')
    else:
        atomic_write(marker, marker_value)
    frozen[str(marker)] = base.sha(marker)
    print('all12 populations/anchor geometry frozen', base.sha(marker), flush=True)
    scored, pending = {}, []
    for key, item in registry.items():
        result = completed_score(item)
        if result is None:
            directory = Path(item['path']).parent
            paths = [directory/'contrasts.npz', directory/'validation.json',
                *(directory/f'null-source-{sid:02}.npz' for sid in range(49))]
            _archive_partial(paths, output, key, 'score')
            pending.append((key, (item, frozen)))
        else:
            scored[key] = result
            print(key, 'reusing fully verified completed score', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        jobs = {pool.submit(score_case, task): key for key, task in pending}
        for future in as_completed(jobs):
            scored[jobs[future]] = future.result()
    outputs = {}
    for key in base.CASE_KEYS:
        item = scored[key]
        outputs[item['path']] = item['sha256']
        report = base.read(item['path'])
        for row in [report['contrasts'], *report['null_evidence'].values()]:
            outputs[str(Path(item['path']).parent/row['path'])] = row['sha256']
    base.verify(bindings); base.verify(frozen); base.verify(outputs)
    result = dict(status='complete', policy=base.POLICY,
        cases={key: scored[key] for key in base.CASE_KEYS}, population_cases=registry,
        bindings=bindings, frozen_files=frozen, output_files=outputs,
        all12_patterns_frozen_before_any_contrasts=True, elapsed_seconds=time.monotonic()-started,
        native_candidate_rendered=False, all_bound_files_unchanged=True)
    if (output/'report.json').exists():
        previous = base.read(output/'report.json')
        if {k: v for k, v in previous.items() if k != 'elapsed_seconds'} != {
                k: v for k, v in result.items() if k != 'elapsed_seconds'}:
            raise ValueError('completed report differs during verification-only resume')
    else:
        atomic_write(output/'report.json', result)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='work/regression/runs/v23-clean-null-prior-v1')
    parser.add_argument('--independent', default='work/regression/v23-diagnostics/independent-v2/report.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
