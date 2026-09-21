"""Checkpointed exact-order execution of the fixed moving-context diagnostic."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from probes import moving_context_validation as base
from probes import moving_context_validation_fast as fast


PROTOCOL = 'probes/moving_context_validation_checkpointed_protocol.md'
NEW_PRODUCERS = (*fast.NEW_PRODUCERS, 'probes/moving_context_validation_checkpointed.py',
    'eval/test_moving_context_validation_checkpointed.py', PROTOCOL)
CHUNK_SIZE = 500


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
        allow_nan=False).encode('ascii')).hexdigest()


def execution_policy(chunk_size):
    if type(chunk_size) is not int or not 1 <= chunk_size <= CHUNK_SIZE:
        raise ValueError('positive anchor chunk size no larger than500 required')
    return dict(schema='moving_context_complete_chunks_v3', chunk_size=chunk_size,
        group_order='unchanged output order and np.unique row order', geometry_policy=base.POLICY)


def _preserve_partial(directory, names, label):
    paths = []
    for name in names:
        paths.extend(path for path in directory.glob(name+'*') if path.is_file())
    fast._archive_partial(sorted(set(paths)), directory, 'case', label)


def _source_contexts(spec):
    """Unchanged v1 complete-source and complete-query population extraction."""
    import cv2
    from eval.regression_fixture import make_regression_case
    cv2.setNumThreads(1)
    started = time.monotonic()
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
    report = dict(key=spec['key'], policy=base.POLICY, source_hashes=hashes,
        source_roster=identities.tolist(), spec=spec, groups=groups, frames=frames, totals=dict(totals),
        supplied_query_access=['background_at', 'binary occluder alpha', 'integer registration'],
        source_patterns_select_on_null_residual_values=False)
    return report, dict(translations=translations, drawing_ids=identities, known_bits=known_bits)


def _load_context(directory, spec, initial_sha, policy):
    receipt_path = directory/'context-complete.json'
    if not receipt_path.exists():
        return None
    receipt = base.read(receipt_path)
    expected = dict(status='complete_all49_sources_all121_contexts', key=spec['key'],
        initial_freeze_sha256=initial_sha, execution_policy=policy, spec_sha256=digest(spec))
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError('context checkpoint input, policy or specification differs')
    expected_paths = {str(directory/'contexts.json'), str(directory/'source-geometry.npz')}
    if set(receipt['files']) != expected_paths:
        raise ValueError('context checkpoint file closure differs')
    base.verify(receipt['files'])
    report = base.read(directory/'contexts.json')
    if (report['spec'] != spec or report['policy'] != base.POLICY
            or report['source_hashes'] != spec['source_hashes']
            or set(report['source_hashes']) != {str(i) for i in range(49)}
            or len(report['source_roster']) != 49
            or [r['output_index'] for r in report['frames']] != list(range(121))
            or sum(g['occurrences'] for g in report['groups']) != report['totals']['eligible']):
        raise ValueError('context checkpoint does not contain the complete fixed population')
    with np.load(directory/'source-geometry.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    if (set(arrays) != {'translations', 'drawing_ids', 'known_bits'}
            or arrays['translations'].shape != (49, 2) or arrays['translations'].dtype != np.int64
            or arrays['drawing_ids'].tolist() != report['source_roster']
            or arrays['known_bits'].ndim != 2 or arrays['known_bits'].dtype != np.uint64
            or np.any(arrays['known_bits'] >> np.uint64(49))):
        raise ValueError('context checkpoint source geometry differs')
    files = {**receipt['files'], str(receipt_path): base.sha(receipt_path)}
    return report, arrays, files


def source_contexts(directory, spec, initial_sha, policy):
    loaded = _load_context(directory, spec, initial_sha, policy)
    if loaded is not None:
        print(spec['key'], 'reusing verified complete source/context checkpoint', flush=True)
        return loaded
    if (directory/'chunks').exists() and any((directory/'chunks').iterdir()):
        raise ValueError('anchor chunks exist without their completed source/context checkpoint')
    _preserve_partial(directory, ('contexts.json', 'source-geometry.npz', 'context-complete.json.tmp-'), 'context')
    report, arrays = _source_contexts(spec)
    base.save_arrays(directory/'source-geometry.npz', **arrays)
    fast.atomic_write(directory/'contexts.json', report)
    fast.atomic_write(directory/'context-complete.json',
        dict(status='complete_all49_sources_all121_contexts', key=spec['key'],
            initial_freeze_sha256=initial_sha, execution_policy=policy, spec_sha256=digest(spec),
            files={str(directory/name): base.sha(directory/name)
                for name in ('contexts.json', 'source-geometry.npz')}))
    return _load_context(directory, spec, initial_sha, policy)


def _validate_chunk(arrays, searches, count):
    if set(arrays) != {'train_xy', 'validation_xy', 'train_ptr', 'validation_ptr', 'control_available'}:
        raise ValueError('anchor chunk array schema differs')
    if len(searches) != count:
        raise ValueError('anchor chunk search count differs')
    total = 0
    for prefix, cap in (('train', base.POLICY['training_cap']), ('validation', base.POLICY['validation_cap'])):
        xy, ptr = arrays[prefix+'_xy'], arrays[prefix+'_ptr']
        if (xy.dtype != np.int64 or xy.ndim != 2 or xy.shape[1] != 2
                or ptr.dtype != np.int64 or ptr.shape != (count+1,) or ptr[0] != 0
                or ptr[-1] != len(xy) or np.any(np.diff(ptr) < 0) or np.any(np.diff(ptr) > cap)):
            raise ValueError('anchor chunk coordinate or pointer contract differs')
        total += len(xy)
    if arrays['control_available'].shape != (total, 2) or arrays['control_available'].dtype != bool:
        raise ValueError('anchor chunk control ordering or shape differs')


def anchor_chunk(directory, groups, start, stop, source, context_sha, initial_sha, policy):
    size = policy['chunk_size']
    if (type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(groups)
            or start % size or stop != min(start+size, len(groups))):
        raise ValueError('anchor chunk must match the fixed complete group partition')
    name = f'chunk-{start:09}-{stop:09}'
    receipt_path, array_path = directory/(name+'.json'), directory/(name+'.npz')
    expected = dict(status='complete_ordered_anchor_chunk', start=start, stop=stop,
        ordered_group_slice_sha256=digest(groups[start:stop]), context_receipt_sha256=context_sha,
        initial_freeze_sha256=initial_sha, execution_policy=policy)
    if receipt_path.exists():
        receipt = base.read(receipt_path)
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError('anchor chunk group slice, context, policy or input binding differs')
        if receipt['array']['path'] != array_path.name:
            raise ValueError('anchor chunk array path differs')
        base.verify({str(array_path): receipt['array']['sha256']})
        with np.load(array_path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        _validate_chunk(arrays, receipt['searches'], stop-start)
        return receipt, arrays, {str(receipt_path): base.sha(receipt_path), str(array_path): receipt['array']['sha256']}
    _preserve_partial(directory, (name+'.npz', name+'.json.tmp-'), 'anchor')
    train, validation, train_ptr, validation_ptr, masks, searches = [], [], [0], [0], [], []
    for row in groups[start:stop]:
        variants = base.stencils(source['translations'], row['query'], row['held'], row['bits'])
        tx, vx, search = fast.select_anchors(source['known_bits'], source['translations'], variants[0])
        train.append(tx); validation.append(vx)
        train_ptr.append(train_ptr[-1]+len(tx)); validation_ptr.append(validation_ptr[-1]+len(vx))
        anchors = np.concatenate((tx, vx))
        controls = []
        for stencil in variants[1:]:
            in_band = np.concatenate([fast.footprint_in_band(a, stencil, search['axis'], band)
                for a, band in zip((tx, vx), search['bands'])])
            controls.append(fast.footprint_available(source['known_bits'], anchors, stencil) & in_band)
        masks.append(np.column_stack(controls)); searches.append(search)
    arrays = dict(train_xy=np.concatenate(train), validation_xy=np.concatenate(validation),
        train_ptr=np.array(train_ptr, np.int64), validation_ptr=np.array(validation_ptr, np.int64),
        control_available=np.concatenate(masks))
    _validate_chunk(arrays, searches, stop-start)
    array = base.save_arrays(array_path, **arrays)
    receipt = dict(**expected, array=array, searches=searches)
    fast.atomic_write(receipt_path, receipt)
    return receipt, arrays, {str(receipt_path): base.sha(receipt_path), str(array_path): array['sha256']}


def assemble_chunks(source, chunks):
    train, validation, train_ptr, validation_ptr, masks, searches = [], [], [0], [0], [], []
    for receipt, arrays in chunks:
        train.append(arrays['train_xy']); validation.append(arrays['validation_xy'])
        train_ptr.extend((arrays['train_ptr'][1:]+train_ptr[-1]).tolist())
        validation_ptr.extend((arrays['validation_ptr'][1:]+validation_ptr[-1]).tolist())
        masks.append(arrays['control_available']); searches.extend(receipt['searches'])
    result = dict(**source,
        train_xy=np.concatenate(train) if train else np.empty((0, 2), np.int64),
        validation_xy=np.concatenate(validation) if validation else np.empty((0, 2), np.int64),
        train_ptr=np.array(train_ptr, np.int64), validation_ptr=np.array(validation_ptr, np.int64),
        control_available=np.concatenate(masks) if masks else np.empty((0, 2), bool))
    return result, searches


def _expected_chunk_paths(directory, total, chunk_size):
    return {str(directory/f'chunk-{start:09}-{min(start+chunk_size, total):09}.{suffix}')
        for start in range(0, total, chunk_size) for suffix in ('json', 'npz')}


def completed_population(directory, spec, initial_sha, policy):
    item = fast.completed_population(directory, spec)
    if item is None:
        return None
    loaded = _load_context(directory, spec, initial_sha, policy)
    if loaded is None:
        raise ValueError('completed population lacks its source/context checkpoint')
    context, _, context_files = loaded
    report = base.read(item['path'])
    files = report['execution_checkpoint_files']
    expected = _expected_chunk_paths(directory/'chunks', len(context['groups']), policy['chunk_size'])
    published = {str(p) for p in (directory/'chunks').glob('chunk-*.json')}
    if (set(files) != set(context_files) | expected or published != {p for p in expected if p.endswith('.json')}
            or any(files.get(k) != v for k, v in context_files.items())
            or any(report[k] != context[k] for k in context)
            or report['execution_policy'] != policy):
        raise ValueError('completed population checkpoint closure differs')
    base.verify(files)
    return item


def collect_case(task, *, chunk_size=CHUNK_SIZE):
    spec, directory, initial_sha = task
    started = time.monotonic()
    policy = execution_policy(chunk_size)
    directory.mkdir(parents=True, exist_ok=True)
    completed = completed_population(directory, spec, initial_sha, policy)
    if completed is not None:
        return completed
    print(spec['key'], 'checkpointed source/context collection started', flush=True)
    context, source, files = source_contexts(directory, spec, initial_sha, policy)
    context_sha = files[str(directory/'context-complete.json')]
    chunk_directory = directory/'chunks'; chunk_directory.mkdir(exist_ok=True)
    expected = _expected_chunk_paths(chunk_directory, len(context['groups']), chunk_size)
    published = {str(p) for p in chunk_directory.glob('chunk-*.json')}
    if not published <= expected:
        raise ValueError('unexpected completed anchor chunk outside fixed group partition')
    chunks = []
    for start in range(0, len(context['groups']), chunk_size):
        stop = min(start+chunk_size, len(context['groups']))
        receipt, arrays, bindings = anchor_chunk(chunk_directory, context['groups'], start, stop,
            source, context_sha, initial_sha, policy)
        chunks.append((receipt, arrays)); files.update(bindings)
        print(spec['key'], 'verified anchor groups', stop, '/', len(context['groups']),
            'elapsed', round(time.monotonic()-started, 2), flush=True)
    arrays, searches = assemble_chunks(source, chunks)
    base.verify(files)
    _preserve_partial(directory, ('geometry.npz', 'population.json', 'population-complete.json.tmp-'), 'final-population')
    geometry = base.save_arrays(directory/'geometry.npz', **arrays)
    report = dict(**context, status='all_patterns_and_anchor_geometry_frozen', searches=searches,
        geometry=geometry, elapsed_seconds=time.monotonic()-started,
        execution_policy=policy, execution_checkpoint_files=files)
    fast.atomic_write(directory/'population.json', report)
    item = dict(path=str(directory/'population.json'), sha256=base.sha(directory/'population.json'),
        geometry_path=str(directory/'geometry.npz'), geometry_sha256=geometry['sha256'])
    fast.atomic_write(directory/'population-complete.json', item)
    print(spec['key'], 'population frozen', len(context['groups']), 'groups', context['totals']['eligible'],
        'eligible occurrences', round(report['elapsed_seconds'], 2), 'seconds', flush=True)
    return item


def run(args):
    output = Path(args.out).resolve()
    if not 1 <= args.workers <= 2 or (output.exists() and not args.resume):
        raise ValueError('fresh output or explicit resume, and one or two workers required')
    output.mkdir(parents=True, exist_ok=True)
    with fast.output_lock(output):
        return _run_locked(args, output)


def _run_locked(args, output):
    started = time.monotonic()
    policy = execution_policy(CHUNK_SIZE)
    cases, bindings = base.load_inputs(args.run, args.independent)
    bindings.update({str(base.ROOT/name): base.sha(base.ROOT/name) for name in NEW_PRODUCERS})
    initial = output/'inputs-frozen.json'
    if initial.exists():
        inputs = base.read(initial)
        if (not args.resume or inputs['policy'] != base.POLICY or inputs['cases'] != cases
                or inputs['bindings'] != bindings or inputs['execution_policy'] != policy):
            raise ValueError('resume input or producer closure changed')
        snapshots = inputs['producer_snapshots']
        base.verify(bindings); base.verify(snapshots)
    else:
        if any(path.name != 'execution.lock' for path in output.iterdir()):
            raise ValueError('missing initial freeze in nonempty output; preserve it and use a fresh directory')
        snapshots = base.snapshot_sources(output, bindings)
        fast.atomic_write(initial, dict(policy=base.POLICY, execution_policy=policy,
            cases=cases, bindings=bindings, producer_snapshots=snapshots,
            source_and_producer_closure_frozen_before_context_collection=True))
    initial_sha = base.sha(initial)
    frozen = {**snapshots, str(initial): initial_sha}
    marker = output/'all-patterns-frozen.json'
    registry, pending = {}, []
    if marker.exists():
        previous = base.read(marker)
        base.verify(previous['files']); base.verify(previous['execution_checkpoint_files'])
    for key in base.CASE_KEYS:
        directory = output/key
        item = completed_population(directory, cases[key], initial_sha, policy)
        if item is None:
            if marker.exists():
                raise ValueError('globally frozen population is missing its completion receipt')
            pending.append((cases[key], directory, initial_sha))
        else:
            registry[key] = item
            print(key, 'reusing fully verified completed population', flush=True)
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        jobs = {pool.submit(collect_case, task): task[0]['key'] for task in pending}
        for future in as_completed(jobs):
            registry[jobs[future]] = future.result()
    registry = {key: registry[key] for key in base.CASE_KEYS}
    checkpoints = {}
    for item in registry.values():
        frozen[item['path']] = item['sha256']; frozen[item['geometry_path']] = item['geometry_sha256']
        checkpoints.update(base.read(item['path'])['execution_checkpoint_files'])
    base.verify(bindings); base.verify(frozen); base.verify(checkpoints)
    marker_value = dict(status='all12_source_patterns_and_geometry_frozen_before_contrasts',
        policy=base.POLICY, cases=registry, files=frozen, execution_checkpoint_files=checkpoints)
    if marker.exists():
        if base.read(marker) != marker_value:
            raise ValueError('global population freeze changed during resume')
    else:
        fast.atomic_write(marker, marker_value)
    frozen[str(marker)] = base.sha(marker)
    print('all12 populations/anchor geometry frozen', base.sha(marker), flush=True)
    scored, pending = {}, []
    for key, item in registry.items():
        result = fast.completed_score(item)
        if result is None:
            directory = Path(item['path']).parent
            paths = [directory/'contrasts.npz', directory/'validation.json',
                *(directory/f'null-source-{sid:02}.npz' for sid in range(49))]
            fast._archive_partial(paths, output, key, 'score')
            pending.append((key, (item, frozen)))
        else:
            scored[key] = result
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        jobs = {pool.submit(fast.score_case, task): key for key, task in pending}
        for future in as_completed(jobs):
            scored[jobs[future]] = future.result()
    outputs = {}
    for key in base.CASE_KEYS:
        item = scored[key]; outputs[item['path']] = item['sha256']
        report = base.read(item['path'])
        for row in [report['contrasts'], *report['null_evidence'].values()]:
            outputs[str(Path(item['path']).parent/row['path'])] = row['sha256']
    base.verify(bindings); base.verify(frozen); base.verify(outputs); base.verify(checkpoints)
    result = dict(status='complete', policy=base.POLICY,
        cases={key: scored[key] for key in base.CASE_KEYS}, population_cases=registry,
        bindings=bindings, frozen_files=frozen, output_files=outputs,
        execution_checkpoint_files=checkpoints,
        all12_patterns_frozen_before_any_contrasts=True, elapsed_seconds=time.monotonic()-started,
        native_candidate_rendered=False, all_bound_files_unchanged=True)
    if (output/'report.json').exists():
        previous = base.read(output/'report.json')
        if {k: v for k, v in previous.items() if k != 'elapsed_seconds'} != {
                k: v for k, v in result.items() if k != 'elapsed_seconds'}:
            raise ValueError('completed report differs during verification-only resume')
    else:
        fast.atomic_write(output/'report.json', result)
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
