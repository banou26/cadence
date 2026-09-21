"""Complete V25 supported-context sizing census, without replacement or scoring."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np

from cadence.clean_opaque_components import _array_sha
from cadence.inverse_drawing import CompositeObservation
from probes import collect_clean_display_families as accepted_sources
from probes import moving_context_validation as contexts
from probes.audit_v15_scenes import geometry, inside
from probes.probe_v15_multiscene import source_only
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import atomic_json, validate_pack
from probes.supported_context_population import REASONS, SIDE_STATES, classify_supported_population
from probes.v15_scene_pipeline import SceneStream, observation_hash


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'probes/supported_context_population_collection_protocol.md'
NEW_PRODUCERS = (set(accepted_sources.NEW_PRODUCERS) | set(contexts.NEW_PRODUCERS) | {
    'probes/collect_supported_context_population.py', 'eval/test_supported_context_population_collection.py',
    'probes/supported_context_population.py', 'eval/test_supported_context_population.py',
    'probes/supported_context_population_protocol.md', PROTOCOL})
POLICY = dict(schema='supported_context_population_sizing_v1', accepted_revision='V25',
    population='all accepted-supported pixels, all12 cases, all121 outputs',
    source_frames=49, source_fps=24, output_fps=60, output_frames=121,
    classification='unchanged supported_context_population primitive in exact row strips',
    disabled='clean frames and rational coincident original anchors, separately retained',
    source_context='every visible same-art exact float32 B context, any endpoint censor invalidates side',
    storage='lossless complete screen context fields; no candidate cohort removed',
    both_exterior_numerical_noop_proved=False, accepted_rgb_access=False,
    original_images_access=True, supplied_query_background_visibility_access=True,
    target_rgb_access=False, error_array_access=False, means_computed=False,
    calibration_or_scores_access=False, native_admission=False, threshold_selected=False,
    all_twelve_sources_frozen_before_query_contexts=True,
    v26_support_claim=False, resource_sizing_only=True)
DEFAULT_ROWS = 128
MAX_MEMORY = 8 << 30
MAX_OUTPUT = 128 << 30


def load_inputs():
    """Pin accepted V25 sources and known-only map containers, without queries.

    The unchanged accepted-source loader also authenticates its canonical and
    bucket archives. Their fitted colors are never inputs to this population.
    V26 is deliberately not an accepted-reference option for this first census.
    """
    inputs = accepted_sources.load_inputs()
    if Path(inputs['accepted_run']).resolve() != accepted_sources.ACCEPTED.resolve():
        raise ValueError('this census is explicitly bound to accepted V25')
    native = contexts.read(accepted_sources.ACCEPTED/'review/report.json')
    independent = contexts.read(accepted_sources.INDEPENDENT)
    registry_path = accepted_sources.BUCKETS/'all-fits-frozen.json'
    if inputs['bindings'].get(str(registry_path)) != contexts.sha(registry_path):
        raise ValueError('accepted source registry binding absent')
    registry = contexts.read(registry_path)
    cases, bindings = {}, dict(inputs['bindings'])
    for key, spec in sorted(inputs['cases'].items()):
        item = registry['cases'][key]
        meta_path = inside(item['fit_path'], accepted_sources.BUCKETS)
        meta = contexts.read(meta_path)
        base_path = Path(meta['base_fit_path']).resolve()
        if (bindings.get(str(meta_path)) != item['fit_sha256']
                or bindings.get(str(base_path)) != meta['base_fit_sha256']):
            raise ValueError('outside-canvas source contract is not in accepted closure')
        base = contexts.read(base_path)
        exterior = base['outside_known']
        if (base['source_hashes'] != spec['source_hashes'] or base['key'] != key
                or set(exterior) != {'a', 'b'} or any(type(v) is not bool for v in exterior.values())):
            raise ValueError('independent exterior/source contract differs')
        masks = []
        for index in range(121):
            path = (accepted_sources.ACCEPTED/'review'/key/'maps'/f'{index:05d}.npz').resolve()
            digest = native['verified_output_bindings'].get(str(path))
            if digest is None or independent['bindings'].get(str(path)) != digest:
                raise ValueError('both accepted receipts must bind every known-only container')
            bindings = merge_bindings(bindings, {str(path): digest})
            masks.append(dict(output_index=index, path=str(path), sha256=digest, array='known'))
        cases[key] = dict(spec, outside_known=exterior,
            outside_provenance=str(base_path)+'#outside_known', masks=masks)
    validate_pack(cases)
    verify_files(bindings)
    return dict(inputs, cases=cases, bindings=bindings)


def known_only(path, shape):
    """Decode only known; the neighboring error NPZ member must remain unopened."""
    with np.load(path, allow_pickle=False) as archive:
        known = archive['known']
    if known.dtype != bool or known.shape != tuple(shape):
        raise ValueError('accepted boolean support mask geometry differs')
    return known


def resource_plan(cases, rows):
    """Conservative array/workspace and uncompressed-storage refusal bounds.

    These are planning bounds, not measured process RSS. The single-process
    runner releases each case before the next and never collects a movie in RAM.
    """
    if type(rows) is not int or not 1 <= rows <= 256:
        raise ValueError('row-strip height must be an integer in [1,256]')
    estimates = {}
    for key, spec in cases.items():
        h, w = map(int, spec['screen_shape']); lh, lw = map(int, spec['local_shape'])
        if min(h, w, lh, lw) < 1 or max(h*w, lh*lw) > 4_194_304:
            raise ValueError('bounded screen and canonical dimensions required')
        n, local = h*w, lh*lw
        # Records: B words, visibility and censorship for all49 originals.
        source = 49*local*14 + n*8
        # Includes array copies, grouping, compression buffers and strip CSR.
        memory = source*3 + n*512 + min(rows, h)*w*512 + (512 << 20)
        # Up to one distinct 4-word group plus count per pixel. No compression
        # ratio is assumed in deciding whether a prospective run can fit.
        frame = n*(3 if spec['clean_confirmed'] else 83) + (1 << 20)
        estimates[key] = dict(source_array_bytes=source, peak_planning_bytes=memory,
            uncompressed_output_bound=source+121*frame, classification_strip_rows=rows)
    return dict(cases=estimates, workers=1,
        peak_planning_bytes=max(v['peak_planning_bytes'] for v in estimates.values()),
        uncompressed_output_bound=sum(v['uncompressed_output_bound'] for v in estimates.values()))


def _source_factory(spec):
    from eval.regression_fixture import make_regression_case
    return source_only(make_regression_case(**spec['fixture_kwargs']))


def _query_factory(spec):
    from eval.regression_fixture import make_regression_case
    case = make_regression_case(**spec['fixture_kwargs'])
    front = np.asarray(case.truth._occluder[1])
    if (front.shape != tuple(spec['screen_shape']) or not np.isfinite(front).all()
            or np.any((front < 0) | (front > 1))):
        raise ValueError('finite supplied foreground coverage in [0,1] required')
    return SimpleNamespace(visibility=front == 0, background=lambda index: case.truth.background_at(index/60))


def collect_sources(spec, directory, *, source_factory=None):
    """Replay complete bound originals; save only B, visibility and censor bits."""
    facade = (source_factory or _source_factory)(spec)
    if (any(hasattr(facade, name) for name in ('truth', 'render', 'background_at'))
            or tuple(facade.screen_shape) != tuple(spec['screen_shape'])
            or tuple(facade.local_shape) != tuple(spec['local_shape'])
            or set(spec['source_roster']) != {str(i) for i in range(49)}):
        raise ValueError('complete restricted original-only case required')
    stream = SceneStream(facade)
    stream.freeze()
    if {str(i): value for i, value in stream.expected.items()} != spec['source_hashes']:
        raise ValueError('complete original fingerprint roster differs')
    records, positions, identities, known, hashes = contexts.source_tables(
        facade, spec['source_hashes'], spec['outside_known'])
    if identities.tolist() != [spec['source_roster'][str(i)] for i in range(49)]:
        raise ValueError('original artwork roster differs')
    stream.verify()
    arrays = dict(translations=positions, drawing_ids=identities, known_bits=known)
    for art in ('a', 'b'):
        rows = records[art]
        arrays.update({art+'_source_ids': np.array([r[0] for r in rows], np.int64),
            art+'_background_bits': np.stack([r[1] for r in rows]),
            art+'_visible': np.stack([r[2] for r in rows]),
            art+'_censored': np.stack([r[3] for r in rows])})
    directory.mkdir(parents=True, exist_ok=False)
    payload = contexts.save_arrays(directory/'source-contexts.npz', **arrays)
    report = dict(key=spec['key'], status='complete_original_contexts_before_queries',
        source_hashes=hashes, source_roster=spec['source_roster'], source_passes=3,
        array_hashes={name: _array_sha(value) for name, value in arrays.items()},
        context_archive=payload, query_access=False)
    atomic_json(directory/'source-report.json', report, exclusive=True)
    return dict(key=spec['key'], path=str((directory/'source-report.json').resolve()),
        sha256=contexts.sha(directory/'source-report.json'),
        arrays_path=str((directory/'source-contexts.npz').resolve()), arrays_sha256=payload['sha256'])


def _load_source(item, spec):
    verify_files({item['path']: item['sha256'], item['arrays_path']: item['arrays_sha256']})
    report = contexts.read(item['path'])
    expected_ids = {str(i) for i in range(49)}
    if (item['key'] != spec['key'] or report['key'] != spec['key']
            or report['status'] != 'complete_original_contexts_before_queries'
            or report['source_hashes'] != spec['source_hashes'] or report['source_roster'] != spec['source_roster']
            or set(spec['source_hashes']) != expected_ids or set(spec['source_roster']) != expected_ids
            or set(spec['source_roster'].values()) != {'a', 'b'}
            or report['query_access'] is not False or type(report['source_passes']) is not int
            or report['source_passes'] != 3
            or report['context_archive'] != dict(path='source-contexts.npz', sha256=item['arrays_sha256'])
            or Path(item['arrays_path']).resolve() != (Path(item['path']).parent/'source-contexts.npz').resolve()):
        raise ValueError('complete source context receipt differs')
    fields = {'translations', 'drawing_ids', 'known_bits'} | {
        art+'_'+name for art in ('a', 'b') for name in ('source_ids', 'background_bits', 'visible', 'censored')}
    with np.load(item['arrays_path'], allow_pickle=False) as archive:
        if set(archive.files) != fields:
            raise ValueError('exact source context archive fields required')
        arrays = {name: archive[name] for name in archive.files}
    if {name: _array_sha(value) for name, value in arrays.items()} != report['array_hashes']:
        raise ValueError('source context array closure differs')
    positions, identities, known = (arrays[name] for name in ('translations', 'drawing_ids', 'known_bits'))
    roster = [spec['source_roster'][str(i)] for i in range(49)]
    if (positions.dtype != np.int64 or positions.shape != (49, 2)
            or any(int(float(value)) != int(value) for value in positions.ravel())
            or identities.dtype != np.dtype('<U1') or identities.shape != (49,) or identities.tolist() != roster
            or known.dtype != np.uint64 or known.shape != tuple(spec['screen_shape'])
            or np.any(known & np.uint64(((1 << 64)-1) ^ ((1 << 49)-1)))):
        raise ValueError('complete49 source geometry, artwork roster or exterior bits differ')
    records = {}
    for art in ('a', 'b'):
        ids = arrays[art+'_source_ids']
        expected = [i for i in range(49) if spec['source_roster'][str(i)] == art]
        if ids.dtype != np.int64 or ids.shape != (len(expected),) or ids.tolist() != expected:
            raise ValueError('absolute same-art source IDs differ')
        shape = (len(expected), *spec['local_shape'])
        background, visible, censored = (arrays[art+'_'+name] for name in ('background_bits', 'visible', 'censored'))
        if (background.dtype != np.uint32 or background.shape != (*shape, 3)
                or visible.dtype != bool or visible.shape != shape or censored.dtype != bool or censored.shape != shape):
            raise ValueError('exact source context row counts, shapes and dtypes required')
        colors = np.ascontiguousarray(background).view(np.float32)
        if not np.isfinite(colors).all() or np.any((colors < 0) | (colors > 255)):
            raise ValueError('bounded finite float32 original background words required')
        records[art] = list(zip(ids.tolist(), background, visible, censored, strict=True))
    return records, arrays['translations'], arrays['drawing_ids']


def _context(records, background, position, visible, local_shape, exterior):
    bits, censored = contexts.context_bits(records, background, position, visible, local_shape)
    return dict(bits=bits, censored=censored, visible=visible,
        exterior=(visible & ~contexts.canvas(position, local_shape, visible.shape))
            if exterior else np.zeros(visible.shape, bool),
        background_bits=np.ascontiguousarray(background).view(np.uint32))


def classify_frame(supported, query, held, *, rows=DEFAULT_ROWS, **contract):
    """Losslessly encode the unchanged classifier, bounded by row-strip height.

    Source bitsets and both full B arrays remain associated with every screen
    coordinate. No both-exterior member is omitted or called a numerical no-op.
    Group rows exclude B, as in the primitive; full B words remain in this archive.
    """
    if type(rows) is not int or not 1 <= rows <= 256:
        raise ValueError('bounded row-strip height required')
    shape = supported.shape
    reason = np.empty(shape, np.uint8)
    states = np.empty(shape, np.uint8)
    totals = Counter()
    nested = {name: Counter() for name in ('reasons', 'query_states_on_supported', 'held_states_on_supported')}
    for top in range(0, shape[0], rows):
        bottom = min(shape[0], top+rows)
        chunk = dict(contract)
        for name in ('query_position', 'held_position'):
            x, y = contract[name]
            chunk[name] = (int(x), int(y)-top)
        sides = [None if side is None else {name: value[top:bottom] for name, value in side.items()}
            for side in (query, held)]
        result = classify_supported_population(supported[top:bottom], *sides, **chunk)
        a = result['arrays']
        reason[top:bottom] = a['reason']
        states[top:bottom] = a['query_state'] | (a['held_state'] << 3) | (a['held_self_missing'].astype(np.uint8) << 6)
        for name, value in result['counts'].items():
            if name in nested:
                nested[name].update(value)
            elif name != 'groups':
                totals[name] += value
    arrays = dict(reason=reason, packed_states=states)
    candidate = reason == REASONS['candidate']
    if query is not None:
        flags = np.zeros(shape, np.uint8)
        for side_index, (label, side) in enumerate((('query', query), ('held', held))):
            arrays[label+'_bits'] = side['bits']
            arrays[label+'_background_bits'] = side['background_bits']
            for offset, name in enumerate(('censored', 'exterior', 'visible')):
                flags |= side[name].astype(np.uint8) << (side_index*3+offset)
        arrays['packed_context_flags'] = flags
        selected = np.column_stack((query['bits'][candidate], held['bits'][candidate],
            query['exterior'][candidate], held['exterior'][candidate])).astype(np.uint64)
        keys, masses = np.unique(selected, axis=0, return_counts=True)
    else:
        keys, masses = np.empty((0, 4), np.uint64), np.empty(0, np.int64)
    arrays.update(group_keys=keys, group_counts=masses.astype(np.int64))
    totals['groups'] = len(keys)
    both_exterior = ((keys[:, 2:] == 1).all(-1)) if len(keys) else np.empty(0, bool)
    totals['both_exterior_candidates'] = int(masses[both_exterior].sum())
    totals['non_both_exterior_candidates'] = int(candidate.sum())-totals['both_exterior_candidates']
    counts = dict(totals, **{name: dict(value) for name, value in nested.items()})
    if (sum(counts['reasons'].values()) != supported.size
            or int(masses.sum()) != counts['candidate_occurrences']):
        raise ValueError('complete population mass partition differs')
    return dict(contract=dict(contract, screen_shape=list(shape)), counts=counts, arrays=arrays)


def collect_case(spec, source_item, directory, *, rows=DEFAULT_ROWS, source_factory=None,
                 query_factory=None, mask_reader=None):
    """Collect all121 support-selected frame memberships after global source freeze."""
    records, positions, identities = _load_source(source_item, spec)
    shape, local_shape = tuple(spec['screen_shape']), tuple(spec['local_shape'])
    matrices = np.repeat(np.eye(3)[None], 49, axis=0)
    matrices[:, :2, 2] = positions
    masks = spec['masks']
    if (len(masks) != 121 or type(spec['clean_confirmed']) is not bool
            or positions.shape != (49, 2) or positions.dtype != np.int64):
        raise ValueError('all121 masks, explicit clean declaration and integer original geometry required')
    directory.mkdir(parents=True, exist_ok=False)
    facade = provider = held = None
    previous = None
    frames, outputs = [], {}
    mask_reader = mask_reader or known_only
    for index, item in enumerate(masks):
        if item['output_index'] != index or item['array'] != 'known':
            raise ValueError('ordered all121 known-only masks required')
        verify_files({item['path']: item['sha256']})
        support = mask_reader(item['path'], shape)
        sid, art, position = geometry(index, matrices, identities.tolist())
        position = contexts.integer_position(position)
        clean, anchor = spec['clean_confirmed'], index % 5 == 0
        active = not (clean or anchor) and bool(support.any())
        query = held_context = None
        if active:
            if provider is None:
                provider = (query_factory or _query_factory)(spec)
                facade = (source_factory or _source_factory)(spec)
            if sid != previous:
                held = facade.source_observation(sid)
                if not isinstance(held, CompositeObservation):
                    held = CompositeObservation(**vars(held))
                if (observation_hash(held) != spec['source_hashes'][str(sid)]
                        or held.source_id != sid or held.time != sid/24 or held.drawing_id != art
                        or held.known_opaque.any() or held.known_transparent.any()
                        or not np.array_equal(contexts.source_position(held.local_to_screen), positions[sid])):
                    raise ValueError('bound held original changed during context collection')
                previous = sid
            held_context = _context(records[art], held.background, positions[sid], held.unoccluded,
                local_shape, spec['outside_known'][art])
            held_self_missing = (held_context['visible'] & contexts.canvas(positions[sid], local_shape, shape)
                & ((held_context['bits'] & (np.uint64(1) << np.uint64(sid))) == 0))
            if held_self_missing.any():
                raise ValueError('complete original context lacks held-self membership; entire case refused')
            query = _context(records[art], provider.background(index), position, provider.visibility,
                local_shape, spec['outside_known'][art])
        contract = dict(case_id=spec['key'], output_index=index, drawing_id=art,
            held_source_id=int(sid), source_ids=tuple(r[0] for r in records[art]),
            query_position=tuple(map(int, position)), held_position=tuple(map(int, positions[sid])),
            local_shape=local_shape, clean=clean, anchor=anchor,
            accepted_support_provenance=item['path']+'#known@'+item['sha256'],
            context_membership_confirmed=True, context_provenance=source_item['path']+'@'+source_item['sha256'],
            exterior_confirmed=spec['outside_known'][art],
            exterior_provenance=spec['outside_provenance'] if spec['outside_known'][art] else None)
        classified = classify_frame(support, query, held_context, rows=rows, **contract)
        path = directory/f'{index:05d}.npz'
        entry = contexts.save_arrays(path, **classified['arrays'])
        outputs[str(path.resolve())] = entry['sha256']
        frames.append(dict(output_index=index, contract=classified['contract'], counts=classified['counts'],
            supported_sha256=_array_sha(support), held_original_fingerprint=spec['source_hashes'][str(sid)],
            array_hashes={name: _array_sha(value) for name, value in classified['arrays'].items()},
            arrays_path=str(path.resolve()), arrays_sha256=entry['sha256'],
            logical_array_bytes=sum(value.nbytes for value in classified['arrays'].values())))
    report = dict(status='complete_source_only_supported_population', key=spec['key'], policy=POLICY,
        source_context=source_item, frames=frames, output_bindings=outputs,
        logical_array_bytes=sum(f['logical_array_bytes'] for f in frames),
        counts={name: sum(f['counts'][name] for f in frames) for name in
            ('total_pixels', 'accepted_supported', 'candidate_occurrences', 'both_exterior_candidates',
             'non_both_exterior_candidates')})
    atomic_json(directory/'report.json', report, exclusive=True)
    return dict(key=spec['key'], path=str((directory/'report.json').resolve()),
        sha256=contexts.sha(directory/'report.json'), output_bindings=outputs, counts=report['counts'])


def verify_case_outputs(item, spec, source_item):
    """Require complete frame/mass/artifact closure, without reading error or RGB."""
    verify_files({item['path']: item['sha256']})
    report = contexts.read(item['path'])
    if (report['status'] != 'complete_source_only_supported_population'
            or report['key'] != spec['key'] or report['policy'] != POLICY
            or report['source_context'] != source_item
            or [f['output_index'] for f in report['frames']] != list(range(121))):
        raise ValueError('complete unchanged all121-frame source-only case required')
    outputs, total = {}, Counter()
    for frame in report['frames']:
        index, contract, count = frame['output_index'], frame['contract'], frame['counts']
        sid = index*24//60
        if (contract['case_id'] != spec['key'] or contract['output_index'] != index
                or contract['held_source_id'] != sid or contract['drawing_id'] != spec['source_roster'][str(sid)]
                or contract['clean'] is not spec['clean_confirmed'] or contract['anchor'] is not (index % 5 == 0)
                or contract['screen_shape'] != spec['screen_shape']
                or set(count['reasons']) != set(REASONS)
                or count['total_pixels'] != int(np.prod(spec['screen_shape']))
                or sum(count['reasons'].values()) != count['total_pixels']
                or count['total_pixels']-count['reasons']['unsupported'] != count['accepted_supported']
                or count['candidate_occurrences'] != count['reasons']['candidate']
                or count['candidate_occurrences'] != count['both_exterior_candidates']+count['non_both_exterior_candidates']
                or frame['held_original_fingerprint'] != spec['source_hashes'][str(sid)]):
            raise ValueError('frame identity, source clock, support or complete reason partition differs')
        for name in ('query_states_on_supported', 'held_states_on_supported'):
            if set(count[name]) != set(SIDE_STATES) or sum(count[name].values()) != count['accepted_supported']:
                raise ValueError('full supported side-state partition differs')
        expected = (Path(item['path']).parent/f'{index:05d}.npz').resolve()
        if Path(frame['arrays_path']).resolve() != expected:
            raise ValueError('frame array path is not its exact ordered case artifact')
        outputs[str(expected)] = frame['arrays_sha256']
        total.update({name: count[name] for name in report['counts']})
    if (outputs != report['output_bindings'] or outputs != item['output_bindings']
            or dict(total) != report['counts'] or report['counts'] != item['counts']):
        raise ValueError('case artifact or total-count closure differs')
    return merge_bindings(outputs, {item['path']: item['sha256']})


def run(args, *, input_loader=None, source_collector=None, case_collector=None):
    """Single-process, all-source-first census; interrupted output is never complete."""
    started = time.monotonic()
    import cv2
    cv2.setNumThreads(1)
    output = Path(args.out).resolve()
    if output.exists():
        raise ValueError('fresh census directory required; partial evidence is preserved')
    inputs = (input_loader or load_inputs)()
    validate_pack(inputs['cases'])
    plan = resource_plan(inputs['cases'], args.rows)
    if (plan['peak_planning_bytes'] > MAX_MEMORY or plan['uncompressed_output_bound'] > MAX_OUTPUT
            or shutil.disk_usage(output.parent).free < plan['uncompressed_output_bound']):
        raise ValueError('conservative census memory/storage refusal; no source accessed')
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != digest for name, digest in inputs['producers'].items()):
        raise ValueError('accepted source producer changed before freeze')
    design = dict(status='all_twelve_frozen_before_original_access', policy=POLICY,
        cases=inputs['cases'], source_dependency_bindings=inputs['bindings'],
        producers=producers, accepted_receipts=inputs['accepted_receipts'], resource_plan=plan)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_hash = contexts.sha(output/'suite-design.json')

    def closure(extra):
        verify_files(merge_bindings(inputs['bindings'], extra))
        verify_producers(output, producers)
        if contexts.sha(output/'suite-design.json') != design_hash:
            raise ValueError('frozen all-twelve census design changed')

    sources, bindings = {}, {}
    for key, spec in sorted(inputs['cases'].items()):
        item = (source_collector or collect_sources)(spec, output/'sources'/key)
        if item['key'] != key:
            raise ValueError('source completion substituted another case')
        sources[key] = item
        bindings = merge_bindings(bindings, {item['path']: item['sha256'], item['arrays_path']: item['arrays_sha256']})
    validate_pack(sources)
    closure(bindings)
    atomic_json(output/'all-sources-frozen.json', dict(status='all_twelve_complete_before_any_query',
        cases=sources, bindings=bindings, suite_design_sha256=design_hash), exclusive=True)
    bindings[str(output/'all-sources-frozen.json')] = contexts.sha(output/'all-sources-frozen.json')
    completed = {}
    for key, spec in sorted(inputs['cases'].items()):
        closure(bindings)
        item = (case_collector or collect_case)(spec, sources[key], output/'cases'/key, rows=args.rows)
        if item['key'] != key or key in completed:
            raise ValueError('query completion substituted or duplicated a case')
        completed[key] = item
        bindings = merge_bindings(bindings, verify_case_outputs(item, spec, sources[key]))
        print(key, 'supported population complete', item['counts'], flush=True)
    validate_pack(completed)
    closure(bindings)
    report = dict(status='complete_source_only_supported_census', policy=POLICY,
        cases=completed, source_cases=sources, suite_design_sha256=design_hash,
        output_bindings=bindings, all_bound_files_unchanged=True,
        all_twelve_sources_frozen_before_query_contexts=True, resource_plan=plan,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=DEFAULT_ROWS)
    run(parser.parse_args())
