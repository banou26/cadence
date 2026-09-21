"""Freeze clean display query demand without target RGB, errors or envelope solves."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np

from cadence.clean_display_families import NOT_CANDIDATE, UNSEEN, OBSERVED
from cadence.clean_opaque_components import _array_sha
from probes import collect_clean_display_families as source_census
from probes.audit_v15_scenes import geometry, inside
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import freeze_producers, verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings, producer_bindings
from probes.run_regression import atomic_json, validate_pack


ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT/'work/regression/source-diagnostics/clean-display-families-v1'
CENSUS_PINS = {
    str(CENSUS/'report.json'): '4e197345e9b11581ebf778dd3bb0cbb8f35ee8bd2cd7c91c74bc8b400502b7ef',
    str(CENSUS/'suite-design.json'): '560bf1532b241a1104b004f4d1e967a0806dc98281b31da3ec082c5e706f639c',
}
SOURCE_REVIEW = ROOT/'work/regression/source-diagnostics/clean-display-families-independent-v1/report.json'
SOURCE_REVIEW_PINS = {
    str(SOURCE_REVIEW): '409acd59191c844cd299f17eeb712d637e89d079c0a2a63751ae166ab7299f51',
    str(SOURCE_REVIEW.parent/'inputs-frozen.json'): 'd04728899fcf8414f57101f6d3e22365b9574eec8de2a331d5944428a619ae62',
}
PROTOCOL = 'probes/clean_display_demand_collection_protocol.md'
NEW_PRODUCERS = {PROTOCOL, 'probes/collect_clean_display_demands.py',
                 'eval/test_clean_display_demand_collection.py'}
MAX_UNKNOWN_PER_CASE = 2_000_000
REQUESTED, OCCLUDED, OUTSIDE, NONCANDIDATE, UNSEEN_SOURCE = range(5)
REASONS = dict(requested=REQUESTED, occluded=OCCLUDED, outside_canvas=OUTSIDE,
               canonical_supported=NONCANDIDATE, unseen_source=UNSEEN_SOURCE)
FIELDS = {'frame_ptr', 'screen_flat_index', 'canonical_flat_index', 'reason', 'request_id',
          'request_family_id', 'request_background_bits', 'request_occurrences',
          'request_anchor_occurrences'}
FAMILY_FIELDS = ('candidate_mask', 'state', 'family_id', 'family_offsets',
                 'family_equation_ids', 'equation_bits', 'source_ids', 'source_times', 'translations')
POLICY = dict(schema='clean_display_query_demand_collection_v1', population='all twelve fixed cases and121 outputs',
    support_selection='only complement of accepted V25 known masks',
    request_key='case, artwork, exact source family ID and three float32 background bit patterns',
    candidate_support_modified=False, target_rgb_access=False, error_array_access=False,
    supplied_query_background_and_visibility_access=True, source_census_complete_before_query_access=True,
    grain_disabled=True, zero_unknown_frames_skip_context=True, maximum_unknown_per_clean_case=MAX_UNKNOWN_PER_CASE,
    all_twelve_demands_frozen_before_any_envelope=True, envelope_access=False, lp_access=False,
    renderer_invoked=False, quality_claim=False)


def _readonly(value):
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def load_inputs(census=CENSUS, *, pins=CENSUS_PINS, source_inputs=None,
                review=SOURCE_REVIEW, review_pins=SOURCE_REVIEW_PINS):
    """Metadata and source/support bindings only; no query provider construction."""
    census = Path(census).resolve()
    for path in (census/'report.json', census/'suite-design.json'):
        if pins.get(str(path)) != sha(path):
            raise ValueError('completed fixed source census receipt changed')
    report, design = read(census/'report.json'), read(census/'suite-design.json')
    validate_pack(report['cases']); validate_pack(design['cases'])
    if (report['status'] != 'complete_source_only_census' or report['policy'] != source_census.POLICY
            or design['policy'] != source_census.POLICY
            or report['suite_design_sha256'] != sha(census/'suite-design.json')
            or report['all_original_rosters_verified'] is not True
            or report['all_twelve_source_contracts_frozen_before_original_access'] is not True):
        raise ValueError('complete all-twelve source census required before query demand')
    source_inputs = source_census.load_inputs() if source_inputs is None else source_inputs
    if (source_inputs['cases'] != design['cases']
            or source_inputs['bindings'] != design['source_dependency_bindings']
            or source_inputs['accepted_receipts'] != design['accepted_receipts']
            or source_inputs['corpus_sha256'] != design['corpus_sha256']):
        raise ValueError('source census differs from unchanged accepted source dependencies')
    outputs = {}
    for key, item in report['cases'].items():
        outputs = merge_bindings(outputs, source_census.verify_case_outputs(item, design['cases'][key]))
    if outputs != report['output_bindings']:
        raise ValueError('complete source census output closure differs')
    verify_producers(census, design['producers'])
    bindings = merge_bindings(source_inputs['bindings'], outputs, pins,
                             producer_bindings(census, design['producers']))
    review = Path(review).resolve()
    review_freeze = review.parent/'inputs-frozen.json'
    for path in (review, review_freeze):
        if review_pins.get(str(path)) != sha(path):
            raise ValueError('independent source artifact review receipt changed')
    reviewed, frozen = read(review), read(review_freeze)
    validate_pack(reviewed['cases'])
    if (reviewed['status'] != 'complete_independent_source_artifact_review'
            or reviewed['source'] != str(census) or frozen['source'] != str(census)
            or reviewed['source_report_sha256'] != pins[str(census/'report.json')]
            or reviewed['source_design_sha256'] != pins[str(census/'suite-design.json')]
            or reviewed['inputs_frozen_sha256'] != sha(review_freeze)
            or reviewed['all_bound_files_unchanged'] is not True or reviewed['all_twelve_cases_checked'] is not True
            or reviewed['bindings'] != frozen['bindings'] or reviewed['policy'] != frozen['policy']
            or any(reviewed['bindings'].get(path) != value for path, value in bindings.items())):
        raise ValueError('independent census recount does not bind the complete source closure')
    bindings = merge_bindings(bindings, reviewed['bindings'], review_pins)
    accepted = Path(design['accepted_run'])
    native = read(accepted/'review/report.json')
    independent_paths = [p for p in design['accepted_receipts'] if p != str(accepted/'review/report.json')]
    if len(independent_paths) != 1:
        raise ValueError('one fixed independent accepted review required')
    independent = read(independent_paths[0])
    cases = {}
    for key, spec in sorted(design['cases'].items()):
        item = report['cases'][key]
        case_report_path = Path(item['report_path'])
        case_report = read(case_report_path)
        families = {}
        for art in ('a', 'b'):
            role = case_report['files'][art]['evidence']
            path = inside(role['path'], case_report_path.parent)
            families[art] = dict(path=str(path), sha256=role['sha256'])
        masks = []
        for index in range(121):
            path = accepted/'review'/key/'maps'/f'{index:05d}.npz'
            digest = native['verified_output_bindings'].get(str(path))
            if digest is None or independent['bindings'].get(str(path)) != digest:
                raise ValueError('all121 support containers require both accepted bindings')
            bindings = merge_bindings(bindings, {str(path): digest})
            masks.append(dict(path=str(path), sha256=digest, output_index=index, array='known'))
        cases[key] = dict(key=key, source_spec=spec, family_inputs=families, masks=masks,
                         source_census_report_path=str(case_report_path), source_census_report_sha256=item['report_sha256'])
    verify_files(bindings)
    return dict(cases=cases, bindings=bindings, producers=design['producers'],
        source_census=str(census), source_census_pins=pins, source_review_pins=review_pins,
        corpus_sha256=design['corpus_sha256'])


def known_only(path, shape):
    """NPZ access is deliberately lazy: never decode the neighboring error member."""
    with np.load(path, allow_pickle=False) as archive:
        known = archive['known']
    if known.dtype != bool or known.shape != tuple(shape):
        raise ValueError('accepted boolean support mask shape differs')
    return _readonly(known)


def source_geometry(contract):
    spec = contract['source_spec']
    tables, owners, translations, times = {}, {}, {}, {}
    for art, item in contract['family_inputs'].items():
        verify_files({item['path']: item['sha256']})
        with np.load(item['path'], allow_pickle=False) as archive:
            table = {name: archive[name] for name in FAMILY_FIELDS}
        expected = [i for i in range(49) if spec['source_roster'][str(i)] == art]
        if (table['source_ids'].tolist() != expected
                or table['source_times'].shape != (len(expected),)
                or table['translations'].shape != (len(expected), 2)
                or table['translations'].dtype != np.int64
                or table['family_id'].shape != tuple(spec['local_shape'])
                or table['candidate_mask'].dtype != bool
                or table['state'].shape != tuple(spec['local_shape'])):
            raise ValueError('complete source family geometry differs')
        for row, sid in enumerate(expected):
            if sid in owners or table['source_times'][row] != sid/24:
                raise ValueError('fixed chronological24fps original geometry required')
            owners[sid], translations[sid], times[sid] = art, table['translations'][row], table['source_times'][row]
        tables[art] = table
    if set(owners) != set(range(49)) or set(tables) != {'a', 'b'}:
        raise ValueError('complete49-source two-art geometry required')
    matrices = []
    for sid in range(49):
        matrix = np.eye(3)
        matrix[:2, 2] = translations[sid]
        if any(int(v) != int(t) for v, t in zip(matrix[:2, 2], translations[sid])):
            raise ValueError('source translation cannot reproduce original float64 geometry')
        matrices.append(matrix)
    return tables, matrices, [owners[i] for i in range(49)]


def _query_provider(spec):
    """The only fixture adapter: supplied B and unoccluded visibility, no render."""
    from eval.regression_fixture import make_regression_case
    case = make_regression_case(**spec['fixture_kwargs'])
    front = np.asarray(case.truth._occluder[1])
    if (front.shape != tuple(spec['screen_shape']) or not np.isfinite(front).all()
            or np.any(front < 0) or np.any(front > 1)):
        raise ValueError('finite supplied foreground coverage in[0,1] required')
    visible = _readonly(front == 0)
    return SimpleNamespace(visibility=lambda index: visible,
                           background=lambda index: case.truth.background_at(index/60))


def _locations(flat, position, local_shape, screen_shape):
    sh, sw = screen_shape
    h, w = local_shape
    dx, dy = map(int, position)
    x, y = flat % sw, flat//sw
    selected = ((x >= max(0, dx)) & (x < min(sw, dx+w))
                & (y >= max(0, dy)) & (y < min(sh, dy+h)))
    canonical = np.full(len(flat), -1, np.int64)
    canonical[selected] = (y[selected]-dy)*w+x[selected]-dx
    return selected, canonical


def _finalize(chunks, requests, anchor_requests):
    lengths = np.array([len(row['screen_flat_index']) for row in chunks], np.int64)
    arrays = dict(frame_ptr=np.r_[0, np.cumsum(lengths)])
    for name, dtype in (('screen_flat_index', np.int64), ('canonical_flat_index', np.int64), ('reason', np.uint8)):
        arrays[name] = np.concatenate([row[name] for row in chunks]).astype(dtype)
    keys = np.concatenate(requests) if requests else np.empty((0, 4), np.uint32)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    anchors = np.concatenate(anchor_requests) if anchor_requests else np.empty(0, bool)
    arrays['request_id'] = np.full(len(arrays['reason']), -1, np.int32)
    arrays['request_id'][arrays['reason'] == REQUESTED] = inverse
    arrays.update(request_family_id=unique[:, 0].astype(np.int32),
        request_background_bits=unique[:, 1:], request_occurrences=np.bincount(inverse, minlength=len(unique)),
        request_anchor_occurrences=np.bincount(inverse[anchors], minlength=len(unique)))
    return {name: _readonly(value) for name, value in arrays.items()}


def collect_demands(contract, tables, matrices, owners, *, mask_reader=None, provider_factory=None):
    """Collect all121 support-selected records; never call a solver or target renderer."""
    spec = contract['source_spec']
    shape, local_shape = tuple(spec['screen_shape']), tuple(spec['local_shape'])
    clean = spec['clean_confirmed']
    mask_reader = known_only if mask_reader is None else mask_reader
    provider_factory = _query_provider if provider_factory is None else provider_factory
    if (type(clean) is not bool or len(contract['masks']) != 121 or len(matrices) != 49
            or owners != [spec['source_roster'][str(i)] for i in range(49)]):
        raise ValueError('explicit clean condition and all121 accepted masks required')
    chunks = {art: [] for art in ('a', 'b')}
    requests, anchor_requests = {art: [] for art in chunks}, {art: [] for art in chunks}
    frames, provider, total_unknown = [], None, 0
    for index, item in enumerate(contract['masks']):
        if item['output_index'] != index or item['array'] != 'known':
            raise ValueError('fixed ordered known-only output masks required')
        known = mask_reader(item['path'], shape)
        if known.dtype != bool or known.shape != shape:
            raise ValueError('accepted known-only mask differs')
        known = _readonly(known)
        flat = np.flatnonzero(~known)
        sid, art, position = geometry(index, matrices, owners)
        coincident = index % 5 == 0
        record = dict(output_index=index, source_id=sid, drawing_id=art, position=position.tolist(),
            coincident_original=coincident, support_sha256=_array_sha(known), unknown_count=len(flat),
            background_sha256=None, visibility_sha256=None, requested_count=0, reason_counts={})
        empty = dict(screen_flat_index=np.empty(0, np.int64), canonical_flat_index=np.empty(0, np.int64),
                     reason=np.empty(0, np.uint8))
        per_art = {identity: empty for identity in chunks}
        if not clean:
            record.update(status='grain_disabled', reason_counts={'grain_disabled': len(flat)})
        elif not len(flat):
            record.update(status='zero_unknown', reason_counts={name: 0 for name in REASONS})
        else:
            total_unknown += len(flat)
            if total_unknown > MAX_UNKNOWN_PER_CASE:
                raise ValueError('complete clean unknown population exceeds fixed memory cap; no truncation')
            if provider is None:
                provider = provider_factory(spec)
            visible = np.asarray(provider.visibility(index))
            if visible.dtype != bool or visible.shape != shape:
                raise ValueError('supplied query visibility shape or dtype differs')
            visible = _readonly(visible)
            record['visibility_sha256'] = _array_sha(visible)
            in_canvas, canonical = _locations(flat, position, local_shape, shape)
            reasons = np.full(len(flat), OUTSIDE, np.uint8)
            table = tables[art]
            local = canonical[in_canvas]
            state = table['state'].ravel()[local]
            family = table['family_id'].ravel()[local]
            candidate = table['candidate_mask'].ravel()[local]
            if (np.any(~np.isin(state, [NOT_CANDIDATE, UNSEEN, OBSERVED]))
                    or np.any((state == OBSERVED) != (family >= 0))
                    or np.any(candidate != (state != NOT_CANDIDATE))):
                raise ValueError('clean source family state and candidate availability differ')
            reasons[in_canvas] = np.where(state == NOT_CANDIDATE, NONCANDIDATE,
                                         np.where(state == UNSEEN, UNSEEN_SOURCE, REQUESTED))
            reasons[~visible.ravel()[flat]] = OCCLUDED
            selected = reasons == REQUESTED
            if selected.any():
                background = np.asarray(provider.background(index))
                if (background.dtype != np.float32 or background.shape != (*shape, 3)
                        or not np.isfinite(background).all() or np.any(background < 0) or np.any(background > 255)):
                    raise ValueError('exact bounded float32 supplied query background required')
                background = _readonly(background)
                record['background_sha256'] = _array_sha(background)
                b = background.reshape(-1, 3)[flat[selected]].view(np.uint32)
                f = table['family_id'].ravel()[canonical[selected]].astype(np.uint32)
                requests[art].append(np.column_stack((f, b)))
                anchor_requests[art].append(np.full(int(selected.sum()), coincident, bool))
            record.update(status='clean_unknown_partitioned', requested_count=int(selected.sum()),
                          reason_counts={name: int((reasons == code).sum()) for name, code in REASONS.items()})
            per_art[art] = dict(screen_flat_index=flat, canonical_flat_index=canonical, reason=reasons)
        frames.append(record)
        for identity in chunks:
            chunks[identity].append(per_art[identity])
    arrays = {art: _finalize(chunks[art], requests[art], anchor_requests[art]) for art in chunks}
    return arrays, frames


def collect_case(task):
    key, contract, output = task
    output = Path(output)
    cv2.setNumThreads(1)
    if contract['key'] != key:
        raise ValueError('frozen demand case identity differs')
    bindings = {item['path']: item['sha256'] for item in contract['masks']}
    bindings.update({item['path']: item['sha256'] for item in contract['family_inputs'].values()})
    verify_files(bindings)
    tables, matrices, owners = source_geometry(contract)
    arrays, frames = collect_demands(contract, tables, matrices, owners)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for art, data in arrays.items():
        path = output/('demands-'+art+'.npz')
        np.savez_compressed(path, **data)
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != FIELDS or any(_array_sha(archive[k]) != _array_sha(v) for k, v in data.items()):
                raise ValueError('persisted demand arrays differ from exact collected bytes')
        files[art] = dict(path=path.name, sha256=sha(path))
    verify_files(bindings)
    report = dict(status='all121_demands_collected_without_envelopes', key=key, policy=POLICY,
        contract=contract, files=files, frames=frames,
        unknown_occurrences=sum(f['unknown_count'] for f in frames),
        requested_occurrences=sum(f['requested_count'] for f in frames),
        unique_requests=sum(len(a['request_family_id']) for a in arrays.values()),
        envelope_access=False, lp_access=False, target_rgb_access=False, error_array_access=False)
    atomic_json(output/'report.json', report, exclusive=True)
    item = dict(key=key, report_path=str((output/'report.json').resolve()), report_sha256=sha(output/'report.json'))
    verify_case_outputs(item, contract)
    print(key+': frozen query requests='+str(report['unique_requests'])+' occurrences='+str(report['requested_occurrences']), flush=True)
    return key, item


def verify_case_outputs(item, contract):
    path = Path(item['report_path']).resolve()
    bindings = {str(path): item['report_sha256']}
    verify_files(bindings)
    report = read(path)
    if (report['key'] != item['key'] or item['key'] != contract['key'] or report['contract'] != contract
            or report['policy'] != POLICY or report['status'] != 'all121_demands_collected_without_envelopes'
            or [f['output_index'] for f in report['frames']] != list(range(121))
            or set(report['files']) != {'a', 'b'} or any(report[k] is not False for k in
                ('envelope_access', 'lp_access', 'target_rgb_access', 'error_array_access'))):
        raise ValueError('complete no-envelope demand receipt differs')
    tables, matrices, owners = source_geometry(contract)
    expected_unknown = []
    for index, frame in enumerate(report['frames']):
        sid, art, position = geometry(index, matrices, owners)
        mask = contract['masks'][index]
        if mask['output_index'] != index or mask['array'] != 'known':
            raise ValueError('fixed known-only frame order differs')
        verify_files({mask['path']: mask['sha256']})
        known = known_only(mask['path'], contract['source_spec']['screen_shape'])
        unknown_count = int((~known).sum())
        flat = (np.flatnonzero(~known) if contract['source_spec']['clean_confirmed'] else np.empty(0, np.int64))
        expected_unknown.append(flat)
        if (frame['source_id'] != sid or frame['drawing_id'] != art or frame['position'] != position.tolist()
                or frame['coincident_original'] is not (index % 5 == 0)
                or frame['support_sha256'] != _array_sha(known) or frame['unknown_count'] != unknown_count
                or frame['requested_count'] < 0 or frame['requested_count'] > unknown_count
                or sum(frame['reason_counts'].values()) != unknown_count):
            raise ValueError('complete support-selected frame provenance differs')
        if not contract['source_spec']['clean_confirmed'] and (
                frame['status'] != 'grain_disabled' or frame['background_sha256'] is not None
                or frame['visibility_sha256'] is not None or frame['requested_count'] != 0
                or frame['reason_counts'] != {'grain_disabled': unknown_count}):
            raise ValueError('grain context access must remain disabled')
        if contract['source_spec']['clean_confirmed']:
            if not unknown_count:
                if (frame['status'] != 'zero_unknown' or frame['background_sha256'] is not None
                        or frame['visibility_sha256'] is not None
                        or frame['reason_counts'] != {name: 0 for name in REASONS}):
                    raise ValueError('zero-unknown frame must retain explicit zero context demand')
            elif (frame['status'] != 'clean_unknown_partitioned'
                    or not isinstance(frame['visibility_sha256'], str) or len(frame['visibility_sha256']) != 64
                    or ((frame['background_sha256'] is not None) != (frame['requested_count'] > 0))):
                raise ValueError('used query context provenance differs from frame demand')
    total_requests, total_occurrences = 0, 0
    for art, entry in report['files'].items():
        if entry['path'] != 'demands-'+art+'.npz' or set(entry) != {'path', 'sha256'}:
            raise ValueError('demand artifact identity differs')
        target = inside(entry['path'], path.parent)
        bindings[str(target)] = entry['sha256']
        verify_files(bindings)
        with np.load(target, allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        if set(data) != FIELDS:
            raise ValueError('complete demand array schema required')
        ptr, rid = data['frame_ptr'], data['request_id']
        count = len(data['request_family_id'])
        if (ptr.dtype != np.int64 or ptr.shape != (122,) or ptr[0] != 0 or ptr[-1] != len(rid)
                or np.any(np.diff(ptr) < 0) or rid.dtype != np.int32
                or data['request_background_bits'].dtype != np.uint32
                or data['request_background_bits'].shape != (count, 3)
                or data['request_family_id'].dtype != np.int32 or np.any(data['request_family_id'] < 0)
                or data['reason'].dtype != np.uint8 or np.any(data['reason'] > UNSEEN_SOURCE)
                or data['screen_flat_index'].dtype != np.int64 or data['canonical_flat_index'].dtype != np.int64
                or any(data[k].shape != rid.shape for k in ('reason', 'screen_flat_index', 'canonical_flat_index'))
                or np.any((rid >= 0) != (data['reason'] == REQUESTED)) or np.any(rid >= count) or np.any(rid < -1)):
            raise ValueError('complete frame/occurrence/request association differs')
        if not np.array_equal(data['request_occurrences'], np.bincount(rid[rid >= 0], minlength=count)):
            raise ValueError('request occurrence census differs')
        colors = np.ascontiguousarray(data['request_background_bits']).view(np.float32)
        if (np.any(data['request_occurrences'] <= 0) or not np.isfinite(colors).all()
                or np.any(colors < 0) or np.any(colors > 255)):
            raise ValueError('request table contains unused keys or invalid query backgrounds')
        keys = np.column_stack((data['request_family_id'].astype(np.uint32), data['request_background_bits']))
        if not np.array_equal(keys, np.unique(keys, axis=0)):
            raise ValueError('exact request keys must be sorted and unique')
        expected_rows = [f['unknown_count'] if contract['source_spec']['clean_confirmed'] and f['drawing_id'] == art else 0
                         for f in report['frames']]
        if not np.array_equal(np.diff(ptr), expected_rows):
            raise ValueError('some clean unknown occurrences were omitted')
        anchor_requests = []
        for index, frame in enumerate(report['frames']):
            start, stop = ptr[index:index+2]
            if stop == start:
                continue
            flat = data['screen_flat_index'][start:stop]
            _, canonical = _locations(flat, frame['position'], contract['source_spec']['local_shape'],
                                      contract['source_spec']['screen_shape'])
            if not np.array_equal(flat, expected_unknown[index]) or not np.array_equal(
                    canonical, data['canonical_flat_index'][start:stop]):
                raise ValueError('unknown screen/canonical indices differ from accepted support and source geometry')
            reasons = data['reason'][start:stop]
            selected = rid[start:stop]
            if (frame['requested_count'] != int((selected >= 0).sum())
                    or frame['reason_counts'] != {name: int((reasons == code).sum()) for name, code in REASONS.items()}):
                raise ValueError('per-frame request count or reason histogram differs')
            requested = selected >= 0
            sites = canonical[requested]
            table = tables[art]
            if (np.any(sites < 0) or np.any(sites >= table['family_id'].size)
                    or np.any(table['state'].ravel()[sites] != OBSERVED)
                    or not table['candidate_mask'].ravel()[sites].all()
                    or not np.array_equal(data['request_family_id'][selected[requested]],
                                          table['family_id'].ravel()[sites])):
                raise ValueError('requested family differs from observed same-art canonical source evidence')
            if frame['coincident_original']:
                anchor_requests.extend(selected[selected >= 0].tolist())
        if not np.array_equal(data['request_anchor_occurrences'], np.bincount(anchor_requests, minlength=count)):
            raise ValueError('source-anchor request mass differs')
        total_requests += count
        total_occurrences += int((rid >= 0).sum())
    if (total_requests != report['unique_requests'] or total_occurrences != report['requested_occurrences']
            or total_occurrences != sum(f['requested_count'] for f in report['frames'])
            or report['unknown_occurrences'] != sum(f['unknown_count'] for f in report['frames'])):
        raise ValueError('complete query demand totals differ')
    verify_files(bindings)
    return bindings


def freeze_design(inputs, output):
    validate_pack(inputs['cases'])
    verify_files(inputs['bindings'])
    output.mkdir(parents=True, exist_ok=False)
    producers = freeze_producers(output, set(inputs['producers']) | NEW_PRODUCERS)
    if any(producers[name] != value for name, value in inputs['producers'].items()):
        raise ValueError('frozen source census producer changed')
    design = dict(status='all_twelve_inputs_frozen_before_query_contexts', policy=POLICY,
        cases=inputs['cases'], bindings=inputs['bindings'], producers=producers,
        source_census=inputs['source_census'], source_census_pins=inputs['source_census_pins'],
        source_review_pins=inputs['source_review_pins'],
        corpus_sha256=inputs['corpus_sha256'])
    atomic_json(output/'suite-design.json', design, exclusive=True)
    return design, sha(output/'suite-design.json')


def finish(output, design, design_sha, completed, started):
    validate_pack(completed)
    if set(completed) != set(design['cases']):
        raise ValueError('all twelve query demand cases must finish before envelopes')
    bindings = {}
    for key, item in sorted(completed.items()):
        bindings = merge_bindings(bindings, verify_case_outputs(item, design['cases'][key]))
    verify_files(design['bindings']); verify_files(bindings)
    verify_producers(output, design['producers'])
    if sha(output/'suite-design.json') != design_sha:
        raise ValueError('demand input freeze changed')
    report = dict(status='all_twelve_demands_frozen_before_any_envelope', policy=POLICY,
        cases=completed, output_bindings=bindings, suite_design_sha256=design_sha,
        all121_outputs_per_case=True, envelope_access=False, lp_access=False,
        target_rgb_access=False, error_array_access=False, quality_claim=False,
        elapsed_seconds=time.monotonic()-started)
    atomic_json(output/'report.json', report, exclusive=True)
    return report


def run(args):
    output = args.out.resolve()
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2):
        raise ValueError('fresh demand output and one or two workers required')
    started = time.monotonic()
    inputs = load_inputs()
    design, design_sha = freeze_design(inputs, output)
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = [(key, contract, output/'cases'/key) for key, contract in sorted(design['cases'].items())]
        for future in as_completed([pool.submit(collect_case, task) for task in tasks]):
            key, item = future.result()
            if key not in design['cases'] or key in completed or item['key'] != key:
                raise ValueError('duplicate or substituted query case')
            completed[key] = item
    return finish(output, design, design_sha, completed, started)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    run(parser.parse_args())
