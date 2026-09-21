"""Frozen six-scene, twelve-case regression audit with explicit coverage.

All candidates, shared settings and optional previous-audit maps are bound
before any oracle scoring. Contextual RGB availability is not matte recovery.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes.audit_v15_scenes import (inside, geometry, compose, screen_field,
    add_observed_count, bounded_bad_mask, verify_audit_producers, load_arrays)
from probes.audit_v11_conditioned_grain import read, write, sha
from probes.audit_occupancy_graph import rgb8, array_sha
from probes.audit_v12_candidate import canonical_risks, error_rows
from probes.audit_v11_complexity import FIELDS
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _observation_hash

SCENES = ('entry', 'platform', 'desk', 'coast', 'forest-scout', 'courtyard-lift')
CASE_KEYS = {scene+'-'+condition for scene in SCENES for condition in ('clean', 'grain')}
AMPLIFICATION_ALLOWANCE = 1e-4
REGRESSION_POLICY = dict(schema='dual_baseline_amplification_v1', error_threshold=4,
    common_already_bad_amplification_allowance=AMPLIFICATION_ALLOWANCE,
    amplification_units='absolute0..255 max-channel error; numerical allowance, not perceptual tolerance',
    amplification_rule='previous error>4 and current error-previous error>allowance on common support',
    comparisons='permanent baseline and optional previous candidate must both pass independently',
    failures=['common_newly_bad', 'common_already_bad_amplified', 'newly_supported_bad', 'support_lost'])
REQUIRED_PRODUCERS = {'probes/audit_regression.py', 'eval/test_regression_audit.py',
    'eval/regression_fixture.py', 'cadence/contextual_composite.py',
    'probes/audit_v15_scenes.py', 'probes/hd_video.py'}


def require_complete_pack(marker):
    if (marker.get('status') != 'complete' or set(marker.get('cases', {})) != CASE_KEYS
            or not marker.get('all_candidates_fixed_before_any_oracle_scoring')):
        raise ValueError('all twelve clean/grain cases across six distinct scenes must freeze before scoring')


def bind_hash(checked, path, expected):
    path = str(Path(path).resolve())
    if path in checked and checked[path] != expected:
        raise ValueError('conflicting duplicate file binding: '+path)
    if sha(path) != expected:
        raise ValueError('frozen binding changed: '+path)
    checked[path] = expected


def verify_suite(run):
    run = run.resolve()
    marker_sha256 = sha(run/'all-fits-frozen.json')
    marker = read(run/'all-fits-frozen.json')
    require_complete_pack(marker)
    if not REQUIRED_PRODUCERS.issubset(marker.get('producers', {})):
        raise ValueError('regression auditor, context model and fixture producers must be bound')
    checked = {}
    def check(path, expected):
        bind_hash(checked, path, expected)
    design_path = inside(marker['suite_design_path'], run)
    check(design_path, marker['suite_design_sha256'])
    design = read(design_path)
    profile_design = design.get('profile_recovery')
    if profile_design is not None:
        from probes.regression_profile_stage import POLICY, PRODUCERS
        if (profile_design != dict(enabled=True, policy=POLICY)
                or not PRODUCERS.issubset(marker['producers'])):
            raise ValueError('optional profile policy and producers must freeze before any case')
    context_design = design.get('profile_context')
    if context_design is not None:
        from probes.regression_context_stage import PRODUCERS, study_design
        if (profile_design is None or context_design != study_design(context_design['study_path'])
                or not PRODUCERS.issubset(marker['producers'])):
            raise ValueError('one optional context study and its producers must freeze before every case')
        check(context_design['study_path'], context_design['study_sha256'])
    corpus_hash = hashlib.sha256(json.dumps(design['corpus'], sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if corpus_hash != design['corpus_sha256']:
        raise ValueError('standing query corpus fingerprint differs')
    for name, digest in design['corpus']['producers'].items():
        if marker['producers'].get(name) != digest:
            raise ValueError('query corpus producer differs from candidate producer binding')
    check(marker['baseline_index'], marker['baseline_index_sha256'])
    baseline_index = read(marker['baseline_index'])
    if (baseline_index.get('status') != 'complete' or set(baseline_index.get('cases', {})) != CASE_KEYS
            or baseline_index.get('corpus_sha256') != corpus_hash):
        raise ValueError('permanent baseline index differs from standing corpus')
    for row in baseline_index['cases'].values():
        check(row['path'], row['sha256'])
    for name, digest in marker['producers'].items():
        check(inside(name, ROOT), digest)
        check(inside(name, run/'producers'), digest)
    cases = {}
    for key in sorted(CASE_KEYS):
        row = marker['cases'][key]
        path = inside(row['fit_path'], run)
        check(path, row['fit_sha256'])
        fit = read(path)
        scene, condition = key.rsplit('-', 1)
        if (fit['scene_id'] != scene or fit['condition'] != condition
                or fit['role'] != 'regression' or fit['fixture_kwargs']['scene_id'] != scene):
            raise ValueError('fixed regression scene/condition identity changed')
        sigma = fit['fixture_kwargs']['noise_sigma']
        if (isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not np.isfinite(sigma)
                or (sigma != 0 if condition == 'clean' else sigma <= 0)):
            raise ValueError('declared clean/grain condition mismatch')
        if set(fit['source_hashes']) != {str(i) for i in range(49)}:
            raise ValueError('all49 original source fingerprints required')
        required = {stage+'-'+identity for stage in ('baseline', 'current', 'contextual') for identity in ('a', 'b')}
        required |= {stage+'-diagnostics-'+identity for stage in ('baseline', 'current') for identity in ('a', 'b')}
        if not required.issubset(fit['files']) or set(fit['contextual_reports']) != {'a', 'b'}:
            raise ValueError('baseline/current arrays, states and frozen contextual evidence required')
        if set(fit['outside_known']) != {'a', 'b'} or any(type(x) is not bool for x in fit['outside_known'].values()):
            raise ValueError('explicit outside-canvas support declarations required')
        for value in fit['files'].values():
            check(inside(value['path'], path.parent), value['sha256'])
        for filename, digest in fit['imported_files'].items():
            check(filename, digest)
        if ('profile_recovery' in fit) != (profile_design is not None):
            raise ValueError('optional profile policy must be identical across all twelve cases')
        if profile_design is not None:
            from probes.regression_profile_stage import verify_profile_bindings
            verify_profile_bindings(path.parent, fit)
        if ('profile_context' in fit) != (context_design is not None):
            raise ValueError('optional context study must be identical across all twelve cases')
        if context_design is not None:
            from probes.regression_context_stage import verify_context_bindings
            verify_context_bindings(path.parent, fit, design=context_design)
        cases[key] = path, fit
    check(run/'all-fits-frozen.json', marker_sha256)
    return dict(marker, corpus_sha256=corpus_hash), cases, checked


def validate_reference_metadata(report, fit):
    if (report.get('fixture_kwargs') != fit['fixture_kwargs']
            or report.get('source_hashes') != fit['source_hashes']
            or report.get('scene_id') != fit['scene_id'] or report.get('condition') != fit['condition']
            or report.get('clock') != {'source_fps': 24, 'source_frames': 49, 'output_fps': 60, 'output_frames': 121}):
        raise ValueError('reference scene, fixture, original sources or clock differs')
    frames = report.get('frames', [])
    if len(frames) != 121 or [x['output_index'] for x in frames] != list(range(121)):
        raise ValueError('reference requires all121 ordered output maps')
    for index, frame in enumerate(frames):
        if frame.get('source_id') != index*24//60 or frame.get('drawing_id') not in ('a', 'b'):
            raise ValueError('reference source clock/identity malformed')


def verify_reference(directory, cases, *, corpus_sha256):
    if directory is None:
        return {}, {}
    directory = directory.resolve()
    top_path = directory/'report.json'
    top = read(top_path)
    if top.get('status') != 'complete' or set(top.get('cases', {})) != CASE_KEYS:
        raise ValueError('reference must be a complete twelve-case audit')
    if top.get('corpus_sha256') != corpus_sha256:
        raise ValueError('reference query corpus fingerprint differs')
    checked = {str(top_path): sha(top_path)}
    references = {}
    for key, (_, fit) in cases.items():
        binding = top['cases'][key]
        path = inside(binding['report_path'], directory)
        bind_hash(checked, path, binding['report_sha256'])
        report = read(path)
        validate_reference_metadata(report, fit)
        if set(report.get('canonical_files', {})) != {'a', 'b'}:
            raise ValueError('reference requires both immutable current canonical drawings')
        for value in report['canonical_files'].values():
            canonical_path = inside(value['path'], path.parent)
            bind_hash(checked, canonical_path, value['sha256'])
        for row in report['frames']:
            map_path = inside(row['error_map']['path'], path.parent)
            bind_hash(checked, map_path, row['error_map']['sha256'])
            with np.load(map_path, allow_pickle=False) as archive:
                if set(archive.files) != {'error', 'known'}:
                    raise ValueError('reference map must contain error and known only')
                validate_error_map(archive['error'], archive['known'])
        references[key] = (path, report)
    return references, checked


def validate_error_map(error, known):
    if (error.ndim != 2 or error.dtype.kind not in 'fui' or not np.isfinite(error).all()
            or (error < 0).any() or error.shape != known.shape or known.dtype != bool):
        raise ValueError('finite nonnegative error map and matching boolean support required')


def pair_counts(current_error, previous_error, current_known, previous_known):
    validate_error_map(current_error, current_known)
    validate_error_map(previous_error, previous_known)
    if current_error.shape != previous_error.shape:
        raise ValueError('current/reference error map shapes differ')
    common = current_known & previous_known
    gained, lost = current_known & ~previous_known, previous_known & ~current_known
    bad, old = current_error > 4, previous_error > 4
    amplified = common & old & (current_error.astype(np.float64)-previous_error.astype(np.float64) > AMPLIFICATION_ALLOWANCE)
    return dict(current_bad=int((current_known & bad).sum()), previous_bad=int((previous_known & old).sum()),
        common_newly_bad=int((common & bad & ~old).sum()), common_resolved=int((common & old & ~bad).sum()),
        common_already_bad_amplified=int(amplified.sum()),
        common_supported=int(common.sum()), support_gained=int(gained.sum()), support_lost=int(lost.sum()),
        newly_supported_bad=int((gained & bad).sum()), lost_supported_previously_bad=int((lost & old).sum()),
        current_supported=int(current_known.sum()), previous_supported=int(previous_known.sum()),
        current_unknown=int((~current_known).sum()), previous_unknown=int((~previous_known).sum()),
        unknown_current_over4=int((~current_known & bad).sum()), total_screen_pixels=int(current_known.size))


def regression_status(counts):
    failures = [name for name in REGRESSION_POLICY['failures'] if counts[name] > 0]
    return dict(regression_detected=bool(failures), regression_reasons=failures,
        complete_within_error_threshold=counts['current_bad'] == 0 and counts['current_unknown'] == 0)


def combined_regression_status(baseline, reference=None):
    statuses = dict(baseline_status=regression_status(baseline),
                    reference_status=regression_status(reference) if reference is not None else None)
    reasons = [label+':'+reason for label in ('baseline', 'reference')
               if statuses[label+'_status'] is not None for reason in statuses[label+'_status']['regression_reasons']]
    return dict(**statuses, regression_detected=bool(reasons), regression_reasons=reasons,
        complete_within_error_threshold=statuses['baseline_status']['complete_within_error_threshold'])


def restore_frame(query, source_fit, source):
    residual = source.astype(np.float64)-source_fit.astype(np.float64)
    return np.clip(query.astype(np.float64)+residual, 0, 255).astype(np.float32)


def array_comparison(current, previous, state, old_state):
    fields = {}
    for name in FIELDS:
        a, b = current[name], previous[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError('canonical field shape/type differs: '+name)
        delta = a != b
        fields[name] = dict(byte_exact=a.tobytes() == b.tobytes(), current_sha256=array_sha(a), baseline_sha256=array_sha(b),
            changed_pixels=int((delta.any(-1) if delta.ndim == 3 else delta).sum()))
    protected = old_state == 3
    return dict(fields=fields, protected_state3_pixels=int(protected.sum()),
        protected_state3_exact=bool(state[protected].tobytes() == old_state[protected].tobytes()
            and current['alpha'][protected].tobytes() == previous['alpha'][protected].tobytes()
            and current['premultiplied'][protected].tobytes() == previous['premultiplied'][protected].tobytes()))


def load_context(path, fit):
    from cadence.contextual_composite import ContextualCompositeEvidence
    context = {}
    for identity in ('a', 'b'):
        with np.load(inside(fit['files']['contextual-'+identity]['path'], path.parent), allow_pickle=False) as source:
            arrays = {name: source[name] for name in source.files}
        context[identity] = ContextualCompositeEvidence.from_arrays(arrays, fit['contextual_reports'][identity])
    return context


def replay_context_sources(case, fit, context, identities):
    from cadence.inverse_drawing import CompositeObservation
    for identity in ('a', 'b'):
        def observations():
            for source_id in range(49):
                if identities[source_id] != identity:
                    continue
                source = case.source_observation(source_id)
                if _observation_hash(source) != fit['source_hashes'][str(source_id)]:
                    raise ValueError('context replay original source fingerprint differs')
                yield source if isinstance(source, CompositeObservation) else CompositeObservation(**vars(source))
        context[identity].verify_sources(observations())


def audit_case(key, path, fit, output, *, video, reference=None, corpus_sha256=None):
    from eval.regression_fixture import make_regression_case, regression_case_spec
    from cadence.contextual_composite import overlay_contextual_composite
    case = make_regression_case(**fit['fixture_kwargs'])
    if list(case.source_ids) != list(range(49)) or case.source_fps != 24:
        raise ValueError('fixture source clock changed')
    drawings, states = load_arrays(path, fit)
    context = load_context(path, fit)
    matrices = [case.source_local_to_screen(i) for i in range(49)]
    identities = [case.drawing_id_at_source(i) for i in range(49)]
    for identity in ('a', 'b'):
        ids = [i for i in range(49) if identities[i] == identity]
        evidence = context[identity]
        if (evidence.drawing_id != identity or list(evidence.source_ids) != ids
                or list(evidence.source_fingerprints) != [fit['source_hashes'][str(i)] for i in ids]
                or (fit['condition'] == 'grain' and evidence.zero_noise_confirmed)):
            raise ValueError('contextual original-source partition or clean confirmation differs')
    if any(not np.array_equal(m[:2, :2], np.eye(2)) or not np.array_equal(m[2], [0, 0, 1])
           or not np.array_equal(m[:2, 2], np.rint(m[:2, 2])) for m in matrices):
        raise ValueError('auditor requires integer source translations')
    if any(drawings[s][i]['alpha'].shape != tuple(case.local_shape) for s in drawings for i in ('a', 'b')):
        raise ValueError('canonical canvas differs from fixture')
    reference_rows = reference[1]['frames'] if reference else None
    for index in range(121):
        source_id, identity, position = geometry(index, matrices, identities)
        if reference_rows and (reference_rows[index]['query_translation'] != position.tolist()
                               or reference_rows[index]['drawing_id'] != identity
                               or reference_rows[index]['source_id'] != source_id):
            raise ValueError('reference query geometry or artwork clock differs')
    replay_context_sources(case, fit, context, identities)
    context_replay = None
    if 'profile_context' in fit:
        from probes.regression_context_stage import replay_context_stage
        context_replay = replay_context_stage(path.parent, fit,
            source_factory=lambda: (case.source_observation(i) for i in range(49)))
        profile_replay = context_replay['raw_profile_replay']
    else:
        from probes.regression_profile_stage import replay_profile_stage
        profile_replay = replay_profile_stage(path.parent, fit)
    canonical_arrays = {i: array_comparison(drawings['current'][i], drawings['baseline'][i], states['current'][i], states['baseline'][i]) for i in ('a', 'b')}
    canonical = {i: canonical_risks(drawings['current'][i], drawings['baseline'][i], case.truth.alpha[i], case.truth.thin_appendage[i]) for i in ('a', 'b')}
    reference_canonical = None
    if reference:
        reference_canonical = {}
        for identity in ('a', 'b'):
            with np.load(inside(reference[1]['canonical_files'][identity]['path'], reference[0].parent), allow_pickle=False) as source:
                prior = {name: source[name] for name in FIELDS}
            reference_canonical[identity] = canonical_risks(drawings['current'][identity], prior,
                case.truth.alpha[identity], case.truth.thin_appendage[identity])
    front_p, front_a = case.truth._occluder
    unoccluded = front_a == 0
    H, W = case.screen_shape
    output.mkdir(parents=True)
    (output/'maps').mkdir()
    canonical_files = {}
    for identity in ('a', 'b'):
        canonical_path = output/('current-'+identity+'.npz')
        np.savez_compressed(canonical_path, **drawings['current'][identity], state=states['current'][identity])
        canonical_files[identity] = dict(path=canonical_path.name, sha256=sha(canonical_path))
    totals, versus_reference, materials = Counter(), Counter(), Counter()
    source_counts = {i: np.zeros(case.local_shape, np.int64) for i in ('a', 'b')}
    frames, anchors, details = [], [], []
    worst, worst_images, held_id = {'maximum': None}, None, None
    query_applied, source_applied = 0, 0
    def predict(stage, identity, matrix, background, visibility):
        rgb, known = compose(drawings[stage][identity], matrix[:2, 2], background, front_p, front_a, fit['outside_known'][identity])
        if stage == 'current':
            value = overlay_contextual_composite(rgb, known, context[identity], background, matrix, unoccluded=visibility)
            return value.image, value.supported, value.applied
        return rgb, known, np.zeros(known.shape, bool)
    with ExitStack() as stack:
        writers = {} if not video else {
            'original': stack.enter_context(CheckedVideo(output/'original-rgb8.mp4', (H, W), rate=24, expected_frames=49)),
            'result': stack.enter_context(CheckedVideo(output/'result-rgb8.mp4', (H, W), rate=60, expected_frames=121)),
            'comparison': stack.enter_context(CheckedVideo(output/'comparison-rgb8.mp4', (H+48, 2*W), rate=60, expected_frames=121)),
        }
        for index in range(121):
            source_id, identity, position = geometry(index, matrices, identities)
            if source_id != held_id:
                held_id = source_id
                source = case.source_observation(source_id)
                if _observation_hash(source) != fit['source_hashes'][str(source_id)]:
                    raise ValueError('original source fingerprint differs: '+key+'/'+str(source_id))
                add_observed_count(source_counts[identity], source.unoccluded, matrices[source_id][:2, 2])
                source_fits = {s: predict(s, identity, matrices[source_id], source.background, source.unoccluded) for s in drawings}
                source_applied += int(source_fits['current'][2].sum())
                source_truth = case.truth.render(source.time)
                grain = source.image.astype(np.float64)-source_truth
                for s, value in source_fits.items():
                    if not np.array_equal(restore_frame(value[0], value[0], source.image), source.image):
                        raise ValueError('source-anchor original RGB changed')
                anchors.append(dict(source_id=source_id, drawing_id=identity, original_exact=True))
                if video:
                    writers['original'].write(rgb8(source.image))
            matrix = np.eye(3); matrix[:2, 2] = position
            background = case.truth.background_at(index/60)
            query = {s: predict(s, identity, matrix, background, unoccluded) for s in drawings}
            query_applied += int(query['current'][2].sum())
            known = {s: value[1] & source_fits[s][1] for s, value in query.items()}
            results = {s: restore_frame(value[0], source_fits[s][0], source.image) for s, value in query.items()}
            if index % 5 == 0 and any(not np.array_equal(value, source.image) for value in results.values()):
                raise ValueError('coincident source anchor changed')
            clean = case.truth.render(index/60)
            oracle = np.clip(clean.astype(np.float64)+grain, 0, 255).astype(np.float32)
            errors = {s: np.abs(value-oracle).max(-1) for s, value in results.items()}
            counts = pair_counts(errors['current'], errors['baseline'], known['current'], known['baseline'])
            counts['current_fit_bad'] = int((known['current'] & (np.abs(query['current'][0]-clean).max(-1) > 4)).sum())
            totals.update(counts)
            ref_counts = None
            if reference:
                with np.load(inside(reference_rows[index]['error_map']['path'], reference[0].parent), allow_pickle=False) as prior:
                    ref_counts = pair_counts(errors['current'], prior['error'], known['current'], prior['known'])
                versus_reference.update(ref_counts)
            alpha = screen_field(case.truth.alpha[identity], position, (H, W))
            bad = known['current'] & (errors['current'] > 4)
            for name, mask in (('transparent', alpha == 0), ('fractional', (alpha > 0) & (alpha < 1)), ('opaque', alpha == 1)):
                materials[name+'_bad'] += int((bad & mask).sum())
                materials[name+'_supported'] += int((known['current'] & mask).sum())
                materials[name+'_unknown'] += int((~known['current'] & mask).sum())
                materials[name+'_error_sum'] += float(errors['current'][known['current'] & mask].sum(dtype=np.float64))
            map_path = output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(map_path, error=errors['current'], known=known['current'])
            maximum = float(errors['current'][known['current']].max()) if known['current'].any() else None
            frames.append(dict(output_index=index, source_id=source_id, drawing_id=identity, query_translation=position.tolist(),
                current_sha256=array_sha(results['current']), baseline_sha256=array_sha(results['baseline']),
                support_sha256=array_sha(known['current']), baseline_support_sha256=array_sha(known['baseline']),
                error_map=dict(path='maps/'+map_path.name, sha256=sha(map_path)), baseline_comparison=counts,
                reference_comparison=ref_counts, current_max=maximum))
            newly = bad & known['baseline'] & (errors['baseline'] <= 4)
            details.extend(error_rows(index, source_id, identity, bounded_bad_mask(bad, errors['current']), newly, errors,
                query['current'][0], source_fits['current'][0], clean, source_truth, source.image, position, matrices[source_id][:2, 2],
                drawings['current'][identity], drawings['baseline'][identity], case.truth.alpha[identity], case.truth.thin_appendage[identity], states['current'][identity]))
            if maximum is not None and (worst['maximum'] is None or maximum > worst['maximum']):
                y, x = np.unravel_index(np.where(known['current'], errors['current'], -1).argmax(), (H, W))
                worst = dict(maximum=maximum, output_index=index, screen_xy=[int(x), int(y)], drawing_id=identity,
                    canonical_xy=(np.array([x, y])-position).tolist())
                worst_images = rgb8(source.image), rgb8(oracle), rgb8(results['current'])
            if video:
                shown = rgb8(results['current']); shown[~known['current']] = [25, 25, 255]
                writers['result'].write(shown)
                panel = np.zeros((H+48, 2*W, 3), np.uint8)
                panel[48:, :W], panel[48:, W:] = rgb8(source.image), shown
                for x, label in ((12, key.upper()+': ORIGINAL (24fps hold)'), (W+12, 'CURRENT (60fps); red = unresolved support')):
                    cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX, .60, (235, 235, 235), 1, cv2.LINE_AA)
                writers['comparison'].write(panel)
    for identity in ('a', 'b'):
        if not np.array_equal(source_counts[identity], context[identity].count):
            raise ValueError('contextual evidence counts differ from original registered visibility')
        for stage in drawings:
            if not np.array_equal(source_counts[identity], drawings[stage][identity]['observation_count']):
                raise ValueError('original registered visibility counts differ from fitted counts')
    exports = {name: writer.report for name, writer in writers.items()}
    previews = {name: compatible_preview(Path(row['path']), output/(name+'-preview.mp4')) for name, row in exports.items()}
    if worst_images is not None:
        for name, image in zip(('original', 'oracle', 'result'), worst_images, strict=True):
            if not cv2.imwrite(str(output/('worst-'+name+'.png')), image):
                raise RuntimeError('failed to write diagnostic PNG')
    report = dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'], role='regression', corpus_sha256=corpus_sha256,
        fixture_kwargs=fit['fixture_kwargs'], fixture_spec=regression_case_spec(**fit['fixture_kwargs']), source_hashes=fit['source_hashes'],
        clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
        baseline_comparison=dict(totals), reference_comparison=dict(versus_reference) if reference else None,
        regression_against=dict(baseline='permanent upstream baseline', reference=str(reference[0]) if reference else None),
        regression_policy=REGRESSION_POLICY, **combined_regression_status(totals, versus_reference if reference else None),
        full_render_supported=totals['current_unknown'] == 0, canonical_arrays=canonical_arrays, canonical_risks=canonical,
        profile_recovery_replay=profile_replay,
        canonical_files=canonical_files, reference_canonical_risks=reference_canonical,
        materials=dict(materials), worst=worst, frames=frames, source_anchors=anchors,
        all49_original_sources_verified=len(anchors) == 49, original_observation_counts_reproduced=True,
        all_contextual_evidence_fields_reproduced_from_original_sources=True,
        contextual_query_pixel_occurrences=query_applied, contextual_source_pixel_occurrences=source_applied,
        error_rows=details, error_rows_limit_per_frame=8, error_rows_total=totals['current_bad'],
        exports=exports, previews=previews,
        limitations=['Backgrounds, foreground visibility, drawing identities and integer geometry are supplied controls.',
            'Contextual availability predicts composite RGB only; it does not promote alpha or recover reusable artwork.',
            'Oracle scoring follows all twelve candidate freezes; no quality-dependent threshold selection.',
            'Unknown support is separate from successful pixels, including hypothetical errors at unknown pixels.',
            'Videos compare original/current only; red pixels explicitly mark unresolved support.',
            'Scene settings are a standing regression pack, not permanently unseen validation after first scoring.'])
    if context_replay is not None:
        report['profile_context_replay'] = context_replay
    write(output/'report.json', report)
    return report


def worker(task):
    key, path, fit, output, video, reference, corpus = task
    cv2.setNumThreads(2)
    return key, audit_case(key, path, fit, output, video=video, reference=reference, corpus_sha256=corpus)


def write_completion(output, report):
    write(output/'report.json', report)
    if report['cases_with_regressions']:
        raise RuntimeError('regression audit completed with failing cases: '+', '.join(report['cases_with_regressions']))


def run(args):
    if args.out.exists():
        raise ValueError('audit requires a fresh output directory')
    if type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('workers must be one, two or three')
    marker, cases, checked = verify_suite(args.run)
    references, reference_hashes = verify_reference(args.reference, cases, corpus_sha256=marker['corpus_sha256'])
    args.out.mkdir(parents=True)
    for name in marker['producers']:
        path = args.out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, path)
    copies = verify_audit_producers(args.out, marker['producers'])
    write(args.out/'audit-inputs-frozen.json', dict(candidate=str(args.run.resolve()), files=checked,
        reference_files=reference_hashes, reference=str(args.reference.resolve()) if args.reference else None,
        corpus_sha256=marker['corpus_sha256'], baseline_index=marker['baseline_index'], baseline_index_sha256=marker['baseline_index_sha256'],
        producers=marker['producers'], producer_copies=copies, all_twelve_fits_bound_before_oracle=True,
        video_requested=args.video, workers=args.workers, error_threshold=4, regression_policy=REGRESSION_POLICY))
    tasks = [(key, path, fit, args.out/key, args.video, references.get(key), marker['corpus_sha256']) for key, (path, fit) in cases.items()]
    reports = {}
    def record(result):
        key, report = result
        reports[key] = report
        print(key, report['baseline_comparison'], report['worst'], flush=True)
    if args.workers == 1:
        for task in tasks:
            record(worker(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(worker, task) for task in tasks]
            try:
                for future in as_completed(futures):
                    record(future.result())
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    if verify_suite(args.run)[2] != checked or verify_reference(args.reference, cases, corpus_sha256=marker['corpus_sha256'])[1] != reference_hashes:
        raise ValueError('suite/reference bindings changed during audit')
    if verify_audit_producers(args.out, marker['producers']) != copies:
        raise ValueError('audit producer copies changed')
    write_completion(args.out, dict(status='complete', audit_inputs_sha256=sha(args.out/'audit-inputs-frozen.json'), corpus_sha256=marker['corpus_sha256'],
        candidate=str(args.run.resolve()), reference=str(args.reference.resolve()) if args.reference else None,
        regression_policy=REGRESSION_POLICY,
        cases={key: dict(report_path=key+'/report.json', report_sha256=sha(args.out/key/'report.json'),
            baseline_comparison=row['baseline_comparison'], reference_comparison=row['reference_comparison'],
            baseline_status=row['baseline_status'], reference_status=row['reference_status'],
            regression_detected=row['regression_detected'], regression_reasons=row['regression_reasons'],
            complete_within_error_threshold=row['complete_within_error_threshold'], full_render_supported=row['full_render_supported'], worst=row['worst'])
            for key, row in sorted(reports.items())},
        cases_with_regressions=[key for key, row in sorted(reports.items()) if row['regression_detected']],
        interpretation='Every case stands separately; reductions elsewhere never excuse a case regression or unresolved support.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--reference', type=Path)
    run(parser.parse_args())
