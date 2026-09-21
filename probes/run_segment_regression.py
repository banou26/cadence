"""Freeze the uniform V16-to-rawV17 joint-screen scalar trial on all twelve cases.

Original source packets, empirical covariance, compiled quadratics and stored
candidate coefficients are fixed before the independent renderer sees truth.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import multiprocessing
from pathlib import Path
import sys
import time

import cv2
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probes.fit_segment_packets import blend_segment_coefficients, compile_packet
from probes.joint_screen_gls import ScreenNoiseModel
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import (_frozen_suite, freeze_producers, verify_files,
    verify_producers, POLICY as BUCKET_POLICY, NEW_PRODUCERS as BUCKET_PRODUCERS)
from probes.audit_bucket_regression import verify_suite as verify_bucket_suite
from probes.audit_regression import REGRESSION_POLICY, combined_regression_status, verify_reference
from probes.run_regression import ROOT, FIELDS, atomic_json, validate_pack
from probes.segment_source_packets import extract_segment_sources
from probes.validate_screen_noise import (POLICY as NOISE_POLICY, PRODUCERS as NOISE_PRODUCERS,
    PROTOCOL as NOISE_PROTOCOL, verify_output_bindings)


SOLVE_SETTINGS = dict(max_iterations=2000, maximum_polish_sweeps=100, gap_tolerance=1e-7)
SOURCE_SETTINGS = dict(maximum_bytes=512*1024**2)
COMPILER_SETTINGS = dict(maximum_entries=2_000_000)
POLICY = dict(schema='restricted_joint_screen_segments_v1',
    selection='all frozen raw V17 profile-result selected texels; no V18 or quality selection',
    segment='stored V16 to stored raw V17 coefficients; scalar lambda in [0,1]',
    fixed_artwork='all unselected V16 coefficients, including explicitly counted unsupported estimates',
    source_rows='all visible covered source times at every affected fixed screen location',
    omitted_rows='screen locations with no selected visible occurrence contribute only constants',
    nuisance='fresh-models mean and full_covariance, uniformly for every case',
    validation_based_model_selection=False, known_grain='only certified visible exterior original residuals',
    covariance_scope='empirical time/channel covariance transported under artwork; spatial composite likelihood',
    maximum_packet_bytes=SOURCE_SETTINGS['maximum_bytes'], maximum_sparse_entries=COMPILER_SETTINGS['maximum_entries'],
    initial_weights='all zero', solve=SOLVE_SETTINGS,
    unresolved_solver='stop without completing candidate or pack',
    stored_endpoints='lambda zero copies V16; lambda one copies raw V17; interior float64 weighted sum then float32',
    support_count_information_unchanged=True, historical_states_are_not_new_inference=True,
    existing_renderer_context_clock_unchanged=True, source_only_fitting=True,
    accepted_clean_context='inherit verified V21 exact clean bucket fills; no influence on coefficient fitting',
    native_rounding_noise_or_quality_certificate=False)
NEW_PRODUCERS = set(BUCKET_PRODUCERS) | set(NOISE_PRODUCERS) | {
    'probes/run_segment_regression.py', 'probes/audit_segment_regression.py',
    'eval/test_segment_regression.py', 'eval/test_segment_regression_audit.py',
    'probes/segment_source_packets.py', 'eval/test_segment_source_packets.py',
    'probes/fit_segment_packets.py', 'eval/test_fit_segment_packets.py',
    'probes/segment_screen_gls.py', 'eval/test_segment_screen_gls.py',
    'probes/joint_screen_gls.py', 'eval/test_joint_screen_gls.py',
    'probes/segment_trial_protocol.md',
}


def merge_bindings(*groups):
    result = {}
    for group in groups:
        for path, digest in group.items():
            path = str(Path(path).resolve())
            if path in result and result[path] != digest:
                raise ValueError('conflicting immutable input bindings: '+path)
            result[path] = digest
    return result


def inside(directory, name):
    path = (Path(directory)/name).resolve()
    if not path.is_relative_to(Path(directory).resolve()):
        raise ValueError('artifact escapes its bound directory')
    return path


def _arrays(path, item, fields=None):
    target = inside(path.parent, item['path'])
    verify_files({str(target): item['sha256']})
    with np.load(target, allow_pickle=False) as archive:
        if fields is not None and set(archive.files) != set(fields):
            raise ValueError('canonical artifact must contain exactly the five standing fields')
        result = {name: archive[name] for name in archive.files}
    return result, {str(target): item['sha256']}


def _same(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def load_inputs(base_path, base_fit, proposal_path, proposal_fit):
    """Verify unchanged V16 input/support and take only the original V17 selection."""
    base_path, proposal_path = Path(base_path).resolve(), Path(proposal_path).resolve()
    for key in ('key', 'condition', 'fixture_kwargs', 'source_hashes', 'outside_known', 'local_shape', 'screen_shape'):
        if base_fit[key] != proposal_fit[key]:
            raise ValueError('V16/rawV17 original source or geometry contract differs: '+key)
    if ('profile_context' in proposal_fit or
            proposal_fit.get('profile_recovery', {}).get('enabled') is not True):
        raise ValueError('raw V17 profile proposal metadata required')
    bindings = {str(base_path): sha(base_path), str(proposal_path): sha(proposal_path)}
    base, proposal, selected = {}, {}, {}
    for identity in sorted(base_fit['outside_known']):
        old, old_binding = _arrays(base_path, base_fit['files']['current-'+identity], FIELDS)
        new, new_binding = _arrays(proposal_path, proposal_fit['files']['current-'+identity], FIELDS)
        incoming_key = proposal_fit['profile_recovery']['inputs'][identity]['current']
        incoming, input_binding = _arrays(proposal_path, proposal_fit['files'][incoming_key], FIELDS)
        selection, selection_binding = _arrays(proposal_path, proposal_fit['files']['profile-result-'+identity])
        mask = selection['selected']
        if (mask.dtype != bool or mask.shape != old['alpha'].shape
                or any(not _same(old[name], incoming[name]) for name in FIELDS)):
            raise ValueError('raw V17 incoming coefficients/support differ from accepted V16')
        if np.any(mask & ~old['supported']):
            raise ValueError('raw V17 selection expands canonical support')
        if base_fit['condition'] == 'clean' and mask.any():
            raise ValueError('clean trial requires the frozen empty source selection')
        for name in FIELDS:
            if name in ('premultiplied', 'alpha'):
                if not _same(old[name][~mask], new[name][~mask]):
                    raise ValueError('raw V17 changes an unselected coefficient')
            elif not _same(old[name], new[name]):
                raise ValueError('raw V17 changes standing support/count/information metadata')
        base[identity], proposal[identity], selected[identity] = old, new, mask
        bindings = merge_bindings(bindings, old_binding, new_binding, input_binding, selection_binding)
    return base, proposal, selected, bindings


def load_noise_study(directory, cases):
    """Bind the complete fixed-policy study without selecting a model from its scores."""
    directory = Path(directory).resolve()
    report_path = directory/'report.json'
    report = read(report_path)
    validate_pack(report.get('cases', {}))
    protocol_path = directory/'protocol-frozen.json'
    if (report.get('status') != 'complete' or report.get('completed_cases') != 12
            or report.get('original_sources_bound') != 12*NOISE_POLICY['source_count']
            or report.get('policy') != NOISE_POLICY or report.get('archived_covariance_used') is not False
            or report.get('protocol_sha256') != sha(protocol_path)
            or set(report['cases']) != set(cases)):
        raise ValueError('complete all-twelve fixed source-noise study required')
    protocol = read(protocol_path)
    inputs = report['input_and_producer_bindings']
    producer_hashes = {name: sha(ROOT/name) for name in NOISE_PRODUCERS}
    if (protocol.get('policy') != NOISE_POLICY or protocol.get('input_files') != inputs
            or protocol.get('producers') != producer_hashes
            or protocol.get('source_hashes') != {key: item[1]['source_hashes'] for key, item in cases.items()}
            or set(protocol.get('split_metadata', {})) != set(cases)
            or protocol.get('all_twelve_inputs_bound_before_any_new_fit') is not True
            or protocol.get('all_twelve_splits_validated_before_any_new_fit') is not True
            or protocol.get('source_only') is not True or protocol.get('native_candidate') is not False
            or protocol.get('old_covariance_read') is not False
            or any(inputs.get(str((ROOT/name).resolve())) != digest for name, digest in producer_hashes.items())):
        raise ValueError('noise study producer/protocol closure differs')
    verify_files(inputs)
    outputs = verify_output_bindings(directory, report['cases'])
    if outputs != report['verified_output_bindings']:
        raise ValueError('noise study complete output registry differs')
    bindings = merge_bindings(inputs, outputs, {str(report_path): sha(report_path), str(protocol_path): sha(protocol_path)})
    models = {}
    for key, item in sorted(report['cases'].items()):
        path = inside(directory, item['path'])
        meta = read(path)
        if (meta['status'] != 'complete' or meta['source_hashes'] != cases[key][1]['source_hashes']
                or meta.get('split') != protocol['split_metadata'][key]
                or meta.get('model_selection') is not False or meta.get('archived_covariance_used') is not False):
            raise ValueError('fresh noise model does not describe the same original sources')
        model_path = inside(path.parent, 'fresh-models.npz')
        models[key] = dict(path=str(model_path), sha256=meta['files']['fresh-models.npz'],
            report_path=str(path), report_sha256=sha(path), fields=['mean', 'full_covariance'],
            source_hashes=meta['source_hashes'])
    return models, bindings


def read_case_noise(info):
    if info.get('fields') != ['mean', 'full_covariance']:
        raise ValueError('uniform fresh full covariance fields required')
    verify_files({info['path']: info['sha256'], info['report_path']: info['report_sha256']})
    report = read(info['report_path'])
    if (report['status'] != 'complete' or report['source_hashes'] != info['source_hashes']
            or Path(info['path']).resolve() != Path(info['report_path']).resolve().parent/'fresh-models.npz'
            or report['files']['fresh-models.npz'] != info['sha256']):
        raise ValueError('noise model/report binding differs')
    with np.load(info['path'], allow_pickle=False) as archive:
        return ScreenNoiseModel(archive['mean'], archive['full_covariance'])


def load_clean_context(directory, base_directory, base_marker, base_cases):
    """Bind an accepted bucket output without passing it to the source fitter.

    Verify its complete source/numerical/video closure and unchanged canonical
    coefficients. This validates the prior accepted reference, not a new
    candidate's quality, and cannot choose variables or covariance models.
    """
    directory, base_directory = Path(directory).resolve(), Path(base_directory).resolve()
    marker, design, cases, suite_bindings = verify_bucket_suite(directory)
    if (Path(design['base']).resolve() != base_directory
            or design['corpus_sha256'] != base_marker['corpus_sha256'] or set(cases) != set(base_cases)):
        raise ValueError('accepted clean-context run must have the same V16 base and corpus')
    review = directory/'review'
    references, reference_bindings = verify_reference(review, base_cases,
        corpus_sha256=base_marker['corpus_sha256'])
    top = read(review/'report.json')
    audit_path = review/'audit-inputs-frozen.json'
    verify_files({str(audit_path): top['audit_inputs_sha256']})
    audit = read(audit_path)
    if (top.get('status') != 'complete' or top.get('policy') != BUCKET_POLICY
            or top.get('regression_policy') != REGRESSION_POLICY or top.get('cases_with_regressions') != []
            or Path(top['candidate']).resolve() != directory
            or Path(top['reference']).resolve() != base_directory/'review'
            or audit.get('files') != suite_bindings or audit.get('policy') != BUCKET_POLICY
            or audit.get('producers') != marker['producers']
            or audit.get('regression_policy') != REGRESSION_POLICY
            or audit.get('all_twelve_fits_bound_before_oracle') is not True
            or Path(audit['candidate']).resolve() != directory
            or Path(audit['reference']).resolve() != base_directory/'review'):
        raise ValueError('complete regression-free accepted clean-context audit required')
    bindings = merge_bindings(suite_bindings, reference_bindings, audit['reference_files'],
        {str(audit_path): top['audit_inputs_sha256']})
    fits = {}
    for key, (path, meta, old_path, old_fit) in sorted(cases.items()):
        base_path, fit = base_cases[key]
        reference_path, report = references[key]
        if (old_path.resolve() != base_path.resolve() or old_fit != fit
                or meta['source_hashes'] != fit['source_hashes']
                or meta['fixture_kwargs'] != fit['fixture_kwargs']
                or report.get('canonical_coefficients_unchanged') is not True
                or report.get('accepted_supported_output_exact') is not True
                or report.get('grain_pixels_and_support_unchanged') is not True
                or report.get('all49_original_sources_verified') is not True
                or report.get('all_bucket_fields_reproduced_from_original_sources') is not True
                or report.get('policy') != BUCKET_POLICY or report.get('regression_policy') != REGRESSION_POLICY
                or report.get('regression_detected') is not False
                or combined_regression_status(report['baseline_comparison'], report['reference_comparison'])['regression_detected']):
            raise ValueError('accepted clean-context case source or preservation contract differs')
        top_case = top['cases'][key]
        for name in ('baseline_comparison', 'reference_comparison', 'regression_detected', 'regression_reasons'):
            if top_case.get(name) != report.get(name):
                raise ValueError('accepted clean-context summary differs from its case report')
        for identity in fit['outside_known']:
            original, original_binding = _arrays(base_path, fit['files']['current-'+identity], FIELDS)
            canonical, canonical_binding = _arrays(reference_path, report['canonical_files'][identity])
            if (set(canonical) != set(FIELDS) | {'state'}
                    or canonical['state'].shape != original['supported'].shape
                    or any(not _same(original[name], canonical[name]) for name in FIELDS)):
                raise ValueError('accepted clean-context run changed V16 canonical coefficients or support')
            bindings = merge_bindings(bindings, original_binding, canonical_binding)
        for name in ('exports', 'previews'):
            if set(report.get(name, {})) != {'original', 'result', 'comparison'}:
                raise ValueError('complete accepted clean-context video registry required')
            for artifact in report[name].values():
                target = inside(reference_path.parent, artifact['path'])
                bindings = merge_bindings(bindings, {str(target): artifact['file_sha256']})
        fits[key] = dict(fit_path=str(path.resolve()), fit_sha256=sha(path))
    verify_files(bindings)
    return fits, bindings


def _save_arrays(output, name, arrays):
    path = output/(name+'.npz')
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(path=path.name, sha256=sha(path))


def _save_json(output, name, value):
    path = output/(name+'.json')
    atomic_json(path, value, exclusive=True)
    return dict(path=path.name, sha256=sha(path))


def fit_case(task):
    key, base_path, base_fit, proposal_path, proposal_fit, noise_info, output = task
    from eval.regression_fixture import make_regression_case
    cv2.setNumThreads(2)
    output.mkdir(parents=True, exist_ok=False)
    base, proposal, selected, input_bindings = load_inputs(base_path, base_fit, proposal_path, proposal_fit)
    noise = read_case_noise(noise_info)
    case = source_only(make_regression_case(**base_fit['fixture_kwargs']))
    packet = extract_segment_sources(case, expected_hashes=base_fit['source_hashes'],
        base=base, proposal=proposal, selected=selected, outside_known=base_fit['outside_known'],
        **SOURCE_SETTINGS)
    evidence = {}
    evidence['source-packet'] = _save_arrays(output, 'source-packet', packet['arrays'])
    evidence['source-packet-report'] = _save_json(output, 'source-packet-report',
        {name: packet[name] for name in ('variable_keys', 'drawing_ids', 'report')})
    for identity, mask in selected.items():
        evidence['selected-'+identity] = _save_arrays(output, 'selected-'+identity, dict(selected=mask))
    quadratic = compile_packet(packet, noise, **COMPILER_SETTINGS)
    evidence['quadratic'] = _save_arrays(output, 'quadratic', dict(data=quadratic.matrix.data,
        indices=quadratic.matrix.indices, indptr=quadratic.matrix.indptr,
        shape=np.asarray(quadratic.matrix.shape, np.int64), linear=quadratic.linear,
        constant=np.asarray(quadratic.constant)))
    solved = quadratic.solve(**SOLVE_SETTINGS)
    evidence['weights'] = _save_arrays(output, 'weights', dict(weights=solved['point']))
    solve_summary = {name: value for name, value in solved.items() if name != 'point'}
    solve_report = dict(solve_summary, solver_settings=SOLVE_SETTINGS,
        compiler_settings=COMPILER_SETTINGS, compile_report=quadratic.report)
    evidence['solve'] = _save_json(output, 'solve', solve_report)
    if solved['status'] not in ('numerical_gap', 'no_variables') or solved['numerical_gap'] > SOLVE_SETTINGS['gap_tolerance']:
        raise ValueError('segment solver unresolved; candidate completion is forbidden: '+key)
    current = blend_segment_coefficients(base, proposal, packet['variable_keys'], solved['point'])
    files = {}
    for identity in sorted(base):
        for name in FIELDS:
            if name not in ('premultiplied', 'alpha') and not _same(current[identity][name], base[identity][name]):
                raise ValueError('segment fit changed standing support metadata')
            if name in ('premultiplied', 'alpha') and not _same(current[identity][name][~selected[identity]],
                                                               base[identity][name][~selected[identity]]):
                raise ValueError('segment fit changed an unselected coefficient')
        files[identity] = _save_arrays(output, 'candidate-'+identity, {name: current[identity][name] for name in FIELDS})
    verify_files(input_bindings)
    read_case_noise(noise_info)
    record = dict(status='frozen_before_any_target_scoring', key=key, policy=POLICY,
        base_fit_path=str(base_path), base_fit_sha256=sha(base_path),
        proposal_fit_path=str(proposal_path), proposal_fit_sha256=sha(proposal_path),
        source_hashes=base_fit['source_hashes'], fixture_kwargs=base_fit['fixture_kwargs'],
        outside_known=base_fit['outside_known'], local_shape=base_fit['local_shape'], screen_shape=base_fit['screen_shape'],
        files=files, evidence=evidence, input_bindings=input_bindings, noise_model=noise_info,
        source_settings=SOURCE_SETTINGS, packet_report=packet['report'], solve_summary=solve_summary,
        historical_state_semantics='V16 diagnostic states remain historical; no new state labels inferred',
        source_only_observation_facade=True, target_artwork_access_by_fitter=False,
        supported_count_information_unchanged=True)
    marker = output/'fit-frozen.json'
    atomic_json(marker, record, exclusive=True)
    print(key+': segment coefficients frozen', flush=True)
    del case, packet, current, quadratic, noise
    gc.collect()
    return key, dict(fit_path=str(marker.resolve()), fit_sha256=sha(marker))


def verify_suite(directory):
    """Bind all original/proposal/noise and candidate artifacts before rendering."""
    directory = Path(directory).resolve()
    marker_path, design_path = directory/'all-fits-frozen.json', directory/'suite-design.json'
    marker, design = read(marker_path), read(design_path)
    validate_pack(marker.get('cases', {}))
    validate_pack(design.get('cases', []))
    if (marker.get('status') != 'complete' or marker.get('policy') != POLICY or design.get('policy') != POLICY
            or marker.get('producers') != design.get('producers')
            or marker.get('all_candidates_fixed_before_any_oracle_scoring') is not True
            or sha(design_path) != marker.get('suite_design_sha256')):
        raise ValueError('complete fixed scalar design and producer binding required')
    base_marker, base_cases, base_bindings = _frozen_suite(Path(design['base']))
    proposal_marker, proposal_cases, proposal_bindings = _frozen_suite(Path(design['proposal']))
    models, noise_bindings = load_noise_study(Path(design['noise_study']), base_cases)
    clean_fits, clean_bindings = load_clean_context(Path(design['clean_context_run']),
        Path(design['base']), base_marker, base_cases)
    required = set(base_marker['producers']) | set(proposal_marker['producers']) | NEW_PRODUCERS
    if not required.issubset(marker['producers']):
        raise ValueError('required original, raw proposal and scalar producers must all be bound')
    if (design['base_files'] != base_bindings or design['proposal_files'] != proposal_bindings
            or design['noise_files'] != noise_bindings or design['noise_models'] != models
            or design['clean_context_files'] != clean_bindings or design['clean_context_fits'] != clean_fits
            or design['corpus_sha256'] != base_marker['corpus_sha256']
            or proposal_marker['corpus_sha256'] != base_marker['corpus_sha256']
            or Path(design['reference']).resolve() != Path(design['clean_context_run']).resolve()/'review'):
        raise ValueError('original/proposal/noise archive or corpus closure differs')
    verify_producers(directory, marker['producers'])
    bindings = merge_bindings(base_bindings, proposal_bindings, noise_bindings, clean_bindings,
        {str(marker_path): sha(marker_path), str(design_path): sha(design_path)})
    cases = {}
    for key, item in sorted(marker['cases'].items()):
        path = inside(directory, item['fit_path'])
        verify_files({str(path): item['fit_sha256']})
        meta = read(path)
        base_path, fit = base_cases[key]
        proposal_path, raw = proposal_cases[key]
        if (meta.get('key') != key or meta.get('status') != 'frozen_before_any_target_scoring'
                or meta.get('policy') != POLICY or Path(meta['base_fit_path']).resolve() != base_path.resolve()
                or Path(meta['proposal_fit_path']).resolve() != proposal_path.resolve()
                or meta['base_fit_sha256'] != sha(base_path) or meta['proposal_fit_sha256'] != sha(proposal_path)
                or meta.get('noise_model') != models[key] or set(meta.get('files', {})) != set(fit['outside_known'])
                or meta.get('source_settings') != SOURCE_SETTINGS
                or meta.get('source_only_observation_facade') is not True
                or meta.get('target_artwork_access_by_fitter') is not False
                or meta.get('supported_count_information_unchanged') is not True):
            raise ValueError('candidate differs from its immutable source/proposal contract')
        for name in ('source_hashes', 'fixture_kwargs', 'outside_known', 'local_shape', 'screen_shape'):
            if meta[name] != fit[name] or raw[name] != fit[name]:
                raise ValueError('candidate original source/geometry differs')
        expected_evidence = {'source-packet', 'source-packet-report', 'quadratic', 'weights', 'solve'}
        expected_evidence.update('selected-'+identity for identity in fit['outside_known'])
        if set(meta.get('evidence', {})) != expected_evidence:
            raise ValueError('candidate numerical evidence registry differs')
        _, _, _, checked_inputs = load_inputs(base_path, fit, proposal_path, raw)
        if checked_inputs != meta['input_bindings']:
            raise ValueError('candidate source coefficient bindings differ')
        local = {str(path): item['fit_sha256']}
        for artifact in [*meta['files'].values(), *meta['evidence'].values()]:
            target = inside(path.parent, artifact['path'])
            local[str(target)] = artifact['sha256']
        verify_files(local)
        solve = read(inside(path.parent, meta['evidence']['solve']['path']))
        summary = {name: value for name, value in solve.items()
                   if name not in ('solver_settings', 'compiler_settings', 'compile_report')}
        if (solve['solver_settings'] != SOLVE_SETTINGS or solve['compiler_settings'] != COMPILER_SETTINGS
                or summary != meta['solve_summary'] or solve['status'] not in ('numerical_gap', 'no_variables')
                or not np.isfinite(solve['numerical_gap']) or solve['numerical_gap'] > SOLVE_SETTINGS['gap_tolerance']):
            raise ValueError('candidate does not satisfy its fixed numerical stop policy')
        bindings = merge_bindings(bindings, local, checked_inputs)
        cases[key] = (path, meta, base_path, fit)
    return marker, design, cases, bindings


def run(args):
    start = time.monotonic()
    output, base, proposal, noise_study, clean_context = map(lambda value: value.resolve(),
        (args.out, args.base, args.proposal, args.noise_study, args.clean_context_run))
    if output.exists() or type(args.workers) is not int or args.workers not in (1, 2, 3):
        raise ValueError('fresh output directory and one to three workers required')
    base_marker, base_cases, base_bindings = _frozen_suite(base)
    proposal_marker, proposal_cases, proposal_bindings = _frozen_suite(proposal)
    validate_pack(base_cases)
    validate_pack(proposal_cases)
    if base_marker['corpus_sha256'] != proposal_marker['corpus_sha256']:
        raise ValueError('base and raw proposal corpora differ')
    models, noise_bindings = load_noise_study(noise_study, base_cases)
    clean_fits, clean_bindings = load_clean_context(clean_context, base, base_marker, base_cases)
    output.mkdir(parents=True)
    producers = freeze_producers(output, set(base_marker['producers']) | set(proposal_marker['producers']) | NEW_PRODUCERS)
    design = dict(policy=POLICY, base=str(base), proposal=str(proposal), noise_study=str(noise_study),
        base_files=base_bindings, proposal_files=proposal_bindings, noise_files=noise_bindings, noise_models=models,
        clean_context_run=str(clean_context), clean_context_files=clean_bindings, clean_context_fits=clean_fits,
        corpus_sha256=base_marker['corpus_sha256'], producers=producers, cases=sorted(base_cases),
        all_twelve_cases_required=True, reference=str(clean_context/'review'), automatic_real_anime_decomposition=False)
    atomic_json(output/'suite-design.json', design, exclusive=True)
    design_hash = sha(output/'suite-design.json')
    tasks = [(key, path, fit, *proposal_cases[key], models[key], output/'cases'/key)
             for key, (path, fit) in sorted(base_cases.items())]
    completed = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(fit_case, task) for task in tasks]):
            key, result = future.result()
            completed[key] = result
    validate_pack(completed)
    verify_files(merge_bindings(base_bindings, proposal_bindings, noise_bindings, clean_bindings))
    verify_producers(output, producers)
    if sha(output/'suite-design.json') != design_hash:
        raise ValueError('scalar design changed during fitting')
    for record in completed.values():
        verify_files({record['fit_path']: record['fit_sha256']})
        meta = read(record['fit_path'])
        verify_files({str(inside(Path(record['fit_path']).parent, item['path'])): item['sha256']
            for item in [*meta['files'].values(), *meta['evidence'].values()]})
    atomic_json(output/'all-fits-frozen.json', dict(status='complete', cases=completed, policy=POLICY,
        suite_design_sha256=design_hash, producers=producers, all_candidates_fixed_before_any_oracle_scoring=True,
        elapsed_seconds=time.monotonic()-start), exclusive=True)
    print('All twelve scalar candidates frozen before rendering', flush=True)
    if not args.fit_only:
        from probes.audit_segment_regression import run as audit
        audit(argparse.Namespace(run=output, out=output/'review', workers=args.workers, video=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, default=ROOT/'work/regression/runs/v16-context-v2-gates')
    parser.add_argument('--proposal', type=Path, default=ROOT/'work/regression/runs/v17-profile-v1')
    parser.add_argument('--noise-study', type=Path,
        default=ROOT/'work/regression/source-diagnostics/screen-noise-validation-v1/results')
    parser.add_argument('--clean-context-run', type=Path,
        default=ROOT/'work/regression/runs/v21-context-buckets-v2')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--fit-only', action='store_true')
    run(parser.parse_args())
