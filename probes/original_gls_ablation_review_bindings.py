"""Bind a completed single-policy ablation before independent native replay.

Inputs must already come from original_gls_ablation_inputs.load_inputs (or an
explicit tiny test substitute). This adapter never calls an accepted loader,
fits a model, reconstructs source observations, reads error arrays, or decodes
video. It authenticates the native source-first graph and original canonical
coefficients. The inspector still owns fresh source replay, independent frame
arithmetic, error/count recomputation and decoded-media verification.
"""
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

import numpy as np

from probes.accepted_context_stream import _immutable, _plain
from probes.audit_null_component_regression import same_bytes
from probes.audit_occupancy_graph import array_sha
from probes.audit_regression import REGRESSION_POLICY
from probes.original_gls_ablation_audit import completion_failures
from probes.regression_profile_stage import read, sha
from probes.run_bucket_regression import verify_files, verify_producers
from probes.run_null_component_regression import merge_bindings
from probes.run_original_gls_ablation import NEW_PRODUCERS, POLICY, resource_plan
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
NATIVE_PRODUCERS = frozenset(NEW_PRODUCERS)
FIELDS = frozenset(('premultiplied', 'alpha', 'supported', 'observation_count', 'information_ratio'))
CLOCK = dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121)
STATUS = 'complete_all12_original_gls_supported_ablation'


def require(value, message):
    if not value:
        raise ValueError(message)


def graph(value):
    require(isinstance(value, Mapping), 'explicit file-binding mapping required')
    result = dict(value)
    for path, digest in result.items():
        require(isinstance(path, str) and str(Path(path).resolve()) == path
            and isinstance(digest, str) and len(digest) == 64
            and all(c in '0123456789abcdef' for c in digest), 'absolute paths and SHA256 bindings required')
    return result


def checked(path, expected):
    path = Path(path).resolve()
    verify_files(graph({str(path): expected}))
    return read(path)


def model_contract(stage, key, inputs):
    """Join the loader's original-role model to this case without refitting it."""
    fit = inputs['cases'][key][7]
    require(stage['key'] == key and stage['stage'] == 'original_gls'
        and tuple(stage['source_ids']) == tuple(range(49))
        and dict(stage['source_hashes']) == dict(fit['source_hashes'])
        and set(stage['source_roster']) == {str(i) for i in range(49)}
        and set(stage['source_roster'].values()) == {'a', 'b'}
        and tuple(stage['local_shape']) == tuple(fit['local_shape'])
        and tuple(stage['screen_shape']) == tuple(fit['screen_shape'])
        and set(stage['drawings']) == set(stage['outside_known']) == {'a', 'b'},
        'complete original-GLS model and accepted case association required')
    hashes = {}
    for art, fields in stage['drawings'].items():
        require(set(fields) == FIELDS and type(stage['outside_known'][art]) is bool,
            'five original canonical fields and explicit exterior declarations required')
        hashes[art] = {name: array_sha(value) for name, value in fields.items()}
    bindings = graph(stage['bindings'])
    require(bindings and all(inputs['bindings'].get(path) == digest for path, digest in bindings.items()),
        'original model source files must be in the authenticated input graph')
    return dict(source_ids=list(stage['source_ids']), source_hashes=dict(stage['source_hashes']),
        source_roster=dict(stage['source_roster']), local_shape=list(stage['local_shape']),
        screen_shape=list(stage['screen_shape']), outside_known=dict(stage['outside_known']),
        array_hashes=hashes, bindings=bindings)


def native_case_graph(path, report, key, inputs, model, source_receipt):
    """All current case roles, including exactly the original five-field arrays."""
    path = Path(path).resolve()
    scene, condition = key.rsplit('-', 1)
    fit = inputs['cases'][key][7]
    require(report['status'] == 'complete' and report['scene_id'] == scene
        and report['condition'] == condition and report['role'] == 'regression'
        and report['policy'] == POLICY and report['regression_policy'] == REGRESSION_POLICY
        and report['clock'] == CLOCK and report['corpus_sha256'] == inputs['corpus_sha256']
        and report['source_hashes'] == model['source_hashes']
        and report['fixture_kwargs'] == _plain(fit['fixture_kwargs'])
        and report['source_replay'] == source_receipt['report']['inherited_source_replay']
        and report['canonical_scope'] == 'original GLS ablation coefficients, no prior-state labels'
        and report['original_gls_array_hashes'] == model['array_hashes']
        and report['original_gls_outside_known'] == model['outside_known']
        and report['original_gls_source_bindings'] == model['bindings']
        and report['candidate_received_only_identity_view'] is True,
        'native case identity, original model, source replay or policy differs')
    completion_failures({key: report})
    require(set(report['canonical_files']) == {'a', 'b'} and len(report['frames']) == 121,
        'complete canonical and native frame registries required')
    result = {str(path): sha(path)}
    for art, item in report['canonical_files'].items():
        require(item['path'] == 'current-'+art+'.npz', 'original canonical role differs')
        target = path.parent/item['path']
        verify_files({str(target): item['sha256']})
        with np.load(target, allow_pickle=False) as archive:
            require(len(archive.files) == len(FIELDS) and set(archive.files) == FIELDS
                and all(same_bytes(archive[name], inputs['original_gls_cases'][key]['drawings'][art][name])
                    for name in FIELDS), 'native canonical bytes are not the bound original GLS model')
        result[str(target)] = item['sha256']
    for index, row in enumerate(report['frames']):
        item = row['error_map']
        require(type(row['output_index']) is int and row['output_index'] == index
            and item['path'] == f'maps/{index:05d}.npz', 'complete ordered native map roles required')
        result[str(path.parent/item['path'])] = item['sha256']
    h, w = fit['screen_shape']
    for variant in ('exports', 'previews'):
        require(set(report[variant]) == {'original', 'result', 'comparison'}, 'all six current videos required')
        for role, item in report[variant].items():
            suffix = '-rgb8.mp4' if variant == 'exports' else '-preview.mp4'
            target = path.parent/(role+suffix)
            count, rate = (49, 24) if role == 'original' else (121, 60)
            height, width = (h+48, 2*w) if role == 'comparison' else (h, w)
            require(Path(item['path']).resolve() == target
                and type(item['frames']) is int and item['frames'] == count
                and Fraction(item['rate']) == rate and item['height'] == height and item['width'] == width
                and item['codec'] == 'h264'
                and item['pixel_format'] == ('gbrp' if variant == 'exports' else 'yuv420p'),
                'current video role, rational clock, geometry or codec differs')
            if variant == 'exports':
                require(item['decoded_pixels_exact'] is True
                    and item['decoded_pixel_sha256'] == item['input_pixel_sha256'],
                    'native RGB8 export must declare exact input pixels')
            else:
                raw = report['exports'][role]
                require(Path(item['source']).resolve() == path.parent/(role+'-rgb8.mp4')
                    and item['source_file_sha256'] == raw['file_sha256']
                    and item['source_decoded_pixel_sha256'] == raw['decoded_pixel_sha256']
                    and item['frame_count_preserved'] is True and item['timing_preserved'] is True
                    and item['decoded_pixels_exact'] is False,
                    'preview must bind its own current RGB8 source without a lossless claim')
            result[str(target)] = item['file_sha256']
    verify_files(graph(result))
    return result


def bind_trial(trial, expected_sha256, inputs):
    """Return an immutable graph for the separate once-per-case native inspector.

    ``cases[key]`` is ``(absolute_report_path, immutable_report)``. ``sources``
    holds all source-preflight receipts; ``models`` contains their original GLS
    contracts. ``bindings`` includes all native evidence and producer snapshots.
    Use ``_plain`` when comparing immutable metadata with JSON list values.
    Ordinary quality failures are retained, not treated as binding failures.
    """
    trial = Path(trial).resolve()
    top_path = trial/'report.json'
    top = checked(top_path, expected_sha256)
    require(top['status'] == STATUS and top['policy'] == POLICY,
        'completed current single-policy ablation required')
    validate_pack(inputs['cases'])
    validate_pack(inputs['original_gls_cases'])
    validate_pack(top['cases'])
    review = trial/'review'
    summary_path = review/'report.json'
    pointer = top['review_report']
    require(pointer['path'] == str(summary_path), 'top must name its own current review summary')
    summary = checked(summary_path, pointer['sha256'])
    require({name: value for name, value in top.items() if name != 'review_report'} == summary,
        'top-level report differs from its bound review summary')
    require(summary['corpus_sha256'] == inputs['corpus_sha256']
        and summary['regression_policy'] == REGRESSION_POLICY
        and summary['source_preservation_failed_cases'] == []
        and summary['all_inputs_unchanged'] is True and summary['all12_sources_before_targets'] is True
        and summary['independent_native_review_required'] is True and summary['automatically_promoted'] is False,
        'complete unpromoted native ablation metadata required')
    declared_inputs = graph(summary['input_bindings'])
    original_inputs = graph(inputs['bindings'])
    design_path = trial/'suite-design.json'
    design = checked(design_path, declared_inputs[str(design_path)])
    models = {key: model_contract(stage, key, inputs) for key, stage in inputs['original_gls_cases'].items()}
    producers = merge_bindings(dict(inputs['producers']), {name: sha(ROOT/name) for name in NATIVE_PRODUCERS})
    require(design == dict(status='all12_original_models_fixed_before_source_replay_or_target',
        policy=POLICY, cases=sorted(inputs['cases']), models=models,
        corpus_sha256=inputs['corpus_sha256'], producers=producers,
        input_bindings=original_inputs, resource_plan=resource_plan(inputs)),
        'fixed all12 original design, producers or input graph differs')
    verify_producers(trial, producers)
    require({str(path.relative_to(trial/'producers')) for path in (trial/'producers').rglob('*') if path.is_file()}
        == set(producers), 'native producer snapshot roster differs')
    bindings = merge_bindings(original_inputs, {str(design_path): sha(design_path)})
    marker_path = trial/'all-sources-frozen.json'
    marker = checked(marker_path, declared_inputs[str(marker_path)])
    require(marker['status'] == 'all12_source_replays_complete_before_any_target'
        and marker['policy'] == POLICY and marker['suite_design_sha256'] == sha(design_path)
        and set(marker['cases']) == set(inputs['cases']), 'complete native source-first marker required')
    sources = marker['cases']
    for key, item in sorted(sources.items()):
        path = trial/'source-preflight'/(key+'.json')
        require(item['path'] == str(path), 'source receipt must occupy its own current case role')
        row = checked(path, item['sha256'])
        model = models[key]
        require(row == item['report'] and row['status'] == 'complete_original_gls_source_preflight'
            and row['key'] == key and row['target_access'] is False
            and row['source_ids'] == list(range(49)) and row['source_hashes'] == model['source_hashes']
            and row['source_roster'] == model['source_roster'] and row['original_gls'] == model
            and isinstance(row['inherited_source_replay'], dict),
            'source receipt body or original model association differs')
        local = graph(row['bindings'])
        require(all(local.get(path) == digest for path, digest in model['bindings'].items()),
            'source receipt omits its original model bindings')
        bindings = merge_bindings(bindings, local, {str(path): item['sha256']})
    require(graph(marker['bindings']) == bindings, 'complete source-marker binding union differs')
    bindings = merge_bindings(bindings, {str(marker_path): sha(marker_path)})
    audit_path = review/'audit-inputs-frozen.json'
    audit = checked(audit_path, summary['audit_inputs_sha256'])
    require(audit == dict(status='all12_original_stages_and_sources_before_native', policy=POLICY,
        files=bindings, reference_files=graph(inputs['reference_bindings']), producers=producers,
        regression_policy=REGRESSION_POLICY, video_requested=True), 'native audit freeze body differs')
    bindings = merge_bindings(bindings, {str(audit_path): sha(audit_path)})
    require(declared_inputs == bindings, 'top/summary input union must also include the audit freeze')
    cases, reports, outputs = {}, {}, {}
    for key, entry in sorted(summary['cases'].items()):
        path = review/key/'report.json'
        require(entry['report_path'] == key+'/report.json', 'current native case summary path differs')
        report = checked(path, entry['report_sha256'])
        outputs = merge_bindings(outputs, native_case_graph(path, report, key, inputs, models[key], sources[key]))
        require(entry == dict(report_path=key+'/report.json', report_sha256=sha(path),
            applied_pixel_occurrences=report['applied_pixel_occurrences'],
            changed_pixel_occurrences=report['changed_pixel_occurrences'],
            reference_comparison=report['reference_comparison'], regression_detected=report['regression_detected']),
            'native summary/case accounting differs')
        cases[key], reports[key] = (path, report), report
    require(graph(summary['verified_output_bindings']) == outputs and len(outputs) == 12*130,
        'complete exact all12 native output graph differs')
    failures = completion_failures(reports)
    require(summary['regression_failed_cases'] == failures,
        'summary quality failures differ from completed cases')
    bindings = merge_bindings(bindings, outputs, graph(inputs['reference_bindings']),
        {str(summary_path): pointer['sha256'], str(top_path): expected_sha256},
        {str(ROOT/name): digest for name, digest in producers.items()},
        {str(trial/'producers'/name): digest for name, digest in producers.items()})
    verify_files(bindings)
    return _immutable(dict(trial=trial, review=review, trial_sha256=expected_sha256,
        top=top, summary=summary, design=design, marker=marker, audit=audit,
        cases=cases, sources=sources, models=models, bindings=bindings,
        reports=reports, case_paths={key: path for key, (path, _report) in cases.items()},
        source_preflights={key: item['report'] for key, item in sources.items()}, stage_contracts=models,
        producers=producers, outputs=outputs,
        native_source_first_graph_authenticated=True, fresh_source_replay_performed=False,
        native_arithmetic_verified=False, decoded_media_verified=False))
