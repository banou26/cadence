"""Import the original, pre-conditioning GLS drawings from accepted V26 inputs.

``extract_original_gls_inputs`` requires an already authenticated accepted-input
mapping. It does not establish V26 acceptance itself. Only ``load_inputs`` calls
the accepted loader. Neither path fits drawings, constructs fixtures, renders
targets, or selects pixels. Loaded arrays and metadata are immutable copies;
the returned accepted inputs retain their original objects and bindings.
"""
from collections.abc import Mapping
from pathlib import Path

from cadence.inverse_drawing import InverseDrawing
from cadence.profile_recovery import _validate_drawing
from probes.accepted_context_stream import _immutable
from probes.regression_profile_stage import FIELDS, _arrays, read, resolve_pipeline, sha
from probes.run_bucket_regression import verify_files
from probes.run_null_component_regression import merge_bindings
from probes.run_regression import validate_pack


ROOT = Path(__file__).resolve().parents[1]
NEW_PRODUCERS = {
    'probes/original_gls_ablation_inputs.py',
    'eval/test_original_gls_ablation_inputs.py',
}
DEPENDENCIES = {
    'cadence/inverse_drawing.py', 'cadence/profile_recovery.py',
    'probes/accepted_context_stream.py', 'probes/accepted_identity_inputs.py',
    'probes/regression_profile_stage.py', 'probes/run_bucket_regression.py',
    'probes/run_null_component_regression.py', 'probes/run_regression.py',
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _shape(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 2
        and all(type(n) is int and n > 0 for n in value),
        'explicit positive integer local and screen shapes required')
    return tuple(value)


def _bound(path, expected, accepted, bindings):
    path = Path(path).resolve()
    _require(isinstance(expected, str) and len(expected) == 64
        and all(c in '0123456789abcdef' for c in expected)
        and accepted.get(str(path)) == expected,
        'original GLS input is absent from accepted bindings: '+str(path))
    verify_files({str(path): expected})
    bindings[str(path)] = expected
    return path


def _case(key, row, accepted):
    _require(isinstance(row, (list, tuple)) and len(row) == 8,
        'complete accepted eight-item case required')
    fit, roster = row[7], row[1]['source_roster']
    _require(isinstance(fit, Mapping) and fit.get('key') == key
        and isinstance(fit.get('scene_id'), str) and isinstance(fit.get('condition'), str)
        and fit['scene_id']+'-'+fit['condition'] == key,
        'accepted original GLS case identity differs')
    sources = fit['source_hashes']
    _require(set(sources) == set(roster) == {str(i) for i in range(49)}
        and set(roster.values()) == {'a', 'b'}, 'complete accepted original/art roster required')
    local_shape, screen_shape = _shape(fit['local_shape']), _shape(fit['screen_shape'])
    outside = fit['outside_known']
    _require(set(outside) == {'a', 'b'} and all(type(v) is bool for v in outside.values()),
        'explicit original GLS exterior declarations required')
    bindings = {}
    fit_path = Path(row[6]).resolve()
    _bound(fit_path, accepted.get(str(fit_path)), accepted, bindings)
    _require(read(fit_path) == fit, 'accepted case metadata changed')
    cache_path = Path(fit['upstream_cache']['current']).resolve()
    _bound(cache_path, accepted.get(str(cache_path)), accepted, bindings)
    cache_path, cache, pipeline_path, pipeline = resolve_pipeline(cache_path, spec=fit)
    _bound(pipeline_path, cache['imported_files'][str(pipeline_path)], accepted, bindings)
    _require(cache['source_hashes'] == sources and cache['local_shape'] == list(local_shape)
        and cache['screen_shape'] == list(screen_shape) and cache['outside_known'] == outside,
        'original GLS cache differs from accepted sources, shape or exterior')
    drawings, reports, archives = {}, {}, {}
    for art in ('a', 'b'):
        artifacts = {}
        for name, suffix in (('original-'+art, '.npz'), ('original-report-'+art, '.json')):
            _require(name in pipeline['files'], 'missing original GLS archive role: '+name)
            item = pipeline['files'][name]
            path = (pipeline_path.parent/item['path']).resolve()
            # Exact producer filenames prevent substituting the later copied
            # profile-input-independent or conditioned-independent stage.
            _require(item['path'] == path.name == name+suffix
                and path.parent == pipeline_path.parent.resolve()
                and cache['imported_files'].get(str(path)) == item['sha256'],
                'original GLS role/path or cache/pipeline binding differs')
            _bound(path, item['sha256'], accepted, bindings)
            artifacts[name] = dict(path=str(path), sha256=item['sha256'])
        arrays = _arrays(artifacts['original-'+art]['path'])
        report = read(artifacts['original-report-'+art]['path'])
        ids = [i for i in range(49) if roster[str(i)] == art]
        _require(set(arrays) == set(FIELDS), 'exact five-field original GLS archive required')
        _require(report.get('drawing_id') == art and report.get('shape') == list(local_shape)
            and report.get('source_ids') == ids
            and report.get('solver', {}).get('converged') is True
            and 'covariance_metric' in report and 'original_data_solver' not in report,
            'original GLS report identity, sources, shape or stage differs')
        drawing = InverseDrawing(art, outside_known=outside[art], report=report, **arrays)
        _validate_drawing(drawing)
        _require(drawing.alpha.shape == local_shape,
            'original GLS canonical shape differs from accepted case')
        _require(report.get('supported_pixels') == int(drawing.supported.sum())
            and report.get('never_observed_pixels') == int((drawing.observation_count == 0).sum())
            and report.get('locally_ambiguous_pixels') == int(
                ((drawing.observation_count > 0) & ~drawing.supported).sum()),
            'original GLS reported canonical counts differ')
        drawings[art], reports[art], archives[art] = arrays, report, artifacts
    verify_files(bindings)
    return _immutable(dict(key=key, scene_id=fit['scene_id'], condition=fit['condition'],
        stage='original_gls', source_ids=tuple(range(49)), source_hashes=dict(sources),
        source_roster=dict(roster), local_shape=local_shape, screen_shape=screen_shape,
        outside_known=dict(outside), drawings=drawings, reports=reports, archives=archives,
        cache_path=str(cache_path), pipeline_path=str(pipeline_path), bindings=bindings))


def extract_original_gls_inputs(inputs):
    """Extend already authenticated all12 V26 inputs without invoking its loader.

    ``original_gls_cases[key]`` exposes ``drawings[art][field]`` and
    ``reports[art]``, explicit source/shape/exterior metadata, and source archive
    paths/hashes. All case evidence is rehashed after the complete extraction.
    The caller still owns prospective producer snapshots and the final complete
    accepted-input rehash. No existing accepted mapping is modified.
    """
    _require(isinstance(inputs, Mapping), 'accepted V26 input mapping required')
    validate_pack(inputs['cases'])
    _require('v26' in inputs['references']
        and set(inputs['references']['v26']) == set(inputs['cases']),
        'complete accepted V26 reference population required')
    additions = {name: sha(ROOT/name) for name in NEW_PRODUCERS | DEPENDENCIES}
    producers = merge_bindings(inputs['producers'], additions)
    bindings = merge_bindings(inputs['bindings'],
        {str(ROOT/name): digest for name, digest in additions.items()})
    cases, evidence = {}, {}
    for key in sorted(inputs['cases']):
        cases[key] = _case(key, inputs['cases'][key], inputs['bindings'])
        evidence = merge_bindings(evidence, dict(cases[key]['bindings']))
    verify_files(merge_bindings(evidence,
        {str(ROOT/name): digest for name, digest in additions.items()}))
    return dict(inputs, original_gls_cases=_immutable(cases),
        bindings=merge_bindings(bindings, evidence), producers=producers)


def load_inputs():
    """Authenticate accepted V26 once, then import its original GLS archives."""
    from probes.accepted_identity_inputs import load_trial_inputs
    return extract_original_gls_inputs(load_trial_inputs())
