"""Freeze source-context diagnostics for every recovered V17 texel.

This is a diagnostic of an already frozen, rejected candidate. It reads no
output maps or audit-selected coordinates and changes no candidate artifacts.
"""
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from probes.audit_regression import bind_hash
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import _arrays, read, sha, verify_profile_bindings
from probes.source_context_diagnostic import analyze_source_contexts
from probes.v15_scene_pipeline import observation_hash


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def _mapping(checked):
    path = ROOT/'work/decomposition-v15/source-preservation-audit/audit.py'
    bind_hash(checked, path, sha(path))
    spec = importlib.util.spec_from_file_location('context_source_mapping', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mapped_array


def _frozen_suite(run):
    path = run/'producers/probes/audit_regression.py'
    spec = importlib.util.spec_from_file_location('frozen_v17_context_verifier', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = run/'producers'
    marker, cases, checked = module.verify_suite(run)
    # Renderer integration can advance while the old source fixture/numerical
    # producers used to extract this study remain byte-bound to the old run.
    integration = {'probes/run_regression.py', 'probes/audit_regression.py'}
    for name, digest in marker['producers'].items():
        if name not in integration:
            bind_hash(checked, ROOT/name, digest)
    return marker, cases, checked


def _case(path, meta, out, checked, mapped_array):
    from eval.regression_fixture import make_regression_case
    case = source_only(make_regression_case(**meta['fixture_kwargs']))
    verify_profile_bindings(path.parent, meta)
    stage = meta['profile_recovery']
    pipeline_path = Path(stage['pipeline_path'])
    pipeline = read(pipeline_path)
    bind_hash(checked, pipeline_path, sha(pipeline_path))
    def pipeline_file(name):
        item = pipeline['files'][name]
        target = pipeline_path.parent/item['path']
        bind_hash(checked, target, item['sha256'])
        return target
    model_path = pipeline_file('grain-model')
    model_report = read(pipeline_file('grain-model-report'))
    prediction = mapped_array(model_path, 'predictions')
    pattern = mapped_array(model_path, 'pattern_ids')
    available = mapped_array(model_path, 'available_by_pattern')
    time_index = {int(sid): index for index, sid in enumerate(model_report['source_ids'])}
    ids = np.asarray(case.source_ids, np.int64)
    if not np.array_equal(ids, np.arange(49)) or set(time_index) != set(ids.tolist()):
        raise ValueError('all49 original source IDs and grain predictions required')
    data = {}
    for identity in case.drawing_ids:
        def load(name):
            item = meta['files'][name]
            target = path.parent/item['path']
            bind_hash(checked, target, item['sha256'])
            return _arrays(target)
        selection_key = 'profile-result-'+identity
        selection = load(selection_key)['selected']
        current = load('current-'+identity)
        independent = load(stage['inputs'][identity]['independent'])
        y, x = np.nonzero(selection)
        shape = (len(x), len(ids), 3)
        inputs = dict(selected=selection_key, raw_current='current-'+identity,
            incoming=stage['inputs'][identity]['current'], independent=stage['inputs'][identity]['independent'],
            raw_current_diagnostics='current-diagnostics-'+identity,
            incoming_diagnostics=stage['inputs'][identity]['current_diagnostics'])
        bindings = {label: dict(path=str(path.parent/meta['files'][key]['path']),
            sha256=meta['files'][key]['sha256']) for label, key in inputs.items()}
        selection_binding = dict(dtype=str(selection.dtype), shape=list(selection.shape),
            sha256=hashlib.sha256(selection.tobytes()).hexdigest())
        data[identity] = dict(x=x, y=y, precision=np.asarray(stage['precision'][identity]),
            input_bindings=bindings, selected_mask=selection_binding,
            expected_count=current['observation_count'][selection],
            archived_alpha=independent['alpha'][selection],
            archived_p=independent['premultiplied'][selection],
            background=np.zeros(shape), original=np.zeros(shape), corrected=np.zeros(shape),
            visible=np.zeros(shape[:2], bool), conditioned=np.zeros(shape[:2], bool))
    source_hashes = {}
    for column, source_id in enumerate(ids):
        observation = case.source_observation(int(source_id))
        fingerprint = observation_hash(observation)
        if fingerprint != meta['source_hashes'][str(source_id)]:
            raise ValueError('original source hash changed: '+str(source_id))
        source_hashes[str(source_id)] = fingerprint
        d = data[observation.drawing_id]
        matrix = observation.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2))
                or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('whole-pixel original registration required')
        sx, sy = d['x']+int(matrix[0, 2]), d['y']+int(matrix[1, 2])
        inside = (sx >= 0) & (sy >= 0) & (sx < case.screen_shape[1]) & (sy < case.screen_shape[0])
        rows = np.flatnonzero(inside)
        rows = rows[observation.unoccluded[sy[rows], sx[rows]]]
        px, py, t = sx[rows], sy[rows], time_index[int(source_id)]
        d['visible'][rows, column] = True
        d['background'][rows, column] = observation.background[py, px]
        d['original'][rows, column] = observation.image[py, px]
        d['corrected'][rows, column] = d['original'][rows, column]-prediction[t, py, px].astype(np.float64)
        d['conditioned'][rows, column] = available[pattern[py, px], t]
        if column % 12 == 0:
            print(json.dumps(dict(case=out.name, source_id=int(source_id), stage='source_verified')), flush=True)
    summaries, drawings, outputs, decision_files, input_bindings = {}, {}, {}, {}, {}
    for identity, d in data.items():
        count = d['visible'].sum(axis=1)
        if not np.array_equal(count, d['expected_count']):
            raise ValueError('visible original count differs from archived fit')
        report = analyze_source_contexts(d['background'], d['corrected'], d['visible'], d['precision'], source_ids=ids)
        for index, row in enumerate(report['points']):
            row.update(drawing_id=identity, canonical_xy=[int(d['x'][index]), int(d['y'][index])],
                archived_profile_alpha=float(d['archived_alpha'][index]),
                archived_profile_premultiplied_bgr=d['archived_p'][index].tolist(),
                conditioning_available_count=int(d['conditioned'][index, d['visible'][index]].sum()))
            row['full_alpha_minus_archived'] = None if row['full_alpha'] is None else row['full_alpha']-row['archived_profile_alpha']
        sequence_path = out/(identity+'-source-sequences.npz')
        np.savez_compressed(sequence_path, canonical_xy=np.column_stack((d['x'], d['y'])),
            drawing_id=np.asarray(identity), source_ids=ids, precision=d['precision'],
            background=d['background'], original=d['original'], corrected=d['corrected'],
            visible=d['visible'], conditioning_available=d['conditioned'],
            archived_count=d['expected_count'], archived_profile_alpha=d['archived_alpha'],
            archived_profile_premultiplied=d['archived_p'])
        report['source_sequences'] = dict(path=sequence_path.name, sha256=sha(sequence_path))
        decision_path = out/(identity+'-context-decisions.npz')
        np.savez_compressed(decision_path, canonical_xy=np.column_stack((d['x'], d['y'])),
            all_contexts_informative=np.asarray([row['all_contexts_informative'] for row in report['points']], bool),
            all_contexts_prefer_profile=np.asarray([row['all_contexts_prefer_profile'] for row in report['points']], bool))
        decision_files[identity] = dict(path=decision_path.name, sha256=sha(decision_path))
        input_bindings[identity] = dict(files=d['input_bindings'], selected_mask=d['selected_mask'])
        result_path = out/(identity+'-contexts.json')
        _write(result_path, report)
        summaries[identity] = report['summary']
        drawings[identity] = dict(path=result_path.name, sha256=sha(result_path))
        outputs[sequence_path.name] = sha(sequence_path)
    result = dict(status='complete', case=out.name, selection='every archived V17 profile-recovery selected texel',
        scene_id=meta['scene_id'], condition=meta['condition'], source_hashes=source_hashes,
        local_shape=list(case.local_shape), screen_shape=list(case.screen_shape),
        summaries=summaries, drawings=drawings, source_arrays=outputs, decisions=decision_files,
        input_bindings=input_bindings, query_truth_access=False,
        source_count_support_reproduced=True, candidate_arrays_changed=False,
        grain_model_sha256=sha(model_path), nuisance_refitted_per_holdout=False,
        precision_refitted_per_holdout=False, source_background_and_visibility_supplied=True)
    _write(out/'report.json', result)
    return result


def run(args):
    """Validate V17 inputs, archive all selected source rows, and freeze diagnostics."""
    start = time.monotonic()
    marker, cases, checked = _frozen_suite(args.run.resolve())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for path in (Path(__file__).resolve(), ROOT/'probes/source_context_diagnostic.py'):
        bind_hash(checked, path, sha(path))
    mapped_array = _mapping(checked)
    _write(out/'inputs-frozen.json', dict(run=str(args.run.resolve()),
        fit_marker_sha256=sha(args.run/'all-fits-frozen.json'),
        selection='all archived selected texels from all six grain cases, no quality-based sampling',
        context_definition='exact numeric BGR equality, no quantization or closeness tolerance',
        predicate='every context identifiable after removal and profile held SSE < matched opaque held SSE minus arithmetic allowance',
        no_query_truth_or_audit_map_reads=True, source_background_and_geometry_supplied=True,
        nuisance_and_precision_fixed_not_cross_fitted=True,
        diagnostic_producers={str(path): checked[str(path)] for path in (
            Path(__file__).resolve(), ROOT/'probes/source_context_diagnostic.py')}))
    results = {}
    for key, (path, meta) in sorted(cases.items()):
        if meta['condition'] != 'grain':
            continue
        directory = out/key
        directory.mkdir()
        result = _case(path, meta, directory, checked, mapped_array)
        results[key] = dict(path=str((directory/'report.json').relative_to(out)),
            sha256=sha(directory/'report.json'), summaries=result['summaries'])
        print(json.dumps(dict(case=key, stage='complete', summaries=result['summaries'])), flush=True)
        gc.collect()
    if len(results) != 6:
        raise ValueError('all six grain cases required')
    for path, expected in checked.items():
        if sha(path) != expected:
            raise ValueError('bound source or producer changed during diagnostic: '+path)
    report = dict(status='complete', elapsed_seconds=time.monotonic()-start, cases=results,
        bound_files=checked, original_source_hashes_verified=294,
        query_truth_access=False, candidate_arrays_changed=False,
        global_fit_marker_sha256=sha(args.run/'all-fits-frozen.json'),
        limitations=['Selected-set diagnosis of rejected V17, not a new unbiased candidate validation.',
            'Conditional grain prediction and covariance remain fixed across background holdouts.',
            'Exact background contexts and source count do not establish independent observations.',
            'Even unanimous predictive preference does not establish latent opacity under correlated grain.'])
    _write(out/'report.json', report)
    print(json.dumps(dict(status='complete', report=str(out/'report.json'), elapsed_seconds=report['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
