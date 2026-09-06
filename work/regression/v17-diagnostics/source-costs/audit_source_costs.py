"""Post-freeze original-equation check; no query truth, scoring or fitting."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path('/home/banou/dev/cadence')
sys.path.insert(0, str(ROOT))
from cadence.inverse_drawing import CompositeObservation
from probes.audit_regression import verify_suite, bind_hash
from probes.regression_profile_stage import FIELDS, verify_profile_bindings
from probes.probe_v15_multiscene import source_only
from probes.v15_scene_pipeline import observation_hash


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def summarize(values):
    values = np.asarray(values)
    if not values.size:
        return dict(count=0, minimum=None, maximum=None, mean=None)
    return dict(count=int(values.size), minimum=float(values.min()), maximum=float(values.max()),
                mean=float(values.mean()))


def audit_case(path, fit, checked):
    # The fixture is consulted only through its original-observation facade.
    from eval.regression_fixture import make_regression_case
    case = source_only(make_regression_case(**fit['fixture_kwargs']))
    verify_profile_bindings(path.parent, fit)
    metadata = fit['profile_recovery']
    pipeline_path = Path(metadata['pipeline_path'])
    pipeline = read(pipeline_path)
    model = pipeline['files']['grain-model']
    model_path = pipeline_path.parent/model['path']
    bind_hash(checked, model_path, model['sha256'])
    with np.load(model_path, allow_pickle=False) as archive:
        predictions = archive['predictions']
    if predictions.shape != (49, *case.screen_shape, 3) or not np.isfinite(predictions).all():
        raise ValueError('invalid bound original grain prediction shape or values')
    data, source_rows = {}, []
    for identity in ('a', 'b'):
        def load(name):
            item = fit['files'][name]
            return arrays(path.parent/item['path'])
        names = metadata['inputs'][identity]
        current = load('current-'+identity)
        incoming = load(names['current'])
        independent = load(names['independent'])
        diag = load(names['complexity_diagnostics'])
        result = load('profile-result-'+identity)
        selected = result['selected']
        y, x = np.nonzero(selected)
        for name in FIELDS:
            if not equal(current[name][~selected], incoming[name][~selected]):
                raise ValueError('unselected source fit bytes changed: '+identity+'/'+name)
            target = independent[name] if name in ('alpha', 'premultiplied') else incoming[name]
            if not equal(current[name][selected], target[selected]):
                raise ValueError('selected source fit bytes differ: '+identity+'/'+name)
        state = load('current-diagnostics-'+identity)['state']
        oldstate = load(names['current_diagnostics'])['state']
        if not np.all(state[selected] == 4) or not equal(state[~selected], oldstate[~selected]):
            raise ValueError('profile state/preservation mismatch')
        data[identity] = dict(current=current, incoming=incoming, diag=diag, result=result,
            selected=selected, y=y, x=x, count=np.zeros(len(y), np.int64),
            new_cost=np.zeros(len(y)), old_cost=np.zeros(len(y)),
            precision=np.asarray(metadata['precision'][identity], np.float64))
    for source_id in case.source_ids:
        observation = case.source_observation(source_id)
        if not isinstance(observation, CompositeObservation):
            observation = CompositeObservation(**vars(observation))
        fingerprint = observation_hash(observation)
        if fingerprint != fit['source_hashes'][str(source_id)]:
            raise ValueError('source observation differs: '+str(source_id))
        source_rows.append(dict(source_id=int(source_id), drawing_id=observation.drawing_id, sha256=fingerprint))
        d = data[observation.drawing_id]
        matrix = observation.local_to_screen
        if (not np.array_equal(matrix[:2, :2], np.eye(2)) or not np.array_equal(matrix[2], [0, 0, 1])
                or not np.array_equal(matrix[:2, 2], np.rint(matrix[:2, 2]))):
            raise ValueError('original whole-pixel translation required')
        sx, sy = d['x']+int(matrix[0, 2]), d['y']+int(matrix[1, 2])
        inside = (sx >= 0) & (sy >= 0) & (sx < case.screen_shape[1]) & (sy < case.screen_shape[0])
        visible = np.flatnonzero(inside)
        visible = visible[observation.unoccluded[sy[visible], sx[visible]]]
        lx, ly, px, py = d['x'][visible], d['y'][visible], sx[visible], sy[visible]
        b = observation.background[py, px].astype(np.float64)
        image = observation.image[py, px].astype(np.float64)
        mean = predictions[int(source_id), py, px].astype(np.float64)
        corrected = image-mean
        for label, drawing in (('new', d['current']), ('old', d['incoming'])):
            residual = drawing['premultiplied'][ly, lx].astype(np.float64)
            residual += (1-drawing['alpha'][ly, lx].astype(np.float64))[:, None]*b-corrected
            d[label+'_cost'][visible] += np.einsum('ni,ij,nj->n', residual, d['precision'], residual)
        d['count'][visible] += 1
    rows = {}
    for identity, d in data.items():
        selected, diag, result = d['selected'], d['diag'], d['result']
        if not equal(d['count'], d['current']['observation_count'][selected]):
            raise ValueError('direct original visibility counts differ')
        pre = diag['continuous_sse'][selected]
        allowance = result['source_storage_allowance'][selected]
        arithmetic = diag['arithmetic_allowance'][selected]
        cap = pre+allowance+arithmetic
        excess = d['new_cost']-cap
        penalty_new = diag['penalized_continuous_sse'][selected]-pre
        penalty_old = (diag['penalized_endpoint_sse'][..., 1][selected]
                       -diag['endpoint_sse'][..., 1][selected])
        actual_data_change = float((d['new_cost']+penalty_new-d['old_cost']-penalty_old).sum())
        olda, newa = d['incoming']['alpha'].astype(float), d['current']['alpha'].astype(float)
        h, v = diag['horizontal_weight'], diag['vertical_weight']
        boundary_change = float((h*(np.abs(newa[:, :-1]-newa[:, 1:])-np.abs(olda[:, :-1]-olda[:, 1:]))).sum()
            +(v*(np.abs(newa[:-1]-newa[1:])-np.abs(olda[:-1]-olda[1:]))).sum())
        actual_change = actual_data_change+boundary_change
        declared_change = -metadata['reports'][identity]['declared_energy_reduction']
        worst = int(np.argmax(excess)) if len(excess) else None
        rows[identity] = dict(selected_texels=int(selected.sum()), original_visible_observations=int(d['count'].sum()),
            support_count_information_exact=True, emitted_profile_bytes_exact=True, unselected_bytes_exact=True,
            original_view_counts_exact=True, precision=d['precision'].tolist(),
            actual_corrected_source_cost=summarize(d['new_cost']), archived_pre_storage_cost=summarize(pre),
            storage_allowance=summarize(allowance), archived_arithmetic_allowance=summarize(arithmetic),
            actual_minus_pre_storage=summarize(d['new_cost']-pre),
            cap_violations=int(np.count_nonzero(excess > 0)), maximum_cap_excess=float(excess.max()) if len(excess) else None,
            actual_minus_pre_plus_storage=summarize(d['new_cost']-pre-allowance),
            actual_penalized_source_and_boundary_change=actual_change,
            conservative_declared_change=declared_change,
            actual_change_minus_conservative_change=actual_change-declared_change,
            worst_cap_texel=None if worst is None else dict(canonical_xy=[int(d['x'][worst]), int(d['y'][worst])],
                count=int(d['count'][worst]), actual_cost=float(d['new_cost'][worst]),
                pre_storage=float(pre[worst]), storage_allowance=float(allowance[worst]), arithmetic=float(arithmetic[worst])))
        if (excess > 0).any():
            raise ValueError('stored profile cost exceeded archived conservative cap: '+identity)
    return dict(status='complete', scene_id=fit['scene_id'], condition=fit['condition'],
        source_hashes=source_rows, grain_model_path=str(model_path), grain_model_sha256=model['sha256'],
        drawings=rows, query_truth_access=False, refitting=False, original_residual_restoration_not_audited_here=True)


def run(args):
    run = args.run.resolve()
    if args.wait:
        while not (run/'all-fits-frozen.json').exists():
            time.sleep(5)
    marker, cases, checked = verify_suite(run)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    producer = Path(__file__).resolve()
    checked[str(producer)] = sha(producer)
    write(out/'inputs-frozen.json', dict(run=str(run), marker_sha256=sha(run/'all-fits-frozen.json'),
        auditor_sha256=checked[str(producer)], sources='all six grain cases; every selected texel',
        query_truth_access=False, source_backgrounds_and_geometry_supplied=True))
    results = {}
    for key in sorted(cases):
        if not key.endswith('-grain'):
            continue
        path, fit = cases[key]
        result = audit_case(path, fit, checked)
        write(out/(key+'.json'), result)
        results[key] = result
        print(json.dumps(dict(case=key, selected=sum(d['selected_texels'] for d in result['drawings'].values()),
            cap_violations=sum(d['cap_violations'] for d in result['drawings'].values()))), flush=True)
    for path, digest in checked.items():
        if sha(path) != digest:
            raise ValueError('bound input/producer changed during source cost audit: '+path)
    report = dict(status='complete', cases=results, bound_files=checked, source_count=294,
        fitting=False, query_truth_access=False,
        limitations=['Checks the archived conditioned source model, not actual latent artwork or actual grain.',
            'Source residual reduction does not imply improvement on other backgrounds.',
            'Arithmetic and storage quantities are conservative bounds, not measured noise variance.',
            'Original residual-hold playback and query rendering are covered by the separate twelve-case audit.'])
    write(out/'report.json', report)
    print(json.dumps(dict(status='complete', report=str(out/'report.json'))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--wait', action='store_true')
    run(parser.parse_args())
