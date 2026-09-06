"""Freeze exact training-pool replays before verification, overlays and truth."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.alias_family_validation import validate_frozen_discovery
from cadence.camera import _errors
from cadence.proposal_pool_replay import (AUDITED_CAMERA_SHA256, AUDITED_MOTION_DISCOVERY_SHA256, canonical_digest,
                                         replay_training_pool, verify_and_expand)
from probes.audit_registration_cycles import resize_to_native, transformed
from probes.probe_hd_entry_motion import _expected_matrix, file_hash, write_json


def grade_expanded_pairs(case, registration, results, old_evaluation):
    """Truth-scored diagnostics after every source-only overlay has frozen."""
    shape = tuple(registration['diagnostics']['analysis_shape'])
    resize = resize_to_native(case.screen_shape, shape)
    inverse = np.linalg.inv(resize)
    front = case.truth.layers_at(0).occluder_alpha
    names = ('background', 'target', 'occluder')

    def labels(points, source_id):
        xy = np.rint(points).astype(int)
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < case.screen_shape[1]) & (xy[:, 1] >= 0) & (xy[:, 1] < case.screen_shape[0])
        value = np.full(len(xy), -1, int)
        rows = np.flatnonzero(valid)
        value[rows] = np.where(front[xy[rows, 1], xy[rows, 0]] >= .999, 2, 0)
        local = xy - case.source_local_to_screen(source_id)[:2, 2].astype(int)
        valid &= (local[:, 0] >= 0) & (local[:, 0] < case.local_shape[1]) & (local[:, 1] >= 0) & (local[:, 1] < case.local_shape[0])
        rows = np.flatnonzero(valid & (value != 2))
        alpha = case.truth.alpha[case.drawing_id_at_source(source_id)][local[rows, 1], local[rows, 0]]
        value[rows[alpha >= .999]] = 1
        value[rows[(alpha > 0) & (alpha < .999)]] = 3
        return value

    previous = {(p['source'], p['target']): p for p in old_evaluation['pairs']}
    threshold = registration['diagnostics']['config']['ransac_threshold']
    geometry_limit = old_evaluation['geometry_tolerance_native_pixels']
    minimum = old_evaluation['minimum_center_labeled_witnesses']
    rows, gains = [], []
    counts = {name: dict(original_validated_pairs=0, replay_overlay_supported_pairs=0) for name in names}
    retained_score_checks = 0
    for result in results:
        if result['status'] != 'exact_original_reproduction':
            rows.append(dict(pair_index=result['pair_index'], status=result['status']))
            continue
        original_pair = registration['pairs'][result['pair_index']]
        source, target = (registration['frame_indices'][original_pair[k]] for k in ('source', 'target'))
        expanded = result['replay']['expanded_discovery']
        p_analysis = np.asarray(expanded['source_points']).reshape(-1, 2)
        q_analysis = np.asarray(expanded['target_points']).reshape(-1, 2)
        p, q = transformed(p_analysis, resize), transformed(q_analysis, resize)
        lp, lq = labels(p, source), labels(q, target)
        hypotheses = []
        for index, hypothesis in enumerate(expanded['hypotheses']):
            matrix = np.asarray(hypothesis['matrix'])
            native = resize @ matrix @ inverse
            supported = np.flatnonzero(_errors(p_analysis, q_analysis, matrix) <= threshold)
            scores = {}
            for label, name in enumerate(names):
                relevant = supported[(lp[supported] == label) & (lq[supported] == label)]
                expected = _expected_matrix(case, name, source, target)
                errors = np.linalg.norm(transformed(p[relevant], native) - transformed(p[relevant], expected), axis=1)
                witness = np.linalg.norm(q[relevant] - transformed(p[relevant], expected), axis=1)
                error90 = float(np.percentile(errors, 90)) if len(relevant) else None
                witness90 = float(np.percentile(witness, 90)) if len(relevant) else None
                scores[name] = dict(center_labeled_witnesses=len(relevant), prediction_error_p90=error90,
                    matched_witness_error_p90=witness90,
                    supported_candidate_present=bool(len(relevant) >= minimum and error90 <= geometry_limit and witness90 <= geometry_limit),
                    expected_source_to_target_native=expected.tolist())
            original_count = len(original_pair['discovery']['hypotheses'])
            if index < original_count:
                expected_scores = previous[source, target]['hypotheses'][index]['layer_scores']
                if canonical_digest(scores) != canonical_digest(expected_scores):
                    raise ValueError('retained candidate truth diagnostic did not reproduce exactly')
                retained_score_checks += 1
            hypotheses.append(dict(hypothesis=index, historical_validated=hypothesis['validated'],
                historical_exported=index < original_count, layer_scores=scores))
        supported_indices = {f['representative'] for f in result['overlay']['families'] if f['representative_geometry_supported']}
        for name in names:
            counts[name]['original_validated_pairs'] += any(h['historical_validated'] is True and h['layer_scores'][name]['supported_candidate_present'] for h in hypotheses)
            counts[name]['replay_overlay_supported_pairs'] += any(hypotheses[i]['layer_scores'][name]['supported_candidate_present'] for i in supported_indices)
        for index in sorted(supported_indices):
            h = hypotheses[index]
            if h['historical_validated'] is not True:
                gains.append(dict(source=source, target=target, **h,
                    supported_center_layers=[name for name, score in h['layer_scores'].items() if score['supported_candidate_present']],
                    contradicted_center_layers=[name for name, score in h['layer_scores'].items()
                        if score['center_labeled_witnesses'] >= minimum and score['prediction_error_p90'] > geometry_limit]))
        rows.append(dict(source=source, target=target, hypotheses=hypotheses, supported_representatives=sorted(supported_indices)))
    return dict(candidate_counts=counts, pairs=rows, newly_supported_representatives=gains,
        retained_truth_diagnostics_exact_checks=retained_score_checks,
        geometry_tolerance_native_pixels=geometry_limit, minimum_center_labeled_witnesses=minimum,
        scope='post-freeze geometric availability only; historical None is never relabeled as an original validation flag',
        limitations=['Only the tested family representative receives new overlay support.',
                     'Center labels do not prove complete descriptor ownership or a semantic layer.',
                     'Supported unresolved families do not certify a unique physical motion.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', default=[ROOT / ('work/decomposition-v9/' + name)
        for name in ('hd-entry-image-motion', 'hd-entry-image-motion-native', 'hd-entry-image-motion-native-bandwidth')])
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must be new')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    names = ('cadence/proposal_pool_replay.py', 'eval/test_proposal_pool_replay.py',
        'eval/test_proposal_pool_probe.py',
        'probes/probe_proposal_pool_replay.py', 'cadence/alias_family_validation.py',
        'cadence/motion_discovery.py', 'cadence/camera.py', 'probes/probe_hd_entry_motion.py',
        'probes/audit_registration_cycles.py', 'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
        'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py')
    producers = {}
    for name in names:
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        producers[name] = file_hash(target)
    cases = []
    for run in args.runs:
        report = json.loads((run / 'report.json').read_text())
        if report['status'] != 'complete' or not report['all_hypotheses_frozen_before_any_truth_scoring']:
            raise ValueError('completed frozen source extraction required')
        archived_hash = report['producers']['cadence/motion_discovery.py']
        if archived_hash != AUDITED_MOTION_DISCOVERY_SHA256 or file_hash(run / 'producers/cadence/motion_discovery.py') != archived_hash:
            raise ValueError('original producer archive is absent or incompatible')
        archived_camera = report['producers']['cadence/camera.py']
        if archived_camera != AUDITED_CAMERA_SHA256 or file_hash(run / 'producers/cadence/camera.py') != archived_camera:
            raise ValueError('original camera dependency archive is absent or incompatible')
        for case in ('clean', 'grain'):
            directory = run / case
            frozen_path = directory / 'frozen-extraction.json'
            if file_hash(frozen_path) != report['cases'][case]['frozen_extraction_sha256']:
                raise ValueError('frozen source-extraction binding changed')
            parts = [p for p in json.loads(frozen_path.read_text())['registrations'] if 'registration_file' in p]
            if len(parts) != 1:
                raise ValueError('bounded fixture replay expects one candidate scene')
            graph_path = directory / parts[0]['registration_file']
            if file_hash(graph_path) != parts[0]['registration_sha256']:
                raise ValueError('original registration binding changed')
            graph = json.loads(graph_path.read_text())
            shape, config = tuple(graph['diagnostics']['analysis_shape']), graph['diagnostics']['config']
            pools = []
            for index, pair in enumerate(graph['pairs']):
                try:
                    replay = replay_training_pool(pair['discovery'], shape, config, archived_producer_sha256=archived_hash,
                                                  archived_camera_sha256=archived_camera)
                    pools.append(dict(pair_index=index, status='training_pool_frozen', pool=replay))
                except ValueError as error:
                    pools.append(dict(pair_index=index, status='refused_training_reproduction', reason=str(error)))
            key = run.name + '-' + case
            target = args.out / (key + '-training.json')
            write_json(target, dict(pairs=pools, registration_file=str(graph_path.resolve()), registration_sha256=file_hash(graph_path)))
            cases.append(dict(key=key, training_file=target.name, training_sha256=file_hash(target),
                archived_camera_sha256=archived_camera,
                registration_file=str(graph_path.resolve()), registration_sha256=file_hash(graph_path),
                evaluation_file=str((directory / 'evaluation.json').resolve()), evaluation_sha256=file_hash(directory / 'evaluation.json')))
            print(key, 'training pools frozen', flush=True)
    write_json(args.out / 'all-training-pools-frozen.json', cases)
    for case in cases:
        training_path = args.out / case['training_file']
        if file_hash(training_path) != case['training_sha256'] or file_hash(case['registration_file']) != case['registration_sha256']:
            raise ValueError('frozen training pool or original graph changed')
        graph = json.loads(Path(case['registration_file']).read_text())
        shape, config = tuple(graph['diagnostics']['analysis_shape']), graph['diagnostics']['config']
        results = []
        for row in json.loads(training_path.read_text())['pairs']:
            if row['status'] != 'training_pool_frozen':
                results.append(row)
                continue
            try:
                result = verify_and_expand(graph['pairs'][row['pair_index']]['discovery'], row['pool'], shape, config,
                                           archived_producer_sha256=AUDITED_MOTION_DISCOVERY_SHA256,
                                           archived_camera_sha256=case['archived_camera_sha256'])
                overlay = validate_frozen_discovery(result['expanded_discovery'], shape, min_inliers=config['min_inliers'])
                results.append(dict(pair_index=row['pair_index'], status='exact_original_reproduction', replay=result, overlay=overlay))
            except ValueError as error:
                results.append(dict(pair_index=row['pair_index'], status='refused_original_discovery_reproduction', reason=str(error)))
        target = args.out / (case['key'] + '-overlay.json')
        write_json(target, dict(pairs=results))
        case.update(overlay_file=target.name, overlay_sha256=file_hash(target),
            attempted_pairs=len(results), refused_pairs=sum(r['status'] != 'exact_original_reproduction' for r in results),
            regenerated_hypotheses=sum(r.get('replay', {}).get('regenerated_hypotheses', 0) for r in results))
        print(case['key'], case['refused_pairs'], 'refusals;', case['regenerated_hypotheses'], 'recovered original candidates', flush=True)
    write_json(args.out / 'all-replays-and-overlays-frozen.json', cases)
    from eval.hd_entry_fixture import make_hd_entry_case
    truth_case = make_hd_entry_case(noise_sigma=0.)
    summaries = {}
    for case in cases:
        if file_hash(args.out / case['overlay_file']) != case['overlay_sha256'] or file_hash(case['evaluation_file']) != case['evaluation_sha256']:
            raise ValueError('overlay or fixed evaluation changed before scoring')
        graph = json.loads(Path(case['registration_file']).read_text())
        results = json.loads((args.out / case['overlay_file']).read_text())['pairs']
        scores = grade_expanded_pairs(truth_case, graph, results, json.loads(Path(case['evaluation_file']).read_text()))
        write_json(args.out / (case['key'] + '-evaluation.json'), scores)
        summaries[case['key']] = {k: v for k, v in scores.items() if k != 'pairs'}
    if any(file_hash(ROOT / name) != digest for name, digest in producers.items()):
        raise ValueError('producer changed during replay study')
    write_json(args.out / 'report.json', dict(status='complete', producers=producers, cases=cases, summaries=summaries,
        all_training_pools_frozen_before_original_validation_replay=True, all_overlays_frozen_before_truth=True,
        original_max_motions_changed=False, new_source_features_extracted=False, original_flags_modified=False,
        runtime=dict(numpy_version=np.__version__, opencv_version=cv2.__version__),
        runtime_scope='NumPy/OpenCV versions recorded, not binary-hash-attested; exact reproduction was required in this runtime'))


if __name__ == '__main__':
    main()
