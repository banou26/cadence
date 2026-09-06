"""Read-only family-validation overlays on frozen registration hypotheses."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.alias_family_validation import validate_frozen_discovery
from probes.probe_hd_entry_motion import file_hash, write_json


def overlay_registration(registration, *, selected_pair=None):
    shape = tuple(registration['diagnostics']['analysis_shape'])
    minimum = registration['diagnostics']['config']['min_inliers']
    rows, checked_singletons = [], 0
    for index, pair in enumerate(registration['pairs']):
        source, target = (registration['frame_indices'][pair[key]] for key in ('source', 'target'))
        if selected_pair is not None and (source, target) != selected_pair:
            continue
        result = validate_frozen_discovery(pair['discovery'], shape, min_inliers=minimum)
        for family in result['families']:
            if len(family['members']) == 1 and result['complete_original_candidate_pool']:
                checked_singletons += 1
                if family['representative_geometry_supported'] != family['original_representative_validated']:
                    raise ValueError('singleton validation differs from the unchanged original full-pool rule')
        rows.append(dict(source=source, target=target, pair_index=index,
            original_selected=pair['selected'], original_status=pair['status'], overlay=result))
    return dict(pairs=rows, attempted_pairs=len(rows), singleton_original_validation_checks=checked_singletons,
        missing_original_pool_pairs=sum(not r['overlay']['complete_original_candidate_pool'] for r in rows),
        unresolved_families=sum(f['unresolved'] for r in rows for f in r['overlay']['families']),
        supported_unresolved_families=sum(f['unresolved'] and f['representative_geometry_supported']
                                         for r in rows for f in r['overlay']['families']),
        source_images_reextracted=False, original_flags_or_selections_changed=False,
        trajectory_or_semantic_layer_created=False)


def score_overlay(overlay, evaluation):
    """Post-freeze diagnostics; family members never inherit representative support."""
    pairs = {(r['source'], r['target']): r for r in evaluation['pairs']}
    new_rows, counts = [], {layer: dict(original_validated_pairs=0, complete_pool_original_validated_pairs=0,
                                      overlay_supported_pairs=0)
                           for layer in ('background', 'target', 'occluder')}
    missing_pool = []
    for row in overlay['pairs']:
        original = pairs[row['source'], row['target']]
        hypotheses = {h['hypothesis']: h for h in original['hypotheses']}
        supported = {name: False for name in counts}
        if not row['overlay']['complete_original_candidate_pool']:
            missing_pool.append([row['source'], row['target']])
        for family in row['overlay']['families']:
            if not family['representative_geometry_supported']:
                continue
            representative = hypotheses[family['representative']]
            for name, score in representative['layer_scores'].items():
                supported[name] |= score['supported_candidate_present']
            if not family['original_representative_validated']:
                scores = representative['layer_scores']
                new_rows.append(dict(source=row['source'], target=row['target'],
                    members=family['members'], representative=family['representative'], status=family['status'],
                    layer_scores=scores,
                    supported_center_layers=[name for name, score in scores.items() if score['supported_candidate_present']],
                    contradicted_center_layers=[name for name, score in scores.items()
                        if score['center_labeled_witnesses'] >= evaluation['minimum_center_labeled_witnesses']
                        and score['prediction_error_p90'] > evaluation['geometry_tolerance_native_pixels']],
                    interpretation='center/geometry diagnostic only, not semantic ownership or oracle selection'))
        for name, score in counts.items():
            score['original_validated_pairs'] += original['candidate_counts'][name]['validated'] > 0
            if row['overlay']['complete_original_candidate_pool']:
                score['complete_pool_original_validated_pairs'] += original['candidate_counts'][name]['validated'] > 0
            score['overlay_supported_pairs'] += supported[name]
    return dict(candidate_counts=counts, newly_supported_formerly_rejected_representatives=new_rows,
        newly_supported_count=len(new_rows), missing_original_pool_pairs=missing_pool,
        geometry_tolerance_native_pixels=evaluation['geometry_tolerance_native_pixels'],
        minimum_center_labeled_witnesses=evaluation['minimum_center_labeled_witnesses'],
        unresolved_families_not_unique_motion=True,
        limitations=['Only the representative was tested; no alias member inherits its heldout support.',
                     'Overlay counts conservatively exclude incomplete original candidate pools, unlike original counts.',
                     'Contradicted center labels can reflect mixed descriptor footprints, not necessarily a wrong complete model.',
                     'Fixture labels are read after all overlays freeze and never choose representatives.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', default=[
        ROOT / 'work/decomposition-v9/hd-entry-image-motion',
        ROOT / 'work/decomposition-v9/hd-entry-image-motion-native',
        ROOT / 'work/decomposition-v9/hd-entry-image-motion-native-bandwidth'])
    parser.add_argument('--battle-registration', type=Path,
        default=ROOT / 'work/decomposition-v1/street-busy-v2/registration-000.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('output must be new')
    args.out.mkdir(parents=True)
    names = ('cadence/alias_family_validation.py', 'eval/test_alias_family_validation.py',
             'eval/test_alias_family_validation_oracle.py',
             'probes/probe_alias_family_validation.py', 'eval/test_alias_family_probe.py',
             'cadence/camera.py', 'cadence/motion_discovery.py', 'probes/probe_hd_entry_motion.py')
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
            raise ValueError('completed frozen extraction required')
        for case in ('clean', 'grain'):
            directory = run / case
            path = directory / 'frozen-extraction.json'
            if file_hash(path) != report['cases'][case]['frozen_extraction_sha256']:
                raise ValueError('frozen extraction binding changed')
            frozen = json.loads(path.read_text())
            records = [r for r in frozen['registrations'] if 'registration_file' in r]
            if len(records) != 1:
                raise ValueError('this bounded fixture overlay expects one candidate scene')
            record = records[0]
            graph_path = directory / record['registration_file']
            if file_hash(graph_path) != record['registration_sha256']:
                raise ValueError('registration binding changed')
            result = overlay_registration(json.loads(graph_path.read_text()))
            key = run.name + '-' + case
            target = args.out / (key + '.json')
            result.update(registration_file=str(graph_path.resolve()), registration_sha256=file_hash(graph_path))
            write_json(target, result)
            cases.append(dict(key=key, overlay_file=target.name, overlay_sha256=file_hash(target),
                evaluation_file=str((directory / 'evaluation.json').resolve()),
                evaluation_sha256=file_hash(directory / 'evaluation.json')))
            print(key, result['supported_unresolved_families'], 'supported unresolved families', flush=True)
    battle = overlay_registration(json.loads(args.battle_registration.read_text()), selected_pair=(39, 40))
    battle.update(registration_file=str(args.battle_registration.resolve()), registration_sha256=file_hash(args.battle_registration))
    write_json(args.out / 'battle-039-040.json', battle)
    write_json(args.out / 'all-overlays-frozen.json', dict(cases=cases,
        battle_overlay_sha256=file_hash(args.out / 'battle-039-040.json')))
    scores = {}
    for record in cases:
        overlay_path = args.out / record['overlay_file']
        evaluation_path = Path(record['evaluation_file'])
        if file_hash(overlay_path) != record['overlay_sha256'] or file_hash(evaluation_path) != record['evaluation_sha256']:
            raise ValueError('frozen overlay or evaluation changed before scoring')
        scores[record['key']] = score_overlay(json.loads(overlay_path.read_text()), json.loads(evaluation_path.read_text()))
    if any(file_hash(ROOT / name) != digest for name, digest in producers.items()):
        raise ValueError('producer changed during overlay study')
    write_json(args.out / 'report.json', dict(status='complete', producers=producers, cases=cases, scores=scores,
        battle=battle, all_overlays_frozen_before_truth_scoring=True, motion_selection_replaced=False,
        source_image_reads=False, preserved_original_graphs=True))


if __name__ == '__main__':
    main()
