"""Freeze whole-shot descriptor translation cohorts before fixture scoring."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.material_identity_graph import build_material_identity_graph
from cadence.translation_track_consensus import build_translation_tracks
from probes.audit_registration_cycles import resize_to_native, transformed
from probes.probe_hd_entry_motion import _expected_matrix, file_hash, write_json


def evaluate_tracks(tracks, case, analysis_shape):
    """No fitting/selection: score every frozen cohort and observed anchor."""
    resize = resize_to_native(case.screen_shape, analysis_shape)
    scale = resize[0, 0]
    front = case.truth.layers_at(0).occluder_alpha
    frame_indices = tracks['frame_indices']
    names = ('background', 'target', 'occluder')
    labels = {}
    for track in tracks['tracklets']:
        for row in track['observations']:
            frame, feature = row['observation'], row['feature_id']
            source = frame_indices[frame]
            xy = np.rint(transformed(np.asarray([row['xy']]), resize)[0]).astype(int)
            label = 'outside'
            if 0 <= xy[0] < case.screen_shape[1] and 0 <= xy[1] < case.screen_shape[0]:
                label = 'occluder' if front[xy[1], xy[0]] >= .999 else 'background'
                local = xy - case.source_local_to_screen(source)[:2, 2].astype(int)
                if label != 'occluder' and 0 <= local[0] < case.local_shape[1] and 0 <= local[1] < case.local_shape[0]:
                    alpha = case.truth.alpha[case.drawing_id_at_source(source)][local[1], local[0]]
                    label = 'target' if alpha >= .999 else 'partial' if alpha > 0 else label
            labels[frame, feature] = label
    cohort_records, availability = [], {name: set() for name in names}
    for cohort in tracks['cohorts']:
        if 'fit' not in cohort:
            continue
        fit = cohort['fit']
        observations = [r for tid in cohort['tracklet_ids'] for r in tracks['tracklets'][tid]['observations']]
        counts = Counter(labels[r['observation'], r['feature_id']] for r in observations)
        rows = []
        for anchor in fit['frame_anchors']:
            frame = anchor['observation']
            at = [r for r in observations if r['observation'] == frame]
            layer_counts = Counter(labels[r['observation'], r['feature_id']] for r in at)
            by_layer = {}
            for name in names:
                expected = _expected_matrix(case, name, fit['gauge_source_frame_index'], anchor['source_frame_index'])
                error = None if anchor['translation'] is None else float(np.linalg.norm(
                    np.asarray(anchor['translation']) * scale - expected[:2, 2]))
                present = (error is not None and error <= 3. and layer_counts[name] >= tracks['config']['minimum_anchor_witnesses'])
                if present:
                    availability[name].add(frame)
                by_layer[name] = dict(center_labeled_witnesses=layer_counts[name],
                    translation_error_native=error, geometrically_supported_anchor_present=present)
            rows.append(dict(observation=frame, source_frame_index=anchor['source_frame_index'],
                fit_status=anchor['status'], layer_scores=by_layer))
        cohort_records.append(dict(cohort_id=cohort['cohort_id'], center_label_counts=dict(counts),
            gauge_source_frame_index=fit['gauge_source_frame_index'], anchor_scores=rows,
            layer_labels_used_to_select_or_fit=False))
    return dict(cohorts=cohort_records,
        layer_anchor_availability={name: dict(observations=len(frame_indices),
            source_frames_with_any_supported_anchor=[frame_indices[i] for i in sorted(values)],
            source_frames_without_supported_anchor=[frame_indices[i] for i in range(len(frame_indices)) if i not in values])
            for name, values in availability.items()},
        evaluation_tolerance_native_pixels=3., scores_are_pixel_perfect_acceptance=False,
        limitations=['Any-cohort availability does not select a single physical trajectory or semantic object.',
            'All cohorts and all anchors are scored, including mixed center labels and contradictory motion.',
            'Center labels do not prove ownership of SIFT footprints or unchanged drawing identity.',
            'Geometry-only stationary descriptors remain authored_material_unknown, including correlated grain.',
            'No fixture transform, alpha or drawing ID entered cohort construction or its joint position solve.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--native', type=Path, default=ROOT / 'work/decomposition-v9/hd-entry-image-motion-native')
    parser.add_argument('--replay', type=Path, default=ROOT / 'work/decomposition-v9/full-pool-replay-v2')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producer_names = ('cadence/translation_track_consensus.py', 'eval/test_translation_track_consensus.py',
        'eval/test_translation_track_audit.py',
        'probes/probe_translation_track_consensus.py', 'cadence/material_identity_graph.py',
        'cadence/proposal_pool_replay.py', 'cadence/alias_family_validation.py', 'cadence/camera.py',
        'probes/audit_registration_cycles.py', 'probes/probe_hd_entry_motion.py',
        'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py')
    producers = {}
    for name in producer_names:
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write((ROOT / name).read_bytes())
        producers[name] = file_hash(target)
    report = json.loads((args.replay / 'report.json').read_text())
    native_report = json.loads((args.native / 'report.json').read_text())
    cases = []
    for case_name in ('clean', 'grain'):
        native = args.native / case_name
        freeze_path = native / 'frozen-extraction.json'
        if file_hash(freeze_path) != native_report['cases'][case_name]['frozen_extraction_sha256']:
            raise ValueError('native source-extraction binding changed')
        extraction = json.loads(freeze_path.read_text())
        parts = [p for p in extraction['registrations'] if 'registration_file' in p]
        if len(parts) != 1:
            raise ValueError('one frozen HD scene required')
        part = parts[0]
        graph_path = native / part['registration_file']
        if file_hash(graph_path) != part['registration_sha256']:
            raise ValueError('frozen registration changed')
        registration = json.loads(graph_path.read_text())
        identity = build_material_identity_graph(registration, provenance=part['identity_provenance'])
        entry = next(r for r in report['cases'] if r['key'] == args.native.name + '-' + case_name)
        replay_path = args.replay / entry['overlay_file']
        if file_hash(replay_path) != entry['overlay_sha256'] or entry['registration_sha256'] != file_hash(graph_path):
            raise ValueError('replay does not bind the native registration')
        replays = json.loads(replay_path.read_text())['pairs']
        print(case_name, 'building witnessed translation cohorts', flush=True)
        tracks = build_translation_tracks(registration, identity, replays)
        target = args.out / (case_name + '-tracks.json')
        write_json(target, tracks)
        cases.append(dict(case=case_name, track_file=target.name, track_sha256=file_hash(target),
            registration_file=str(graph_path.resolve()), registration_sha256=file_hash(graph_path),
            replay_file=str(replay_path.resolve()), replay_sha256=file_hash(replay_path),
            analysis_shape=extraction['analysis_shape'], summary=tracks['summary']))
        print(case_name, json.dumps(tracks['summary']), flush=True)
    write_json(args.out / 'all-tracks-frozen.json', cases)
    from eval.hd_entry_fixture import make_hd_entry_case
    fixture = make_hd_entry_case(noise_sigma=0.)
    summaries = {}
    for case in cases:
        path = args.out / case['track_file']
        if file_hash(path) != case['track_sha256']:
            raise ValueError('frozen track evidence changed before truth scoring')
        scores = evaluate_tracks(json.loads(path.read_text()), fixture, tuple(case['analysis_shape']))
        write_json(args.out / (case['case'] + '-evaluation.json'), scores)
        summaries[case['case']] = scores['layer_anchor_availability']
    for name, digest in producers.items():
        if file_hash(ROOT / name) != digest:
            raise ValueError('producer changed during track study')
    write_json(args.out / 'report.json', dict(status='complete', cases=cases, producers=producers,
        evaluation_summary=summaries, all_track_fits_frozen_before_truth=True,
        semantic_layers_produced=False, appearance_authorship_classification=False,
        source_frames_reextracted=False, renderer_run=False))


if __name__ == '__main__':
    main()
