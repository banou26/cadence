"""Image-only motion proposals on the native entry fixture, truth scored afterward.

All 49 source RGB images enter this separate motion experiment. The older
inverse-matte training/holdout partition is not an evaluation split here.
No target transform, opacity, drawing ID, background plate or mask enters the
extractor. Scoring uses those fixture truths only after both cases are frozen.
"""
import argparse
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cadence.analysis import AnalysisConfig, analyze_sequence
from cadence.material_identity_graph import (IDENTITY_CONTRACT, build_material_identity_graph,
                                             registration_digest, trace_witnesses)
from cadence.registration_graph import RegistrationConfig, register_sequence
from probes.audit_registration_cycles import native_patch_scores, resize_to_native, transformed
from probes.probe_material_identity import AUDITED_EXTRACTOR_SHA256


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def pixel_hash(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, separators=(',', ':'), allow_nan=False)
        handle.write('\n')


def extract_image_motion(images, *, analysis_width=640, baselines=(1, 2, 4, 8), config=None,
                         analysis_spatial_sigma=1.):
    """The extraction boundary: chronological BGR arrays and generic settings only."""
    if isinstance(analysis_width, bool) or not isinstance(analysis_width, int) or analysis_width < 32:
        raise ValueError('analysis width must be an integer at least 32')
    analysis_config = AnalysisConfig(spatial_sigma=analysis_spatial_sigma)
    frames, hashes, native_shape = [], [], None
    for image in images:
        image = np.asarray(image)
        if (image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 32
                or not np.isfinite(image).all() or image.min() < 0 or image.max() > 255):
            raise ValueError('bounded native BGR images required, not observation/context objects')
        if native_shape is not None and image.shape[:2] != native_shape:
            raise ValueError('source frame geometry changed')
        native_shape = image.shape[:2]
        hashes.append(dict(pixel_sha256=pixel_hash(image), shape=list(image.shape), dtype=str(image.dtype)))
        scale = min(1., analysis_width / image.shape[1])
        size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
        frames.append(cv2.resize(image.astype(np.float32), size, interpolation=cv2.INTER_AREA))
    if len(frames) < 2:
        raise ValueError('at least two chronological RGB images required')
    analysis = analyze_sequence(frames, config=analysis_config)
    graphs = []
    for part in analysis.candidate_scenes:
        if part.stop - part.start < 2:
            graphs.append(dict(candidate_scene=part.summary(), registration=None,
                               reason='fewer than two observations in source-derived candidate scene'))
            continue
        print(f'Image-only registration [{part.start},{part.stop})', flush=True)
        graph = register_sequence([f.analysis_bgr for f in analysis.frames[part.start:part.stop]],
            frame_indices=np.arange(part.start, part.stop), baselines=baselines, config=config)
        graphs.append(dict(candidate_scene=part.summary(), registration=graph.to_dict(include_correspondences=True)))
    return dict(source_pixels=hashes, native_shape=list(native_shape), analysis_shape=list(frames[0].shape[:2]),
        analysis=analysis.summary(), candidate_graphs=graphs,
        extraction_inputs='chronological composite BGR arrays only; no alpha/B/transform/identity/occlusion inputs',
        original_pixels_modified=False, registration_config=asdict(RegistrationConfig() if config is None else config),
        baselines=list(baselines), evaluation_truth_accessed=False)


def freeze_case_sources(case, out):
    """Generate original composite observations; discard every supplied context field."""
    sources = out / 'sources'
    sources.mkdir(parents=True)
    manifest = []
    for source_id in case.source_ids:
        image = case.source_observation(source_id).image
        path = sources / f'{source_id:05d}.npy'
        with path.open('xb') as handle:
            np.save(handle, image, allow_pickle=False)
        manifest.append(dict(source_index=source_id, path=str(path.resolve()), file_sha256=file_hash(path),
                             pixel_sha256=pixel_hash(image), shape=list(image.shape), dtype=str(image.dtype)))
        if source_id % 12 == 0:
            print(f'Archived original RGB {source_id + 1}/49: {out.name}', flush=True)
    write_json(out / 'source-manifest.json', manifest)
    return manifest


def freeze_motion_evidence(manifest, out, *, analysis_width, analysis_spatial_sigma=1.):
    images = (np.load(row['path'], mmap_mode='r', allow_pickle=False) for row in manifest)
    evidence = extract_image_motion(images, analysis_width=analysis_width,
                                   analysis_spatial_sigma=analysis_spatial_sigma)
    for actual, original in zip(evidence['source_pixels'], manifest):
        if any(actual[key] != original[key] for key in ('pixel_sha256', 'shape', 'dtype')):
            raise ValueError('extractor did not consume the exact archived original RGB')
    if len(evidence['source_pixels']) != len(manifest):
        raise ValueError('extractor source count changed')
    extractor_hash = file_hash(ROOT / 'cadence/registration_graph.py')
    if extractor_hash != AUDITED_EXTRACTOR_SHA256:
        raise ValueError('cached feature-coordinate contract requires re-audit for this extractor revision')
    registrations = []
    for index, candidate in enumerate(evidence.pop('candidate_graphs')):
        record = dict(candidate_scene=candidate['candidate_scene'])
        registration = candidate['registration']
        if registration is None:
            record['reason'] = candidate['reason']
            registrations.append(record)
            continue
        path = out / f'registration-{index:03d}.json'
        write_json(path, registration)
        provenance = dict(identity_contract=IDENTITY_CONTRACT,
            registration_canonical_sha256=registration_digest(registration),
            registration_file_sha256=file_hash(path), extractor_sha256=extractor_hash,
            source_manifest_sha256=file_hash(out / 'source-manifest.json'),
            audit_note='The unchanged audited extractor caches unique coordinates once per observation. '
                       'New image-only extraction consumed the archived original RGB; no fixture motion or masks were supplied.')
        graph = build_material_identity_graph(registration, provenance=provenance)
        identity_path = out / f'identity-{index:03d}.json'
        write_json(identity_path, graph.to_dict())
        record.update(registration_file=path.name, registration_sha256=file_hash(path),
            identity_file=identity_path.name, identity_sha256=file_hash(identity_path),
            identity_summary=graph.summary(), identity_provenance=provenance)
        registrations.append(record)
    evidence['registrations'] = registrations
    attempted = {(r['source_frame_index'], r['target_frame_index'])
                 for item in registrations if 'registration_file' in item
                 for r in json.loads((out / item['registration_file']).read_text())['pairs']}
    possible = [(source, source + offset) for source in range(len(manifest)) for offset in evidence['baselines']
                if source + offset < len(manifest)]
    evidence['configured_baseline_pair_count'] = len(possible)
    evidence['unattempted_source_pairs'] = [dict(source=source, target=target,
        reason='different source-derived candidate scenes or singleton scene')
        for source, target in possible if (source, target) not in attempted]
    write_json(out / 'frozen-extraction.json', evidence)
    return evidence


def _expected_matrix(case, layer, source, target):
    if layer == 'target':
        return case.source_local_to_screen(target) @ np.linalg.inv(case.source_local_to_screen(source))
    matrix = np.eye(3)
    if layer == 'background':
        matrix[0, 2] = -(target - source) * max(1, round(case.screen_shape[1] * 7 / 1920))
    return matrix


def evaluate_frozen_case(case, out, *, geometry_tolerance=3., minimum_layer_witnesses=8):
    """Oracle-labeled evaluation after extraction; this never changes proposals."""
    frozen_path = out / 'frozen-extraction.json'
    before = file_hash(frozen_path)
    frozen = json.loads(frozen_path.read_text())
    manifest = json.loads((out / 'source-manifest.json').read_text())
    front = case.truth.layers_at(0).occluder_alpha
    resize = resize_to_native(case.screen_shape, frozen['analysis_shape'])
    inverse_resize = np.linalg.inv(resize)
    layer_names = ('background', 'target', 'occluder')

    def labels(points, source_id):
        xy = np.rint(points).astype(int)
        valid = ((xy[:, 0] >= 0) & (xy[:, 0] < case.screen_shape[1]) &
                 (xy[:, 1] >= 0) & (xy[:, 1] < case.screen_shape[0]))
        result = np.full(len(points), -1, int)
        selected = np.flatnonzero(valid)
        xx, yy = xy[selected].T
        result[selected] = np.where(front[yy, xx] >= .999, 2, 0)
        matrix = case.source_local_to_screen(source_id)
        local = xy - matrix[:2, 2].astype(int)
        valid &= ((local[:, 0] >= 0) & (local[:, 0] < case.local_shape[1]) &
                  (local[:, 1] >= 0) & (local[:, 1] < case.local_shape[0]))
        selected = np.flatnonzero(valid & (result != 2))
        alpha = case.truth.alpha[case.drawing_id_at_source(source_id)][local[selected, 1], local[selected, 0]]
        result[selected[alpha >= .999]] = 1
        result[selected[(alpha > 0) & (alpha < .999)]] = 3
        return result

    def visible_target(source_id):
        alpha = case.truth.alpha[case.drawing_id_at_source(source_id)]
        tx, ty = case.source_local_to_screen(source_id)[:2, 2].astype(int)
        x0, y0 = max(0, -tx), max(0, -ty)
        x1, y1 = min(alpha.shape[1], case.screen_shape[1] - tx), min(alpha.shape[0], case.screen_shape[0] - ty)
        if x0 >= x1 or y0 >= y1:
            return 0
        return int(np.count_nonzero((alpha[y0:y1, x0:x1] > 0) &
            (front[y0 + ty:y1 + ty, x0 + tx:x1 + tx] == 0)))

    @lru_cache(maxsize=3)
    def source_image(source_id):
        row = manifest[source_id]
        if file_hash(row['path']) != row['file_sha256']:
            raise ValueError('source archive changed before native patch evaluation')
        return np.load(row['path'], mmap_mode='r', allow_pickle=False)

    pair_reports, continuity, patches = [], [], []
    for part in frozen['registrations']:
        if 'registration_file' not in part:
            continue
        path = out / part['registration_file']
        if file_hash(path) != part['registration_sha256'] or file_hash(out / part['identity_file']) != part['identity_sha256']:
            raise ValueError('frozen motion evidence changed before evaluation')
        registration = json.loads(path.read_text())
        identity = build_material_identity_graph(registration, provenance=part['identity_provenance'])
        identity_data = identity.to_dict()
        node_records = identity_data['nodes']
        node_lookup = {(n['pair_index'], n['hypothesis_index']): n for n in node_records}
        local_pairs = {}
        for pair_index, pair in enumerate(registration['pairs']):
            source, target = (registration['frame_indices'][pair[k]] for k in ('source', 'target'))
            p = transformed(np.asarray(pair['discovery']['source_points']).reshape(-1, 2), resize)
            q = transformed(np.asarray(pair['discovery']['target_points']).reshape(-1, 2), resize)
            source_labels, target_labels = labels(p, source), labels(q, target)
            hypotheses, layer_choices = [], {name: [] for name in layer_names}
            for hypothesis_index, hypothesis in enumerate(pair['discovery']['hypotheses']):
                matrix = resize @ np.asarray(hypothesis['matrix']) @ inverse_resize
                rows = np.asarray(hypothesis['support_indices'], int)
                layer_scores = {}
                for label, layer in enumerate(layer_names):
                    relevant = rows[(source_labels[rows] == label) & (target_labels[rows] == label)]
                    expected = _expected_matrix(case, layer, source, target)
                    prediction_error = np.linalg.norm(transformed(p[relevant], matrix) - transformed(p[relevant], expected), axis=1)
                    witness_error = np.linalg.norm(q[relevant] - transformed(p[relevant], expected), axis=1)
                    enough = len(relevant) >= minimum_layer_witnesses
                    present = bool(enough and np.percentile(prediction_error, 90) <= geometry_tolerance
                                   and np.percentile(witness_error, 90) <= geometry_tolerance)
                    layer_scores[layer] = dict(center_labeled_witnesses=len(relevant),
                        prediction_error_p90=None if not len(relevant) else float(np.percentile(prediction_error, 90)),
                        matched_witness_error_p90=None if not len(relevant) else float(np.percentile(witness_error, 90)),
                        supported_candidate_present=present,
                        expected_source_to_target_native=expected.tolist())
                    if present:
                        node = node_lookup[pair_index, hypothesis_index]
                        positions = {row: i for i, row in enumerate(node['support_rows'])}
                        layer_choices[layer].append(dict(hypothesis=hypothesis_index, validated=hypothesis['validated'],
                            starting_feature_ids=[node['source_feature_ids'][positions[row]] for row in relevant]))
                hypotheses.append(dict(hypothesis=hypothesis_index, validated=hypothesis['validated'],
                    source_to_target_native=matrix.tolist(), layer_scores=layer_scores))
                if target - source == 1 and source in (0, 1, 5, 11, 17, 23, 29, 35, 41, 47):
                    candidates = hypothesis['validation_indices'] or hypothesis['training_indices']
                    chosen, cells = [], set()
                    for row in candidates:
                        cell = tuple(np.floor(p[row] / 72).astype(int))
                        if cell not in cells:
                            chosen.append(row)
                            cells.add(cell)
                        if len(chosen) == 12:
                            break
                    if chosen:
                        score = native_patch_scores(source_image(source), source_image(target), p[chosen], matrix)
                        patches.append(dict(source=source, target=target, hypothesis=hypothesis_index,
                            point_selection='first distinct 72-native-pixel cells from frozen validation rows, else training rows; max12',
                            center_layer_labels=source_labels[chosen].tolist(), validated=hypothesis['validated'], **score))
            changes = [i for i in range(source + 1, target + 1)
                       if case.drawing_id_at_source(i) != case.drawing_id_at_source(i - 1)]
            record = dict(source=source, target=target, pair_index=pair_index,
                registration_file=part['registration_file'], original_status=pair['status'],
                selected_hypothesis=pair['selected'], source_target_visible_pixels=visible_target(source),
                target_target_visible_pixels=visible_target(target),
                same_endpoint_drawing=case.drawing_id_at_source(source) == case.drawing_id_at_source(target),
                crossed_redraw_sources=changes, hypotheses=hypotheses,
                candidate_counts={layer: dict(retained=len(values), validated=sum(v['validated'] for v in values))
                                  for layer, values in layer_choices.items()})
            pair_reports.append(record)
            local_pairs[source, target] = (pair_index, pair, layer_choices)
        frames = registration['frame_indices']
        for source in frames:
            if (source, source + 1) not in local_pairs or (source + 1, source + 2) not in local_pairs:
                continue
            first_index, first_pair, first_choices = local_pairs[source, source + 1]
            second_index, second_pair, second_choices = local_pairs[source + 1, source + 2]
            for layer in layer_names:
                evaluations = []
                for first in first_choices[layer]:
                    for second in second_choices[layer]:
                        trace = trace_witnesses(identity, [(first_index, first['hypothesis'], first_pair['source']),
                            (second_index, second['hypothesis'], second_pair['source'])],
                            starting_feature_ids=first['starting_feature_ids'])
                        endpoint = second_pair['target']
                        final_ids = [w['history'][-1][1] for w in trace['witnesses']]
                        endpoint_points = np.asarray(identity_data['endpoint_feature_coordinates'][endpoint]).reshape(-1, 2)
                        final_labels = labels(transformed(endpoint_points[final_ids], resize), source + 2)
                        carried = int(np.count_nonzero(final_labels == layer_names.index(layer)))
                        evaluations.append(dict(hypotheses=[first['hypothesis'], second['hypothesis']],
                            carried_witnesses=carried, raw_carried_witnesses=trace['surviving_witnesses'],
                            all_validated=trace['all_candidates_validated'],
                            identity_conflicts=len(trace['conflicts'])))
                continuity.append(dict(source=source, target=source + 2, layer=layer,
                    crossed_redraw=any(case.drawing_id_at_source(i) != case.drawing_id_at_source(i - 1)
                                        for i in (source + 1, source + 2)),
                    maximum_carried_witnesses=max((r['carried_witnesses'] for r in evaluations), default=0),
                    supported_validated_path_present=any(r['all_validated'] and r['carried_witnesses'] >= minimum_layer_witnesses
                                                        and not r['identity_conflicts'] for r in evaluations),
                    alternatives=evaluations, scope='truth-labeled availability diagnostic after freeze, not extractor path selection'))
    summary = {}
    for layer in layer_names:
        summary[layer] = {}
        for group in ('all', 'adjacent', 'cross_redraw', 'same_drawing_endpoints'):
            eligible = [r for r in pair_reports if group == 'all' or
                (group == 'adjacent' and r['target'] - r['source'] == 1) or
                (group == 'cross_redraw' and bool(r['crossed_redraw_sources'])) or
                (group == 'same_drawing_endpoints' and r['same_endpoint_drawing'])]
            summary[layer][group] = dict(attempted_pairs=len(eligible),
                retained_candidate_present=sum(r['candidate_counts'][layer]['retained'] > 0 for r in eligible),
                validated_candidate_present=sum(r['candidate_counts'][layer]['validated'] > 0 for r in eligible),
                source_target_invisible=sum(r['source_target_visible_pixels'] == 0 for r in eligible) if layer == 'target' else None)
    if file_hash(frozen_path) != before:
        raise ValueError('evaluation altered frozen extraction')
    result = dict(summary=summary, pairs=pair_reports, three_observation_continuity=continuity,
        native_patch_diagnostics=patches, geometry_tolerance_native_pixels=geometry_tolerance,
        minimum_center_labeled_witnesses=minimum_layer_witnesses,
        evaluation_scope='fixture truth used only after both image-only extraction cases were written and hashed',
        limitations=['Center ownership is evaluation-only and does not prove an entire SIFT footprint belongs to that layer.',
            'Candidate presence is not automatic layer selection, segmentation or a retimed trajectory.',
            'Three-observation path tests do not certify a single whole-shot material identity.',
            'Endpoint drawing equality does not imply no redraw happened between those endpoints.',
            'Native filtered patch residuals are diagnostics, not calibrated pure-grain measurements.',
            'All49 originals are extraction inputs; the old inverse-matte holdout split is not held out here.'])
    write_json(out / 'evaluation.json', result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--analysis-width', type=int, default=640)
    parser.add_argument('--analysis-spatial-sigma', type=float, default=1.,
        help='fixed analysis-only spatial Gaussian; registration luma sigma and all geometric gates remain unchanged')
    args = parser.parse_args()
    AnalysisConfig(spatial_sigma=args.analysis_spatial_sigma)
    if args.out.exists():
        parser.error('output must be new')
    cv2.setNumThreads(4)
    args.out.mkdir(parents=True)
    producer_names = ('probes/probe_hd_entry_motion.py', 'probes/probe_material_identity.py',
        'eval/test_hd_entry_motion_probe.py',
        'probes/audit_registration_cycles.py', 'cadence/material_identity_graph.py',
        'cadence/registration_graph.py', 'cadence/motion_discovery.py', 'cadence/analysis.py',
        'cadence/grain.py', 'cadence/camera.py', 'eval/hd_entry_fixture.py',
        'eval/hd_drawing_fixture.py', 'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py')
    producers = {}
    for name in producer_names:
        source = ROOT / name
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as handle:
            handle.write(source.read_bytes())
        producers[name] = file_hash(target)
    from eval.hd_entry_fixture import make_hd_entry_case
    frozen_cases = {}
    for name, sigma in (('clean', 0.), ('grain', 1.7)):
        out = args.out / name
        case = make_hd_entry_case(noise_sigma=sigma)
        manifest = freeze_case_sources(case, out)
        frozen = freeze_motion_evidence(manifest, out, analysis_width=args.analysis_width,
                                       analysis_spatial_sigma=args.analysis_spatial_sigma)
        frozen_cases[name] = dict(noise_sigma_generation_only=sigma,
            frozen_extraction_sha256=file_hash(out / 'frozen-extraction.json'),
            source_manifest_sha256=file_hash(out / 'source-manifest.json'),
            attempted_pairs=sum(r.get('identity_summary', {}).get('pairs', 0) for r in frozen['registrations']))
    write_json(args.out / 'all-extraction-frozen.json', frozen_cases)
    summaries = {}
    for name, sigma in (('clean', 0.), ('grain', 1.7)):
        summaries[name] = evaluate_frozen_case(make_hd_entry_case(noise_sigma=sigma), args.out / name)
        print(json.dumps(dict(case=name, summary=summaries[name]), indent=2), flush=True)
    if any(file_hash(ROOT / name) != digest for name, digest in producers.items()):
        raise ValueError('producer changed during the experiment')
    write_json(args.out / 'report.json', dict(status='complete', producers=producers,
        cases=frozen_cases, evaluation_summaries=summaries,
        source_schema='only native composite RGB plus chronological source indices',
        all_hypotheses_frozen_before_any_truth_scoring=True, renderer_run=False,
        native_shape=[1080, 1920], analysis_width=args.analysis_width,
        analysis_spatial_sigma=args.analysis_spatial_sigma))


if __name__ == '__main__':
    main()
