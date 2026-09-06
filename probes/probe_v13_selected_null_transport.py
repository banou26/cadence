"""Error-driven source-RGB selected probes using the frozen moving-null design."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from probes import probe_v12_native_null_transport as frozen


PRODUCERS = tuple(dict.fromkeys((*frozen.PRODUCERS,
    'probes/probe_v13_selected_null_transport.py', 'eval/test_v13_selected_null_transport.py')))


def selected_probes(document, shape):
    """Validate supplied coordinates, not the truth of their provenance claim."""
    if (not isinstance(document, dict) or document.get('selection_role') != 'error-driven source RGB inspection'
            or document.get('alpha_truth_used') is not False
            or not isinstance(document.get('provenance'), str) or not document['provenance'].strip()
            or not isinstance(document.get('probes'), list) or not 1 <= len(document['probes']) <= 8):
        raise ValueError('bounded explicit error-driven source-RGB selection declaration required')
    result, names = [], set()
    for row in document['probes']:
        name, identity, point = row.get('name'), row.get('identity'), row.get('canonical_xy')
        if (not isinstance(name, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,47}', name) is None
                or name in names or identity not in ('a', 'b') or not isinstance(point, list) or len(point) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in point)
                or not (0 <= point[0] < shape[1] and 0 <= point[1] < shape[0])):
            raise ValueError('unique filename-safe probe name, known identity and integer canvas coordinates required')
        names.add(name)
        result.append((name, identity, tuple(point)))
    return result


def extract_samples(inputs, sources, controls):
    """Source-only replay; covered query images are archived separately, never noise."""
    for obs in inputs.original():
        for control in controls.values():
            if control is None:
                continue
            for t, row in enumerate(control['rows']):
                if obs.source_id != row['source_id'] and obs.source_id not in row['donor_ids']:
                    continue
                points = control['paths'][:, t]
                if not frozen.null_valid(points, sources[obs.source_id], inputs.case.local_shape).all():
                    raise ValueError('non-null sample reached residual extraction')
                x, y = points[:, 0], points[:, 1]
                residual = obs.image[y, x].astype(float)-obs.background[y, x].astype(float)
                if obs.source_id == row['source_id']:
                    control['raw'][:, t] = residual
                    control['corrected'][:, t] += residual
                    qx, qy = control['query_screen_xy'][t]
                    index = inputs.temporal.sources[obs.source_id][0]
                    original = obs.image[qy, qx].astype(float)
                    prediction = inputs.temporal.predictions[index, qy, qx].astype(float)
                    control['query_original_images'][t] = original
                    control['query_nuisance_predictions'][t] = prediction
                    control['query_corrected_images'][t] = original-prediction
                else:
                    offset = row['donor_ids'].index(obs.source_id)
                    control['corrected'][:, t] -= residual@row['operator'][:, 3*offset:3*offset+3].T


def run(reference, selection, out):
    reference, selection, out = (Path(value).resolve() for value in (reference, selection, out))
    if out.exists():
        raise ValueError('fresh selected-source diagnostic directory required')
    selection_hash = frozen._hash_file(selection)
    document = json.loads(selection.read_text())
    inputs = frozen.import_reference(reference)
    requested = selected_probes(document, inputs.case.local_shape)
    out.mkdir(parents=True)
    producers = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        producers[name] = hashlib.sha256(content).hexdigest()
        destination = out/'producers'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    selection_copy = out/'source-rgb-selection.json'
    selection_copy.write_bytes(selection.read_bytes())
    if frozen._hash_file(selection_copy) != selection_hash:
        raise ValueError('selection changed before source-only design freeze')
    design_path = out/'design-frozen.json'
    frozen.write_json(design_path, dict(settings=frozen.SETTINGS, requested_probes=document,
        selection_file=str(selection), selection_sha256=selection_hash,
        selection_role='error-driven, not an independent success estimate',
        producers=producers, imported_files=inputs.imported_files,
        original_source_hashes=inputs.binding['source_hashes'],
        conditioning_source_fingerprints=inputs.temporal.report['sources'],
        fitter_and_renderer_unchanged=True, alpha_truth_accessed=False))
    design_hash = frozen._hash_file(design_path)
    points = sorted({point for _, _, point in requested})
    sources = {}
    for obs in inputs.original():
        translation = np.array(frozen._translation(obs.local_to_screen))
        backgrounds = {}
        for point in points:
            sx, sy = np.array(point)+translation
            if 0 <= sx < obs.image.shape[1] and 0 <= sy < obs.image.shape[0]:
                backgrounds[point] = obs.background[sy, sx].astype(float)
        sources[obs.source_id] = dict(identity=obs.drawing_id, translation=translation,
            visible=obs.unoccluded.copy(), probe_backgrounds=backgrounds)
    if inputs.original.seen != inputs.binding['source_hashes']:
        raise ValueError('all49 original source hashes must reproduce')
    controls, reports = {}, {}
    for name, identity, point in requested:
        controls[name], reports[name] = frozen.prepare_probe(identity, point, sources, inputs)
        print(json.dumps(dict(stage='selected_source_path_availability', probe=name,
            status=reports[name]['status'], paths=reports[name].get('selected_disjoint_paths', 0),
            groups=reports[name].get('group_counts', []))), flush=True)
    extract_samples(inputs, sources, controls)
    files = {}
    for name, control in controls.items():
        if control is None:
            continue
        path = out/(name+'-sequences.npz')
        np.savez_compressed(path, screen_paths_xy=control['paths'], groups=control['group'],
            source_ids=np.asarray(reports[name]['source_ids']), raw=control['raw'], corrected=control['corrected'],
            target_backgrounds=control['backgrounds'],
            **{key: control[key] for key in ('query_screen_xy', 'query_original_images',
                'query_corrected_images', 'query_nuisance_predictions')})
        files[name] = dict(path=path.name, sha256=frozen._hash_file(path))
    sequence_path = out/'sequences-frozen.json'
    frozen.write_json(sequence_path, dict(files=files, reports=reports, design_sha256=design_hash,
        source_hashes=inputs.original.seen, source_only=True, candidate_fits_changed=False))
    sequence_hash = frozen._hash_file(sequence_path)
    for name, control in controls.items():
        if control is not None:
            reports[name]['groups'] = {str(group): {kind: frozen.sequence_summary(
                control[kind][control['group'] == group], inputs.temporal.precision, control['backgrounds'])
                for kind in ('raw', 'corrected')} for group in (0, 1)}
    frozen.verify_inputs(inputs)
    for name, expected in producers.items():
        if frozen._hash_file(ROOT/name) != expected or frozen._hash_file(out/'producers'/name) != expected:
            raise ValueError('selected-path diagnostic producer changed')
    for path, expected in ((selection, selection_hash), (selection_copy, selection_hash),
                           (design_path, design_hash), (sequence_path, sequence_hash)):
        if frozen._hash_file(path) != expected:
            raise ValueError('source-only selection or frozen binding changed')
    if any(frozen._hash_file(out/value['path']) != value['sha256'] for value in files.values()):
        raise ValueError('frozen complete sequences changed')
    frozen.write_json(out/'report.json', dict(status='complete', probes=reports, files=files,
        producers=producers, settings=frozen.SETTINGS, imported_files=inputs.imported_files,
        source_hashes=inputs.original.seen, design_file=design_path.name, design_sha256=design_hash,
        sequences_file=sequence_path.name, sequences_sha256=sequence_hash,
        selection_file=str(selection), selection_sha256=selection_hash,
        selection_role='error-driven source RGB inspection, not independent success evaluation',
        alpha_truth_accessed=False, covered_residuals_used_as_noise=False,
        observed_query_images_archived_separately=True,
        fixed_screen_covariance_used_as_path_covariance=False,
        original_fixed_screen_operator_reapplied_at_translated_null_locations=True,
        source_fit_changed=False, opacity_decision=None, gaussian_confidence_claimed=False,
        limitations=['Only the fixed source-RGB selected locations are represented.',
            'Disjoint spatial paths are not independent samples; exterior nuisance may not transfer to covered material.',
            'Original conditioning is full-source preprocessing and is not cross-fitted here.',
            'Below256 paths per group remains insufficient under the unchanged sampling criterion.',
            'No temporal fit, source-cap rule or candidate update is performed.']))
    print(json.dumps(dict(stage='selected_source_null_diagnostic_complete', probes=len(reports))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'work/decomposition-v11/complexity-review/grain')
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference, args.selection, args.out)
