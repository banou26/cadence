"""Stream original-source silhouette hypotheses without changing homes or motion."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from compare_layers import digest, picture, require, review_outputs, verify
from layer_files import state_paths
from refine_layer_states import export_named, validate_name
from source_silhouette import refine


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'test/out/layers-market-pan'
OUTPUT = INPUT / 'aligned'
PRODUCERS = ('refine_source_states.py', 'test_refine_source_states.py', 'source_silhouette.py',
             'reconstruct.py', 'refine_layer_states.py', 'layer_files.py', 'compare_layers.py',
             'plate_alpha.py', 'support_diagnostic.py', 'source_motion_evidence.py')


def clipped_slices(frame_shape, state_shape, origin):
    height, width = frame_shape
    h, w = state_shape
    x, y = origin
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        return None
    return ((slice(top, bottom), slice(left, right)),
            (slice(top - y, bottom - y), slice(left - x, right - x)))


def audit_frame(original, rgb, current, refined, origin, shows=30):
    """Judge all visible state pixels, never use their error to choose the output."""
    masks = dict(old=current, new=refined, inherited=current & refined,
                 added=refined & ~current, removed=current & ~refined)
    overlap = clipped_slices(original.shape[:2], current.shape, origin)
    rows = {}
    for name, mask in masks.items():
        rows[name] = dict(pixels=int(mask.sum()), visible=0, over30=0,
                          max_error=None, mean_error=None)
    if overlap is None:
        return rows
    target, source = overlap
    difference = np.abs(original[target].astype(np.float32) - rgb[source].astype(np.float32)) / 257
    gap = difference.max(axis=2)
    for name, mask in masks.items():
        visible = mask[source]
        if visible.any():
            rows[name].update(visible=int(visible.sum()), over30=int((gap[visible] > shows).sum()),
                              max_error=float(gap[visible].max()),
                              mean_error=float(difference[visible].mean()))
    return rows


def shifted_placements(placements, old_origin, new_origin, state_id):
    dx, dy = new_origin[0] - old_origin[0], new_origin[1] - old_origin[1]
    return [{**p, 'x': p['x'] + dx, 'y': p['y'] + dy} for p in placements if p['state'] == state_id]


def validate_receipt(scene, receipt, manifest_path, output, shot):
    require(receipt['status'] == 'complete_source_state_refinement'
            and scene['shot'] == shot.name, 'completed guarded receipt and matching shot required')
    require(type(scene['frames']) is int and scene['frames'] > 0, 'positive original frame count required')
    sources = [shot / f'f{index:05d}.png' for index in range(scene['frames'])]
    require(sorted(shot.glob('f*.png')) == sources, 'complete original frame roster required')
    bindings = {str(manifest_path): digest(manifest_path)}
    require(receipt['output_bindings'].get(str(manifest_path)) == bindings[str(manifest_path)],
            'guarded manifest differs from its receipt')
    plate_name = Path(scene['plate']['file'])
    require(not plate_name.is_absolute() and '..' not in plate_name.parts
            and (output / plate_name).resolve().is_relative_to(output), 'plate path escapes input directory')
    artifacts = [output / plate_name]
    for layer in scene['layers']:
        artifacts.extend(state_paths(output, layer))
    for path in artifacts:
        checksum = digest(path)
        require(receipt['output_bindings'].get(str(path)) == checksum,
                f'guarded artifact differs from its receipt: {path.name}')
        bindings[str(path)] = checksum
    for source in sources:
        checksum = digest(source)
        require(receipt['input_bindings'].get(str(source)) == checksum,
                f'original differs from guarded receipt: {source.name}')
        bindings[str(source)] = checksum
    require([layer['layer'] for layer in scene['layers']] == list(range(1, len(scene['layers']) + 1)),
            'consecutive layer IDs required by flat exporter')
    return bindings


def run(shot, output=OUTPUT, *, input_root=INPUT, name='source'):
    shot, output, input_root = [Path(path).resolve() for path in (shot, output, input_root)]
    validate_name(name)
    require(name != 'guarded' and output.is_dir() and input_root.is_dir() and output != input_root,
            'reuse existing separate output; do not overwrite guarded inputs')
    manifest_path, receipt_path = input_root / 'guarded-layers.json', input_root / 'guarded-report.json'
    scene, receipt = [json.loads(path.read_bytes()) for path in (manifest_path, receipt_path)]
    bindings = validate_receipt(scene, receipt, manifest_path, input_root, shot)
    bindings[str(receipt_path)] = digest(receipt_path)
    producers = {str(Path(__file__).with_name(name).resolve()): digest(Path(__file__).with_name(name))
                 for name in PRODUCERS}
    bindings.update(producers)
    report_path = review_outputs(output, [f'{name}-report.json'], bindings)[f'{name}-report.json']
    verify(bindings)
    report_path.unlink(missing_ok=True)
    cv2.setNumThreads(1)
    results, rows = [], []
    totals = {name: dict(visible=0, over30=0) for name in ('old', 'new', 'inherited', 'added', 'removed')}
    expected_shape = (scene['size'][1], scene['size'][0], 3)
    for layer in scene['layers']:
        receipt_layer = next(row for row in receipt['layers'] if row['layer'] == layer['layer'])
        runs = receipt_layer['geometry']['runs']
        require(len(runs) == layer['states'], 'one guarded source receipt per saved state required')
        states, placements = [], []
        for state_id, path in enumerate(state_paths(input_root, layer)):
            diagnostic = runs[state_id]
            home, origin = diagnostic['home'], tuple(diagnostic['source_origin'])
            members = [p for p in layer['placements'] if p['state'] == state_id]
            require(sorted(p['frame'] for p in members) == sorted(diagnostic['run'])
                    and len({p['frame'] for p in members}) == len(members)
                    and home in diagnostic['run'], 'source run differs from placements')
            require(all(type(p[k]) is int for p in members for k in ('frame', 'state', 'x', 'y')),
                    'integer frozen source placements required')
            source = shot / f'f{home:05d}.png'
            original, saved = picture(source, 3), picture(path, 4)
            require(original.dtype == saved.dtype == np.uint16 and original.shape == expected_shape,
                    'original and saved source must be source16 images with matching geometry')
            x, y = origin
            h, w = saved.shape[:2]
            require(np.array_equal(saved[..., :3], original[y:y + h, x:x + w]),
                    'guarded state RGB is not its declared original cut')
            require(np.all((saved[..., 3] == 0) | (saved[..., 3] == 65535)), 'binary saved alpha required')
            result = refine(original, saved[..., 3] > 0, origin, source_anchors=True)
            nx, ny = result.origin
            nh, nw = result.rgb.shape[:2]
            require(np.array_equal(result.rgb, original[ny:ny + nh, nx:nx + nw]),
                    'refinement modified original RGB')
            updated = shifted_placements(members, origin, result.origin, state_id)
            observations = []
            for placement in updated:
                index = placement['frame']
                target = original if index == home else picture(shot / f'f{index:05d}.png', 3)
                require(target.dtype == np.uint16 and target.shape == expected_shape,
                        'held original has incompatible image geometry')
                audit = audit_frame(target, result.rgb, result.current, result.refined,
                                    (placement['x'], placement['y']))
                for category, values in audit.items():
                    for key in ('visible', 'over30'):
                        totals[category][key] += values[key]
                observations.append(dict(frame=index, placement=[placement['x'], placement['y']], **audit))
                placement['error'] = audit['new']['mean_error'] or 0.
                del target
            states.append((result.rgb, result.refined.astype(np.uint8)))
            placements.extend(updated)
            row = dict(layer=layer['layer'], state=state_id, home=home, run=diagnostic['run'],
                       inherited_pixels=int((result.current & result.refined).sum()),
                       **result.report, source_identity=observations,
                       physical_translation_unchanged=True, source_rgb_exact=True,
                       source_identity_used_for_selection=False)
            rows.append(row)
            print(json.dumps(dict(layer=layer['layer'], state=state_id, home=home,
                added=row['added_pixels'], removed=row['removed_pixels'],
                seconds=round(row['seconds'], 3), audited_frames=len(observations))), flush=True)
            del original, saved, result
        results.append((states, sorted(placements, key=lambda p: p['frame'])))
    verify(bindings)
    candidate, outputs = export_named(output, name, scene, input_root / scene['plate']['file'], results)
    verify(bindings)
    verify(outputs)
    require(sum(layer['states'] for layer in candidate['layers']) == sum(layer['states'] for layer in scene['layers']),
            'state roster changed during source refinement')
    report = dict(status='complete_unpromoted_source_silhouette_hypothesis', source=str(shot),
        source_manifest=str(manifest_path), source_receipt=str(receipt_path), source_anchors=True,
        states=len(rows), state_rows=rows, occurrence_identity=totals,
        plate_byte_identical=digest(output / candidate['plate']['file']) == digest(input_root / scene['plate']['file']),
        homes_unchanged=True, physical_translations_unchanged=True, original_rgb_only=True,
        source_identity_used_for_selection=False, interpolation=False, inpainting=False,
        manually_selected_regions=False, quality_claim=False, promoted=False,
        limitations='Source-only silhouette hypotheses inherit contaminated foreground seeds and uncertain background anchors. Identity scores are diagnostics, not selection or ownership proof.',
        producer_bindings=producers, input_bindings=bindings, output_bindings=outputs)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT / 'work/shots/market-pan')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--name', default='source')
    args = parser.parse_args()
    run(args.shot, args.out, input_root=args.input, name=args.name)
