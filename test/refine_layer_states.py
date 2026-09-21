"""Retest source drawing states without new output folders or background changes."""
import argparse
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np

import extract
import reconstruct
from layer_files import state_paths
from source_motion_evidence import digest
from result_paths import validate_result_directory

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'test/out/layers-market-pan/aligned'


def load_corrected_masks(cache, shot, scene):
    report_path, masks_path = cache/'report.json', cache/'foreground-masks.npz'
    report = json.loads(report_path.read_bytes())
    if report['status'] != 'private_source_only_foreground_repair' \
            or digest(masks_path) != report['output_bindings']['foreground-masks.npz']:
        raise ValueError('authenticated corrected foreground masks required')
    sources = [shot/f'f{index:05d}.png' for index in range(scene['frames'])]
    if sorted(shot.glob('f*.png')) != sources or shot.name != scene['shot']:
        raise ValueError('complete original frame roster required')
    bindings = {str(path): digest(path) for path in sources}
    if any(report['input_bindings'].get(path) != checksum for path, checksum in bindings.items()):
        raise ValueError('originals differ from corrected-mask evidence')
    with np.load(masks_path, allow_pickle=False) as data:
        shape = tuple(data['shape'])
        packed = data['cleaned']
    width, height = scene['size']
    if shape != (scene['frames'], height, width) or packed.dtype != np.uint8 \
            or packed.shape != (scene['frames'], height, (width+7)//8):
        raise ValueError('corrected masks have incompatible geometry')
    bindings.update({str(report_path): digest(report_path), str(masks_path): digest(masks_path)})
    return np.unpackbits(packed, axis=-1)[..., :width].astype(bool), report, bindings


def validate_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9-]{0,39}', name):
        raise ValueError('short lowercase filename prefix required')


def fitted_states(frames, entries, runs, spots, fixed=False, retain_prior_alpha=False,
                  validate_added_components=False):
    from state_geometry import states_in_fitted_coordinates
    from fixed_state_geometry import states_in_fixed_coordinates
    states, placements, diagnostics, refusals = [], [], [], []
    queue = [list(run) for run in runs]
    splits = 0
    while queue:
        run = queue.pop(0)
        function = states_in_fixed_coordinates if fixed else states_in_fitted_coordinates
        options = dict(retain_prior_alpha=retain_prior_alpha,
                       validate_added_components=validate_added_components) if fixed else dict(max_wrong_fraction=None)
        result = function(frames, entries, [run], spots,
            shows=extract.SHOWS, max_wrong=extract.WRONG, **options)
        diagnostics.extend(result.diagnostics)
        if result.refusals:
            refusals.extend(result.refusals)
            if retain_prior_alpha:
                raise ValueError(f'cannot preserve original run by splitting it: {result.refusals}')
            if len(run) == 1:
                raise ValueError(f'original singleton refused: {result.refusals}')
            middle = len(run)//2
            queue[:0] = [run[:middle], run[middle:]]
            splits += 1
            continue
        offset = len(states)
        states.extend(result.states)
        placements.extend([{**item, 'state': int(item['state'])+offset} for item in result.placements])
    return states, sorted(placements, key=lambda item: item['frame']), dict(
        refused_runs_bisected=splits, runs=diagnostics, refusals=refusals,
        fallback_rule=('Refused runs abort; no new source, placement, or coverage after a split.'
                       if retain_prior_alpha else
                       'Refused runs bisected within established boundaries; no pixel-specific rescue.'))


def export_named(output, name, scene, plate_path, layer_states):
    validate_name(name)
    output = validate_result_directory(output)
    if not output.is_dir():
        raise ValueError('reuse an existing output directory; no new result folders')
    manifest_path = output/f'{name}-layers.json'
    names = [f'{name}-plate.png', manifest_path.name]
    names.extend(f'{name}-layer-{number}-state-{index:03d}.png'
                 for number, (states, _) in enumerate(layer_states, 1) for index in range(len(states)))
    for filename in names:
        path = output/filename
        if path.is_symlink() or path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError('output must be an unlinked regular file')
    if any((output/filename).resolve() == plate_path.resolve() for filename in names):
        raise ValueError('candidate plate must not overwrite its input')
    shutil.copyfile(plate_path, output/names[0])
    layers = []
    for number, (states, placements) in enumerate(layer_states, 1):
        files = []
        for index, (rgb, alpha) in enumerate(states):
            if rgb.dtype != np.uint16 or rgb.shape != (*alpha.shape, 3):
                raise ValueError('source16 RGB and matching mask required')
            filename = f'{name}-layer-{number}-state-{index:03d}.png'
            image = np.dstack((rgb, alpha.astype(bool).astype(np.uint16)*65535))
            if not cv2.imwrite(str(output/filename), image):
                raise OSError('could not write named drawing')
            files.append(filename)
        layers.append(dict(layer=number, states=len(states), files=files, placements=placements))
    candidate = dict(shot=scene['shot'], frames=scene['frames'], size=scene['size'],
        plate=dict(file=names[0], at=scene['plate']['at']), layers=layers)
    manifest_path.write_text(json.dumps(candidate, indent=2, allow_nan=False)+'\n')
    return candidate, {str(output/filename): digest(output/filename) for filename in names}


def run(shot, baseline, mask_cache, output, name, geometry=False, fixed=False,
        boundary_cuts=True, retain_prior_alpha=False, validate_added_components=False):
    from hold_boundaries import load_baseline_tracks, constrain_holds
    shot, baseline, mask_cache, output = [Path(p).resolve() for p in (shot, baseline, mask_cache, output)]
    output = validate_result_directory(output)
    validate_name(name)
    if geometry and fixed:
        raise ValueError('choose either joint fitting or fixed geometry')
    if retain_prior_alpha and not fixed:
        raise ValueError('retaining prior coverage requires fixed source and placement')
    if validate_added_components and not retain_prior_alpha:
        raise ValueError('component validation requires retained prior coverage')
    if not output.is_dir() or output == baseline:
        raise ValueError('existing output distinct from archived baseline required')
    report_path = output/f'{name}-report.json'
    if report_path.is_symlink() or report_path.exists() and not report_path.is_file():
        raise ValueError('report must be a regular file')
    scene_path, evidence_path = baseline/'layers.json', baseline/'plate-evidence.npz'
    scene = json.loads(scene_path.read_bytes())
    plate_path = baseline/scene['plate']['file']
    marks, previous, bindings = load_corrected_masks(mask_cache, shot, scene)
    original_manifest_paths = [path for path in previous['input_bindings'] if path.endswith('/layers.json')]
    if len(original_manifest_paths) != 1:
        raise ValueError('unambiguous baseline drawing provenance required')
    old_root = Path(original_manifest_paths[0]).parent
    for path in [scene_path, evidence_path, *[p for layer in scene['layers'] for p in state_paths(baseline, layer)]]:
        if digest(path) != previous['input_bindings'].get(str(old_root/path.relative_to(baseline))):
            raise ValueError('baseline drawings or geometry differ from the corrected-mask trial')
        bindings[str(path)] = digest(path)
    bindings[str(plate_path)] = digest(plate_path)
    with np.load(evidence_path, allow_pickle=False) as data:
        spots, contested = data['spots'], data['contested']
    if spots.shape != (scene['frames'], 2) or not np.isfinite(spots).all() \
            or not np.allclose(spots, scene['plate']['at'], rtol=0, atol=.005001):
        raise ValueError('registered source poses differ from baseline')
    producers = ['refine_layer_states.py', 'extract.py', 'reconstruct.py', 'hold_boundaries.py',
                 'layer_files.py', 'source_motion_evidence.py', 'result_paths.py']
    if geometry or fixed:
        producers.append('state_geometry.py')
    if fixed:
        producers.append('fixed_state_geometry.py')
    bindings.update({str(Path(__file__).with_name(p)): digest(Path(__file__).with_name(p)) for p in producers})
    tracks = load_baseline_tracks(baseline)
    report_path.unlink(missing_ok=True)
    cv2.setNumThreads(1)
    _, frames = reconstruct.read_shot(shot)
    height, width = frames.shape[1:3]
    boxes = [extract.boxes_of(reconstruct.view_of(contested.astype(np.float32)*255., *spot,
              height, width) > 127, extract.PAD, (height, width)) for spot in spots]
    results, rows = [], []
    for line in extract.layers_of(list(marks), spots):
        entries = extract.per_frame(line, (height, width))
        if len(entries) < extract.LASTS:
            continue
        entries = [(*entry[:5], entry[5].copy()) for entry in entries]
        candidate_runs = extract.holds_of(entries, boxes, frames, spots)
        if boundary_cuts:
            runs, boundary_report = constrain_holds(entries, candidate_runs, tracks)
        else:
            runs, boundary_report = candidate_runs, dict(mode='source_tested_runs',
                note='Historical missing-detection gaps are not asserted to be artwork changes.')
        if geometry or fixed:
            states, placements, details = fitted_states(frames, entries, runs, spots, fixed,
                retain_prior_alpha, validate_added_components)
        else:
            retested = [part for run in runs for part in (
                [run] if len(run) == 1 else extract.against_its_state(run, entries, spots, frames))]
            pooled = extract.union_over_hold(entries, retested, spots, (height, width))
            states, placements = extract.states_of(frames, pooled, retested)
            details = dict(retested_runs=retested)
        results.append((states, placements))
        row = dict(layer=len(results), original_candidate_runs=len(candidate_runs),
            bounded_runs=len(runs), states=len(states), placements=len(placements),
            boundary=boundary_report, geometry=details)
        rows.append(row)
        print(json.dumps({key: row[key] for key in ('layer', 'original_candidate_runs',
            'bounded_runs', 'states', 'placements')}), flush=True)
    if any(digest(path) != checksum for path, checksum in bindings.items()):
        raise ValueError('source or producer changed during state extraction')
    candidate, output_bindings = export_named(output, name, scene, plate_path, results)
    if any(digest(path) != checksum for path, checksum in bindings.items()):
        raise ValueError('source changed during export')
    report = dict(status='complete_source_state_refinement', source=str(shot), baseline=str(baseline),
        corrected_mask_cache=str(mask_cache), geometry=('fixed_state_local' if fixed else
            'fitted_state_local' if geometry else 'camera_pooled_control'),
        historical_boundaries_enforced=boundary_cuts, retain_prior_alpha=retain_prior_alpha,
        validate_added_components=validate_added_components,
        previous_corrected_states=previous['layer_summary']['states'],
        baseline_states=sum(layer['states'] for layer in scene['layers']),
        states=sum(layer['states'] for layer in candidate['layers']), layers=rows,
        plate_byte_identical=digest(output/candidate['plate']['file']) == digest(plate_path),
        source_rgb_only=True, inpainting=False, pixel_specific_exceptions=False,
        background_ownership_improved=False, quality_claim=False,
        mask_cache_note='Frozen corrected masks are inputs, not regenerated by the changed state extractor.',
        input_bindings=bindings, output_bindings=output_bindings)
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=ROOT/'work/shots/market-pan')
    parser.add_argument('--baseline', type=Path, default=ROOT/'test/out/.market-coherent-recovery/layers')
    parser.add_argument('--mask-cache', type=Path, default=ROOT/'test/out/.market-foreground-masks-v1')
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--name', default='foreground')
    parser.add_argument('--geometry', action='store_true')
    parser.add_argument('--fixed-geometry', action='store_true')
    parser.add_argument('--no-boundary-cuts', action='store_true')
    parser.add_argument('--retain-prior-alpha', action='store_true')
    parser.add_argument('--validate-added-components', action='store_true')
    args = parser.parse_args()
    run(args.shot, args.baseline, args.mask_cache, args.out, args.name, args.geometry, args.fixed_geometry,
        not args.no_boundary_cuts, args.retain_prior_alpha, args.validate_added_components)
