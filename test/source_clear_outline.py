"""Source fringe control using clear-view evidence independent of plate replacement."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import manifest, require, review_outputs
from layer_files import state_paths
from result_paths import RESULT_ROOT, validate_result_directory
from review_source_outline import expand_mask
from review_source_phase import phase_registry
from source_phase_outline_check import component_phase_check
from source_supported_outline import sample_observed, supported_proposals, without_other_owners
from support_diagnostic import digest, picture, verify


def retain_passing(prior, proposed, checks):
    """Keep the old control fixed and admit only whole new components."""
    require(prior.dtype == proposed.dtype == bool and prior.shape == proposed.shape
            and not (prior & ~proposed).any(), 'new proposal universe must preserve the previous control')
    new = proposed & ~prior
    count, labels, stats, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8), connectivity=8)
    indexed = {row['component']: row for row in checks}
    require(len(indexed) == len(checks) and set(indexed) == set(range(1, count)), 'exact new component roster required')
    accepted = prior.copy()
    for label, row in indexed.items():
        require(row['pixels'] == int(stats[label, cv2.CC_STAT_AREA]) and type(row['phase_accepted']) is bool,
                'new component size or verdict differs')
        if row['phase_accepted']:
            require(row['phase_source_over30_occurrences'] == row['phase_missing_tap_occurrences']
                    == row['target_offscreen_occurrences'] == 0
                    and np.isfinite(row['phase_max_source_error']) and 0 <= row['phase_max_source_error'] <= 30,
                    'accepted source component has failing evidence')
            accepted[labels == label] = True
    return accepted


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'reuse existing diagnostics directory')
    scene, _, _, placements, bindings = manifest(layers)
    joint_path = output/'source-phase-joint-report.json'
    joint = json.loads(joint_path.read_bytes())
    require(joint['status'] == 'complete_unpromoted_source_phase_joint_review', 'completed joint control required')
    require(all(joint['input_bindings'].get(name) == value for name, value in bindings.items()),
            'joint control belongs to different current layers')
    verify(joint['input_bindings'])
    verify(joint['output_bindings'])
    bindings.update(joint['input_bindings'])
    bindings[str(joint_path)] = digest(joint_path)
    clear_path, atlas_path = output/'source-clear-support.json', output/'source-clear-support.png'
    clear = json.loads(clear_path.read_bytes())
    require(clear['status'] == 'complete_conditional_source_clear_support', 'completed clear-view support required')
    verify(clear['input_bindings'])
    verify(clear['output_bindings'])
    require(clear['output_bindings'].get(str(atlas_path)) == digest(atlas_path), 'clear-view atlas differs')
    require(all(name not in bindings or bindings[name] == value for name, value in clear['input_bindings'].items()),
            'clear-view and joint provenance conflict')
    bindings.update(clear['input_bindings'])
    bindings[str(clear_path)], bindings[str(atlas_path)] = digest(clear_path), digest(atlas_path)
    outline = json.loads((output/'source-supported-outline.json').read_bytes())
    source = json.loads((layers/'source-report.json').read_bytes())
    phases = phase_registry(scene, json.loads((output/'source-phase-fit.json').read_bytes()), source['state_rows'])
    provenance = {(row['layer'], row['state']): row for row in source['state_rows']}
    original_rows = {(row['layer'], row['state']): row for row in outline['states']}
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    require(set(provenance) == set(original_rows) == expected, 'complete source-state roster required')
    originals = [shot/f'f{frame:05d}.png' for frame in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'complete original roster required')
    for path in originals:
        require(bindings.get(str(path)) == digest(path), 'original differs from joint control')
    for name in ('source_clear_outline.py', 'test_source_clear_outline.py', 'source_supported_outline.py',
                 'source_phase_outline_check.py', 'review_source_outline.py', 'review_source_phase.py',
                 'reconstruct.py', 'compare_layers.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        require(str(path) not in bindings or bindings[str(path)] == digest(path), 'frozen producer changed')
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-clear-outline.json', 'source-clear-outline.npz'), bindings)
    files['source-clear-outline.json'].unlink(missing_ok=True)
    observed = picture(atlas_path, 4)
    require(np.isin(observed[..., 3], (0, 65535)).all(), 'binary observed-data coverage required')
    known = observed[..., 3] == 65535
    atlas_rgb = np.ascontiguousarray(observed[..., :3])
    rows, masks = [], {}
    threads = cv2.getNumThreads()

    @lru_cache(maxsize=8)
    def saved(path):
        return picture(path, 4)

    try:
        cv2.setNumThreads(1)
        with np.load(output/'source-supported-outline.npz', allow_pickle=False) as prior_masks:
            for layer in scene['layers']:
                for index, path in enumerate(state_paths(layers, layer)):
                    key = layer['layer'], index
                    row, previous = provenance[key], original_rows[key]
                    state = saved(path)
                    alpha = state[..., 3] > 0
                    home, (x, y) = row['home'], row['crop_origin']
                    height, width = alpha.shape
                    original = picture(originals[home], 3)
                    require(np.array_equal(state[..., :3], original[y:y+height, x:x+width]),
                            'saved drawing RGB differs from its original')
                    prior = expand_mask(prior_masks[previous['masks']['proposed']], previous['shape'])
                    members = [p for p in layer['placements'] if p['state'] == index]
                    unique = np.ones(alpha.shape, bool)
                    for member in members:
                        others = ((saved(other)[..., 3] > 0, ox, oy)
                                  for other, ox, oy in placements[member['frame']] if other != path)
                        unique &= without_other_owners(alpha.shape, (member['x'], member['y']), others)
                    sx, sy = scene['plate']['at'][home]
                    background, support = sample_observed(atlas_rgb, known, alpha.shape, (x+sx, y+sy))
                    _, _, ink = reconstruct.flat_regions(original)
                    proposed, counts = supported_proposals(state[..., :3], alpha, ink[y:y+height, x:x+width],
                                                           background, support, unique)
                    require(not (prior & ~proposed).any(), 'clear-view evidence changed a prior joint proposal')
                    offsets = {p['frame']: phases[*key, p['frame']] for p in members}
                    checks = component_phase_check(state[..., :3], proposed & ~prior, members, offsets,
                        lambda frame: original if frame == home else picture(originals[frame], 3))
                    accepted = retain_passing(prior, proposed, checks)
                    require(not (accepted & alpha).any(), 'new fringe overlaps existing alpha')
                    prefix = f'layer_{key[0]}_state_{index}'
                    names = {name: prefix+'_'+name for name in ('prior', 'proposed', 'accepted')}
                    for name, values in (('prior', prior), ('proposed', proposed), ('accepted', accepted)):
                        masks[names[name]] = np.packbits(values, axis=-1)
                    result = dict(layer=key[0], state=index, home=home, origin=[x, y], shape=[height, width],
                        prior_pixels=int(prior.sum()), accepted_pixels=int(accepted.sum()),
                        new_proposed_pixels=int((proposed & ~prior).sum()),
                        new_accepted_pixels=int((accepted & ~prior).sum()),
                        new_rejected_pixels=int((proposed & ~accepted).sum()),
                        masks=names, components=checks, **counts)
                    rows.append(result)
                    print(json.dumps({name: result[name] for name in ('layer', 'state', 'new_proposed_pixels',
                                                                     'new_accepted_pixels', 'new_rejected_pixels')}), flush=True)
    finally:
        saved.cache_clear()
        cv2.setNumThreads(threads)
    verify(bindings)
    np.savez_compressed(files['source-clear-outline.npz'], **masks)
    totals = {name: sum(row[name] for row in rows) for name in ('prior_pixels', 'proposed_pixels',
        'accepted_pixels', 'new_proposed_pixels', 'new_accepted_pixels', 'new_rejected_pixels')}
    result = dict(status='complete_unpromoted_source_clear_outline_control', states=rows, totals=totals,
        input_bindings=bindings, output_bindings={str(files['source-clear-outline.npz']): digest(files['source-clear-outline.npz'])},
        scope=dict(current_changed=False, prior_joint_fringe_preserved=True, stored_rgb_changed=False,
            plate_changed=False, phase_refit=False, manual_inference_regions=False,
            thresholds_unchanged=True, observed_support_does_not_require_occlusion=True,
            semantic_ownership_proved=False, shifted_matte_validated=False, promoted=False,
            limitation='Stable exterior-anchored clear views provide conditional background evidence. '
                'Source color/phase checks do not certify an arbitrary-background matte or all new resampled boundary pixels.'))
    files['source-clear-outline.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT/'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT/'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
