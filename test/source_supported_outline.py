"""Diagnostic fringe ownership from independently observed background samples."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

import reconstruct
from compare_layers import manifest, require, review_outputs
from layer_files import state_paths
from render_source_plate_context import authenticated_candidate
from result_paths import RESULT_ROOT, validate_result_directory
from source_outline_context import validate_components
from source_plate_context import strict_sample
from support_diagnostic import digest, picture, verify


def boundary_support(alpha):
    require(alpha.ndim == 2 and alpha.dtype == bool, 'boolean alpha required')
    if not alpha.any():
        return np.zeros(alpha.shape, bool)
    return cv2.distanceTransform((~alpha).astype(np.uint8), cv2.DIST_L2, 5) <= 2.01


def supported_proposals(rgb, alpha, ink, background, supported, unique_owner):
    require(rgb.dtype == np.uint16 and rgb.shape == (*alpha.shape, 3)
            and background.shape == rgb.shape and np.isfinite(background).all()
            and all(mask.dtype == bool and mask.shape == alpha.shape
                    for mask in (alpha, ink, supported, unique_owner)),
            'source16 RGB, finite background codes, and matching boolean masks required')
    band = boundary_support(alpha) & ~alpha
    on_ink = band & ink
    observed = on_ink & supported
    residual = np.abs(rgb.astype(np.float32) / 257. - background).max(axis=2)
    unexplained = observed & (residual > 12.)
    proposed = unexplained & unique_owner
    return proposed, dict(band_pixels=int(band.sum()), source_ink_candidates=int(on_ink.sum()),
        supported_pixels=int(observed.sum()), unexplained_pixels=int(unexplained.sum()),
        ambiguous_owner_pixels=int((unexplained & ~unique_owner).sum()),
        proposed_pixels=int(proposed.sum()))


def without_other_owners(shape, origin, others):
    """Exclude any other layer's present alpha or two-pixel candidate band."""
    result = np.ones(shape, bool)
    x, y = origin
    height, width = shape
    for mask, ox, oy in others:
        support = boundary_support(mask)
        left, top = max(x, ox), max(y, oy)
        right, bottom = min(x + width, ox + mask.shape[1]), min(y + height, oy + mask.shape[0])
        if right > left and bottom > top:
            result[top-y:bottom-y, left-x:right-x] &= ~support[top-oy:bottom-oy, left-ox:right-ox]
    return result


def observed_atlas(shape, pool, accepted, chosen, samples):
    require(len(shape) == 2 and pool.ndim == 2 and pool.shape[1] == 2
            and np.issubdtype(pool.dtype, np.integer) and accepted.dtype == bool
            and accepted.shape == chosen.shape == (len(pool),)
            and np.issubdtype(chosen.dtype, np.integer)
            and samples.ndim == 3 and samples.shape[1:] == (len(pool), 3)
            and np.isfinite(samples).all() and np.all((samples >= 0) & (samples <= 255)),
            'well-formed observed-source evidence required')
    ys, xs = pool.T
    require(np.all((ys >= 0) & (xs >= 0) & (ys < shape[0]) & (xs < shape[1]))
            and len(np.unique(ys * shape[1] + xs)) == len(pool), 'distinct in-atlas evidence coordinates required')
    require(np.all((chosen[accepted] >= 0) & (chosen[accepted] < len(samples)))
            and np.all(chosen[~accepted] == -1), 'chosen original observation must match accepted evidence')
    rgb = np.zeros((*shape, 3), np.uint16)
    support = np.zeros(shape, bool)
    slots = np.flatnonzero(accepted)
    rgb[ys[slots], xs[slots]] = np.rint(samples[chosen[slots], slots] * 257.).astype(np.uint16)
    support[ys[slots], xs[slots]] = True
    return rgb, support


def sample_observed(rgb, support, shape, origin):
    yy, xx = np.indices(shape, dtype=np.float32)
    mx, my = xx + np.float32(origin[0]), yy + np.float32(origin[1])
    sample, known = strict_sample(rgb, mx, my, support)
    return sample / 257., known


def run(shot, layers=RESULT_ROOT / 'aligned', output=RESULT_ROOT / 'diagnostics'):
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostic directory required')
    scene, _, _, placements, bindings = manifest(layers)
    candidate, plate_receipt, bindings = authenticated_candidate(output, bindings)
    evidence_path = output / 'source-edge-context-plate-evidence.npz'
    require(plate_receipt['output_bindings'].get(str(evidence_path)) == digest(evidence_path),
            'observed plate evidence binding differs')
    bindings[str(evidence_path)] = digest(evidence_path)
    receipt_path = layers / 'source-report.json'
    receipt = json.loads(receipt_path.read_bytes())
    require(receipt['status'] == 'complete_unpromoted_source_silhouette_hypothesis',
            'source silhouette provenance required')
    bindings[str(receipt_path)] = digest(receipt_path)
    rows = {(row['layer'], row['state']): row for row in receipt['state_rows']}
    sources = [shot / f'f{index:05d}.png' for index in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == sources,
            'complete original source roster required')
    for path in sources:
        bindings[str(path)] = digest(path)
        require(receipt['input_bindings'].get(str(path)) == bindings[str(path)],
                'original source differs from silhouette receipt')
    for name in ('source_supported_outline.py', 'test_source_supported_outline.py', 'source_outline_context.py',
                 'source_plate_context.py', 'render_source_plate_context.py', 'reconstruct.py',
                 'compare_layers.py', 'plate_alpha.py', 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        bindings[str(path)] = digest(path)
    outputs = review_outputs(output, ('source-supported-outline.json', 'source-supported-outline.npz'), bindings)
    verify(bindings)
    outputs['source-supported-outline.json'].unlink(missing_ok=True)
    plate_shape = picture(candidate, 4).shape[:2]
    with np.load(evidence_path, allow_pickle=False) as evidence:
        observed, support = observed_atlas(plate_shape, evidence['pool_yx'], evidence['accepted'],
                                          evidence['chosen_slot'], evidence['samples_codes'])
    require(int(support.sum()) == plate_receipt['accepted_evidence_pixels'], 'accepted support count differs')

    @lru_cache(maxsize=8)
    def state(path):
        return picture(path, 4)

    reports, masks = [], {}
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        for layer in scene['layers']:
            for index, path in enumerate(state_paths(layers, layer)):
                row = rows[layer['layer'], index]
                home = row['home']
                x, y = row['crop_origin']
                saved, original = state(path), picture(sources[home], 3)
                h, w = saved.shape[:2]
                require(np.array_equal(saved[..., :3], original[y:y+h, x:x+w]),
                        'state RGB differs from its chosen original crop')
                require(np.isin(saved[..., 3], (0, 65535)).all(), 'binary source alpha required')
                alpha = saved[..., 3] > 0
                members = [p for p in layer['placements'] if p['state'] == index]
                require(members and any(p['frame'] == home and (p['x'], p['y']) == (x, y) for p in members),
                        'chosen original must retain its source placement')
                unique = np.ones((h, w), bool)
                for place in members:
                    others = ((state(other)[..., 3] > 0, ox, oy)
                              for other, ox, oy in placements[place['frame']] if other != path)
                    unique &= without_other_owners((h, w), (place['x'], place['y']), others)
                sx, sy = scene['plate']['at'][home]
                background, known = sample_observed(observed, support, (h, w), (x + sx, y + sy))
                _, _, ink = reconstruct.flat_regions(original)
                proposed, counts = supported_proposals(saved[..., :3], alpha, ink[y:y+h, x:x+w],
                                                       background, known, unique)

                def load_frame(frame):
                    return original if frame == home else picture(sources[frame], 3)

                accepted, components = validate_components(saved[..., :3], proposed, members, load_frame)
                require(not (accepted & alpha).any() and not (accepted & ~proposed).any(),
                        'accepted fringe escaped its proposed source support')
                stem = f'layer_{layer["layer"]}_state_{index}'
                masks[stem + '_proposed'] = np.packbits(proposed, axis=-1)
                masks[stem + '_accepted'] = np.packbits(accepted, axis=-1)
                result = dict(layer=layer['layer'], state=index, home=home, origin=[x, y], shape=[h, w],
                    current_pixels=int(alpha.sum()), accepted_pixels=int(accepted.sum()),
                    rejected_pixels=int((proposed & ~accepted).sum()), components=components,
                    masks=dict(proposed=stem + '_proposed', accepted=stem + '_accepted'), **counts)
                reports.append(result)
                print(json.dumps({k: v for k, v in result.items() if k not in ('components', 'masks')}), flush=True)
                del original, ink
    finally:
        cv2.setNumThreads(threads)
        state.cache_clear()
    verify(bindings)
    np.savez_compressed(outputs['source-supported-outline.npz'], **masks)
    report = dict(status='complete_unpromoted_source_supported_outline_control', states=reports,
        proposed_pixels=sum(row['proposed_pixels'] for row in reports),
        accepted_pixels=sum(row['accepted_pixels'] for row in reports),
        rejected_pixels=sum(row['rejected_pixels'] for row in reports),
        input_bindings=bindings, output_bindings={str(outputs['source-supported-outline.npz']):
            digest(outputs['source-supported-outline.npz'])},
        background_source='Only accepted temporal evidence; one chosen registered original observation per atlas pixel. '
                          'No legacy plate RGB is used for foreground selection.',
        thresholds=dict(boundary_distance_pixels=2.01, source_background_difference_codes=12.,
                        whole_component_max_source_difference_codes=30.),
        scope=dict(rgb_unchanged=True, poses_unchanged=True, source_homes_unchanged=True, roster_unchanged=True,
            manual_regions=False, recomposition_used=False, old_plate_rgb_used=False, promoted=False,
            manifest_exported=False, source_color_fringe_only=True, physical_matte=False,
            limitation='Background witnesses and current layer identities are inferred, not semantic ground truth. '
                       'Binary source-color fringes contain mixed original background and are not arbitrary-background mattes.'))
    outputs['source-supported-outline.json'].write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1] / 'work/shots/market-pan')
    parser.add_argument('--layers', type=Path, default=RESULT_ROOT / 'aligned')
    parser.add_argument('--out', type=Path, default=RESULT_ROOT / 'diagnostics')
    args = parser.parse_args()
    run(args.shot, args.layers, args.out)
