"""Bounded source-ink completion control; not a physical matte or ownership proof."""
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
from source_clear_outline import retain_passing
from source_outline_context import exterior_flat_regions
from source_phase_outline_check import component_phase_check
from source_supported_outline import sample_observed, without_other_owners
from support_diagnostic import digest, picture, verify


def complete_ink(rgb, original_alpha, prior, ink, exterior, unique):
    """Lock existing ownership and reconsider only a three-pixel original band.

    Raw source RGB supplies GrabCut's color/edge evidence. Exterior source-flat
    anchors and all pixels beyond the original band remain hard background.
    Only source ink with unique nearby ownership can be added. This is a local
    shape/color prior: a touching background stroke may still be mistaken for
    foreground. Temporal source checks are a separate mandatory control.
    """
    require(rgb.dtype == np.uint16 and rgb.ndim == 3 and rgb.shape[2] == 3
            and all(mask.dtype == bool and mask.shape == rgb.shape[:2]
                    for mask in (original_alpha, prior, ink, exterior, unique)),
            'source16 RGB and equal boolean masks required')
    require(not (prior & original_alpha).any(), 'prior fringe must be outside original alpha')
    seed = original_alpha | prior
    proposed = prior.copy()
    if not original_alpha.any():
        require(not prior.any(), 'empty original cannot carry a prior fringe')
        return proposed, dict(candidate_pixels=0, graphcut_pixels=0, added_pixels=0)
    distance = cv2.distanceTransform((~original_alpha).astype(np.uint8), cv2.DIST_L2, 5)
    candidate = ~seed & (distance <= 3.01) & ink & ~exterior & unique
    counts = dict(candidate_pixels=int(candidate.sum()), graphcut_pixels=0, added_pixels=0)
    if not candidate.any() or not (~(seed | candidate)).any():
        return proposed, counts
    labels = np.full(seed.shape, cv2.GC_BGD, np.uint8)
    labels[candidate] = cv2.GC_PR_BGD
    labels[seed] = cv2.GC_FGD
    analysis = cv2.convertScaleAbs(rgb, alpha=1/257.)
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(0)
        cv2.grabCut(analysis, labels, None, np.zeros((1, 65), np.float64),
                    np.zeros((1, 65), np.float64), 5, cv2.GC_INIT_WITH_MASK)
    finally:
        cv2.setNumThreads(previous_threads)
    require(np.all(labels[seed] == cv2.GC_FGD), 'locked foreground changed')
    chosen = candidate & ((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD))
    proposed |= chosen
    counts.update(graphcut_pixels=int(chosen.sum()), added_pixels=int(chosen.sum()))
    return proposed, counts


def complete_ridge(rgb, original_alpha, prior, ink, exterior, unique):
    """Retain an attached dark contour up to its observed outward color rise.

    The ray is a local shape prior, not independently observed background. A
    disconnected dark stroke separated by a bright gap refuses, as does an
    outward ray crossing another part of the seed. Co-moving scenery attached
    directly to a contaminated mask can remain ambiguous.
    """
    require(rgb.dtype == np.uint16 and rgb.shape == (*original_alpha.shape, 3)
            and all(mask.dtype == bool and mask.shape == original_alpha.shape
                    for mask in (original_alpha, prior, ink, exterior, unique)), 'matching source16 and masks required')
    require(not (prior & original_alpha).any(), 'prior fringe overlaps original alpha')
    proposed = prior.copy()
    counts = dict(candidate_pixels=0, ray_supported_pixels=0, added_pixels=0)
    if not original_alpha.any() or original_alpha.all():
        return proposed, counts
    seed = original_alpha | prior
    distance, nearest = cv2.distanceTransformWithLabels((~original_alpha).astype(np.uint8), cv2.DIST_L2, 5,
                                                       labelType=cv2.DIST_LABEL_PIXEL)
    fy, fx = np.nonzero(original_alpha)
    lookup_x = np.zeros(int(nearest.max())+1, np.int32)
    lookup_y = np.zeros_like(lookup_x)
    lookup_x[nearest[original_alpha]], lookup_y[nearest[original_alpha]] = fx, fy
    candidate = ~seed & ink & ~exterior & unique & (distance <= 3.01)
    ys, xs = np.nonzero(candidate)
    counts['candidate_pixels'] = len(xs)
    if not len(xs):
        return proposed, counts
    nx, ny = lookup_x[nearest[ys, xs]], lookup_y[nearest[ys, xs]]
    dx, dy = xs-nx, ys-ny
    length = np.hypot(dx, dy)
    dx, dy = dx/length, dy/length
    height, width = seed.shape
    ray_x = np.rint(xs[None] + np.arange(1, 7)[:, None]*dx).astype(int)
    ray_y = np.rint(ys[None] + np.arange(1, 7)[:, None]*dy).astype(int)
    valid = ((ray_x >= 0) & (ray_x < width) & (ray_y >= 0) & (ray_y < height)).all(axis=0)
    ids = np.flatnonzero(valid)
    if not len(ids):
        return proposed, counts
    color = rgb.astype(np.float32)/257.
    ray = color[ray_y[:, ids], ray_x[:, ids]]
    center = color[ys[ids], xs[ids]]
    background = ray[-3:].mean(axis=0)
    difference = background-center
    keep = (difference.min(axis=1) >= 8.) & (difference.max(axis=1) >= 12.)
    keep &= ~seed[ray_y[:, ids], ray_x[:, ids]].any(axis=0)
    keep &= exterior[ray_y[-3:, ids], ray_x[-3:, ids]].sum(axis=0) >= 2
    # All outward samples must approach the terminal side, never enter a new
    # darker stroke. Running maxima prevent accumulating slack over many steps.
    high = center.copy()
    for sample in ray:
        keep &= (sample >= high-12.).all(axis=1)
        high = np.maximum(high, sample)
    inward = color[ny[ids], nx[ids]]
    ceiling = np.maximum(inward, center)+12.
    for fraction in (.25, .5, .75):
        px = np.rint(nx[ids] + fraction*(xs[ids]-nx[ids])).astype(int)
        py = np.rint(ny[ids] + fraction*(ys[ids]-ny[ids])).astype(int)
        keep &= (color[py, px] <= ceiling).all(axis=1)
    chosen = ids[keep]
    proposed[ys[chosen], xs[chosen]] = True
    counts.update(ray_supported_pixels=len(chosen), added_pixels=len(chosen))
    return proposed, counts


def veto_observed_background(rgb, prior, proposed, background, known):
    require(rgb.dtype == np.uint16 and rgb.shape == background.shape
            and all(mask.dtype == bool and mask.shape == rgb.shape[:2] for mask in (prior, proposed, known))
            and not (prior & ~proposed).any(), 'matching source, support and additive proposal required')
    explained = known & (np.abs(rgb.astype(np.float32)/257.-background).max(axis=2) <= 12.)
    rejected = proposed & ~prior & explained
    return proposed & ~rejected, int(rejected.sum())


def run(shot, layers=RESULT_ROOT/'aligned', output=RESULT_ROOT/'diagnostics', *, method='ridge'):
    require(method in ('ridge', 'grabcut'), 'known contour method required')
    shot, layers = Path(shot).resolve(), Path(layers).resolve()
    output = validate_result_directory(output)
    require(output.is_dir() and output != layers, 'existing separate diagnostics required')
    scene, _, _, placements, bindings = manifest(layers)
    prior_path, archive_path = output/'source-clear-outline.json', output/'source-clear-outline.npz'
    prior_report = json.loads(prior_path.read_bytes())
    require(prior_report['status'] == 'complete_unpromoted_source_clear_outline_control', 'completed prior fringe required')
    verify(prior_report['input_bindings'])
    verify(prior_report['output_bindings'])
    require(all(prior_report['input_bindings'].get(path) == value for path, value in bindings.items()),
            'prior belongs to different current layers')
    bindings.update(prior_report['input_bindings'])
    bindings.update({str(path): digest(path) for path in (prior_path, archive_path)})
    source_path, phase_path = layers/'source-report.json', output/'source-phase-fit.json'
    source = json.loads(source_path.read_bytes())
    phases = phase_registry(scene, json.loads(phase_path.read_bytes()), source['state_rows'])
    provenance = {(row['layer'], row['state']): row for row in source['state_rows']}
    prior_rows = {(row['layer'], row['state']): row for row in prior_report['states']}
    expected = {(layer['layer'], index) for layer in scene['layers'] for index in range(layer['states'])}
    require(set(provenance) == set(prior_rows) == expected, 'complete source roster required')
    originals = [shot/f'f{frame:05d}.png' for frame in range(scene['frames'])]
    require(scene['shot'] == shot.name and sorted(shot.glob('f*.png')) == originals, 'original roster differs')
    for path in originals + [source_path, phase_path]:
        require(bindings.get(str(path)) == digest(path), 'source or phase changed')
    for name in ('source_contour_completion.py', 'test_source_contour_completion.py', 'source_clear_outline.py',
                 'source_outline_context.py', 'source_phase_outline_check.py', 'source_supported_outline.py',
                 'review_source_outline.py', 'review_source_phase.py', 'reconstruct.py', 'compare_layers.py',
                 'layer_files.py', 'support_diagnostic.py', 'result_paths.py'):
        path = Path(__file__).with_name(name).resolve()
        require(str(path) not in bindings or bindings[str(path)] == digest(path), 'frozen dependency changed')
        bindings[str(path)] = digest(path)
    files = review_outputs(output, ('source-contour-completion.json', 'source-contour-completion.npz'), bindings)
    files['source-contour-completion.json'].unlink(missing_ok=True)
    rows, masks = [], {}
    threads = cv2.getNumThreads()
    observed_path = output/'source-clear-support.png'
    require(bindings.get(str(observed_path)) == digest(observed_path), 'independent background binding differs')
    observed = picture(observed_path, 4)
    observed_rgb, observed_known = np.ascontiguousarray(observed[..., :3]), observed[..., 3] == 65535

    @lru_cache(maxsize=8)
    def saved(path):
        return picture(path, 4)

    try:
        cv2.setNumThreads(1)
        with np.load(archive_path, allow_pickle=False) as archive:
            for layer in scene['layers']:
                for index, path in enumerate(state_paths(layers, layer)):
                    key = layer['layer'], index
                    row, old = provenance[key], prior_rows[key]
                    state = saved(path)
                    alpha = state[..., 3] > 0
                    home, (x, y) = row['home'], row['crop_origin']
                    height, width = alpha.shape
                    original = picture(originals[home], 3)
                    require(np.array_equal(state[..., :3], original[y:y+height, x:x+width]), 'source RGB changed')
                    prior = expand_mask(archive[old['masks']['accepted']], old['shape'])
                    members = [p for p in layer['placements'] if p['state'] == index]
                    unique = np.ones(alpha.shape, bool)
                    for member in members:
                        others = ((saved(other)[..., 3] > 0, ox, oy)
                                  for other, ox, oy in placements[member['frame']] if other != path)
                        unique &= without_other_owners(alpha.shape, (member['x'], member['y']), others)
                    _, regions, ink = reconstruct.flat_regions(original)
                    exterior = exterior_flat_regions(regions, alpha, (x, y))
                    complete = complete_ridge if method == 'ridge' else complete_ink
                    proposed, counts = complete(state[..., :3], alpha, prior,
                        ink[y:y+height, x:x+width], exterior, unique)
                    sx, sy = scene['plate']['at'][home]
                    background, known = sample_observed(observed_rgb, observed_known, alpha.shape, (x+sx, y+sy))
                    proposed, counts['observed_background_veto_pixels'] = veto_observed_background(
                        state[..., :3], prior, proposed, background, known)
                    offsets = {p['frame']: phases[*key, p['frame']] for p in members}
                    checks = component_phase_check(state[..., :3], proposed & ~prior, members, offsets,
                        lambda frame: original if frame == home else picture(originals[frame], 3))
                    accepted = retain_passing(prior, proposed, checks)
                    prefix = f'layer_{key[0]}_state_{index}'
                    names = {name: prefix+'_'+name for name in ('prior', 'proposed', 'accepted')}
                    for name, values in (('prior', prior), ('proposed', proposed), ('accepted', accepted)):
                        masks[names[name]] = np.packbits(values, axis=-1)
                    result = dict(layer=key[0], state=index, home=home, origin=[x, y], shape=[height, width],
                        prior_pixels=int(prior.sum()), proposed_pixels=int(proposed.sum()),
                        accepted_pixels=int(accepted.sum()), new_proposed_pixels=int((proposed & ~prior).sum()),
                        new_accepted_pixels=int((accepted & ~prior).sum()),
                        new_rejected_pixels=int((proposed & ~accepted).sum()), masks=names, components=checks,
                        contour=counts)
                    rows.append(result)
                    print(json.dumps({name: result[name] for name in ('layer', 'state', 'new_proposed_pixels',
                                                                     'new_accepted_pixels', 'new_rejected_pixels')}), flush=True)
    finally:
        saved.cache_clear()
        cv2.setNumThreads(threads)
    verify(bindings)
    np.savez_compressed(files['source-contour-completion.npz'], **masks)
    totals = {name: sum(row[name] for row in rows) for name in ('prior_pixels', 'proposed_pixels',
        'accepted_pixels', 'new_proposed_pixels', 'new_accepted_pixels', 'new_rejected_pixels')}
    result = dict(status='complete_unpromoted_source_contour_completion', states=rows, totals=totals,
        input_bindings=bindings, output_bindings={str(files['source-contour-completion.npz']):
                                                digest(files['source-contour-completion.npz'])},
        scope=dict(current_changed=False, source_rgb_changed=False, plate_changed=False, phase_refit=False,
            manual_inference_regions=False, prior_fringe_preserved=True, original_band_radius=3.01,
            method=method, graphcut_iterations=5 if method == 'grabcut' else None,
            outward_ray_pixels=6 if method == 'ridge' else None,
            terminal_exterior_flat_samples=2 if method == 'ridge' else None,
            terminal_exterior_population=3 if method == 'ridge' else None,
            observed_background_agreement_veto_codes=12,
            analysis_blurred=False, exact_background_required=False,
            source_identity_max_codes=30, physical_matte=False, promoted=False,
            limitation='Local ink/color/shape priors can retain background strokes attached to contaminated seeds. '
                       'Source correspondence and recomposition are not ownership proof.'))
    files['source-contour-completion.json'].write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shot', type=Path, default=Path(__file__).resolve().parents[1]/'work/shots/market-pan')
    parser.add_argument('--method', choices=('ridge', 'grabcut'), default='ridge')
    args = parser.parse_args()
    run(args.shot, method=args.method)
