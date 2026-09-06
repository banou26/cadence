"""Compare observed light models with literal image-warp WORLD motion.

All compared errors use the same observed support. A reliable WORLD alternative
can veto a proposed light correction; it never supplies new RGB or certifies an
unknown region as background.
"""
import cv2
import numpy as np

from cadence.camera import CameraPath
from cadence.layers import warp_image, warp_validity
from probes.probe_additive_plate import additive_fit, smooth_fit_inputs


def world_component_evidence(images_pair, camera_pair, candidate_mask, *,
                             backgrounds_pair, validity_pair):
    """Return same-component WORLD/light comparisons on genuinely common pixels.

Camera matrices map a common world reference into each image. The WORLD model
warps the actual first image, not the estimated plate. All models require the
light fit's complete 9x9 plate neighborhoods and informative plate difference,
plus complete 9x9 image neighborhoods under the WORLD interpolation footprint.
"""
    images = np.asarray(images_pair)
    if images.ndim != 4 or len(images) != 2 or images.shape[-1] != 3:
        raise ValueError('exactly two native color observations are required')
    camera = CameraPath(camera_pair)
    if len(camera) != 2:
        raise ValueError('exactly two camera matrices are required')
    smooth_images, smooth_backgrounds, common = smooth_fit_inputs(
        images, backgrounds_pair, validity_pair, candidate_mask)
    if not np.isfinite(smooth_images).all() or not np.isfinite(smooth_backgrounds).all():
        raise ValueError('observations and backgrounds must be finite')
    mask = np.asarray(candidate_mask)
    full = cv2.erode(np.ones(mask.shape, np.uint8), np.ones((9, 9), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    transform = camera.matrices[1] @ np.linalg.inv(camera.matrices[0])
    warped_valid = warp_validity(np.ones(mask.shape, bool), transform)
    world_valid = cv2.erode(warped_valid.astype(np.uint8), np.ones((9, 9), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    common &= full & world_valid
    # Smooth in the observation's coordinates; scale changes do not commute
    # with a fixed-pixel Gaussian in the reference coordinates.
    world_prediction = cv2.GaussianBlur(warp_image(images[0], transform), (9, 9), 1)
    world_error = np.mean(np.abs(smooth_images[1] - world_prediction), axis=2)
    difference = smooth_backgrounds[1] - smooth_backgrounds[0]
    informative = common & (np.sum(difference * difference, axis=2) > 4)
    informative &= smooth_backgrounds[0].max(axis=2) < 254
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    reports = []
    for label in range(1, count):
        x, y, width, height, area = map(int, stats[label])
        bounds = np.s_[y:y + height, x:x + width]
        component = labels[bounds] == label
        scope = common[bounds] & component
        fit = additive_fit(smooth_images[:, y:y + height, x:x + width],
                           smooth_backgrounds[:, y:y + height, x:x + width], scope)
        identified = informative[bounds] & component
        if int(identified.sum()) != fit['identified_pixels']:
            raise RuntimeError('WORLD and light comparator support differ')
        reports.append(dict(component=label, bounds_xywh=[x, y, width, height], pixels=area,
            valid_pixels=int(scope.sum()), valid_coverage=float(scope.sum() / area),
            identified_pixels=fit['identified_pixels'], informative_coverage=fit['identified_pixels'] / area,
            world_mae=float(world_error[bounds][identified].mean()) if identified.any() else None,
            comparator_fit=fit, comparison_support='identical WORLD/q0/q1/SCREEN observed pixels'))
    return reports


def _validated_pairs(evidence, stats):
    pairs = {}
    expected = set(range(1, len(stats)))
    for pair in evidence:
        indices = pair.get('source_pair')
        if (not isinstance(indices, (list, tuple)) or len(indices) != 2
                or any(not isinstance(i, (int, np.integer)) for i in indices)
                or abs(indices[0] - indices[1]) != 1):
            raise ValueError('evidence must identify distinct adjacent source observations')
        key = tuple(indices)
        if key in pairs:
            raise ValueError('duplicate adjacent observation')
        components = {}
        for row in pair.get('components', []):
            label = row.get('component')
            if label not in expected or label in components:
                raise ValueError('evidence component identity differs from the proposal')
            if (row.get('bounds_xywh') != stats[label, :4].tolist()
                    or row.get('pixels') != int(stats[label, cv2.CC_STAT_AREA])):
                raise ValueError('evidence component geometry differs from the proposal')
            components[label] = row
        if set(components) != expected:
            raise ValueError('evidence must report every proposal component')
        pairs[key] = components
    references = {key[0] for key in pairs}
    if len(references) > 1:
        raise ValueError('all evidence must refer to the same current source')
    return pairs


def apply_world_veto(candidate_mask, codes, light_pair_evidence, world_pair_evidence, *,
                     min_pixels=128, min_coverage=.5, max_world_mae=3.,
                     min_light_gain=1., max_light_ratio=.6):
    """Remove light codes unless they clearly outperform a reliable WORLD model.

The selected light model is compared with WORLD on each pair's common support.
Any informative WORLD tie/better alternative vetoes the entire component. A
WORLD comparison lacking observed support abstains and leaves existing codes
unchanged. Original light evidence binds labels/pairs, not comparator averages.
"""
    mask, codes = np.asarray(candidate_mask), np.asarray(codes)
    if (mask.ndim != 2 or mask.dtype != np.bool_ or codes.shape != mask.shape
            or codes.dtype != np.uint8 or not np.isin(codes, [0, 1, 2]).all()
            or np.any((codes > 0) & ~mask)):
        raise ValueError('boolean proposal and contained uint8 light model codes are required')
    if (not isinstance(min_pixels, (int, np.integer)) or min_pixels < 1
            or not np.isfinite([min_coverage, max_world_mae, min_light_gain, max_light_ratio]).all()
            or not 0 <= min_coverage <= 1 or max_world_mae < 0 or min_light_gain < 0
            or not 0 <= max_light_ratio <= 1):
        raise ValueError('invalid WORLD comparison thresholds')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    light = _validated_pairs(light_pair_evidence, stats)
    world = _validated_pairs(world_pair_evidence, stats)
    if not light or light.keys() != world.keys():
        raise ValueError('light and WORLD evidence must cover the same nonempty adjacent pairs')
    result = codes.copy()
    decisions = []
    for label in range(1, len(stats)):
        selected = np.unique(codes[(labels == label) & (codes > 0)])
        if len(selected) > 1:
            raise ValueError('a connected component cannot mix selected light models')
        row = dict(component=label, bounds_xywh=stats[label, :4].tolist(),
                   pixels=int(stats[label, cv2.CC_STAT_AREA]), world_veto=False, comparisons=[])
        if not len(selected):
            row['reason'] = 'light already abstained'
            decisions.append(row)
            continue
        code = int(selected[0])
        key = 'q1_mae' if code == 1 else 'screen_blend_mae'
        row['selected_model'] = 'additive' if code == 1 else 'screen-blend'
        if not any(component[label].get('accepted') for component in light.values()):
            raise ValueError('selected light component has no accepted pair evidence')
        for pair, components in world.items():
            evidence = components[label]
            fit = evidence.get('comparator_fit', {})
            count = evidence.get('identified_pixels', -1)
            coverage = evidence.get('informative_coverage', -1)
            if (not isinstance(count, (int, np.integer)) or not 0 <= count <= row['pixels']
                    or not np.isfinite(coverage) or abs(coverage - count / row['pixels']) > 1e-12
                    or fit.get('identified_pixels') != count):
                raise ValueError('WORLD comparator support is inconsistent')
            werror, lerror = evidence.get('world_mae'), fit.get(key)
            reliable = count >= min_pixels and coverage >= min_coverage
            if count and (werror is None or lerror is None
                          or not np.isfinite([werror, lerror]).all() or min(werror, lerror) < 0):
                raise ValueError('WORLD comparator errors must be finite and nonnegative')
            reliable = reliable and werror is not None and werror <= max_world_mae
            clearly_better = (reliable and werror - lerror >= min_light_gain
                              and lerror / max(werror, 1e-8) <= max_light_ratio)
            veto = reliable and not clearly_better
            row['comparisons'].append(dict(source_pair=list(pair), identified_pixels=count,
                informative_coverage=coverage, world_mae=werror, light_mae=lerror,
                reliable_world=bool(reliable), light_clearly_better=bool(clearly_better), veto=bool(veto)))
            row['world_veto'] |= bool(veto)
        if row['world_veto']:
            result[labels == label] = 0
            row['reason'] = 'light does not clearly beat an observed WORLD alternative'
        else:
            row['reason'] = 'no reliable WORLD alternative contradicts selected light'
        decisions.append(row)
    return result, decisions
