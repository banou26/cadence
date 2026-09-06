"""Conservative same-object pair measurements; no ownership carry or integration."""

import cv2
import numpy as np

from cadence.layers import warp_validity


def _noise_level(gray, core):
    detail = gray - cv2.GaussianBlur(gray, (0, 0), 2)
    values = detail[core]
    return float(1.4826 * np.median(np.abs(values - np.median(values)))) if len(values) else 0.0


def _gradient(gray):
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return np.hypot(dx, dy)


def _residual_statistics(error, scope, fit_limit):
    values = error[scope]
    return dict(pixels=int(values.size), mae=float(values.mean()),
                p90=float(np.percentile(values, 90)),
                fit_fraction=float((values <= fit_limit).mean()))


def _spatial_decision(report, errors, common, target_core, textured, fit_limit, margin):
    yy, xx = np.where(target_core)
    x_edges = np.linspace(xx.min(), xx.max() + 1, 5, dtype=int)
    y_edges = np.linspace(yy.min(), yy.max() + 1, 5, dtype=int)
    textured_tiles, supported_area = 0, 0
    votes = dict(screen=0, world=0)
    vote_pixels = dict(screen=0, world=0)
    for y0, y1 in zip(y_edges[:-1], y_edges[1:]):
        for x0, x1 in zip(x_edges[:-1], x_edges[1:]):
            core, texture = common[y0:y1, x0:x1], textured[y0:y1, x0:x1]
            area, count = int(core.sum()), int(texture.sum())
            if area < 8 or count < max(6, .03 * area):
                continue
            textured_tiles += 1
            supported_area += area
            means = {name: float(error[y0:y1, x0:x1][texture].mean()) for name, error in errors.items()}
            winner = min(means, key=means.get)
            loser = 'world' if winner == 'screen' else 'screen'
            decisive = (means[winner] <= fit_limit and means[loser] >= means[winner] + margin
                        and means[loser] >= 2.5 * means[winner])
            if decisive:
                votes[winner] += 1
                vote_pixels[winner] += count
            report['tiles'].append(dict(bounds=[int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
                                         interior_pixels=area, textured_pixels=count, residual_mae=means,
                                         hold_space=winner if decisive else 'unknown'))
    coverage = supported_area / report['common_pixels']
    report.update(textured_tiles=textured_tiles, spatial_coverage=coverage,
                  decisive_tiles=votes, decisive_texture_pixels=vote_pixels)
    if textured_tiles < 4 or coverage < .35:
        report['reason'] = 'insufficient_spatial_support'
        return report
    if all(votes[name] >= 2 or vote_pixels[name] >= .05 * report['textured_pixels'] for name in votes):
        report['reason'] = 'mixed_local_motion'
        return report
    winner = min(report['models'], key=lambda name: report['models'][name]['mae'])
    loser = 'world' if winner == 'screen' else 'screen'
    best, other = report['models'][winner], report['models'][loser]
    if best['mae'] > fit_limit or best['p90'] > 2.5 * fit_limit or best['fit_fraction'] < .75:
        report['reason'] = 'neither_model_fits'
    elif other['mae'] < best['mae'] + margin or other['mae'] < 2.5 * best['mae']:
        report['reason'] = 'indistinguishable_models'
    elif votes[winner] < 3 or vote_pixels[winner] < .5 * report['textured_pixels']:
        report['reason'] = 'insufficient_agreement'
    else:
        report.update(hold_space=winner, reason='consistent_pair')
    return report


def measure_object_pair(first, second, mask_first, mask_second, source_to_target, *,
                        max_width=640, interior_radius=3, minimum_pixels=64,
                        max_fit_error=3.0):
    """Return screen/world/unknown and diagnostics for an observed object pair.

    Images are finite BGR arrays on 0..255; boolean masks identify the same
    opaque object in matching geometry. The finite 3x3 affine matrix maps first
    coordinates to second-camera coordinates. Other object transforms are not
    fitted. No hidden images, rendered outputs, or semantic labels are used.

    Identity and camera models use the SAME target pixels: eroded second and
    first masks, plus the first mask's valid cubic footprint under camera motion.
    Low-pass color residuals must fit absolutely, discriminate between models,
    and agree across textured parts of a 4x4 object grid. Detail must have both
    gradient and curvature; smooth grain alone is insufficient. A conservative
    detail/noise scale raises thresholds and may also include drawing texture.
    Blank, mixed, ambiguous, and redrawn pairs abstain.
    Thresholds are heuristic, not calibrated certificates. Unknown never means
    world, and no later decision is carried through a redraw.
    """
    first, second = np.asarray(first), np.asarray(second)
    masks = (np.asarray(mask_first), np.asarray(mask_second))
    matrix = np.asarray(source_to_target, np.float64)
    if (first.ndim != 3 or first.shape[-1] != 3 or first.shape != second.shape
            or min(first.shape[:2]) < 8):
        raise ValueError('pair images must share nonempty (H,W,3) geometry')
    if any(mask.dtype != np.bool_ or mask.shape != first.shape[:2] for mask in masks):
        raise ValueError('object masks must be boolean and match image geometry')
    if (not np.isfinite(first).all() or not np.isfinite(second).all()
            or min(first.min(), second.min()) < 0 or max(first.max(), second.max()) > 255):
        raise ValueError('pair images must contain finite BGR levels on 0..255')
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[2], [0, 0, 1], atol=1e-10)
            or abs(np.linalg.det(matrix[:2, :2])) < 1e-8):
        raise ValueError('source_to_target must be a finite nonsingular 3x3 affine matrix')
    if (not isinstance(max_width, int) or max_width < 32
            or not isinstance(interior_radius, int) or interior_radius < 1
            or not isinstance(minimum_pixels, int) or minimum_pixels < 8
            or not np.isfinite(max_fit_error) or max_fit_error <= 0):
        raise ValueError('invalid pair measurement configuration')
    height, width = first.shape[:2]
    scale = min(1.0, max_width / width)
    size = (round(width * scale), max(8, round(height * scale)))
    images = [cv2.resize(frame.astype(np.float32), size, interpolation=cv2.INTER_AREA)
              for frame in (first, second)]
    masks = [cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) >= .999
             for mask in masks]
    sx, sy = size[0] / width, size[1] / height
    scaling = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    transform = scaling @ matrix @ np.linalg.inv(scaling)
    kernel = np.ones((2 * interior_radius + 1,) * 2, np.uint8)
    cores = [cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                       borderValue=0).astype(bool) for mask in masks]
    common = cores[1] & cores[0] & warp_validity(cores[0], transform)
    target_pixels, common_pixels = int(cores[1].sum()), int(common.sum())
    report = dict(hold_space='unknown', reason='insufficient_common_interior',
                  analysis_size=list(size), target_interior_pixels=target_pixels,
                  common_pixels=common_pixels, common_fraction=common_pixels / max(target_pixels, 1),
                  thresholds={}, models={}, tiles=[])
    if common_pixels < minimum_pixels or report['common_fraction'] < .45:
        return report
    gray = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in images]
    noise = max(_noise_level(frame, core) for frame, core in zip(gray, cores))
    smooth = [cv2.GaussianBlur(frame, (0, 0), 1) for frame in images]
    target_gray = cv2.cvtColor(smooth[1], cv2.COLOR_BGR2GRAY)
    curvature = np.abs(target_gray - cv2.GaussianBlur(target_gray, (0, 0), 1))
    textured = common & (_gradient(target_gray) >= max(2, 2.5 * noise))
    textured &= curvature >= max(1, .2 * noise)
    textured_pixels = int(textured.sum())
    fit_limit, margin = max_fit_error + min(4, .5 * noise), max(2, .5 * noise)
    report.update(noise_sigma=noise, noise_scale_interpretation='conservative detail/noise proxy, not calibrated grain sigma',
                  textured_pixels=textured_pixels,
                  textured_fraction=textured_pixels / common_pixels,
                  thresholds=dict(fit_mae=fit_limit, fit_p90=2.5 * fit_limit,
                                  texture_gradient=max(2, 2.5 * noise),
                                  texture_curvature=max(1, .2 * noise),
                                  winning_margin=margin, winning_ratio=2.5,
                                  minimum_spatial_coverage=.35))
    if textured_pixels < minimum_pixels or textured_pixels / common_pixels < .015:
        report['reason'] = 'insufficient_texture'
        return report
    aligned = cv2.warpAffine(smooth[0], transform[:2], size, flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT)
    errors = dict(screen=np.abs(smooth[1] - smooth[0]).mean(axis=2),
                  world=np.abs(smooth[1] - aligned).mean(axis=2))
    report['models'] = {name: dict(**_residual_statistics(error, textured, fit_limit),
                                 interior_mae=float(error[common].mean()))
                        for name, error in errors.items()}
    return _spatial_decision(report, errors, common, cores[1], textured, fit_limit, margin)
