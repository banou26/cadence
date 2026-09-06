"""Post-fit native matte failure classification; no fitting or source selection.

Truth chooses diagnostic failure coordinates and labels errors only. All local
conditioning and color-cohort measurements use the unchanged training partition.
The color-cohort statistics are descriptive hypotheses, not recovered support.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_drawing import _observation_hash


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantiles(values):
    values = np.asarray(values)
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'),
                    np.quantile(values, [0, .1, .5, .9, 1]).tolist())) if values.size else None


def masks(alpha):
    return dict(transparent=alpha == 0, fractional=(alpha > 0) & (alpha < 1), opaque=alpha == 1)


def overlap(matrix, local_shape, screen_shape):
    x, y = matrix[:2, 2].astype(int)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(screen_shape[1], x + local_shape[1]), min(screen_shape[0], y + local_shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0 - y:y1 - y, x0 - x:x1 - x]


def rgb8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def patch(array, x, y, radius):
    size = 2 * radius + 1
    result = np.zeros((size, size, *array.shape[2:]), array.dtype)
    x0, y0 = max(0, x - radius), max(0, y - radius)
    x1, y1 = min(array.shape[1], x + radius + 1), min(array.shape[0], y + radius + 1)
    if x1 > x0 and y1 > y0:
        result[y0 - y + radius:y1 - y + radius, x0 - x + radius:x1 - x + radius] = array[y0:y1, x0:x1]
    return result


def point_report(point, drawing, truth_alpha, truth_p, precision, out):
    radius = 8
    images, backgrounds, visible = (np.asarray(point.pop(name)) for name in ('images', 'backgrounds', 'visible'))
    count = visible.sum(axis=0)
    denominator = np.maximum(count, 1)[..., None]
    mean_i = (images * visible[..., None]).sum(axis=0) / denominator
    mean_b = (backgrounds * visible[..., None]).sum(axis=0) / denominator
    std_i = np.sqrt(((images - mean_i) ** 2 * visible[..., None]).sum(axis=0) / denominator)
    std_b = np.sqrt(((backgrounds - mean_b) ** 2 * visible[..., None]).sum(axis=0) / denominator)
    center_visible = visible[:, radius, radius]
    i, b = images[center_visible, radius, radius], backgrounds[center_visible, radius, radius]
    x, y = point['x'], point['y']
    alpha, p = float(drawing['alpha'][y, x]), drawing['premultiplied'][y, x].astype(float)
    reference_alpha, reference_p = float(truth_alpha[y, x]), truth_p[y, x].astype(float)
    fitted = p + (1 - alpha) * b
    reference = reference_p + (1 - reference_alpha) * b
    chroma = i - b - (i - b).mean(axis=1, keepdims=True)
    centered_b = b - b.mean(axis=0)
    covariance_b = centered_b.T @ centered_b / len(b)
    def sse(residual):
        return float(np.einsum('ni,ij,nj->', residual, precision, residual))
    cohort = ((count >= 4) & (np.abs(mean_i - mean_i[radius, radius]).max(axis=2) <= 3.)
              & (std_i.max(axis=2) <= 3.))
    nearby_alpha = patch(drawing['alpha'], x, y, radius)
    nearby_p = patch(drawing['premultiplied'], x, y, radius)
    nearby_f = np.divide(nearby_p, nearby_alpha[..., None], out=np.zeros_like(nearby_p),
                         where=nearby_alpha[..., None] > 0)
    known = patch(drawing['supported'], x, y, radius)
    cohort &= known
    color_known = cohort & (nearby_alpha > 0)
    np.savez_compressed(out / f"point-{point['drawing_id']}-{x}-{y}.npz", images=images,
        backgrounds=backgrounds, visible=visible, source_ids=point['source_ids'], local_xy=[x, y],
        cohort=cohort, estimated_alpha=nearby_alpha, estimated_p=nearby_p)
    point.update(training_count=int(center_visible.sum()),
        center_source_ids=np.asarray(point['source_ids'])[center_visible].tolist(),
        training_i=i.tolist(), training_b=b.tolist(), training_i_std=i.std(axis=0).tolist(),
        background_span=np.ptp(b, axis=0).tolist(), background_covariance=covariance_b.tolist(),
        background_eigenvalues=np.linalg.eigvalsh(covariance_b).tolist(),
        chromatic_residual_max=float(np.abs(chroma).max()),
        weighted_background_centered_energy=float(np.trace(precision @ covariance_b) * len(b)),
        fitted_alpha=alpha, fitted_p=p.tolist(), truth_alpha=reference_alpha, truth_p=reference_p.tolist(),
        weighted_sse=dict(frozen_fit=sse(i - fitted), transparent=sse(i - b),
                          opaque_mean_color=sse(i - i.mean(axis=0)), evaluation_truth=sse(i - reference)),
        neighboring_training_color_cohort=dict(pixels=int(cohort.sum()),
            rule='count>=4; mean observed BGR within3 of center; temporal per-channel std<=3; not opaque evidence',
            fitted_alpha=quantiles(nearby_alpha[cohort]),
            fitted_foreground_color_channel_span=np.ptp(nearby_f[color_known], axis=0).tolist() if color_known.any() else None,
            background_std=quantiles(std_b[cohort].max(axis=1)),
            source_color_std=quantiles(std_i[cohort].max(axis=1)),
            limitation='Background-matching or translucent art can also satisfy this descriptive cohort.'))
    return point


def run(native, out, small):
    out.mkdir(parents=True, exist_ok=False)
    (out / 'producer.py').write_bytes(Path(__file__).read_bytes())
    prior = json.loads((native / 'report.json').read_text())
    frozen = json.loads((native / 'training-frozen.json').read_text())
    bound = json.loads((native.parent / 'report.json').read_text())['code_sha256']
    for name in ('eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
                 'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py'):
        if digest(ROOT / name) != bound[name]:
            raise ValueError(f'fixture producer changed: {name}')
    case = make_hd_entry_case(noise_sigma=prior['noise_sigma'])
    drawings = {identity: dict(np.load(native / f'drawing-{identity}.npz')) for identity in case.drawing_ids}
    reports, points, accumulators = {}, [], {}
    for identity, drawing in drawings.items():
        path = native / f'drawing-{identity}.npz'
        if digest(path) != prior['fitted_files'][identity]['sha256']:
            raise ValueError('archived drawing changed')
        alpha = case.truth.alpha[identity]
        error = np.abs(drawing['alpha'] - alpha)
        reports[identity] = {}
        for name, mask in masks(alpha).items():
            selected = mask & drawing['supported']
            y, x = np.unravel_index(np.argmax(np.where(selected, error, -1)), case.local_shape)
            points.append(dict(drawing_id=identity, category=name, x=int(x), y=int(y),
                               images=[], backgrounds=[], visible=[], source_ids=[]))
            reports[identity][name] = dict(pixels=int(mask.sum()), supported=int(selected.sum()),
                unknown=int((mask & ~drawing['supported']).sum()), alpha_error=quantiles(error[selected]),
                alpha_error_over_point01=int((selected & (error > .01)).sum()),
                alpha_error_over_point1=int((selected & (error > .1)).sum()))
        h, w = case.local_shape
        accumulators[identity] = dict(n=np.zeros((h, w)), bi=np.zeros((h, w, 3)),
            ii=np.zeros((h, w, 3)), b2=np.zeros((h, w)), i2=np.zeros((h, w, 3)),
            bwb=np.zeros((h, w)), bgray2=np.zeros((h, w)))
        bg = np.full((h, w, 3), [35., 40., 45.])
        reference = case.truth.premultiplied[identity] + (1 - alpha[..., None]) * bg
        prediction = drawing['premultiplied'] + (1 - drawing['alpha'][..., None]) * bg
        displayed = rgb8(prediction)
        displayed[~drawing['supported']] = [25, 25, 255]
        cv2.imwrite(str(out / f'canonical-{identity}.png'), np.concatenate((rgb8(reference), displayed), axis=1))
    worst = prior['worst']
    motion = prior['motion'][worst['output_index']]
    local_x, local_y = np.array([worst['x'], worst['y']]) - np.asarray(motion['translation'], int)
    points.append(dict(drawing_id=motion['drawing_id'], category='worst_native_output',
        x=int(local_x), y=int(local_y), images=[], backgrounds=[], visible=[], source_ids=[]))
    precision = {identity: np.asarray(frozen['drawings'][identity]['covariance_metric']['precision'])
                 for identity in case.drawing_ids}
    verified = []
    for source_id in case.training_source_ids:
        observation = case.source_observation(source_id)
        if _observation_hash(observation) != frozen['training_sha256'][str(source_id)]:
            raise ValueError('training source fingerprint mismatch')
        verified.append(source_id)
        identity = observation.drawing_id
        dx, dy = observation.local_to_screen[:2, 2].astype(int)
        for point in points:
            if point['drawing_id'] == identity:
                x, y = point['x'] + dx, point['y'] + dy
                for name, array in (('images', observation.image), ('backgrounds', observation.background),
                                    ('visible', observation.unoccluded)):
                    point[name].append(patch(array, x, y, 8))
                point['source_ids'].append(source_id)
        slices = overlap(observation.local_to_screen, case.local_shape, case.screen_shape)
        if slices is None:
            continue
        screen, local = slices
        visible = observation.unoccluded[screen]
        b, i = observation.background[screen].astype(float), observation.image[screen].astype(float)
        data = accumulators[identity]
        data['n'][local] += visible
        data['bi'][local] += b * visible[..., None]
        data['ii'][local] += i * visible[..., None]
        data['b2'][local] += np.sum(b * b, axis=2) * visible
        data['i2'][local] += i * i * visible[..., None]
        data['bwb'][local] += np.einsum('...i,ij,...j->...', b, precision[identity], b) * visible
        data['bgray2'][local] += b.sum(axis=2) ** 2 / 3 * visible
    for identity, data in accumulators.items():
        n = np.maximum(data['n'], 1)
        b_energy = np.maximum(data['b2'] - np.sum(data['bi'] ** 2, axis=2) / n, 0)
        gray_energy = np.maximum(data['bgray2'] - data['bi'].sum(axis=2) ** 2 / (3 * n), 0)
        weighted_energy = np.maximum(data['bwb'] - np.einsum('...i,ij,...j->...',
            data['bi'], precision[identity], data['bi']) / n, 0)
        metrics = dict(views=data['n'], background_channel_rms=np.sqrt(b_energy / (3 * n)),
            background_chromatic_rms=np.sqrt(np.maximum(b_energy - gray_energy, 0) / (3 * n)),
            weighted_background_energy=weighted_energy,
            observed_max_channel_std=np.sqrt(np.maximum(data['i2'] - data['ii'] ** 2 / n[..., None], 0)
                                             / n[..., None]).max(axis=2))
        np.savez_compressed(out / f'conditioning-{identity}.npz', **metrics)
        drawing = drawings[identity]
        alpha = case.truth.alpha[identity]
        error = np.abs(drawing['alpha'] - alpha)
        for name, region in masks(alpha).items():
            for subset, selection in (('all_supported', region & drawing['supported']),
                                      ('alpha_error_over_point1', region & drawing['supported'] & (error > .1))):
                reports[identity][name][subset + '_conditioning'] = {
                    key: quantiles(value[selection]) for key, value in metrics.items()}
    points = [point_report(point, drawings[point['drawing_id']], case.truth.alpha[point['drawing_id']],
        case.truth.premultiplied[point['drawing_id']], precision[point['drawing_id']], out) for point in points]
    context = case.truth.layers_at(worst['output_index'] / 60)
    drawing = drawings[context.drawing_id]
    target = context.background.copy()
    screen, local = overlap(context.local_to_screen, case.local_shape, case.screen_shape)
    target[screen] = drawing['premultiplied'][local] + (1 - drawing['alpha'][local][..., None]) * target[screen]
    predicted = context.occluder_premultiplied + (1 - context.occluder_alpha[..., None]) * target
    reference = case.truth.render(worst['output_index'] / 60)
    error = np.abs(predicted - reference).max(axis=2)
    frame_classes = {}
    for name, region in masks(context.target_alpha).items():
        region &= context.occluder_alpha < 1
        frame_classes[name] = dict(pixels=int(region.sum()), pixels_over4=int((region & (error > 4)).sum()),
                                   maximum=float(error[region].max()) if region.any() else None)
    cv2.imwrite(str(out / 'worst-reference.png'), rgb8(reference))
    cv2.imwrite(str(out / 'worst-result.png'), rgb8(predicted))
    rgb_error = np.repeat(error[..., None], 3, axis=2) * 8
    cv2.imwrite(str(out / 'worst-crop.png'), np.concatenate([
        rgb8(patch(array, worst['x'], worst['y'], 72)) for array in (reference, predicted, rgb_error)], axis=1))
    small_reports = {}
    for path in sorted(small.glob('*/report.json')):
        record = json.loads(path.read_text())
        small_reports[path.parent.name] = dict(report_sha256=digest(path),
            heldout=record['partitions']['heldout']['summary']['clean_reference']['screen_unoccluded'],
            novel=record['novel_backgrounds']['summary']['all'],
            regions={name: record['canonical'][name] for name in
                     ('similar_color', 'isolated_partial', 'translucent_flat', 'translucent_texture', 'thin_partial_line')})
    report = dict(scope='evaluation-only frozen-fit diagnosis; no fitting or acceptance changes',
        native=str(native), native_report_sha256=digest(native / 'report.json'),
        drawing_sha256={identity: digest(native / f'drawing-{identity}.npz') for identity in drawings},
        verified_training_source_ids=verified, heldout_used_for_training_statistics=False,
        canonical=reports, diagnostic_points=points, worst_frame=worst, worst_frame_classes=frame_classes,
        small_frozen_controls=small_reports,
        limitations=['Truth labels and failure locations are evaluation-only, not support inference.',
            'Counts and background variation are descriptive, not independent-sample uncertainty bounds.',
            'Neighbor observed-color cohorts do not prove opacity or authorize pixel deletion.',
            'Canonical PNGs use an evaluation-only dark backdrop to expose latent ambiguity; red is unknown.',
            'No fitted parameters, masks, drawing timing, or original archives are changed.'])
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(out=str(out), worst=worst, classes=frame_classes)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=ROOT / 'work/decomposition-v7/entry-covariance-review/grain')
    parser.add_argument('--small', type=Path, default=ROOT / 'work/decomposition-v7/color-line-noise-ridge-correlation')
    parser.add_argument('--out', type=Path, default=ROOT / 'work/decomposition-v8/failure-audit')
    args = parser.parse_args()
    run(args.native, args.out, args.small)
