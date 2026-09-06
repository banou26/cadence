"""Fixed-pixel GLS identifiability audit, not a new recovery treatment.

Locations are selected from already-published oracle worst-pixel reports. Only
original RGB, supplied context/geometry and frozen training calibration enter
the candidate profiles. Target RGBA is read after source profiles are frozen.
Noise-energy comparisons are deterministic scales, not confidence intervals.
"""
from itertools import product
from fractions import Fraction
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import lsq_linear, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.hd_entry_fixture import make_hd_entry_case
from probes.probe_hd_drawing import _observation_hash, _rgb8, sample_track

FIXED_CASES = ((84, 251, 240), (73, 280, 228))
ALPHAS = (0., .25, .5, .75, 1.)
PRODUCERS = ('probes/probe_v8_pixel_identifiability.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
    'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
    'probes/probe_hd_drawing.py', 'cadence/covariance_integer_drawing.py')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _inputs(image, background, precision, alpha):
    image, background, precision = (np.asarray(value, np.float64)
                                     for value in (image, background, precision))
    if (image.ndim != 2 or image.shape[1] != 3 or not len(image)
            or background.shape != image.shape or precision.shape != (3, 3)
            or not all(np.isfinite(value).all() for value in (image, background, precision))
            or not np.isfinite(alpha) or not 0 <= alpha <= 1
            or not np.allclose(precision, precision.T, atol=1e-12, rtol=0)):
        raise ValueError('finite nonempty Nx3 RGB/background, symmetric SPD metric and alpha in [0,1] required')
    np.linalg.cholesky(precision)
    return image, background, precision


def fixed_alpha_profile(image, background, precision, alpha):
    """Exact three-channel physical GLS projection; code-value units throughout."""
    image, background, precision = _inputs(image, background, precision, alpha)
    upper = 255 * alpha
    targets = image - (1 - alpha) * background
    mean = targets.mean(axis=0)
    best = None
    for pattern in product((0, 1, 2), repeat=3):
        free = np.flatnonzero(np.asarray(pattern) == 1)
        bound = np.flatnonzero(np.asarray(pattern) != 1)
        p = upper * (np.asarray(pattern) == 2).astype(np.float64)
        if len(free):
            p[free] = mean[free]
            if len(bound):
                p[free] -= np.linalg.solve(precision[np.ix_(free, free)],
                    precision[np.ix_(free, bound)] @ (p[bound] - mean[bound]))
        if np.any(p < -1e-9) or np.any(p > upper + 1e-9):
            continue
        p = np.clip(p, 0, upper)
        residual = p - targets
        sse = float(np.einsum('ni,ij,nj->', residual, precision, residual))
        if best is None or sse < best['weighted_sse_code_squared']:
            best = dict(alpha=float(alpha), premultiplied_bgr=p.tolist(),
                weighted_sse_code_squared=sse, weighted_sse_normalized=sse / 255**2,
                unweighted_sse_code_squared=float(np.square(residual).sum()),
                residual_maximum_code=float(np.abs(residual).max()),
                physical_face=list(pattern))
    if best is None:
        raise RuntimeError('no feasible color face')
    return best


def scipy_profile(image, background, precision, alpha):
    """Independent stacked whitened box least squares, no face enumeration."""
    image, background, precision = _inputs(image, background, precision, alpha)
    if alpha == 0:
        return np.zeros(3), True
    root = np.linalg.cholesky(precision).T
    design = np.tile(root, (len(image), 1))
    target = ((image - (1-alpha)*background) / 255 @ root.T).ravel()
    result = lsq_linear(design, target, bounds=(0, alpha), method='bvls', tol=1e-13,
                        max_iter=1000)
    return result.x * 255, bool(result.success)


def background_evidence(background, query):
    """Distance from supplied query color to observed colors and their hull."""
    background, query = np.asarray(background, np.float64), np.asarray(query, np.float64)
    if background.ndim != 2 or background.shape[1] != 3 or not len(background):
        raise ValueError('nonempty Nx3 background evidence required')
    colors = np.unique(background, axis=0)
    n = len(colors)
    normalized, target = colors / 255, query / 255
    result = minimize(lambda w: np.square(w @ normalized - target).sum(),
        np.full(n, 1/n), jac=lambda w: 2 * normalized @ (w @ normalized - target),
        bounds=[(0., 1.)] * n, constraints=[dict(type='eq', fun=lambda w: w.sum()-1,
        jac=lambda w: np.ones(n))], method='SLSQP', options=dict(ftol=1e-14, maxiter=1000))
    if not result.success:
        raise RuntimeError('background color hull projection failed')
    centered = background-background.mean(axis=0)
    chroma = centered-centered.mean(axis=1, keepdims=True)
    return dict(count=len(background), unique_bgr=colors.tolist(),
        minimum_bgr=background.min(axis=0).tolist(), maximum_bgr=background.max(axis=0).tolist(),
        span_bgr=np.ptp(background, axis=0).tolist(), query_bgr=query.tolist(),
        query_outside_channel_range=bool(np.any((query < background.min(axis=0)-1e-8)
                                                | (query > background.max(axis=0)+1e-8))),
        nearest_observed_color_l2=float(np.linalg.norm(background-query, axis=1).min()),
        convex_hull_distance_l2=float(np.linalg.norm(result.x @ colors-query)),
        centered_background_singular_values=np.linalg.svd(centered, compute_uv=False).tolist(),
        maximum_centered_chroma_norm=float(np.linalg.norm(chroma, axis=1).max()))


def profile_set(rows, query_background, precision, covariance):
    image = np.asarray([row['image_bgr'] for row in rows])
    background = np.asarray([row['background_bgr'] for row in rows])
    energy = float(len(rows)*np.trace(precision @ covariance))
    profiles = []
    for alpha in ALPHAS:
        profile = fixed_alpha_profile(image, background, precision, alpha)
        independent, success = scipy_profile(image, background, precision, alpha)
        difference = float(np.abs(independent-np.asarray(profile['premultiplied_bgr'])).max())
        if not success or difference > 1e-5:
            raise RuntimeError(f'independent box solver mismatch: {difference}')
        profile.update(independent_solver_success=success, independent_maximum_color_difference=difference,
            query_bgr=(np.asarray(profile['premultiplied_bgr'])+(1-alpha)*query_background).tolist(),
            sse_over_calibrated_noise_energy=profile['weighted_sse_code_squared']/energy,
            within_absolute_noise_energy=bool(profile['weighted_sse_code_squared'] <= energy))
        profiles.append(profile)
    minimum = min(p['weighted_sse_code_squared'] for p in profiles)
    for profile in profiles:
        excess = profile['weighted_sse_code_squared']-minimum
        profile.update(excess_over_five_profile_minimum=excess,
                       excess_over_noise_energy=excess/energy,
                       within_one_noise_energy_of_five_profile_minimum=bool(excess <= energy))
    def divergence(key):
        accepted = [p for p in profiles if p[key]]
        maximum = max((float(np.max(np.abs(np.asarray(a['query_bgr'])-b['query_bgr'])))
                       for a in accepted for b in accepted), default=0.)
        return dict(alphas=[p['alpha'] for p in accepted], maximum_query_channel_divergence=maximum,
                    diverge_by_at_least_100_codes=bool(maximum >= 100))
    return dict(source_ids=[row['source_id'] for row in rows], background=background_evidence(background, query_background),
        calibrated_noise_energy_code_squared=energy, calibrated_noise_energy_normalized=energy/255**2,
        profiles=profiles, absolute_budget=divergence('within_absolute_noise_energy'),
        excess_budget=divergence('within_one_noise_energy_of_five_profile_minimum'))


def run(out, archive):
    out.mkdir(parents=True)
    metadata = json.loads((archive/'report.json').read_text())
    frozen_path = archive/metadata['fit_file']
    if digest(frozen_path) != metadata['fit_file_sha256']:
        raise RuntimeError('full-input fit provenance mismatch')
    frozen = json.loads(frozen_path.read_text())
    if frozen['fit_source_ids'] != list(range(49)) or frozen['heldout_source_ids']:
        raise RuntimeError('expected all49-source archive')
    expected = {int(i): value for i, value in frozen['source_sha256'].items()}
    parent = json.loads((archive.parent/'report.json').read_text())
    snapshots = {}
    for name in PRODUCERS:
        content = (ROOT/name).read_bytes()
        value = hashlib.sha256(content).hexdigest()
        if name in parent['code_sha256'] and parent['code_sha256'][name] != value:
            raise RuntimeError(f'input producer differs from full-input archive: {name}')
        path = out/'producers'/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        snapshots[name] = value
    covariance = np.asarray(frozen['calibration']['bgr_covariance'])
    precision = np.asarray(frozen['drawings']['a']['covariance_metric']['precision'])
    if not np.array_equal(precision, np.asarray(frozen['drawings']['b']['covariance_metric']['precision'])):
        raise RuntimeError('expected one shared unchanged precision')
    case = make_hd_entry_case(noise_sigma=metadata['noise_sigma'])
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    cases = []
    for output, x, y in FIXED_CASES:
        track = sample_track(matrices, identities, output, source_rate=case.source_fps)
        tx, ty = track.matrix[:2, 2].astype(int)
        cases.append(dict(output_index=output, source_index=track.source_index, drawing_id=track.drawing_id,
            screen_xy=[x, y], canonical_xy=[int(x-tx), int(y-ty)], observed=[], excluded=[]))
    patch_arrays = {}
    for source_id in case.source_ids:
        observation = case.source_observation(source_id)
        if _observation_hash(observation) != expected[source_id]:
            raise RuntimeError('original source hash differs from full-input fit')
        tx, ty = observation.local_to_screen[:2, 2].astype(int)
        for item in cases:
            cx, cy = item['canonical_xy']
            x, y = int(cx+tx), int(cy+ty)
            record = dict(source_id=source_id, drawing_id=observation.drawing_id, screen_xy=[x, y])
            if not (0 <= x < case.screen_shape[1] and 0 <= y < case.screen_shape[0]):
                item['excluded'].append(dict(**record, reason='offscreen'))
            elif not observation.unoccluded[y, x]:
                item['excluded'].append(dict(**record, reason='front_occluded'))
            else:
                if observation.known_opaque is not None and observation.known_opaque[y, x]:
                    raise RuntimeError('unexpected opacity label')
                if observation.known_transparent is not None and observation.known_transparent[y, x]:
                    raise RuntimeError('unexpected opacity label')
                item['observed'].append(dict(**record, image_bgr=observation.image[y, x].tolist(),
                    background_bgr=observation.background[y, x].tolist()))
                if abs(source_id-item['source_index']) <= 1:
                    key = f"output{item['output_index']}_source{source_id}"
                    patch_arrays[key+'_rgb'] = observation.image[y-8:y+9, max(0, x-8):x+9].copy()
                    patch_arrays[key+'_background'] = observation.background[y-8:y+9, max(0, x-8):x+9].copy()
        if source_id % 12 == 0:
            print(json.dumps(dict(stage='source_pixel_collection', source_id=source_id)), flush=True)
    for item in cases:
        x, y = item['screen_xy']
        query = case.truth.background_at(float(Fraction(item['output_index'], 60)))[y, x].astype(np.float64)
        item['by_drawing'] = {}
        for identity in case.drawing_ids:
            rows = [row for row in item['observed'] if row['drawing_id'] == identity]
            value = profile_set(rows, query, precision, covariance)
            path = archive/frozen['fitted_files'][identity]['path']
            if digest(path) != frozen['fitted_files'][identity]['sha256']:
                raise RuntimeError('archived fit array changed')
            with np.load(path) as arrays:
                cx, cy = item['canonical_xy']
                value['archived_fit'] = dict(alpha=float(arrays['alpha'][cy, cx]),
                    premultiplied_bgr=arrays['premultiplied'][cy, cx].tolist(),
                    supported=bool(arrays['supported'][cy, cx]),
                    observation_count=int(arrays['observation_count'][cy, cx]))
            item['by_drawing'][identity] = value
        item['all_drawing_background_evidence_only'] = background_evidence(
            np.asarray([row['background_bgr'] for row in item['observed']]), query)
        item['pre_truth_classification'] = dict(
            same_art_query_outside_color_range=item['by_drawing'][item['drawing_id']]['background']['query_outside_channel_range'],
            all_art_query_outside_color_range=item['all_drawing_background_evidence_only']['query_outside_channel_range'],
            cross_art_pixel_equivalence='not inferred; background colors are compared, RGB observations are not pooled',
            same_art_absolute_budget=item['by_drawing'][item['drawing_id']]['absolute_budget'],
            same_art_excess_budget=item['by_drawing'][item['drawing_id']]['excess_budget'])
    np.savez_compressed(out/'source-patches.npz', **patch_arrays)
    assumptions = [
        'Fixed locations were selected by previous oracle error reports, not random population samples.',
        'Original RGB and supplied clean background, visibility, identity and integer registration are conditional inputs.',
        'All49 source hashes match the full-input fit; offscreen and occluded observations are explicitly excluded.',
        'The other drawing is diagnosed separately; no unchanged-region assumption or cross-art pooling is made.',
        'N*trace(W*C) is a deterministic marginal noise-energy scale, not statistical confidence or an independent sample count.',
        'No degrees-of-freedom subtraction, temporal whitening or sigma/sqrt(N) claim is made.',
        'Absolute budget is SSE <= energy; excess budget is SSE <= minimum of these five profiles + energy, not exact global minimum.',
        'Color hull extrapolation is not spatial extrapolation: a color can be in the viewport but never observed behind this texel.',
        'No opacity/color truth or query target image is accessed by candidate profiling; source generator necessarily synthesizes RGB internally.',
        'This probe diagnoses ambiguity; no candidate is installed into a fitter or video.']
    source_report = dict(status='source_candidates_frozen', archive=str(archive), archive_report_sha256=digest(archive/'report.json'),
        fit_freeze_sha256=digest(frozen_path), source_sha256=expected,
        source_patch_sha256=digest(out/'source-patches.npz'), producer_sha256=snapshots,
        precision=precision.tolist(), calibration_covariance=covariance.tolist(),
        alpha_grid=list(ALPHAS), assumptions=assumptions, cases=cases)
    freeze_path = out/'source-profiles-frozen.json'
    freeze_path.write_text(json.dumps(source_report, indent=2, allow_nan=False)+'\n')
    freeze_hash = digest(freeze_path)
    # Truth below is evaluation only: all candidate colors and classifications are fixed.
    evaluations = []
    for item in cases:
        identity, (cx, cy), (x, y) = item['drawing_id'], item['canonical_xy'], item['screen_xy']
        context = case.truth.layers_at(float(Fraction(item['output_index'], 60)))
        target = case.truth.render(float(Fraction(item['output_index'], 60)))
        truth = dict(alpha=float(case.truth.alpha[identity][cy, cx]),
            premultiplied_bgr=case.truth.premultiplied[identity][cy, cx].tolist(), query_bgr=target[y, x].tolist(),
            other_drawing_alpha={key: float(case.truth.alpha[key][cy, cx]) for key in case.drawing_ids},
            query_front_alpha=float(context.occluder_alpha[y, x]))
        fitted = item['by_drawing'][identity]['archived_fit']
        query_b = np.asarray(item['by_drawing'][identity]['background']['query_bgr'])
        predicted = np.asarray(fitted['premultiplied_bgr'])+(1-fitted['alpha'])*query_b
        rows = item['by_drawing'][identity]['profiles']
        evaluations.append(dict(output_index=item['output_index'], truth=truth,
            archived_fit_query_bgr=predicted.tolist(), archived_fit_query_maximum_error=float(np.abs(predicted-target[y, x]).max()),
            candidate_query_errors=[dict(alpha=row['alpha'], maximum_error=float(np.abs(np.asarray(row['query_bgr'])-target[y, x]).max())) for row in rows]))
        # Native diagnostic crops only; these images never enter any fit.
        crop = np.s_[max(0, y-24):y+25, max(0, x-24):x+25]
        cv2.imwrite(str(out/f"output-{item['output_index']}-query-background.png"), _rgb8(context.background[crop]))
        cv2.imwrite(str(out/f"output-{item['output_index']}-oracle-after-freeze.png"), _rgb8(target[crop]))
    if digest(freeze_path) != freeze_hash or digest(frozen_path) != metadata['fit_file_sha256']:
        raise RuntimeError('frozen profiles or upstream fit changed during evaluation')
    if any(digest(ROOT/name) != value for name, value in snapshots.items()):
        raise RuntimeError('producer changed during audit')
    result = dict(status='complete', scope='fixed-pixel source-evidence audit; no recovery modification',
        frozen_profiles=freeze_path.name, frozen_profiles_sha256=freeze_hash, assumptions=assumptions,
        cases=cases, oracle_evaluation_after_freeze=evaluations)
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=ROOT/'work/decomposition-v8/full-input-covariance/grain')
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('use a new output directory')
    cv2.setNumThreads(4)
    report = run(args.out, args.archive)
    print(json.dumps(dict(status=report['status'], output=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
