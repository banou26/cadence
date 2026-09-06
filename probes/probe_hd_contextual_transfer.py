"""Native same-art contextual RGB prediction, not a recovered RGBA layer.

All source observations are inputs. Clean below/front context, integer motion,
canvas and drawing identity remain supplied. Frozen GLS alpha is imported from
an independently archived all-input fit. No target oracle reaches rendering.
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.contextual_color_transfer import ContextEvidence, register_context_observations, transfer_context
from cadence.integer_drawing import _translation
from cadence.inverse_drawing import CompositeObservation
from eval.hd_entry_fixture import make_hd_entry_case
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_contextual_color_transfer import array_hash, file_hash
from probes.probe_hd_drawing import _observation_hash, _pair, _region_score, _rgb8, _summary, sample_track


PRODUCERS = ('probes/probe_hd_contextual_transfer.py', 'probes/probe_hd_drawing.py',
    'probes/probe_contextual_color_transfer.py', 'probes/hd_video.py',
    'probes/probe_decomposition.py', 'tools/playback.py',
    'cadence/contextual_color_transfer.py', 'cadence/integer_drawing.py',
    'cadence/inverse_drawing.py', 'cadence/drawing_recovery.py',
    'cadence/sampling_operator.py', 'cadence/inverse_observability.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py', 'eval/inverse_drawing_fixture.py',
    'eval/decomposition_fixture.py')
SUBSET = (30, 60, 73, 84, 120)


def slices(matrix, local_shape, screen_shape):
    dx, dy = _translation(matrix)
    lh, lw = local_shape
    sh, sw = screen_shape
    x0, x1, y0, y1 = max(0, dx), min(sw, dx + lw), max(0, dy), min(sh, dy + lh)
    if x0 >= x1 or y0 >= y1:
        return None
    return np.s_[y0:y1, x0:x1], np.s_[y0-dy:y1-dy, x0-dx:x1-dx]


def canonical_background(background, matrix, local_shape):
    result = np.zeros((*local_shape, 3), np.float32)
    crop = slices(matrix, local_shape, background.shape[:2])
    if crop is not None:
        screen, local = crop
        result[local] = background[screen]
    return result


def compose_context_result(result, matrix, background, front_p, front_a):
    """Paste contextual RGB, then supplied front context; never access target art.

    Outside the declared finite canvas is supplied background. Unobserved
    pixels inside it remain unknown unless the supplied front is fully opaque.
    """
    pixels = np.asarray(background, np.float32).copy()
    known = np.ones(pixels.shape[:2], bool)
    bound = np.zeros(pixels.shape[:2], np.float64)
    crop = slices(matrix, result['available'].shape, pixels.shape[:2])
    if crop is not None:
        screen, local = crop
        pixels[screen] = result['image'][local]
        known[screen] = result['available'][local]
        bound[screen] = result['alpha_only_bound'][local]
    pixels = front_p + (1 - front_a[..., None]) * pixels
    bound = np.multiply(bound, 1-front_a, out=np.zeros_like(bound), where=front_a < 1)
    return pixels.astype(np.float32), known | (front_a == 1), bound


def predict_query(evidence, alpha, matrix, background, front_p, front_a):
    query = canonical_background(background, matrix, evidence.observed.shape[1:])
    local = transfer_context(evidence, query, alpha=alpha)
    image, available, bound = compose_context_result(local, matrix, background, front_p, front_a)
    return local, image, available, bound


def bind_evidence(case, fit_dir, out):
    """Stream original sources; fit manifest is checked before oracle evaluation."""
    fit_path = fit_dir / 'fit-frozen.json'
    fit_hash = file_hash(fit_path)
    fitted = json.loads(fit_path.read_text())
    if tuple(fitted['fit_source_ids']) != tuple(case.source_ids):
        raise ValueError('imported fit must use every source, in declared order')
    expected = {int(key): value for key, value in fitted['source_sha256'].items()}
    groups = {identity: tuple(i for i in case.source_ids if case.drawing_id_at_source(i) == identity)
              for identity in case.drawing_ids}
    arrays = {identity: dict(images=np.zeros((len(ids), *case.local_shape, 3), np.float32),
                            backgrounds=np.zeros((len(ids), *case.local_shape, 3), np.float32),
                            observed=np.zeros((len(ids), *case.local_shape), bool))
              for identity, ids in groups.items()}
    manifest = []
    for source_id in case.source_ids:
        observation = case.source_observation(source_id)
        digest = _observation_hash(observation)
        if digest != expected.get(source_id):
            raise RuntimeError(f'original source fingerprint mismatch: {source_id}')
        identity = observation.drawing_id
        registered = register_context_observations([CompositeObservation(**vars(observation))], case.local_shape)
        position = groups[identity].index(source_id)
        for name in arrays[identity]:
            arrays[identity][name][position] = getattr(registered, name)[0]
        manifest.append(dict(source_id=source_id, drawing_id=identity, sha256=digest))
    evidence, alpha, bindings = {}, {}, {}
    for identity, ids in groups.items():
        evidence[identity] = ContextEvidence(identity, ids, **arrays.pop(identity))
        prior = fitted['fitted_files'][identity]
        path = fit_dir / prior['path']
        if file_hash(path) != prior['sha256']:
            raise RuntimeError('archived GLS drawing fingerprint mismatch')
        with np.load(path) as data:
            alpha[identity] = data['alpha'].copy()
        if alpha[identity].shape != case.local_shape:
            raise ValueError('imported alpha does not match canonical shape')
        target = out / f'evidence-{identity}.npz'
        np.savez_compressed(target, images=evidence[identity].images,
                            backgrounds=evidence[identity].backgrounds,
                            observed=evidence[identity].observed,
                            source_ids=np.array(ids, np.int64), alpha=alpha[identity])
        bindings[identity] = dict(path=target.name, sha256=file_hash(target),
            imported_drawing_path=str(path), imported_drawing_sha256=prior['sha256'],
            source_ids=list(ids), alpha_sha256=array_hash(alpha[identity]))
    frozen = dict(scope='all-source contextual RGB inputs; no heldout source validation',
        fit_path=str(fit_path), fit_sha256=fit_hash, source_manifest=manifest, evidence=bindings,
        support='available original same-art samples, not alpha identifiability',
        context='supplied clean background and front; no source grain outside transferred canvas',
        grain='convex original donor residual mixture inside observed canvas, attenuated by supplied front',
        source_anchor='art timing retained; source noise is not guaranteed byte-exact at source instants')
    (out / 'inputs-frozen.json').write_text(json.dumps(frozen, indent=2, allow_nan=False) + '\n')
    return evidence, alpha, frozen


def freeze_outputs(case, out, evidence, alpha, indices):
    """This phase reads supplied context only, never target alpha/P/clean RGB."""
    matrices = np.stack([case.source_local_to_screen(i) for i in case.source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in case.source_ids)
    front_p, front_a = case.truth._occluder  # Explicit supplied non-target context.
    rows = []
    for index in indices:
        start = time.perf_counter()
        track = sample_track(matrices, identities, index, source_rate=case.source_fps)
        background = case.truth.background_at(float(Fraction(index, 60)))
        local, image, available, bound = predict_query(evidence[track.drawing_id], alpha[track.drawing_id],
            track.matrix, background, front_p, front_a)
        path = out / f'output-{index:03d}.npz'
        np.savez_compressed(path, image=image, available=available, screen_alpha_only_bound=bound,
                            **{f'local_{key}': value for key, value in local.items() if isinstance(value, np.ndarray)})
        row = dict(output_index=index, source_index=track.source_index, drawing_id=track.drawing_id,
            local_to_screen=track.matrix.tolist(), path=path.name, sha256=file_hash(path),
            image_sha256=array_hash(image), available_sha256=array_hash(available),
            supplied_background_sha256=array_hash(background), front_p_sha256=array_hash(front_p),
            front_a_sha256=array_hash(front_a), seconds=time.perf_counter()-start,
            clipped_canonical_pixels=local['clipped_pixels'])
        rows.append(row)
        print(json.dumps(dict(stage='freeze_context_prediction', **row)), flush=True)
    path = out / 'predictions-frozen.json'
    path.write_text(json.dumps(dict(status='frozen_before_target_oracle', outputs=rows),
                               indent=2, allow_nan=False) + '\n')
    return rows, file_hash(path)


def policy_noise(evidence, local, clean_p, clean_a):
    """Evaluation only, after prediction freeze; actual transported source residual."""
    noise = np.zeros((*clean_a.shape, 3), np.float64)
    for index, source_id in enumerate(evidence.source_ids):
        weights = (local['first_weight'] * (local['first_source'] == source_id)
                   + (1-local['first_weight']) * (local['second_source'] == source_id))
        expected = (clean_p + (1-clean_a[..., None]) * evidence.backgrounds[index]).astype(np.float64)
        residual = evidence.images[index].astype(np.float64) - expected
        noise += weights[..., None] * residual
    return noise


def evaluate_outputs(case, out, evidence, rows, frozen_hash):
    tolerance = .01 if case.noise_sigma == 0 else 4.
    scores, policy_scores, foreground, policy_foreground, details = [], [], [], [], []
    worst = None
    for row in rows:
        path = out / row['path']
        if file_hash(path) != row['sha256']:
            raise RuntimeError('candidate output changed before evaluation')
        with np.load(path) as data:
            image, available = data['image'], data['available']
            local = {key[6:]: data[key] for key in data.files if key.startswith('local_')}
            screen_bound = data['screen_alpha_only_bound']
        index, identity = row['output_index'], row['drawing_id']
        time_value = float(Fraction(index, 60))
        context = case.truth.layers_at(time_value)
        matrix = np.array(row['local_to_screen'])
        if context.drawing_id != identity or not np.array_equal(context.local_to_screen, matrix):
            raise RuntimeError('independent oracle disagrees with source-driven art/geometry')
        if array_hash(context.background) != row['supplied_background_sha256']:
            raise RuntimeError('supplied query background changed after prediction freeze')
        if (array_hash(context.occluder_premultiplied) != row['front_p_sha256']
                or array_hash(context.occluder_alpha) != row['front_a_sha256']):
            raise RuntimeError('supplied front context changed after prediction freeze')
        reference = case.truth.render_context(context)
        noise = policy_noise(evidence[identity], local, case.truth.premultiplied[identity], case.truth.alpha[identity])
        query = canonical_background(context.background, matrix, case.local_shape)
        clean_local = (case.truth.premultiplied[identity].astype(np.float64)
                       + (1-case.truth.alpha[identity][..., None]) * query)
        policy_local = dict(image=np.clip(clean_local + noise, 0, 255).astype(np.float32),
                            available=local['available'], alpha_only_bound=local['alpha_only_bound'])
        policy, _, _ = compose_context_result(policy_local, matrix, context.background,
                                               context.occluder_premultiplied, context.occluder_alpha)
        regions = dict(all=np.ones(case.screen_shape, bool),
                       foreground=(context.target_alpha > 0) & (context.occluder_alpha < 1),
                       transparent=(context.target_alpha == 0) & (context.occluder_alpha < 1),
                       opaque=(context.target_alpha == 1) & (context.occluder_alpha < 1),
                       fractional=(context.target_alpha > 0) & (context.target_alpha < 1) & (context.occluder_alpha < 1))
        raw = {name: _region_score(reference, image, available, mask, tolerance) for name, mask in regions.items()}
        matched = {name: _region_score(policy, image, available, mask, tolerance) for name, mask in regions.items()}
        scores.append(raw['all']); policy_scores.append(matched['all'])
        foreground.append(raw['foreground']); policy_foreground.append(matched['foreground'])
        error = np.abs(image-policy).max(axis=2)
        y, x = np.unravel_index(np.argmax(np.where(available, error, -1)), case.screen_shape)
        dx, dy = _translation(matrix)
        lx, ly = int(x-dx), int(y-dy)
        point = dict(x=int(x), y=int(y), same_donor_noise_error=float(error[y,x]),
                     clean_error=float(np.abs(image-reference)[y,x].max()),
                     alpha_only_bound=float(screen_bound[y,x]))
        if 0 <= lx < case.local_shape[1] and 0 <= ly < case.local_shape[0]:
            point.update(local_x=lx, local_y=ly, background_distance=float(local['background_distance'][ly,lx]),
                         first_source=int(local['first_source'][ly,lx]), second_source=int(local['second_source'][ly,lx]),
                         first_weight=float(local['first_weight'][ly,lx]),
                         output_roundoff_bound=float(local['output_roundoff_bound'][ly,lx]))
        details.append(dict(output_index=index, source_index=row['source_index'], drawing_id=identity,
                            clean=raw, same_donor_noise=matched, worst_signal_point=point))
        if worst is None or point['same_donor_noise_error'] > worst['same_donor_noise_error']:
            worst = dict(output_index=index, **point)
            cv2.imwrite(str(out / 'worst-result.png'), _rgb8(image))
            cv2.imwrite(str(out / 'worst-clean-reference.png'), _rgb8(reference))
            cv2.imwrite(str(out / 'worst-policy-reference.png'), _rgb8(policy))
            cv2.imwrite(str(out / 'worst-error-x8.png'), _rgb8(np.repeat(error[...,None], 3, axis=2)*8))
            y0, y1, x0, x1 = max(0,y-140), min(case.screen_shape[0],y+141), max(0,x-140), min(case.screen_shape[1],x+141)
            cv2.imwrite(str(out / 'worst-crop.png'), _pair(_rgb8(policy[y0:y1,x0:x1]),
                _rgb8(image[y0:y1,x0:x1]), 'Policy reference', 'Context result'))
    if file_hash(out / 'predictions-frozen.json') != frozen_hash:
        raise RuntimeError('prediction manifest changed during evaluation')
    return dict(status='complete', scope='native all-input same-art contextual RGB; not RGBA recovery or heldout validation',
        output_indices=[row['output_index'] for row in rows], raw_clean_summary=_summary(scores),
        same_donor_noise_summary=_summary(policy_scores), foreground_clean_summary=_summary(foreground),
        foreground_same_donor_noise_summary=_summary(policy_foreground), frames=details, worst_signal=worst,
        predictions_frozen_sha256=frozen_hash, tolerance=tolerance,
        limitations=['Background, foreground context, identity, finite canvas and integer geometry are supplied.',
            'All49 sources are evidence; there are no withheld original observations.',
            'Availability is original same-art RGB visibility, not recovered alpha support.',
            'Clean supplied context outside the transferred canvas contains no original grain.',
            'Inside the canvas original donor residuals are convexly mixed; source noise is not restored unchanged.',
            'Same-donor-noise reference is evaluation-only and does not imply a denoised or recovered RGBA cutout.',
            'No viewport next-drawing substitution or target-art selection is performed.'])


def export_video(case, out, rows):
    if [row['output_index'] for row in rows] != list(range(121)):
        raise ValueError('video requires all121 chronological outputs')
    result = CheckedVideo(out / 'result-rgb8.mp4', case.screen_shape, rate=60, expected_frames=121)
    comparison = CheckedVideo(out / 'comparison-rgb8.mp4', (case.screen_shape[0]+48, case.screen_shape[1]*2),
                              rate=60, expected_frames=121)
    previous = None
    with result, comparison:
        for row in rows:
            with np.load(out / row['path']) as data:
                pixels, available = _rgb8(data['image']), data['available']
            pixels[~available] = [25,25,255]
            if previous != row['source_index']:
                previous = row['source_index']
                original = _rgb8(case.source_observation(previous).image)
            result.write(pixels)
            comparison.write(_pair(original, pixels, 'Original source: 24 fps',
                                    'Contextual RGB: 60 fps | donor grain mixed | unknown red'))
    reports = dict(result=result.report, comparison=comparison.report)
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4') for name in reports}
    return reports, previews


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--fit-root', type=Path, default=ROOT / 'work/decomposition-v8/full-input-covariance')
    parser.add_argument('--case', choices=('clean','grain'), action='append')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    if args.out.exists() or (args.video and not args.full):
        parser.error('use a fresh directory; --video requires --full')
    args.out.mkdir(parents=True)
    cv2.setNumThreads(4)
    producers = {}
    for name in PRODUCERS:
        source = ROOT / name
        target = args.out / 'producers' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        producers[name] = file_hash(source)
    document = dict(status='running', producers=producers, cases={})
    try:
        for name in args.case or ('clean','grain'):
            start = time.perf_counter()
            out = args.out / name
            out.mkdir()
            case = make_hd_entry_case(noise_sigma=0. if name == 'clean' else 1.7)
            evidence, alpha, inputs = bind_evidence(case, args.fit_root / name, out)
            rows, freeze_hash = freeze_outputs(case, out, evidence, alpha, tuple(range(121)) if args.full else SUBSET)
            report = evaluate_outputs(case, out, evidence, rows, freeze_hash)
            if args.video:
                report['exports'], report['previews'] = export_video(case, out, rows)
            report['seconds'] = time.perf_counter()-start
            report['input_bindings'] = inputs
            (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
            document['cases'][name] = dict(seconds=report['seconds'], raw=report['raw_clean_summary'],
                same_donor_noise=report['same_donor_noise_summary'], worst=report['worst_signal'])
            print(json.dumps(dict(case=name, **document['cases'][name])), flush=True)
        if any(file_hash(ROOT / name) != digest for name,digest in producers.items()):
            raise RuntimeError('producer changed during native context run')
        document['status'] = 'complete'
    except BaseException as error:
        document.update(status='failed', error=str(error))
        raise
    finally:
        (args.out / 'report.json').write_text(json.dumps(document, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
