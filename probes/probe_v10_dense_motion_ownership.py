"""Six-pair native RGB-only ownership-prior control; no rendered interpolation.

The overlay video displays separate source-pair diagnostics at2fps. It is not a
motion-compensated result, semantic segmentation, or an extracted clean layer.
"""
from dataclasses import asdict
from fractions import Fraction
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cadence.dense_motion_ownership import OwnershipConfig, propose_dense_ownership
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_hd_drawing import _rgb8, _pair
from probes.probe_hd_entry_motion import file_hash, pixel_hash, write_json

STUDY = ROOT/'work/decomposition-v9/multiscale-native-witnesses'
NATIVE = ROOT/'work/decomposition-v9/hd-entry-image-motion-native'
PRODUCERS = ('cadence/dense_motion_ownership.py', 'eval/test_dense_motion_ownership.py',
    'probes/probe_v10_dense_motion_ownership.py', 'probes/hd_video.py', 'tools/playback.py',
    'probes/probe_hd_drawing.py', 'probes/probe_hd_entry_motion.py',
    'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py')
PALETTE = np.array([[75, 220, 90], [80, 170, 255], [240, 160, 70], [220, 80, 220],
    [65, 220, 240], [225, 220, 75], [140, 90, 245], [200, 140, 110]], np.float32)
ARRAYS = ('labels', 'measured_seed_labels', 'prior_filled', 'unknown', 'eligible',
          'cue_discriminating', 'cue_winners', 'costs', 'contrasts', 'valid')


def _load(path, expected):
    if file_hash(path) != expected['file_sha256']:
        raise ValueError('original image file binding mismatch')
    image = np.load(path, allow_pickle=False)
    if pixel_hash(image) != expected['pixel_sha256']:
        raise ValueError('original pixel binding mismatch')
    return image


def measure(out, config, video):
    metadata = json.loads((STUDY/'report.json').read_text())
    frozen_path = STUDY/'measurements-frozen.json'
    if metadata['status'] != 'complete' or file_hash(frozen_path) != metadata['frozen_measurements_sha256']:
        raise ValueError('unchanged frozen witness study required')
    previous = json.loads(frozen_path.read_text())
    bindings = dict(previous['input_bindings'])
    bindings[str(frozen_path)] = file_hash(frozen_path)
    for path, expected in bindings.items():
        if file_hash(path) != expected:
            raise ValueError('original source/proposal archive changed')
    results = {}
    for name in ('clean', 'grain'):
        directory = out/name
        directory.mkdir()
        manifest = json.loads((NATIVE/name/'source-manifest.json').read_text())
        pairs = []
        for pair in previous['cases'][name]:
            if pair['status'] != 'measured':
                pairs.append(dict(source=pair['source'], target=pair['target'], status='no_frozen_candidates'))
                continue
            source = _load(manifest[pair['source']]['path'], manifest[pair['source']])
            target = _load(manifest[pair['target']]['path'], manifest[pair['target']])
            start = time.perf_counter()
            result = propose_dense_ownership(source, target, pair['candidates'], config)
            path = directory/f"pair-{pair['source']:02d}-{pair['target']:02d}.npz"
            np.savez_compressed(path, **{key: result[key] for key in ARRAYS})
            record = dict(source=pair['source'], target=pair['target'], status='measured',
                candidates=pair['candidates'], families=result['families'], report=result['report'],
                arrays=path.name, arrays_sha256=file_hash(path), seconds=time.perf_counter()-start)
            pairs.append(record)
            print(json.dumps(dict(stage='dense_rgb_prior_before_oracle', case=name,
                pair=[pair['source'], pair['target']], families=len(result['families']),
                seeds=result['report']['measured_seed_pixels'], prior=result['report']['prior_filled_pixels'],
                unknown=result['report']['unknown_pixels'], seconds=record['seconds'])), flush=True)
        results[name] = dict(pairs=pairs)
        if video:
            results[name]['video'] = overlay_video(directory, pairs, manifest)
    return dict(status='all_pair_labels_frozen_before_oracle', config=asdict(config), cases=results,
        source_pairs=previous['source_pairs'], input_bindings=bindings,
        scope='spatial-prior ownership of supplied RGB-only motion candidates, not semantic identity or clean layers',
        source_truth_used=False, calibration_or_clean_background_used=False,
        graphcut_reference='https://pmneila.github.io/PyMaxflow/maxflow.html',
        graphcut_scope='approximate metric Potts alpha-expansion; global optimum not claimed')


def overlay_video(directory, pairs, manifest):
    first = np.load(manifest[0]['path'], mmap_mode='r', allow_pickle=False)
    shape = first.shape[:2]
    writer = CheckedVideo(directory/'ownership-rgb8.mp4', (shape[0]+48, shape[1]*2), rate=2,
                          expected_frames=len(pairs))
    with writer:
        for pair in pairs:
            source = _load(manifest[pair['source']]['path'], manifest[pair['source']])
            overlay = source.copy()
            if pair['status'] == 'measured':
                with np.load(directory/pair['arrays']) as arrays:
                    labels, seeds, filled = arrays['labels'], arrays['measured_seed_labels'], arrays['prior_filled']
                for label in range(len(pair['families'])):
                    color = PALETTE[label % len(PALETTE)]
                    measured = seeds == label
                    prior = (labels == label) & filled
                    overlay[measured] = .25*source[measured]+.75*color
                    overlay[prior] = .7*source[prior]+.3*color
                overlay = _rgb8(overlay)
                for label, family in enumerate(pair['families']):
                    matrix = np.asarray(family['matrix'])
                    text = f"F{label}: dx={matrix[0,2]:.1f} dy={matrix[1,2]:.1f}"
                    position = (20, 30+label*27)
                    cv2.putText(overlay, text, position, cv2.FONT_HERSHEY_SIMPLEX, .65,
                                tuple(map(int, PALETTE[label % len(PALETTE)])), 2, cv2.LINE_AA)
            frame = _pair(_rgb8(source), _rgb8(overlay),
                f"Original RGB source {pair['source']} | next source {pair['target']} | six sampled pairs, NOT interpolated video",
                'EXPERIMENTAL OWNERSHIP | strong tint: source seeds | pale: spatial prior | untinted: unknown')
            writer.write(frame)
    preview = compatible_preview(directory/'ownership-rgb8.mp4', directory/'ownership-preview.mp4')
    return dict(lossless=writer.report, preview=preview, rate=2, interpretation='one fixed ownership diagnostic per source pair, not60fps interpolation')


def evaluate(frozen, out):
    # Target art, occluders and expected motions first enter after every pair freezes.
    from eval.hd_entry_fixture import make_hd_entry_case
    reports = {}
    for name, item in frozen['cases'].items():
        case = make_hd_entry_case(noise_sigma=0 if name == 'clean' else 1.7)
        h, w = case.screen_shape
        yy, xx = np.mgrid[:h, :w]
        front = case.truth._occluder[1]
        pairs = []
        for pair in item['pairs']:
            if pair['status'] != 'measured':
                continue
            path = out/name/pair['arrays']
            if file_hash(path) != pair['arrays_sha256']:
                raise RuntimeError('ownership arrays changed before evaluation')
            with np.load(path) as arrays:
                labels, seeds, prior, unknown = (arrays[key] for key in ('labels', 'measured_seed_labels', 'prior_filled', 'unknown'))
            tx, ty = case.source_local_to_screen(pair['source'])[:2, 2].astype(int)
            local_x, local_y = xx-tx, yy-ty
            inside = ((local_x >= 0) & (local_x < case.local_shape[1]) & (local_y >= 0) & (local_y < case.local_shape[0]))
            alpha, thin = np.zeros((h, w)), np.zeros((h, w), bool)
            identity = case.drawing_id_at_source(pair['source'])
            alpha[inside] = case.truth.alpha[identity][local_y[inside], local_x[inside]]
            thin[inside] = case.truth.thin_appendage[identity][local_y[inside], local_x[inside]]
            regions = dict(background=(front == 0) & (alpha == 0), target=(front == 0) & (alpha > 0),
                stationary_front=front > 0, thin=(front == 0) & thin)
            dx = np.where(front > 0, 0, np.where(alpha > 0, 22, -7))*(pair['target']-pair['source'])
            correct = np.zeros((h, w), bool)
            for label, family in enumerate(pair['families']):
                matrix = np.asarray(family['matrix'])
                predicted_dx = matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2]-xx
                predicted_dy = matrix[1,0]*xx+matrix[1,1]*yy+matrix[1,2]-yy
                correct |= (labels == label) & (np.hypot(predicted_dx-dx, predicted_dy) <= 3)
            values = {}
            for key, mask in regions.items():
                values[key] = dict(pixels=int(mask.sum()), measured_seed=int((mask & (seeds >= 0)).sum()),
                    prior_filled=int((mask & prior).sum()), unknown=int((mask & unknown).sum()),
                    measured_geometry_correct=int((mask & (seeds >= 0) & correct).sum()),
                    prior_geometry_correct=int((mask & prior & correct).sum()),
                    assigned_geometry_wrong=int((mask & ~unknown & ~correct).sum()))
            pairs.append(dict(source=pair['source'], target=pair['target'], regions=values))
        reports[name] = pairs
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    producers = {}
    for name in PRODUCERS:
        target = args.out/'producers'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT/name).read_bytes())
        producers[name] = file_hash(target)
    frozen = measure(args.out, OwnershipConfig(), args.video)
    frozen['producer_sha256'] = producers
    path = args.out/'ownership-frozen.json'
    write_json(path, frozen)
    expected = file_hash(path)
    scores = evaluate(frozen, args.out)
    if file_hash(path) != expected or any(file_hash(path) != digest for path, digest in frozen['input_bindings'].items()):
        raise RuntimeError('frozen labels or source/proposal archives changed')
    if any(file_hash(ROOT/name) != digest for name, digest in producers.items()):
        raise RuntimeError('producer changed during ownership study')
    write_json(args.out/'report.json', dict(status='complete', ownership_frozen_sha256=expected,
        source_pairs=frozen['source_pairs'], config=frozen['config'], evaluation_after_freeze=scores,
        scope=frozen['scope'], limitations=[
            'Center-pixel layer labels are oracle evaluation only, never proposal or unary inputs.',
            'Constant or aperture regions can be inherently unmeasured; their dense labels are explicit prior-filled hypotheses.',
            'A successful energy descent is not a correct ownership, motion, occlusion or semantic decomposition certificate.',
            'Six2fps ownership-overlay frames are not an interpolated result video.']))
    print(json.dumps(dict(status='complete', output=str(args.out))), flush=True)


if __name__ == '__main__':
    main()
