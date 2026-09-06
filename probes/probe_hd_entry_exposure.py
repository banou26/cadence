"""Native-HD viewport fallback control using supplied, source-visible RGBA.

This is not RGB layer recovery. The one-second entry window intentionally ends
before the moving character reaches a pillar. Foreground disocclusion requires
other observations and is tested separately, not repaired by this policy.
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
from cadence.viewport_exposure import select_viewport_exposure
from eval.hd_drawing_fixture import _paste
from eval.hd_entry_fixture import make_hd_entry_case, SOURCE_LAYER_PROVENANCE
from probes.hd_video import CheckedVideo, compatible_preview
from probes.probe_decomposition import reconstruction_score
from probes.probe_hd_drawing import (
    _observation_hash, _pair, _rgb8, _summary, composite_drawing, sample_track,
)


def run(out):
    """Archive actual crop inputs and independently check this entry trajectory."""
    out.mkdir(parents=True)
    (out / 'source-crops').mkdir()
    producers = ['probes/probe_hd_entry_exposure.py', 'probes/probe_hd_drawing.py',
        'probes/probe_decomposition.py', 'probes/hd_video.py', 'tools/playback.py',
        'eval/hd_entry_fixture.py', 'eval/hd_drawing_fixture.py',
        'eval/inverse_drawing_fixture.py', 'eval/decomposition_fixture.py',
        'cadence/viewport_exposure.py', 'cadence/integer_drawing.py',
        'cadence/inverse_drawing.py', 'cadence/drawing_recovery.py',
        'cadence/inverse_observability.py', 'cadence/sampling_operator.py']
    hashes = {}
    for name in producers:
        data = (ROOT / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        destination = out / 'producers' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    case = make_hd_entry_case(noise_sigma=0)
    start = time.perf_counter()
    source_ids = tuple(range(25))
    matrices = np.stack([case.source_local_to_screen(i) for i in source_ids])
    identities = tuple(case.drawing_id_at_source(i) for i in source_ids)
    crops, manifest, anchor_scores = {}, [], []
    source_video = CheckedVideo(out / 'source-rgb8.mp4', case.screen_shape, 24, expected_frames=25)
    with source_video:
        for index in source_ids:
            crop = case.source_layer_crop(index)
            crops[index] = crop
            observation = case.source_observation(index)
            context = case.truth.layers_at(index / 24)
            predicted, supported = composite_drawing(crop, matrices[index], context.background,
                context.occluder_premultiplied, context.occluder_alpha)
            anchor_scores.append(reconstruction_score(observation.image, predicted, supported, tolerance=0))
            if not supported.all() or not np.array_equal(predicted, observation.image):
                raise RuntimeError('supplied source crop failed exact original-frame reconstruction')
            source_video.write(_rgb8(observation.image))
            path = out / 'source-crops' / f'{index:05d}.npz'
            np.savez_compressed(path, premultiplied=crop.premultiplied, alpha=crop.alpha,
                supported=crop.supported, observation_count=crop.observation_count,
                information_ratio=crop.information_ratio, matrix=matrices[index], drawing_id=identities[index])
            manifest.append(dict(source_id=index, rgb_observation_sha256=_observation_hash(observation),
                crop_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), crop_report=crop.report))
    result_video = CheckedVideo(out / 'result-rgb8.mp4', case.screen_shape, 60, expected_frames=61)
    comparison_video = CheckedVideo(out / 'comparison-rgb8.mp4',
        (case.screen_shape[0] + 48, case.screen_shape[1] * 2), 60, expected_frames=61)
    scores, strict_hold_scores, decisions = [], [], []
    previous_index, latched, original = None, False, None
    with result_video, comparison_video:
        for index in range(61):
            timestamp = float(Fraction(index, 60))
            position = Fraction(index * 2, 5)
            track = sample_track(matrices, identities, index)
            lower, upper = track.source_index, min(track.source_index + 1, 24)
            source_anchor = position.denominator == 1
            if lower != previous_index:
                previous_index, latched = lower, False
                original = _rgb8(case.source_observation(lower).image)
            context = case.truth.layers_at(timestamp)
            decision = select_viewport_exposure(crops[lower], crops[upper],
                previous_transform=matrices[lower], query_transform=track.matrix,
                screen_shape=case.screen_shape, source_anchor=source_anchor,
                front_alpha=context.occluder_alpha, prefer_following=latched)
            latched = decision.used_following
            # Independent expected policy for this fixed, monotone left entrance.
            # The static rail cannot uncover pixels; the pillar is not reached.
            expected_following = bool(not source_anchor and matrices[lower, 0, 2] < 0
                                     and track.matrix[0, 2] > matrices[lower, 0, 2])
            expected_id = identities[upper if expected_following else lower]
            if decision.used_following != expected_following or decision.drawing.drawing_id != expected_id:
                raise RuntimeError('selector disagrees with the independent entrance policy')
            expected_p = _paste(case.truth.premultiplied[expected_id], track.matrix, case.screen_shape)
            expected_a = _paste(case.truth.alpha[expected_id], track.matrix, case.screen_shape)
            expected = expected_p + (1 - expected_a[..., None]) * context.background
            expected = context.occluder_premultiplied + (1 - context.occluder_alpha[..., None]) * expected
            predicted, supported = composite_drawing(decision.drawing, track.matrix, context.background,
                context.occluder_premultiplied, context.occluder_alpha)
            score = reconstruction_score(expected, predicted, supported, tolerance=0)
            scores.append(score)
            strict_hold_scores.append(reconstruction_score(case.truth.render(timestamp), predicted,
                                                            supported, tolerance=0))
            decisions.append(dict(output_index=index, time=timestamp, source_index=lower,
                source_anchor=source_anchor, translation=track.matrix[:2, 2].tolist(),
                expected_following=expected_following, **decision.summary()))
            json.dumps(decisions[-1], allow_nan=False)
            if not score['within_declared_tolerance']:
                raise RuntimeError('entrance result has unknown or changed pixels against declared policy')
            pixels = _rgb8(predicted)
            panel = _pair(original, pixels, 'Source: 24 fps | native 1920x1080 | entry crop control',
                          '60 fps | source-visible RGBA control | whole-drawing fallback')
            result_video.write(pixels)
            comparison_video.write(panel)
            if index in (0, 14, 29, 44, 59, 60):
                cv2.imwrite(str(out / f'comparison-{index:03d}.png'), panel)
                np.savez_compressed(out / f'output-{index:03d}.npz', prediction=predicted,
                                    policy_reference=expected, supported=supported)
            if index % 15 == 0:
                print(json.dumps(dict(stage='crop_policy_output', output=index)), flush=True)
    exports = dict(source=source_video.report, result=result_video.report, comparison=comparison_video.report)
    previews = {name: compatible_preview(out / f'{name}-rgb8.mp4', out / f'{name}-preview.mp4')
                for name in exports}
    report = dict(status='complete', scope=SOURCE_LAYER_PROVENANCE,
        closed_interval_seconds=[0, 1], source_rate=24, output_rate=60,
        native_shape=list(case.screen_shape), code_sha256=hashes,
        seconds=time.perf_counter() - start, source_manifest=manifest, decisions=decisions,
        original_source_summary=_summary(anchor_scores), policy_summary=_summary(scores),
        strict_held_art_summary=_summary(strict_hold_scores),
        advanced_output_indices=[d['output_index'] for d in decisions if d['art_advanced']],
        fallback_output_count=sum(d['used_following'] for d in decisions), exports=exports, previews=previews,
        limitations=[
            'Component test: clean source-visible RGBA, identities, geometry and background are supplied.',
            'Unknown source-crop texels remain zero-filled unsupported storage, not known transparency.',
            'The full layer may adopt the next source drawing early; strict held-art differences are reported separately.',
            'Only integer translations are tested; grain, RGB decomposition and fractional motion are not assessed.',
            'This crop-only control ends at one second before pillar disocclusion; the RGB recovery review runs two seconds.',
            'Source anchors are checked at every original time, including those absent from the 60fps time grid.',
            'No next-frame fallback is claimed to recover content missing from both candidates.'])
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('use a new output directory')
    cv2.setNumThreads(4)
    report = run(args.out)
    print(json.dumps(dict(policy=report['policy_summary'],
                          advanced_output_indices=report['advanced_output_indices'])), flush=True)


if __name__ == '__main__':
    main()
