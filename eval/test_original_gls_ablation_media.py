"""Tiny real-codec controls, not an accepted/native source replay."""
from dataclasses import replace
from fractions import Fraction
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import av
import cv2
import numpy as np

from cadence.contextual_composite import observation_fingerprint
from cadence.inverse_drawing import _readonly
from cadence.original_gls_ablation import OriginalGLSAblation
from eval.test_accepted_context_stream import prepare_control, resources
from eval.test_composite_identity_audit import controlled_pairs
from eval.test_original_gls_ablation_audit import stage_control
from probes.accepted_context_stream import _immutable
from probes import original_gls_ablation_audit as audit
from probes.hd_video import _decode_report
from probes.probe_v15_multiscene import SourceOnlyCase
from probes.regression_profile_stage import read, sha


def even_codec_control(path):
    """Expand the 1x5 packet fixture; do not pretend its old archives are 2x10."""
    data = resources(path, clean=False)
    prepared = prepare_control(data)

    def expand(value):
        return _readonly(np.repeat(np.repeat(value, 2, axis=0), 2, axis=1))

    def color(value):
        return _readonly(expand(value)+np.array([0, 3, 7], np.float32))

    observations = {index: replace(source, image=color(source.image),
        background=color(source.background), unoccluded=expand(source.unoccluded),
        known_opaque=expand(source.known_opaque), known_transparent=expand(source.known_transparent))
        for index, source in data.sources.observations.items()}
    hashes = {str(index): observation_fingerprint(source)
        for index, source in observations.items()}
    facade = SourceOnlyCase(tuple(range(49)), ('a', 'b'), (2, 10), (2, 10),
        observations.__getitem__, lambda index: observations[index].drawing_id)
    fit = dict(scene_id='entry', condition='grain', source_hashes=hashes,
        local_shape=[2, 10], screen_shape=[2, 10],
        fixture_kwargs=dict(screen_shape=[2, 10], synthetic_codec_control=True))
    prepared = replace(prepared, source=facade, fit=_immutable(fit),
        drawings=_immutable({label: {art: {name: expand(value)
            for name, value in drawing.items()} for art, drawing in drawings.items()}
            for label, drawings in prepared.drawings.items()}),
        states=_immutable({label: {art: expand(value) for art, value in states.items()}
            for label, states in prepared.states.items()}),
        contexts=None, buckets=None, prior=None, input_bindings=_immutable({}),
        source_report=_immutable(dict(schema='synthetic_codec_packets_v1',
            accepted_archive_replay_claimed=False)))
    pairs = []
    for frame, packet in controlled_pairs(data):
        view = replace(frame.candidate, image=color(frame.candidate.image),
            supported=expand(frame.candidate.supported),
            background=color(frame.candidate.background),
            unoccluded=expand(frame.candidate.unoccluded))
        source = observations[view.source_id]
        oracle = color(frame.oracle)
        if view.output_index == 1:
            # Known scalar result is source + .5*(25-5), not accepted +18.
            background, image, oracle = view.background.copy(), view.image.copy(), oracle.copy()
            background[view.supported] += 20
            image[view.supported] += 18
            oracle[view.supported] += 18
            view = replace(view, image=_readonly(image), background=_readonly(background))
            oracle = _readonly(oracle)
        frame = replace(frame, candidate=view, original_rgb=source.image,
            oracle=oracle, baseline_rgb=oracle,
            baseline_supported=expand(frame.baseline_supported),
            accepted_error=_readonly(np.abs(view.image-oracle).max(-1)))
        pairs.append((frame, replace(packet, accepted=view, source=source,
            source_fingerprint=hashes[str(view.source_id)])))
    return prepared, stage_control(prepared), pairs


def expected_media(pairs):
    """Independent fixed-fixture arithmetic and presentation, without the core."""
    original, result, comparison = [], [], []

    def bgr8(value):
        return np.clip(np.rint(value), 0, 255).astype(np.uint8)

    for frame, packet in pairs:
        view = packet.accepted
        current = view.image.copy()
        if view.output_index % 5:
            current[view.supported] = packet.source.image[view.supported]
            if view.output_index == 1:
                current[view.supported] += 10
        shown = bgr8(current)
        shown[~view.supported] = [25, 25, 255]
        if frame.source_changed:
            original.append(bgr8(frame.original_rgb))
        result.append(shown)
        panel = np.zeros((50, 20, 3), np.uint8)
        panel[48:, :10], panel[48:, 10:] = bgr8(frame.original_rgb), shown
        for x, label in ((12, 'ENTRY-GRAIN: ORIGINAL (24fps hold)'),
                (22, 'ORIGINAL-GLS ABLATION (60fps); red = unresolved')):
            cv2.putText(panel, label, (x, 31), cv2.FONT_HERSHEY_SIMPLEX,
                .60, (235, 235, 235), 1, cv2.LINE_AA)
        comparison.append(panel)
    return dict(original=original, result=result, comparison=comparison)


class OriginalGLSAblationMediaTests(unittest.TestCase):
    def test_real_six_videos_exact_pixels_clocks_and_complete_quality_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prepared, stage, pairs = even_codec_control(root)
            expected = expected_media(pairs)
            candidate = OriginalGLSAblation(stage['drawings'], outside_known=stage['outside_known'])
            output = root/'review'
            report = audit.audit_original_gls_case(prepared, iter(pairs), candidate,
                stage, output, key='entry-grain', corpus_sha256='1'*64,
                policy=dict(schema='tiny_actual_codec_control_v1'), video=True)

            self.assertEqual(report['status'], 'complete')
            self.assertTrue(report['regression_detected'])
            self.assertEqual(report['applied_pixel_occurrences'], 96*4)
            self.assertEqual(report['changed_pixel_occurrences'], 4)
            self.assertEqual(report['applied_bad'], 4)
            self.assertEqual(report['applied_max_error'], 8)
            for name in ('baseline_comparison', 'reference_comparison'):
                self.assertEqual(report[name]['common_newly_bad'], 4)
                self.assertEqual(report[name]['support_gained'], 0)
                self.assertEqual(report[name]['support_lost'], 0)
            self.assertEqual(audit.completion_failures({'entry-grain': report}), ['entry-grain'])
            self.assertEqual(report['clock'], dict(source_fps=24, source_frames=49,
                output_fps=60, output_frames=121))
            self.assertEqual(report['coincident_originals_verified'], 25)
            self.assertEqual(len(report['frames']), 121)
            self.assertEqual(len(report['source_anchors']), 49)
            self.assertEqual(read(output/'report.json'), report)
            self.assertEqual(len(audit.verify_case_outputs(output, report, video_requested=True)), 130)
            self.assertEqual({path.name for path in output.glob('*.mp4')},
                {name+suffix for name in expected for suffix in ('-rgb8.mp4', '-preview.mp4')})

            for role, supplied in expected.items():
                rate = Fraction(24 if role == 'original' else 60)
                count = 49 if role == 'original' else 121
                shape = (50, 20, 3) if role == 'comparison' else (2, 10, 3)
                raw_report, preview_report = report['exports'][role], report['previews'][role]
                raw_hash = sha(output/(role+'-rgb8.mp4'))
                expected_hash = hashlib.sha256(b''.join(frame.tobytes() for frame in supplied)).hexdigest()
                self.assertEqual(len(supplied), count)
                self.assertEqual(raw_report['input_pixel_sha256'], expected_hash)
                self.assertEqual(raw_report['decoded_pixel_sha256'], expected_hash)
                self.assertIs(raw_report['decoded_pixels_exact'], True)
                self.assertEqual(preview_report['source_file_sha256'], raw_hash)
                self.assertEqual(preview_report['source_decoded_pixel_sha256'], expected_hash)
                self.assertEqual(Path(preview_report['source']), output/(role+'-rgb8.mp4'))
                self.assertIs(preview_report['frame_count_preserved'], True)
                self.assertIs(preview_report['timing_preserved'], True)
                self.assertIs(preview_report['decoded_pixels_exact'], False)

                for lossy, registry in ((False, raw_report), (True, preview_report)):
                    with self.subTest(role=role, preview=lossy):
                        path = output/(role+('-preview.mp4' if lossy else '-rgb8.mp4'))
                        decoded = _decode_report(path, rate, shape)
                        self.assertEqual(Path(registry['path']), path)
                        for name, value in decoded.items():
                            self.assertEqual(registry[name], value, name)
                        self.assertEqual(decoded['frames'], count)
                        self.assertEqual(decoded['codec'], 'h264')
                        self.assertEqual(decoded['pixel_format'], 'yuv420p' if lossy else 'gbrp')
                        with av.open(str(path)) as container:
                            self.assertEqual(len(container.streams), 1)
                            stream = container.streams.video[0]
                            stream.codec_context.thread_count = 1
                            self.assertEqual(Fraction(stream.average_rate), rate)
                            frames = list(container.decode(stream))
                            self.assertEqual(len(frames), count)
                            self.assertEqual([frame.pts*frame.time_base for frame in frames],
                                [Fraction(index, rate) for index in range(count)])
                            for index, frame in enumerate(frames):
                                pixels = frame.to_ndarray(format='bgr24')
                                self.assertEqual(pixels.shape, shape)
                                if not lossy:
                                    np.testing.assert_array_equal(pixels, supplied[index])
                        self.assertEqual(sha(output/(role+'-rgb8.mp4')), raw_hash)

            # The encoded result must be the current replacement, not accepted RGB.
            np.testing.assert_array_equal(expected['result'][1][0, 8], [50, 54, 58])
            self.assertFalse(np.array_equal(expected['result'][1][0, 8],
                np.rint(pairs[1][0].candidate.image[0, 8]).astype(np.uint8)))
            np.testing.assert_array_equal(expected['result'][1][:, :8],
                np.broadcast_to(np.array([25, 25, 255], np.uint8), (2, 8, 3)))
            for index in range(0, 121, 5):
                source_id = index*24//60
                np.testing.assert_array_equal(expected['comparison'][index][48:, :10],
                    expected['original'][source_id])


if __name__ == '__main__':
    unittest.main()
