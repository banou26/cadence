from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.composite_identity import RESIDUAL_POLICY, overlay_composite_identity
from cadence.contextual_composite import ContextualCompositeResult, observation_fingerprint
from cadence.inverse_drawing import _readonly
from eval.test_accepted_context_stream import prepare_control, resources
from eval.test_post_accepted_overlay_audit import (RecordingVideo, controlled_frames,
    recording_preview)
from probes.accepted_opaque_stream import IdentityCandidateView
from probes import composite_identity_audit as audit
from probes.regression_profile_stage import read


def controlled_pairs(data):
    for frame in controlled_frames(data):
        source = data.sources.observations[frame.candidate.source_id]
        yield frame, IdentityCandidateView(frame.candidate, source, observation_fingerprint(source))


def identity(packet):
    view = packet.accepted
    matrix = np.eye(3)
    matrix[:2, 2] = view.position
    return overlay_composite_identity(view.image, view.supported, packet.source,
        source_fingerprint=packet.source_fingerprint, output_index=view.output_index,
        source_fps=24, output_fps=60, drawing_id=view.drawing_id, matrix=matrix,
        background=view.background, unoccluded=view.unoccluded,
        residual_policy=RESIDUAL_POLICY, identity_enabled=True)


class CompositeIdentityAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = resources(self.root)
        self.prepared = prepare_control(self.data)
        self.output = self.root/'review'
        self.calls = []
        RecordingVideo.instances = []

    def candidate(self, packet):
        self.assertIsInstance(packet, IdentityCandidateView)
        self.assertEqual({f.name for f in fields(packet)}, {'accepted', 'source', 'source_fingerprint'})
        self.assertFalse(hasattr(packet.source, 'render'))
        self.calls.append(packet)
        return identity(packet)

    def run_case(self, *, frames=None, callback=None, video=False):
        return audit.audit_composite_identity_case(self.prepared,
            controlled_pairs(self.data) if frames is None else frames,
            self.candidate if callback is None else callback, self.output,
            key='entry-'+self.data.row[-1]['condition'], corpus_sha256='1'*64,
            policy=dict(schema='controlled_identity_v1'), video=video)

    def test_complete_clean_case_exact_and_separate_temporal_counts(self):
        report = self.run_case()
        self.assertEqual(len(self.calls), 121)
        self.assertEqual(report['added_source_anchor_occurrences'], 100)
        self.assertEqual(report['added_intermediate_occurrences'], 288)
        self.assertEqual(report['added_pixel_occurrences'], 388)
        self.assertEqual(report['added_nonzero_error'], 0)
        self.assertEqual(report['added_max_error'], 0)
        self.assertFalse(report['regression_detected'])
        self.assertEqual(report['baseline_comparison']['current_unknown'], 96)
        self.assertEqual(read(self.output/'report.json'), report)
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=False)), 124)
        for art in ('a', 'b'):
            with np.load(self.output/('current-'+art+'.npz'), allow_pickle=False) as archive:
                for name, value in self.prepared.drawings['current'][art].items():
                    self.assertEqual(archive[name].tobytes(), value.tobytes())

    def test_grain_support_is_allowed_only_for_exact_source_identity(self):
        self.data = resources(self.root, clean=False)
        self.prepared = prepare_control(self.data)
        report = self.run_case()
        self.assertEqual(report['added_pixel_occurrences'], 388)
        self.assertEqual(report['added_nonzero_error'], 0)
        self.assertTrue(report['grain_supported_pixels_unchanged'])
        self.assertNotIn('grain_pixels_and_support_unchanged', report)
        for row in report['frames']:
            self.assertEqual(row['current_sha256'], row['accepted_sha256'])

    def test_exactness_failure_still_finishes_all_maps_and_six_exports(self):
        def altered_referee():
            for frame, packet in controlled_pairs(self.data):
                if frame.candidate.output_index == 1:
                    oracle = frame.oracle.copy()
                    oracle[0, 0] += .5
                    frame = replace(frame, oracle=_readonly(oracle),
                        accepted_error=_readonly(np.abs(frame.candidate.image-oracle).max(-1)))
                yield frame, packet
        with patch.object(audit, 'CheckedVideo', RecordingVideo), \
                patch.object(audit, 'compatible_preview', recording_preview):
            report = self.run_case(frames=altered_referee(), video=True)
        self.assertEqual(len(self.calls), 121)
        self.assertEqual([len(v.frames) for v in RecordingVideo.instances], [49, 121, 121])
        self.assertEqual((len(report['exports']), len(report['previews'])), (3, 3))
        self.assertEqual(report['added_nonzero_error'], 1)
        self.assertEqual(report['added_max_error'], .5)
        self.assertTrue(report['added_exactness_failed'])
        self.assertFalse(report['regression_detected'])
        self.assertEqual(audit.completion_failures({'entry-clean': report}), ([], ['entry-clean']))
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=True)), 130)

    def test_output_guard_rejects_subset_protected_or_nonoriginal_changes(self):
        _, packet = list(controlled_pairs(self.data))[1]
        good = identity(packet)
        for failure in ('subset', 'protected', 'source_rgb', 'outside', 'dropped', 'nonfinite'):
            image, known, applied = good.image.copy(), good.supported.copy(), good.applied.copy()
            if failure == 'subset':
                applied[0, 0] = known[0, 0] = False
            elif failure == 'protected':
                applied[0, 4] = True
            elif failure == 'source_rgb':
                image[0, 0] += 1
            elif failure == 'outside':
                image[0, 2] += 1
            elif failure == 'dropped':
                known[0, 4] = False
            else:
                image[0, 0] = np.nan
            with self.subTest(failure=failure), self.assertRaises(ValueError):
                audit._result(ContextualCompositeResult(image, known, applied, {}), packet, anchor=False)

    def test_nonanchor_occluded_pixel_is_not_admitted(self):
        _, packet = list(controlled_pairs(self.data))[1]
        visible = packet.accepted.unoccluded.copy()
        visible[0, 0] = False
        hidden = replace(packet, accepted=replace(packet.accepted, unoccluded=_readonly(visible)))
        audit._result(identity(hidden), hidden, anchor=False)
        with self.assertRaises(ValueError):
            audit._result(identity(packet), hidden, anchor=False)

    def test_wrong_source_fingerprint_or_detached_view_fails_before_callback(self):
        frame, packet = next(controlled_pairs(self.data))
        for bad in (replace(packet, source_fingerprint='0'*64),
                    replace(packet, source=replace(packet.source, image=packet.source.image+1)),
                    replace(packet, accepted=replace(packet.accepted))):
            with self.assertRaisesRegex(ValueError, 'identity|source'):
                audit._identity_view(bad, frame, self.prepared)
        bad = replace(packet, source_fingerprint='0'*64)
        with self.assertRaises(ValueError):
            self.run_case(frames=[(frame, bad)])
        self.assertFalse(self.calls)
        self.assertFalse((self.output/'report.json').exists())

    def test_anchor_rgb_change_is_integrity_failure(self):
        def bad(packet):
            result = identity(packet)
            image = result.image.copy()
            image[0, 0] += 1
            return replace(result, image=image)
        with self.assertRaises(ValueError):
            self.run_case(callback=bad)
        self.assertFalse((self.output/'report.json').exists())

    def test_missing_frames_or_late_source_failure_never_complete(self):
        pairs = list(controlled_pairs(self.data))
        with self.assertRaisesRegex(ValueError, 'ended before'):
            self.run_case(frames=pairs[:-1])
        self.assertFalse((self.output/'report.json').exists())
        self.output = self.root/'late-failure'
        def late():
            yield from pairs
            raise ValueError('late source mutation')
        with self.assertRaisesRegex(ValueError, 'late source mutation'):
            self.run_case(frames=late())
        self.assertFalse((self.output/'report.json').exists())

    def test_referee_error_mismatch_is_not_an_identity_decision(self):
        frame, packet = next(controlled_pairs(self.data))
        bad = replace(frame, accepted_error=np.ones((1, 5), np.float32))
        with self.assertRaisesRegex(ValueError, 'referee error'):
            self.run_case(frames=[(bad, packet)])
        self.assertFalse(self.calls)


if __name__ == '__main__':
    unittest.main()
