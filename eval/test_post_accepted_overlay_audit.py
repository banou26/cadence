from dataclasses import fields, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import ContextualCompositeResult
from cadence.inverse_drawing import _readonly
from cadence.opaque_component_overlay import overlay_clean_opaque_prior
from eval.test_accepted_context_stream import prepare_control, resources
from probes.accepted_context_stream import AcceptedContextFrame, CandidateContextView
from probes import post_accepted_overlay_audit as audit
from probes.regression_profile_stage import read, sha


def controlled_frames(data):
    """Referee packets for evaluator controls, not a claimed native V24 replay."""
    for index in range(121):
        source_id = index*24//60
        source = data.sources.observations[source_id]
        grain = np.float32(0 if data.sources.clean else .5)
        oracle = data.sources.render(index/60)+grain
        known = np.array([[False, False, False, False, True]])
        view = CandidateContextView(index, source_id, source.drawing_id,
            _readonly(np.zeros(2, int)), _readonly(oracle), _readonly(known),
            _readonly(data.sources.background_at(index/60)), _readonly(np.ones((1, 5), bool)))
        yield AcceptedContextFrame(view, source.image, _readonly(oracle),
            _readonly(oracle), _readonly(known), _readonly(np.zeros((1, 5), np.float32)),
            index == 0 or source_id != (index-1)*24//60, source.time, index % 5 == 0)


class RecordingVideo:
    """Unit-only writer double; no codec/actual native video claim."""
    instances = []

    def __init__(self, path, shape, rate, expected_frames):
        self.path, self.shape, self.rate, self.expected = Path(path), shape, rate, expected_frames
        self.frames = []
        self.instances.append(self)

    def __enter__(self):
        return self

    def write(self, frame):
        if frame.shape != (*self.shape, 3) or frame.dtype != np.uint8:
            raise ValueError('wrong video shape/type')
        self.frames.append(frame.copy())

    def __exit__(self, kind, _value, _traceback):
        if kind is not None:
            return False
        if len(self.frames) != self.expected:
            raise ValueError('incomplete video')
        self.path.write_bytes(('unit-only recording '+str(len(self.frames))).encode())
        self.report = dict(path=str(self.path.resolve()), file_sha256=sha(self.path),
            frames=len(self.frames), fps=self.rate)
        return False


def recording_preview(source, output):
    output.write_bytes(b'unit-only preview '+source.read_bytes())
    return dict(path=str(output.resolve()), file_sha256=sha(output),
        source=str(source.resolve()), source_file_sha256=sha(source))


class PostAcceptedOverlayAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.data = resources(self.path)
        self.prepared = prepare_control(self.data)
        self.output = self.path/'evaluation'
        self.calls = []
        RecordingVideo.instances = []

    def callback(self, bad=None):
        def apply(view):
            self.calls.append(view)
            self.assertIsInstance(view, CandidateContextView)
            self.assertFalse(any(name in {field.name for field in fields(view)}
                for name in ('oracle', 'accepted_error', 'baseline_rgb', 'source', 'referee')))
            mask = np.array([[True, False, False, False, False]])
            paint = np.zeros((1, 5, 3), np.float32)
            paint[0, 0] = 64 if bad is None or view.output_index != bad[0] else bad[1]
            matrix = np.eye(3)
            matrix[:2, 2] = view.position
            return overlay_clean_opaque_prior(view.image, view.supported, mask, paint,
                matrix, unoccluded=view.unoccluded, clean_confirmed=self.prepared.clean_confirmed,
                material_prior_enabled=True)
        return apply

    def run_case(self, candidate=None, frames=None, *, video=False):
        return audit.audit_post_accepted_case(self.prepared,
            controlled_frames(self.data) if frames is None else frames,
            self.callback() if candidate is None else candidate, self.output,
            key='entry-'+self.data.row[-1]['condition'], corpus_sha256='1'*64,
            policy=dict(schema='controlled_overlay_v1'), video=video)

    def test_complete_exact_additions_split_source_anchors_and_intermediates(self):
        before = {name: value.tobytes() for name, value in self.prepared.drawings['current']['a'].items()}
        report = self.run_case()
        self.assertEqual(len(self.calls), 121)
        self.assertEqual(report['added_pixel_occurrences'], 121)
        self.assertEqual(report['added_source_anchor_occurrences'], 25)
        self.assertEqual(report['added_intermediate_occurrences'], 96)
        self.assertEqual(report['added_nonzero_error'], 0)
        self.assertEqual(report['added_max_error'], 0)
        self.assertFalse(report['added_exactness_failed'])
        self.assertFalse(report['regression_detected'])
        self.assertEqual([row['source_id'] for row in report['source_anchors']], list(range(49)))
        self.assertEqual(read(self.output/'report.json'), report)
        self.assertEqual(before, {name: value.tobytes() for name, value in self.prepared.drawings['current']['a'].items()})
        with np.load(self.output/'current-a.npz', allow_pickle=False) as archive:
            self.assertEqual(set(archive.files), set(before) | {'state'})
            for name in before:
                self.assertEqual(archive[name].tobytes(), before[name])
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=False)), 124)
        self.assertEqual(audit.completion_failures({'entry-clean': report}), ([], []))

    def test_subthreshold_quality_failure_still_finishes_all_maps_and_six_exports(self):
        with patch.object(audit, 'CheckedVideo', RecordingVideo), \
                patch.object(audit, 'compatible_preview', recording_preview):
            report = self.run_case(self.callback((1, 64.5)), video=True)
        self.assertEqual(len(self.calls), 121)
        self.assertEqual([len(value.frames) for value in RecordingVideo.instances], [49, 121, 121])
        self.assertEqual(len(report['exports']), 3)
        self.assertEqual(len(report['previews']), 3)
        self.assertEqual(report['added_nonzero_error'], 1)
        self.assertEqual(report['added_max_error'], .5)
        self.assertTrue(report['added_exactness_failed'])
        self.assertFalse(report['regression_detected'])
        self.assertEqual(report['added_by_time']['source_anchor']['nonzero_error'], 0)
        self.assertEqual(report['added_by_time']['intermediate']['nonzero_error'], 1)
        self.assertEqual(audit.completion_failures({'entry-clean': report}), ([], ['entry-clean']))
        self.assertEqual(len(audit.verify_case_outputs(self.output, report, video_requested=True)), 130)

    def test_ordinary_regression_also_returns_complete_failed_report(self):
        report = self.run_case(self.callback((1, 72)))
        self.assertTrue(report['regression_detected'])
        self.assertTrue(report['added_exactness_failed'])
        self.assertEqual(report['added_max_error'], 8)
        self.assertEqual(len(report['frames']), 121)
        self.assertEqual(audit.completion_failures({'entry-clean': report}), (['entry-clean'], ['entry-clean']))

    def test_grain_noop_preserves_every_map_and_has_no_additions(self):
        self.data = resources(self.path, clean=False)
        self.prepared = prepare_control(self.data)
        report = self.run_case()
        self.assertEqual(report['added_pixel_occurrences'], 0)
        self.assertIsNone(report['added_max_error'])
        self.assertFalse(report['regression_detected'])
        for row in report['frames']:
            self.assertEqual(row['current_sha256'], row['accepted_sha256'])
            self.assertEqual(row['support_sha256'], row['accepted_support_sha256'])

    def test_original_anchor_rgb_change_is_integrity_failure_not_completed_quality_report(self):
        with self.assertRaisesRegex(ValueError, 'coincident original anchor RGB'):
            self.run_case(self.callback((0, 65)))
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(len(self.calls), 1)

    def test_protected_or_invisible_changes_and_malformed_result_fail_closed(self):
        frame = next(controlled_frames(self.data))
        for case in ('protected', 'invisible', 'nan', 'outside'):
            with self.subTest(case=case):
                view = frame.candidate
                if case == 'invisible':
                    view = replace(view, unoccluded=_readonly(np.zeros((1, 5), bool)))
                image, known, applied = view.image.copy(), view.supported.copy(), np.zeros((1, 5), bool)
                if case in ('protected', 'invisible'):
                    where = 4 if case == 'protected' else 0
                    image[0, where] += 1
                    applied[0, where], known[0, where] = True, True
                elif case == 'nan':
                    image[0, 0] = np.nan
                else:
                    image[0, 0] += 1
                value = ContextualCompositeResult(image, known, applied, {})
                with self.assertRaises(ValueError):
                    audit._result(value, view, clean=True)

    def test_referee_packet_mismatch_is_rejected_before_candidate(self):
        first = next(controlled_frames(self.data))
        bad = replace(first, accepted_error=np.ones((1, 5), np.float32))
        with self.assertRaisesRegex(ValueError, 'referee error'):
            self.run_case(frames=[bad])
        self.assertFalse(self.calls)
        self.assertFalse((self.output/'report.json').exists())

    def test_truncated_stream_and_trailing_provenance_failure_are_not_complete(self):
        frames = list(controlled_frames(self.data))
        with self.assertRaisesRegex(ValueError, 'ended before'):
            self.run_case(frames=frames[:-1])
        self.assertFalse((self.output/'report.json').exists())
        self.output = self.path/'late-failure'

        def late_failure():
            yield from frames
            raise ValueError('late accepted reference closure failed')

        with self.assertRaisesRegex(ValueError, 'late accepted reference'):
            self.run_case(frames=late_failure())
        self.assertFalse((self.output/'report.json').exists())

    def test_grain_mutation_is_refused_even_when_color_is_numerically_correct(self):
        frame = next(controlled_frames(self.data))
        view = frame.candidate
        applied = np.array([[True, False, False, False, False]])
        value = ContextualCompositeResult(view.image, view.supported | applied, applied, {})
        with self.assertRaisesRegex(ValueError, 'grain RGB or support changed'):
            audit._result(value, view, clean=False)

    def test_invalid_entry_arguments_do_not_consume_frames(self):
        def forbidden():
            raise AssertionError('must not consume frames')
            yield

        for changes in ({'video': 1}, {'key': 'desk-clean'}, {'policy': None}, {'corpus_sha256': 'bad'}):
            kwargs = dict(key='entry-clean', corpus_sha256='1'*64, policy={}, video=False)
            kwargs.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit.audit_post_accepted_case(self.prepared, forbidden(), self.callback(), self.output, **kwargs)

    def test_policy_snapshot_and_completion_count_contract_are_stable(self):
        policy = dict(schema='controlled_overlay_v1', nested=dict(enabled=True))
        base_callback = self.callback()

        def mutate_callers_policy(view):
            policy['nested']['enabled'] = False
            return base_callback(view)

        report = audit.audit_post_accepted_case(self.prepared, controlled_frames(self.data),
            mutate_callers_policy, self.output, key='entry-clean', corpus_sha256='1'*64,
            policy=policy)
        self.assertIs(report['policy']['nested']['enabled'], True)
        for changes in (dict(added_source_anchor_occurrences=-1),
                dict(added_nonzero_error=122, added_exactness_failed=True),
                dict(regression_detected=1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                audit.completion_failures({'entry-clean': dict(report, **changes)})


if __name__ == '__main__':
    unittest.main()
