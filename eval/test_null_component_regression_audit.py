from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from cadence.contextual_buckets import fit_contextual_buckets
from cadence.inverse_drawing import CompositeObservation
from probes.audit_null_component_regression import (apply_after_reference, replay_buckets,
    verify_preservation, verify_reference_frame, verify_case_outputs, completion_failures)
from probes.audit_occupancy_graph import array_sha
from probes.regression_profile_stage import sha
from probes.run_regression import atomic_json
from probes.v15_scene_pipeline import SceneStream


class NullPriorAuditTests(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(36, dtype=np.float32).reshape(3, 4, 3)
        self.known = np.ones((3, 4), bool)
        self.known[0, 1] = False
        self.position = np.array([2., 3.])
        self.row = dict(output_index=3, source_id=1, drawing_id='a', query_translation=[2., 3.],
            current_sha256=array_sha(self.image), support_sha256=array_sha(self.known),
            baseline_sha256=array_sha(self.image), baseline_support_sha256=array_sha(self.known))
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.error = np.zeros_like(self.known, dtype=np.float32)
        target = self.directory/'map.npz'
        np.savez_compressed(target, error=self.error, known=self.known)
        self.row['error_map'] = dict(path=target.name, sha256=sha(target))
        self.map_args = dict(accepted_error=self.error, reference_path=self.directory/'report.json')

    def arguments(self, row=None):
        return (3, 1, 'a', self.position, self.image, self.known, self.image, self.known,
                self.row if row is None else row)

    def test_exact_accepted_replay_precedes_overlay_callback(self):
        callback = Mock(return_value='candidate')
        self.assertEqual(apply_after_reference(*self.arguments(), callback, **self.map_args), 'candidate')
        callback.assert_called_once_with()

    def test_nonzero_prior_error_fails_even_without_standing_regression(self):
        cases = dict(clean=dict(regression_detected=False, prior_added_nonzero_error=1, prior_exactness_failed=True),
            grain=dict(regression_detected=False, prior_added_nonzero_error=0, prior_exactness_failed=False))
        self.assertEqual(completion_failures(cases), ([], ['clean']))
        cases['clean']['prior_exactness_failed'] = False
        with self.assertRaises(ValueError):
            completion_failures(cases)

    def test_each_reference_mismatch_prevents_candidate_call(self):
        for field in self.row:
            if field == 'error_map':
                continue
            bad = dict(self.row)
            if field.endswith('sha256'):
                bad[field] = '0'*64
            elif field == 'query_translation':
                bad[field] = [2., 4.]
            elif field == 'drawing_id':
                bad[field] = 'b'
            else:
                bad[field] += 1
            callback = Mock()
            with self.subTest(field=field), self.assertRaises(ValueError):
                apply_after_reference(*self.arguments(bad), callback, **self.map_args)
            callback.assert_not_called()

    def test_mismatched_full_map_prevents_candidate_callback(self):
        callback = Mock()
        wrong = self.error.copy(); wrong[1, 1] = 1
        with self.assertRaisesRegex(ValueError, 'full error/support map'):
            apply_after_reference(*self.arguments(), callback,
                **dict(self.map_args, accepted_error=wrong))
        callback.assert_not_called()

    def test_changed_full_map_hash_prevents_candidate_callback(self):
        callback = Mock()
        np.savez_compressed(self.directory/'map.npz', error=self.error+1, known=self.known)
        with self.assertRaises(ValueError):
            apply_after_reference(*self.arguments(), callback, **self.map_args)
        callback.assert_not_called()

    def test_replay_checks_float_bits_not_just_color_equality(self):
        self.image[0, 0, 0] = -0.
        with self.assertRaises(ValueError):
            verify_reference_frame(*self.arguments())

    def test_only_new_support_changes_are_allowed(self):
        applied = np.zeros_like(self.known); applied[0, 1] = True
        result = self.image.copy(); result[applied] = 99
        verify_preservation(result, self.known | applied, applied, self.image, self.known, clean=True)
        result[1, 1] += 1
        with self.assertRaises(ValueError):
            verify_preservation(result, self.known | applied, applied, self.image, self.known, clean=True)

    def test_grain_rejects_even_exact_color_support_gain(self):
        applied = ~self.known
        with self.assertRaises(ValueError):
            verify_preservation(self.image, self.known | applied, applied, self.image, self.known, clean=False)
        verify_preservation(self.image, self.known, np.zeros_like(self.known), self.image, self.known, clean=False)

    def test_preservation_rejects_support_loss_and_touching_known(self):
        for known, applied in ((np.zeros_like(self.known), np.zeros_like(self.known)),
                               (self.known, self.known)):
            with self.assertRaises(ValueError):
                verify_preservation(self.image, known, applied, self.image, self.known, clean=True)

    def test_bucket_replay_normalizes_real_shaped_original_wrappers(self):
        observations = []
        for source_id in range(6):
            identity = 'a' if source_id < 3 else 'b'
            bg = np.full((3, 4, 3), source_id, np.float32)
            obs = CompositeObservation(source_id, identity, source_id/24, bg.copy(), bg,
                np.eye(3), np.ones((3, 4), bool))
            observations.append(SimpleNamespace(**vars(obs)))
        facade = SimpleNamespace(source_ids=tuple(range(6)), drawing_ids=('a', 'b'),
            local_shape=(3, 4), screen_shape=(3, 4),
            source_observation=observations.__getitem__, drawing_id_at_source=lambda i: observations[i].drawing_id)
        stream = SceneStream(facade)
        stream.freeze()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'fit.json'
            meta = dict(independent_clean_confirmed=True, files={}, reports={})
            drawings = {}
            for identity in ('a', 'b'):
                mask = np.ones((3, 4), bool)
                evidence = fit_contextual_buckets(stream(identity), (3, 4), candidate_mask=mask,
                    zero_noise_confirmed=True, zero_noise_provenance='unit-test clean fixture')
                target = path.parent/('bucket-'+identity+'.npz')
                np.savez_compressed(target, **evidence.to_arrays())
                meta['files'][identity] = dict(path=target.name, sha256=sha(target))
                meta['reports'][identity] = evidence.summary()
                drawings[identity] = dict(supported=~mask)
            result = replay_buckets(path, meta, drawings, stream)
            self.assertEqual(set(result), {'a', 'b'})
            stream.verify()
            drawings['a']['supported'][0, 0] = True
            with self.assertRaises(ValueError):
                replay_buckets(path, meta, drawings, stream)


class NullPriorOutputBindingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)
        (self.output/'maps').mkdir()
        self.report = dict(status='complete', canonical_files={}, frames=[], exports={}, previews={})
        for identity in ('a', 'b'):
            target = self.output/('current-'+identity+'.npz')
            np.savez_compressed(target, alpha=np.zeros((1, 1), np.float32))
            self.report['canonical_files'][identity] = dict(path=target.name, sha256=sha(target))
        for index in range(121):
            target = self.output/'maps'/f'{index:05d}.npz'
            np.savez_compressed(target, error=np.zeros((1, 1), np.float32), known=np.ones((1, 1), bool))
            self.report['frames'].append(dict(output_index=index,
                error_map=dict(path='maps/'+target.name, sha256=sha(target))))
        self.save()

    def save(self):
        atomic_json(self.output/'report.json', self.report)

    def test_complete_maps_and_canonical_hashes_are_checked(self):
        bindings = verify_case_outputs(self.output, self.report, video_requested=False)
        self.assertEqual(len(bindings), 124)
        np.savez_compressed(self.output/'maps/00075.npz', error=np.ones((1, 1), np.float32))
        with self.assertRaises(ValueError):
            verify_case_outputs(self.output, self.report, video_requested=False)

    def test_changed_report_and_missing_canonical_are_rejected(self):
        atomic_json(self.output/'report.json', dict(self.report, status='changed'))
        with self.assertRaises(ValueError):
            verify_case_outputs(self.output, self.report, video_requested=False)
        self.save()
        (self.output/'current-b.npz').unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            verify_case_outputs(self.output, self.report, video_requested=False)

    def test_video_request_is_strict_and_complete(self):
        for flag in (True, 1, None):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                verify_case_outputs(self.output, self.report, video_requested=flag)

    def test_video_preview_must_reference_its_bound_master(self):
        for name in ('original', 'result', 'comparison'):
            raw, preview = self.output/(name+'-rgb8.mp4'), self.output/(name+'-preview.mp4')
            # Hash-bound stand-ins suffice for this registry test; decoding is the video writer's job.
            raw.write_bytes(b'raw '+name.encode('ascii'))
            preview.write_bytes(b'preview '+name.encode('ascii'))
            self.report['exports'][name] = dict(path=str(raw), file_sha256=sha(raw))
            self.report['previews'][name] = dict(path=str(preview), file_sha256=sha(preview),
                source=str(raw), source_file_sha256=sha(raw))
        self.save()
        self.assertEqual(len(verify_case_outputs(self.output, self.report, video_requested=True)), 130)
        self.report['previews']['result']['source'] = str(self.output/'original-rgb8.mp4')
        self.save()
        with self.assertRaisesRegex(ValueError, 'preview-source'):
            verify_case_outputs(self.output, self.report, video_requested=True)


if __name__ == '__main__':
    unittest.main()
