from pathlib import Path
from concurrent.futures import Future
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from probes import audit_v15_scenes as audit
from cadence.inverse_drawing import CompositeObservation


class SceneAuditTests(unittest.TestCase):
    def test_workers_are_bounded_before_dispatch_or_verification(self):
        with TemporaryDirectory() as temporary:
            for workers in (0, 4, -1, 1.0, True, '2'):
                with self.subTest(workers=workers), patch.object(audit, 'case_worker') as worker, patch.object(audit, 'verify_suite') as verify:
                    with self.assertRaises(ValueError):
                        audit.evaluate_cases({}, Path(temporary), video=False, workers=workers)
                    with self.assertRaises(ValueError):
                        audit.run(SimpleNamespace(run=Path('/unused'), out=Path(temporary)/'new', video=False, workers=workers))
                    worker.assert_not_called()
                    verify.assert_not_called()

    def test_serial_and_spawn_dispatch_preserve_case_results_and_order(self):
        cases = {key: (Path('/input')/key, {'identity': key}) for key in ('z', 'a', 'm')}
        tasks = []
        def worker(task):
            tasks.append(task)
            return task[0], dict(totals={'count': ord(task[0])}, worst={'maximum': 2})
        pool = MagicMock()
        pool.__enter__.return_value = pool
        def submit(function, task):
            future = Future()
            future.set_result(function(task))
            return future
        pool.submit.side_effect = submit
        with patch.object(audit, 'case_worker', side_effect=worker), patch('builtins.print'):
            serial = audit.evaluate_cases(cases, Path('/out'), video=True, workers=1)
            with patch.object(audit, 'ProcessPoolExecutor', return_value=pool) as executor, patch.object(audit, 'as_completed', side_effect=lambda fs: reversed(fs)):
                parallel = audit.evaluate_cases(cases, Path('/out'), video=True, workers=3)
        self.assertEqual(serial, parallel)
        self.assertEqual(list(parallel), ['a', 'm', 'z'])
        self.assertEqual(executor.call_args.kwargs['max_workers'], 3)
        self.assertEqual(executor.call_args.kwargs['mp_context'].get_start_method(), 'spawn')
        self.assertEqual([task[3] for task in tasks[:3]], [Path('/out')/key for key in ('a', 'm', 'z')])
        self.assertTrue(all(task[4] for task in tasks))
        pool.__exit__.assert_called_once()

    def test_failed_worker_cancels_queued_cases_and_closes_pool(self):
        failed, queued = Future(), Future()
        failed.set_exception(ValueError('case failed'))
        pool = MagicMock()
        pool.__enter__.return_value = pool
        pool.submit.side_effect = [failed, queued]
        with patch.object(audit, 'ProcessPoolExecutor', return_value=pool), patch.object(audit, 'as_completed', return_value=iter([failed])):
            with self.assertRaisesRegex(ValueError, 'case failed'):
                audit.evaluate_cases({'a': (Path('/a'), {}), 'b': (Path('/b'), {})}, Path('/out'), video=False, workers=2)
        self.assertTrue(queued.cancelled())
        pool.__exit__.assert_called_once()

    def test_parent_freezes_inputs_and_checks_own_copies_before_and_after_dispatch(self):
        for corrupt_after in (False, True):
            with self.subTest(corrupt_after=corrupt_after), TemporaryDirectory() as temporary:
                root = Path(temporary)
                source = root/'code'
                source.mkdir()
                (source/'producer.py').write_text('original producer\n')
                args = SimpleNamespace(run=root/'run', out=root/'out', video=True, workers=3)
                args.run.mkdir()
                audit.write(args.run/'all-fits-frozen.json', {'complete': True})
                marker = {'producers': {'producer.py': audit.sha(source/'producer.py')}}
                binding = (marker, {}, {'input': 'fixed'})
                def dispatch(cases, output, *, video, workers):
                    frozen = audit.read(output/'audit-inputs-frozen.json')
                    self.assertTrue(frozen['all_six_fits_bound_before_oracle'])
                    self.assertEqual(frozen['case_workers'], 3)
                    copied = output/'producers'/'producer.py'
                    self.assertEqual(frozen['audit_producer_copies'][str(copied.resolve())], audit.sha(copied))
                    self.assertTrue(video)
                    self.assertEqual(workers, 3)
                    if corrupt_after:
                        copied.write_text('changed after dispatch\n')
                    return {}
                with patch.object(audit, 'ROOT', source), patch.object(audit, 'verify_suite', return_value=binding) as verify, patch.object(audit, 'evaluate_cases', side_effect=dispatch) as evaluate:
                    if corrupt_after:
                        with self.assertRaisesRegex(ValueError, 'archived audit producer changed'):
                            audit.run(args)
                        self.assertFalse((args.out/'report.json').exists())
                    else:
                        audit.run(args)
                        self.assertEqual(audit.read(args.out/'report.json')['status'], 'complete')
                    self.assertEqual(verify.call_count, 2)
                    evaluate.assert_called_once()

    def test_corrupt_audit_copy_blocks_any_case_dispatch(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(run=root/'run', out=root/'out', video=False, workers=2)
            marker = {'producers': {'producer.py': 'incorrect hash'}}
            def corrupt_copy(source, destination):
                destination.write_text('wrong bytes\n')
            with patch.object(audit, 'verify_suite', return_value=(marker, {}, {})), patch.object(audit.shutil, 'copyfile', side_effect=corrupt_copy), patch.object(audit, 'evaluate_cases') as evaluate:
                with self.assertRaisesRegex(ValueError, 'archived audit producer changed'):
                    audit.run(args)
                evaluate.assert_not_called()
                self.assertFalse((args.out/'audit-inputs-frozen.json').exists())

    def test_role_spelling_normalization_cannot_reclassify_a_scene(self):
        self.assertEqual(audit.normalized_role('holdout'), 'heldout')
        self.assertEqual(audit.normalized_role('heldout'), 'heldout')
        self.assertNotEqual(audit.normalized_role('development'), audit.ROLES['coast'])
        with self.assertRaises(ValueError):
            audit.normalized_role('new-development')

    def test_all_six_cases_required_before_factory_or_output(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(run=root/'run', out=root/'out', video=False)
            partial = dict(cases={'platform-clean': {}}, all_candidates_fixed_before_any_oracle_scoring=True)
            with patch.object(audit, 'read', return_value=partial), patch.object(audit, 'audit_case') as render:
                with self.assertRaises(ValueError):
                    audit.run(args)
                render.assert_not_called()
                self.assertFalse(args.out.exists())

    def test_existing_output_refuses_before_verification(self):
        with TemporaryDirectory() as temporary:
            args = SimpleNamespace(run=Path('/unused'), out=Path(temporary), video=False)
            with patch.object(audit, 'verify_suite') as verify:
                with self.assertRaises(ValueError):
                    audit.run(args)
                verify.assert_not_called()

    def test_unknown_is_separate_not_a_successful_error_pixel(self):
        error = np.array([[9., 20., 3.]])
        old = np.array([[2., 30., 8.]])
        known = np.array([[True, False, True]])
        alpha = np.array([[1., .5, 0.]])
        counts, mats, fresh, regions, mechanisms, bad, new = audit.frame_counts(error, old, error, known,
            alpha, np.repeat(error[..., None], 3, -1), np.zeros((1, 3, 3)))
        self.assertEqual(counts['current_bad'], 1)
        self.assertEqual(counts['unknown'], 1)
        self.assertEqual(counts['unknown_current_over4'], 1)
        self.assertEqual(counts['newly_bad'], 1)
        self.assertEqual(counts['resolved'], 1)
        self.assertEqual(mats['opaque'], 1)
        self.assertEqual(regions['fractional']['unknown'], 1)
        self.assertIsNone(regions['fractional']['current_max'])

    def test_detail_limit_does_not_rewrite_full_bad_mask(self):
        bad = np.ones((3, 4), bool)
        before = bad.copy()
        selected = audit.bounded_bad_mask(bad, np.arange(12).reshape(3, 4), limit=3)
        self.assertEqual(int(selected.sum()), 3)
        self.assertEqual(np.flatnonzero(selected).tolist(), [9, 10, 11])
        np.testing.assert_array_equal(bad, before)

    def test_own_integer_geometry_preserves_source_art_clock(self):
        matrices = [np.array([[1., 0., 3*i], [0., 1., 2.], [0., 0., 1.]]) for i in range(49)]
        identities = ['a' if i < 2 else 'b' for i in range(49)]
        donor, identity, xy = audit.geometry(4, matrices, identities)
        self.assertEqual((donor, identity), (1, 'a'))
        np.testing.assert_array_equal(xy, [5, 2])
        donor, identity, xy = audit.geometry(5, matrices, identities)
        self.assertEqual((donor, identity), (2, 'b'))
        np.testing.assert_array_equal(xy, [6, 2])

    def test_unknown_exterior_does_not_become_confirmed_background(self):
        drawing = dict(alpha=np.ones((1, 1), np.float32), premultiplied=np.ones((1, 1, 3), np.float32), supported=np.ones((1, 1), bool))
        b = np.zeros((2, 3, 3), np.float32)
        front_a = np.zeros((2, 3), np.float32)
        _, known = audit.compose(drawing, [1, 0], b, b, front_a, False)
        self.assertEqual(int(known.sum()), 1)
        front_a[1, 2] = 1
        _, covered = audit.compose(drawing, [1, 0], b, b, front_a, False)
        self.assertEqual(int(covered.sum()), 2)
        _, exterior = audit.compose(drawing, [1, 0], b, b, front_a, True)
        self.assertTrue(exterior.all())

    def test_suite_owned_path_cannot_escape(self):
        with self.assertRaises(ValueError):
            audit.inside('../outside', Path('/tmp/suite'))

    def test_registered_counts_separate_viewport_crop_from_occlusion(self):
        count = np.zeros((2, 3), np.int64)
        visible = np.array([[True, False, True], [True, True, True]])
        audit.add_observed_count(count, visible, [-1, 0])
        np.testing.assert_array_equal(count, [[0, 1, 0], [0, 1, 1]])
        audit.add_observed_count(count, visible, [2, 0])
        np.testing.assert_array_equal(count, [[1, 1, 0], [1, 1, 1]])

    def test_tiny_supplied_array_renderer_preserves_colored_grain_and_all_anchors(self):
        # This is a renderer-only control, not a fitted or real v15 scene.
        class TinyCase:
            scene_role = 'development'
            source_ids = range(49)
            source_fps = 24
            local_shape = (2, 2)
            screen_shape = (4, 6)
            def __init__(self):
                self.truth = self
                self.alpha = {i: np.ones((2, 2), np.float32) for i in ('a', 'b')}
                self.premultiplied = {i: np.full((2, 2, 3), value, np.float32) for i, value in (('a', 100), ('b', 120))}
                self.thin_appendage = {i: np.zeros((2, 2), bool) for i in ('a', 'b')}
                self._occluder = np.zeros((4, 6, 3), np.float32), np.zeros((4, 6), np.float32)
            def spec(self):
                return {'scope': 'tiny renderer-only test'}
            def drawing_id_at_source(self, i):
                return 'a' if (i//6) % 2 == 0 else 'b'
            def source_local_to_screen(self, i):
                return np.eye(3)
            def background_at(self, time):
                return np.full((4, 6, 3), 80, np.float32)
            def render(self, time):
                image = self.background_at(time)
                identity = self.drawing_id_at_source(min(48, int(np.floor(time*24+1e-9))))
                image[:2, :2] = self.premultiplied[identity]
                return image
            def source_observation(self, i):
                time = i/24
                image = self.render(time)+np.array([1, -2, 3], np.float32)
                return CompositeObservation(i, self.drawing_id_at_source(i), time, image,
                    self.background_at(time), np.eye(3), np.ones((4, 6), bool))
        case = TinyCase()
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fit = dict(scene_id='platform', condition='grain', role='development', fixture_kwargs={},
                source_hashes={str(i): audit._observation_hash(case.source_observation(i)) for i in range(49)},
                outside_known={'a': True, 'b': True}, files={})
            for stage in ('baseline', 'current'):
                for identity in ('a', 'b'):
                    name = stage+'-'+identity
                    path = directory/(name+'.npz')
                    np.savez(path, premultiplied=case.premultiplied[identity], alpha=case.alpha[identity],
                        supported=np.ones((2, 2), bool), observation_count=np.full((2, 2),
                            sum(case.drawing_id_at_source(i) == identity for i in range(49)), np.int32),
                        information_ratio=np.ones((2, 2), np.float32))
                    fit['files'][name] = {'path': path.name}
                    name = stage+'-diagnostics-'+identity
                    path = directory/(name+'.npz')
                    np.savez(path, state=np.ones((2, 2), np.int8))
                    fit['files'][name] = {'path': path.name}
            report = audit.audit_case('tiny', directory/'fit.json', fit, directory/'output', lambda: case, video=False)
            self.assertEqual(report['totals']['current_bad'], 0)
            self.assertEqual(report['totals']['unknown'], 0)
            self.assertEqual(report['totals']['newly_bad'], 0)
            self.assertEqual(report['worst']['maximum'], 0)
            self.assertEqual(len(report['frames']), 121)
            self.assertEqual(len(report['source_anchors']), 49)
            self.assertTrue(all(row['original_exact'] for row in report['source_anchors']))


if __name__ == '__main__':
    unittest.main()
