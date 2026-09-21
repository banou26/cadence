"""Original-only replay, storage and unchanged native gate controls for V22."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from cadence.contextual_composite import fit_contextual_composite
from cadence.contextual_buckets import fit_contextual_buckets
from cadence.inverse_drawing import CompositeObservation
from eval.test_segment_regression import fixture_files
from probes import audit_segment_regression as audit
from probes.audit_regression import pair_counts
from probes.audit_occupancy_graph import array_sha
from probes.probe_v15_multiscene import source_only
from probes.regression_profile_stage import read, sha
from probes.run_regression import atomic_json
from probes.run_segment_regression import fit_case


def freeze_tiny(directory, *, clean=False):
    case, kwargs, task = fixture_files(directory, clean=clean)
    with patch('eval.regression_fixture.make_regression_case', return_value=case), contextlib.redirect_stdout(io.StringIO()):
        _, binding = fit_case(task)
    path = Path(binding['fit_path'])
    return case, kwargs, task, path, read(path)


def change_archive(path, record, change):
    target = path.parent/record['path']
    with np.load(target, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    change(arrays)
    np.savez_compressed(target, **arrays)
    record['sha256'] = sha(target)


def frozen_row():
    rendered = dict(v16=np.full((2, 3, 3), 90, np.float32), baseline=np.full((2, 3, 3), 89, np.float32))
    known = dict(v16=np.ones((2, 3), bool), baseline=np.ones((2, 3), bool))
    row = dict(output_index=1, source_id=0, drawing_id='a', query_translation=[1, 0],
        current_sha256=array_sha(rendered['v16']), support_sha256=array_sha(known['v16']),
        baseline_sha256=array_sha(rendered['baseline']), baseline_support_sha256=array_sha(known['baseline']))
    return rendered, known, row


class SourceReplayTests(unittest.TestCase):
    def test_reconstructs_every_packet_quadratic_solve_and_stored_coefficient(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, kwargs, task, path, meta = freeze_tiny(Path(temporary))
            candidate, summary = audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))
            self.assertTrue(summary['source_packet_exact'])
            self.assertTrue(summary['quadratic_exact'])
            self.assertTrue(summary['solver_weights_exact'])
            self.assertTrue(summary['candidate_storage_exact'])
            self.assertEqual(summary['original_sources_replayed_twice'], 6)
            self.assertFalse(summary['query_truth_exposed_to_replayer'])
            self.assertEqual(summary['selected_variables'], 2)
            for identity in candidate:
                for name in audit.UNCHANGED_FIELDS:
                    self.assertTrue(audit.same_bytes(candidate[identity][name], kwargs['base'][identity][name]))

    def test_empty_clean_selection_replays_and_preserves_every_coefficient(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, kwargs, task, path, meta = freeze_tiny(Path(temporary), clean=True)
            candidate, summary = audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))
            self.assertEqual(summary['selected_variables'], 0)
            for identity in candidate:
                audit.require_array_replay(candidate[identity], kwargs['base'][identity], 'clean control')

    def test_source_packet_tamper_cannot_hide_behind_refreshed_hash(self):
        for field in ('original', 'background', 'visible', 'variable_ids', 'fixed_premultiplied', 'delta_alpha'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as temporary:
                case, _, task, path, meta = freeze_tiny(Path(temporary))

                def alter(arrays):
                    value = arrays[field]
                    value.flat[0] = not value.flat[0] if value.dtype == bool else value.flat[0]+1

                change_archive(path, meta['evidence']['source-packet'], alter)
                with self.assertRaisesRegex(ValueError, 'source packet'):
                    audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))

    def test_qp_weights_and_candidates_recomputed_not_just_hash_checked(self):
        for artifact, field in (('quadratic', 'linear'), ('weights', 'weights'), ('a', 'premultiplied')):
            with self.subTest(artifact=artifact), tempfile.TemporaryDirectory() as temporary:
                case, _, task, path, meta = freeze_tiny(Path(temporary))
                record = meta['files'][artifact] if artifact == 'a' else meta['evidence'][artifact]

                def alter(arrays):
                    arrays[field].flat[0] += .125

                change_archive(path, record, alter)
                with self.assertRaisesRegex(ValueError, 'replay'):
                    audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))

    def test_redraw_registry_tamper_fails_before_compilation(self):
        with tempfile.TemporaryDirectory() as temporary:
            case, _, task, path, meta = freeze_tiny(Path(temporary))
            record = meta['evidence']['source-packet-report']
            target = path.parent/record['path']; value = read(target)
            value['variable_keys'][0][0] = 'b'
            atomic_json(target, value); record['sha256'] = sha(target)
            with patch.object(audit, 'compile_packet') as compile_call:
                with self.assertRaisesRegex(ValueError, 'identity'):
                    audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))
            compile_call.assert_not_called()

    def test_solver_threshold_or_claim_cannot_be_rewritten(self):
        for change in ('settings', 'summary'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                case, _, task, path, meta = freeze_tiny(Path(temporary))
                if change == 'settings':
                    record = meta['evidence']['solve']; target = path.parent/record['path']
                    value = read(target); value['solver_settings']['gap_tolerance'] = 1.
                    atomic_json(target, value); record['sha256'] = sha(target)
                else:
                    meta['solve_summary']['numerical_gap'] = 999.
                with self.assertRaisesRegex(ValueError, 'solver|summary'):
                    audit.verify_case_sources(path, meta, task[1], task[2], source_only(case))

    def test_support_count_information_and_clean_coefficients_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, kwargs, _, _, _ = freeze_tiny(Path(temporary))
            base = kwargs['base']
            for field in (*audit.UNCHANGED_FIELDS, 'premultiplied', 'alpha'):
                with self.subTest(field=field):
                    candidate = {identity: {name: value.copy() for name, value in row.items()}
                        for identity, row in base.items()}
                    value = candidate['a'][field]
                    value.flat[0] = not value.flat[0] if value.dtype == bool else value.flat[0]+.125
                    if field == 'observation_count':
                        value.flat[0] += 1
                    with self.assertRaises(ValueError):
                        audit.validate_candidate(candidate, base, clean=True)


class NativeBoundaryTests(unittest.TestCase):
    def test_direct_cli_help_from_outside_repository(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, str(Path(audit.__file__).resolve()), '--help'],
                cwd=temporary, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--video', result.stdout)

    def test_inherits_accepted_clean_support_and_rejects_missing_or_wrong_pixels(self):
        original = np.full((1, 2, 3), 40, np.float32)
        v16 = np.array([[[100, 100, 100], [0, 0, 0]]], np.float32)
        known = np.array([[True, False]])
        bucket_image = np.array([[[10, 10, 10], [123, 123, 123]]], np.float32)
        bucket_known = np.array([[False, True]])
        expected = v16.copy(); expected[0, 1] = 123
        reference = dict(current_sha256=array_sha(expected), support_sha256=array_sha(np.ones((1, 2), bool)))
        bucket = SimpleNamespace(image=bucket_image, supported=bucket_known)
        current, supported, applied = audit.inherit_clean_reference(v16, known, v16, known,
            original, bucket, reference)
        np.testing.assert_array_equal(current, expected)
        np.testing.assert_array_equal(supported, [[True, True]])
        np.testing.assert_array_equal(applied, [[False, True]])
        for failure in ('missing_support', 'wrong_pixel', 'changed_v16'):
            with self.subTest(failure=failure):
                bad_bucket = SimpleNamespace(image=bucket_image.copy(), supported=bucket_known.copy())
                candidate = v16.copy()
                if failure == 'missing_support':
                    bad_bucket.supported[0, 1] = False
                elif failure == 'wrong_pixel':
                    bad_bucket.image[0, 1, 0] += 1
                else:
                    candidate[0, 0, 0] += 1
                with self.assertRaisesRegex(ValueError, 'inherit'):
                    audit.inherit_clean_reference(candidate, known, v16, known, original, bad_bucket, reference)

    def test_accepted_bucket_fields_replay_from_same_originals_and_base(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            case, kwargs, task = fixture_files(directory, clean=True)
            folder = directory/'accepted'; folder.mkdir()
            meta = dict(base_fit_path=str(task[1]), base_fit_sha256=sha(task[1]),
                source_hashes=task[2]['source_hashes'], fixture_kwargs=task[2]['fixture_kwargs'],
                independent_clean_confirmed=True, files={}, reports={})
            for identity in ('a', 'b'):
                ids = [i for i in case.source_ids if case.drawing_id_at_source(i) == identity]
                bucket = fit_contextual_buckets((case.source_observation(i) for i in ids), case.local_shape,
                    candidate_mask=~kwargs['base'][identity]['supported'], zero_noise_confirmed=True,
                    zero_noise_provenance='declared synthetic clean input')
                path = folder/(identity+'.npz'); np.savez_compressed(path, **bucket.to_arrays())
                meta['files'][identity] = dict(path=path.name, sha256=sha(path))
                meta['reports'][identity] = bucket.summary()
            accepted = folder/'fit.json', meta
            buckets, summary = audit.replay_accepted_buckets(accepted, task[1], task[2], kwargs['base'], source_only(case))
            self.assertEqual(set(buckets), {'a', 'b'})
            self.assertTrue(all(row['original_source_fields_reproduced'] for row in summary.values()))
            meta['independent_clean_confirmed'] = False
            with self.assertRaisesRegex(ValueError, 'identity'):
                audit.replay_accepted_buckets(accepted, task[1], task[2], kwargs['base'], source_only(case))

    def test_native_source_wrappers_keep_hashes_and_replay_accepted_buckets(self):
        from eval.regression_fixture import make_regression_case

        for scene_id in ('entry', 'coast', 'desk', 'platform', 'courtyard-lift', 'forest-scout'):
            with self.subTest(scene_id=scene_id), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                fixture_kwargs = dict(scene_id=scene_id, noise_sigma=0., screen_shape=[64, 96], local_shape=[32, 32])
                case = make_regression_case(**fixture_kwargs)
                facade = source_only(case)
                originals, hashes = {}, {}
                for source_id in facade.source_ids:
                    raw = facade.source_observation(source_id)
                    self.assertNotIsInstance(raw, CompositeObservation)
                    normalized = CompositeObservation(**vars(raw))
                    self.assertEqual(audit.observation_hash(raw), audit.observation_hash(normalized))
                    originals[source_id] = normalized
                    hashes[str(source_id)] = audit.observation_hash(raw)
                base = {identity: {'supported': np.zeros(case.local_shape, bool)} for identity in ('a', 'b')}
                fit = dict(condition='clean', source_hashes=hashes, fixture_kwargs=fixture_kwargs)
                base_path = directory/'base.json'; atomic_json(base_path, fit)
                meta = dict(base_fit_path=str(base_path), base_fit_sha256=sha(base_path),
                    source_hashes=hashes, fixture_kwargs=fixture_kwargs, independent_clean_confirmed=True,
                    files={}, reports={})
                for identity in ('a', 'b'):
                    bucket = fit_contextual_buckets((originals[i] for i in facade.source_ids
                        if facade.drawing_id_at_source(i) == identity), case.local_shape,
                        candidate_mask=~base[identity]['supported'], zero_noise_confirmed=True,
                        zero_noise_provenance='declared native clean control')
                    path = directory/(identity+'.npz'); np.savez_compressed(path, **bucket.to_arrays())
                    meta['files'][identity] = dict(path=path.name, sha256=sha(path))
                    meta['reports'][identity] = bucket.summary()
                buckets, summary = audit.replay_accepted_buckets((directory/'fit.json', meta),
                    base_path, fit, base, facade)
                self.assertEqual(set(buckets), {'a', 'b'})
                self.assertTrue(all(row['original_source_fields_reproduced'] for row in summary.values()))

    def test_complete121_frame_loop_restores_each_candidate_held_fit_and_historical_states(self):
        shape = (2, 3)

        class TinyCase:
            source_ids = tuple(range(49)); drawing_ids = ('a', 'b'); source_fps = 24
            local_shape = screen_shape = shape

            def __init__(self):
                self.truth = SimpleNamespace(_occluder=(np.zeros((*shape, 3), np.float32),
                    np.zeros(shape, np.float32)),
                    render=lambda time: np.full((*shape, 3), 100, np.float32),
                    background_at=lambda time: np.zeros((*shape, 3), np.float32))

            def drawing_id_at_source(self, source_id):
                return 'a' if source_id < 25 else 'b'

            def source_local_to_screen(self, source_id):
                return np.eye(3)

            def source_observation(self, source_id):
                return CompositeObservation(source_id=source_id, time=source_id/24,
                    drawing_id=self.drawing_id_at_source(source_id),
                    image=np.full((*shape, 3), 100, np.float32), background=np.zeros((*shape, 3), np.float32),
                    local_to_screen=np.eye(3), unoccluded=np.ones(shape, bool))

        case = TinyCase()
        original_hashes = {str(i): audit.observation_hash(case.source_observation(i)) for i in range(49)}
        base, candidate, contexts, states = {}, {}, {}, {}
        for identity in ('a', 'b'):
            ids = [i for i in range(49) if case.drawing_id_at_source(i) == identity]
            base[identity] = dict(premultiplied=np.full((*shape, 3), 100, np.float32),
                alpha=np.ones(shape, np.float32), supported=np.ones(shape, bool),
                observation_count=np.full(shape, len(ids), np.int64), information_ratio=np.ones(shape, np.float64))
            candidate[identity] = {name: value.copy() for name, value in base[identity].items()}
            candidate[identity]['premultiplied'][:] = 60 if identity == 'a' else 70
            candidate[identity]['alpha'][:] = .5 if identity == 'a' else .6
            contexts[identity] = fit_contextual_composite((case.source_observation(i) for i in ids), shape)
            states[identity] = np.full(shape, 2, np.uint8)
        fit = dict(fixture_kwargs={}, source_hashes=original_hashes, outside_known={'a': True, 'b': True},
            condition='grain', scene_id='tiny')
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); reference_dir = directory/'reference'; reference_dir.mkdir()
            map_path = reference_dir/'map.npz'
            np.savez_compressed(map_path, error=np.zeros(shape, np.float32), known=np.ones(shape, bool))
            image_hash = array_sha(np.full((*shape, 3), 100, np.float32))
            support_hash = array_sha(np.ones(shape, bool))
            rows = [dict(output_index=i, source_id=i*24//60, drawing_id=case.drawing_id_at_source(i*24//60),
                query_translation=[0, 0], current_sha256=image_hash, baseline_sha256=image_hash,
                support_sha256=support_hash, baseline_support_sha256=support_hash,
                error_map=dict(path=map_path.name, sha256=sha(map_path))) for i in range(121)]
            reference = (reference_dir/'report.json', dict(frames=rows))
            task = ('tiny-grain', directory/'candidate', {'policy': {}}, directory/'base', fit,
                directory/'output', reference, reference, 'test-corpus', False, None)
            with patch('eval.regression_fixture.make_regression_case', return_value=case), \
                    patch('eval.regression_fixture.regression_case_spec', return_value={}), \
                    patch.object(audit, 'load_arrays', return_value=(dict(baseline=base, current=base),
                        dict(baseline=states, current=states))), \
                    patch.object(audit, 'load_context', return_value=contexts), \
                    patch.object(audit, 'verify_case_sources', return_value=(candidate, {'test_replay': True})), \
                    patch.object(audit, 'replay_accepted_buckets', return_value=({}, {'test_replay': True})), \
                    contextlib.redirect_stdout(io.StringIO()):
                _, report = audit.audit_case(task)
            self.assertEqual(len(report['frames']), 121)
            self.assertEqual(len(report['source_anchors']), 49)
            self.assertEqual(report['changed_pixel_occurrences'], 0)
            self.assertFalse(report['regression_detected'])
            self.assertTrue(report['canonical_support_count_information_exact'])
            self.assertEqual(report['canonical_state_role'], audit.STATE_ROLE)
            with np.load(directory/'output/current-a.npz') as archive:
                np.testing.assert_array_equal(archive['state'], states['a'])
                np.testing.assert_array_equal(archive['alpha'], candidate['a']['alpha'])

    def test_all_six_videos_must_keep_exact_completed_hash_and_source_binding(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            report = dict(exports={}, previews={})
            for name in ('original', 'result', 'comparison'):
                raw, preview = directory/(name+'-raw.mp4'), directory/(name+'-preview.mp4')
                raw.write_bytes(b'raw test '+name.encode()); preview.write_bytes(b'preview test '+name.encode())
                report['exports'][name] = dict(path=str(raw), file_sha256=sha(raw))
                report['previews'][name] = dict(path=str(preview), file_sha256=sha(preview),
                    source=str(raw), source_file_sha256=sha(raw))
            audit.verify_video_bindings(directory, report, video_requested=True)
            (directory/'result-preview.mp4').write_bytes(b'changed video')
            with self.assertRaisesRegex(ValueError, 'video'):
                audit.verify_video_bindings(directory, report, video_requested=True)
            with self.assertRaisesRegex(ValueError, 'registry'):
                audit.verify_video_bindings(directory, report, video_requested=False)

    def test_boolean_worker_count_rejected_before_suite_or_oracle_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(run=Path(temporary)/'run', out=Path(temporary)/'out', workers=True, video=False)
            with patch('probes.run_segment_regression.verify_suite') as verify, self.assertRaises(ValueError):
                audit.run(args)
            verify.assert_not_called()

    def test_candidate_callback_is_after_both_native_hash_checks(self):
        for changed in ('none', 'v16', 'baseline', 'v16_support', 'clock'):
            with self.subTest(changed=changed):
                rendered, known, row = frozen_row()
                if changed in ('v16', 'baseline'):
                    rendered[changed][0, 0, 0] += 1
                elif changed == 'v16_support':
                    known['v16'][0, 0] = False
                elif changed == 'clock':
                    row['source_id'] = 1
                with patch.object(audit, 'compose', return_value='candidate') as callback:
                    if changed == 'none':
                        self.assertEqual(audit.after_verified_replay(1, 0, 'a', np.array([1, 0]),
                            rendered, known, row, callback), 'candidate')
                        callback.assert_called_once()
                    else:
                        with self.assertRaisesRegex(ValueError, 'native image'):
                            audit.after_verified_replay(1, 0, 'a', np.array([1, 0]), rendered, known, row, callback)
                        callback.assert_not_called()

    def test_source_evidence_failure_precedes_any_truth_property_access(self):
        class SourceCase:
            source_ids = tuple(range(49)); drawing_ids = ('a', 'b'); source_fps = 24
            local_shape = (2, 3); screen_shape = (4, 5)

            @property
            def truth(self):
                raise AssertionError('query truth accessed before source replay')

            def source_observation(self, source_id):
                raise AssertionError('mocked source replayer should stop first')

            def drawing_id_at_source(self, source_id):
                return 'a'

        def reject(path, meta, base_path, fit, facade):
            self.assertFalse(hasattr(facade, 'truth'))
            self.assertFalse(hasattr(facade, 'query'))
            raise ValueError('source evidence rejected')

        task = ('test', Path('candidate'), {}, Path('base'), {'fixture_kwargs': {}},
            Path('output'), None, None, 'corpus', False, None)
        with patch('eval.regression_fixture.make_regression_case', return_value=SourceCase()), \
                patch.object(audit, 'load_arrays', return_value=({}, {})), \
                patch.object(audit, 'load_context', return_value={}), \
                patch.object(audit, 'verify_case_sources', side_effect=reject), \
                self.assertRaisesRegex(ValueError, 'source evidence rejected'):
            audit.audit_case(task)

    def test_incomplete_twelve_case_marker_blocks_worker_and_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); run = directory/'run'; run.mkdir()
            atomic_json(run/'all-fits-frozen.json', dict(status='complete', cases={'entry-clean': {}}))
            atomic_json(run/'suite-design.json', dict(cases=['entry-clean']))
            args = SimpleNamespace(run=run, out=directory/'output', workers=1, video=False)
            with patch.object(audit, 'audit_case') as worker, \
                    patch('eval.regression_fixture.make_regression_case') as factory, \
                    self.assertRaises(ValueError):
                audit.run(args)
            worker.assert_not_called(); factory.assert_not_called()
            self.assertFalse(args.out.exists())

    def test_reference_map_replayed_even_if_local_hash_is_refreshed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            error, known = np.zeros((2, 3), np.float32), np.ones((2, 3), bool)
            path = directory/'map.npz'; np.savez_compressed(path, error=error+1, known=known)
            reference = directory/'report.json', {'frames': [dict(error_map=dict(path=path.name, sha256=sha(path)))]}
            with self.assertRaisesRegex(ValueError, 'oracle error map'):
                audit._reference_error(reference, 0, expected_error=error, expected_known=known)

    def test_both_endpoint_restore_and_held_artwork_clock_use_original_arithmetic(self):
        original = np.array([[[123., 45., 67.]]], np.float32)
        source_prediction = np.array([[[33., 25., 7.]]], np.float32)
        query_prediction = np.array([[[34., 26., 8.]]], np.float32)
        np.testing.assert_array_equal(audit.restore_frame(source_prediction, source_prediction, original), original)
        np.testing.assert_array_equal(audit.restore_frame(query_prediction, source_prediction, original), original+1)
        matrices = [np.eye(3) for _ in range(49)]
        for index, matrix in enumerate(matrices):
            matrix[0, 2] = 10*index
        identities = ['a']*25+['b']*24
        source, identity, position = audit.geometry(62, matrices, identities)
        self.assertEqual(source, 24); self.assertEqual(identity, 'a')
        np.testing.assert_array_equal(position, [248, 0])
        self.assertEqual(audit.geometry(63, matrices, identities)[1], 'b')

    def test_each_existing_gate_and_v16_only_regression_remain_failures(self):
        good = pair_counts(np.array([[1.]]), np.array([[1.]]), np.ones((1, 1), bool), np.ones((1, 1), bool))
        scenarios = ((5., 1., True, True, 'common_newly_bad'),
            (6., 5., True, True, 'common_already_bad_amplified'),
            (5., 1., True, False, 'newly_supported_bad'),
            (1., 1., False, True, 'support_lost'))
        for error, previous, supported, was_supported, reason in scenarios:
            counts = pair_counts(np.array([[error]]), np.array([[previous]]),
                np.array([[supported]]), np.array([[was_supported]]))
            result = audit.segment_regression_status(good, counts, good)
            self.assertTrue(result['regression_detected'])
            self.assertIn('v16:'+reason, result['regression_reasons'])
        self.assertIn('historical_v16', audit.STATE_ROLE)
        self.assertIn('not_final_candidate', audit.STATE_ROLE)


if __name__ == '__main__':
    unittest.main()
