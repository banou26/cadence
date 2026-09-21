"""Tiny all-twelve V26 metadata graphs; no sources, arrays or codecs execute."""
from contextlib import ExitStack, contextmanager
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from eval.test_identity_trial_inputs import fixture as prior_graph, write
from probes import accepted_identity_inputs as subject


def fixture(root):
    data = prior_graph(root)
    data.inputs['references']['v25'] = {}
    outputs = {}
    for key, (path, old_report) in data.refs.items():
        source = data.marker['cases'][key]['report']
        old_source = data.previous/'source-preflight'/(key+'.json')
        data.inputs['bindings'][str(old_source)] = write(old_source, source)
        native = dict(old_report, policy=subject.accepted_runner.POLICY, regression_policy=subject.REGRESSION_POLICY,
            corpus_sha256=data.inputs['corpus_sha256'], fixture_kwargs=data.inputs['cases'][key][7]['fixture_kwargs'],
            source_hashes=source['source_hashes'], clock=dict(source_fps=24, source_frames=49, output_fps=60, output_frames=121),
            grain_supported_pixels_unchanged=True, candidate_received_only_identity_view=True,
            eligibility_independently_recounted=True, added_original_bits_verified=True,
            source_anchors=[dict(source_id=i, original_exact=True) for i in range(49)], canonical_files={}, frames=[])
        for art in ('a', 'b'):
            array = path.parent/('current-'+art+'.npz')
            digest = write(array, dict(art=art, accepted='v26'))
            native['canonical_files'][art] = dict(path=array.name, sha256=digest)
            outputs[str(array)] = digest
        for index in range(121):
            array = path.parent/'maps'/f'{index:05d}.npz'
            digest = write(array, dict(index=index, map=True))
            outputs[str(array)] = digest
            native['frames'].append(dict(output_index=index, source_id=index*24//60,
                drawing_id=source['source_roster'][str(index*24//60)], coincident_original=index % 5 == 0,
                current_sha256='a'*64, accepted_sha256='a'*64, support_sha256='b'*64,
                accepted_support_sha256='b'*64, added_pixels=0, added_nonzero=0, added_max_error=None,
                error_map=dict(path='maps/'+array.name, sha256=digest)))
        for role in ('original', 'result', 'comparison'):
            native['previews'][role].update(source=native['exports'][role]['path'],
                source_file_sha256=native['exports'][role]['file_sha256'])
        outputs[str(path)] = write(path, native)
        for variant in ('exports', 'previews'):
            outputs.update({value['path']: value['file_sha256'] for value in native[variant].values()})
        data.refs[key] = path, native
        data.native['cases'][key].update(report_sha256=outputs[str(path)])
        old_path = data.previous/'review'/key/'report.json'
        previous = dict(frames=copy.deepcopy(native['frames']))
        data.inputs['bindings'][str(old_path)] = write(old_path, previous)
        data.inputs['reference_bindings'][str(old_path)] = data.inputs['bindings'][str(old_path)]
        data.inputs['references']['v25'][key] = old_path, previous
        detail_path = data.independent.parent/(key+'.json')
        detail = subject.read(detail_path)
        detail.update(all_full_rgb_hashes_equal_to_v25=True, unexpected_rgb_hash_frames=[],
            explicit_float32_replay_required=False, eligibility_mismatch_frames=[], full_error_map_change_frames=[],
            lossless_pixel_mismatch_frames=[], lossless_pixels_checked=True, independent_identity_checks_failed=False,
            all49_original_fingerprints_verified=True, independent_original_source_passes=2,
            original_rgb8_frames_verified=49, lossless_result_pairs_verified=121)
        detail['frames'] = [dict(output_index=i, added_pixels=0, expected_added_pixels=0,
            added_nonzero_error=0, added_max_error=None, eligibility_mismatch_pixels=0, lossless_pixel_mismatches=0,
            full_rgb_hash_equal_to_v25=True, errors_outside_added_support_byte_equal=True,
            source_fingerprint=source['source_hashes'][str(i*24//60)], original_rgb_sha256='a'*64)
            for i in range(121)]
        data.review['cases'][key]['sha256'] = write(detail_path, detail)
    data.design.update(policy=subject.accepted_runner.POLICY, input_bindings=data.inputs['bindings'])
    data.design.pop('source_collection')
    design_path = data.accepted/'suite-design.json'
    data.marker.update(policy=subject.accepted_runner.POLICY, suite_design_sha256=write(design_path, data.design))
    marker_path = data.accepted/'all-sources-replayed.json'
    marker_hash = write(marker_path, data.marker)
    data.audit.update(policy=subject.accepted_runner.POLICY,
        reference_files=data.inputs['reference_bindings'], files=subject.merge_bindings(data.inputs['bindings'],
            {str(design_path): subject.sha(design_path), str(marker_path): marker_hash},
            {item['path']: item['sha256'] for item in data.marker['cases'].values()}))
    audit_path = data.accepted/'review/audit-inputs-frozen.json'
    data.native.update(policy=subject.accepted_runner.POLICY, audit_inputs_sha256=write(audit_path, data.audit),
        verified_output_bindings=outputs)
    native_path = data.accepted/'review/report.json'
    data.pins[str(native_path)] = write(native_path, data.native)
    verifier_path = root/'diagnostics/reviewer-policy-v1/verifier-frozen.json'
    for name in data.producers:
        source, snapshot = root/name, verifier_path.parent/'producers'/name
        digest = write(snapshot, subject.read(source))
        data.verifier['bindings'].update({str(source): digest, str(snapshot): digest})
        data.verifier['snapshots'][str(snapshot)] = digest
    data.verifier.update(frozen_before_any_native_frame=True, review_policy=subject.REVIEW_POLICY)
    verifier_sha = write(verifier_path, data.verifier)
    required = subject.merge_bindings(data.audit['files'], outputs, data.verifier['bindings'],
        {str(native_path): data.pins[str(native_path)], str(audit_path): subject.sha(audit_path), str(verifier_path): verifier_sha},
        {str(root/name): digest for name, digest in data.producers.items()},
        {str(data.accepted/'producers'/name): digest for name, digest in data.producers.items()})
    data.frozen['bindings'] = required
    frozen_path = data.independent.parent/'inputs-frozen.json'
    frozen_sha = write(frozen_path, data.frozen)
    data.review.update(all_full_rgb_hashes_equal_to_v25=True, explicit_float32_replay_required=False,
        cases_with_independent_identity_failures=[], eligibility_regenerated_from_complete_bound_originals=True,
        all_lossless_result_pixels_match_v25_plus_original_copies=True, review_policy=subject.REVIEW_POLICY,
        full_float32_rgb_hash_comparisons=1452, independent_original_fingerprints_verified=588,
        decoded_original_frames_against_sources_verified=588, lossless_result_pairs_verified=1452)
    data.review['bindings'] = {str(path): subject.sha(path) for path in root.rglob('*')
        if path.is_file() and path != data.independent}
    data.review['bindings'][str(frozen_path)] = frozen_sha
    data.pins[str(data.independent)] = write(data.independent, data.review)
    return data


@contextmanager
def stubs(data):
    def producer_bindings(directory, producers):
        return {str(root/name): digest for root in (data.root, directory/'producers') for name, digest in producers.items()}
    def verify_producers(directory, producers):
        subject.verify_files(producer_bindings(directory, producers))
    with ExitStack() as stack:
        stack.enter_context(patch.multiple(subject, ROOT=data.root, ACCEPTED=data.accepted, PREVIOUS=data.previous,
            INDEPENDENT=data.independent, PINS=data.pins, NATIVE_NEW_PRODUCERS={'new.py'},
            REVIEW_EXTRA_PRODUCERS={'reviewer.py'}))
        stack.enter_context(patch.object(subject.previous, 'load_trial_inputs', return_value=data.inputs))
        stack.enter_context(patch.object(subject, 'producer_bindings', side_effect=producer_bindings))
        stack.enter_context(patch.object(subject, 'verify_producers', side_effect=verify_producers))
        for name in ('subprocess.run', 'subprocess.Popen', 'numpy.load', 'eval.regression_fixture.make_regression_case'):
            stack.enter_context(patch(name, side_effect=AssertionError('no execution/array decode in V26 loader')))
        yield


def publish_review(data):
    data.pins[str(data.independent)] = write(data.independent, data.review)


def rebind_detail(data, path, value):
    digest = write(path, value)
    data.review['bindings'][str(path)] = digest
    return digest


class AcceptedIdentityInputsTests(unittest.TestCase):
    def test_complete_graph_preserves_all_previous_objects_and_adds_only_v26(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            with stubs(data): result = subject.load_trial_inputs()
            self.assertIs(result['cases'], data.inputs['cases'])
            self.assertIs(result['opaque_cases'], data.inputs['opaque_cases'])
            for name, value in data.inputs['references'].items():
                self.assertIs(result['references'][name], value)
            self.assertEqual(set(result['references']), {'v16', 'v21', 'v23', 'v24', 'v25', 'v26'})
            self.assertEqual(len(result['references']['v26']), 12)
            self.assertTrue(all(result['bindings'].get(path) == value for path, value in data.review['bindings'].items()))

    def test_bad_pins_and_missing_cases_refuse(self):
        for mode in ('pin', 'native_case', 'independent_case', 'inherited_stage'):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp))
                if mode == 'pin': data.pins[str(data.independent)] = '0'*64
                elif mode == 'native_case':
                    data.native['cases'].pop(next(iter(data.native['cases'])))
                    path = data.accepted/'review/report.json'; data.pins[str(path)] = write(path, data.native)
                elif mode == 'independent_case':
                    data.review['cases'].pop(next(iter(data.review['cases']))); publish_review(data)
                else: data.inputs['references'].pop('v25')
                with stubs(data), self.subTest(mode=mode), self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_bad_quality_or_incomplete_independent_proof_refuses(self):
        for name, value in (('quality_passed', False), ('all_full_rgb_hashes_equal_to_v25', False),
                ('explicit_float32_replay_required', True), ('decoded_original_frames_against_sources_verified', 587),
                ('lossless_result_pairs_verified', 1451), ('cases_with_independent_identity_failures', ['coast-clean'])):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp)); data.review[name] = value; publish_review(data)
                with stubs(data), self.subTest(name=name), self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_missing_source_producer_map_export_reel_or_review_binding_refuses(self):
        for mode in ('source', 'native_producer', 'reviewer_producer', 'map', 'export', 'reel', 'independent_child'):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp))
                key = sorted(data.refs)[0]
                path = {'source': data.accepted/'source-preflight'/(key+'.json'),
                    'native_producer': data.accepted/'producers/new.py',
                    'reviewer_producer': data.root/'diagnostics/reviewer-policy-v1/producers/old.py',
                    'map': data.accepted/'review'/key/'maps/00000.npz',
                    'export': data.accepted/'review'/key/'result-rgb8.mp4',
                    'reel': data.accepted/'reels/grain-six-comparison-preview.mp4',
                    'independent_child': data.independent.parent/(key+'.json')}[mode]
                if mode == 'independent_child':
                    del data.review['bindings'][str(path)]; publish_review(data)
                else: path.unlink()
                with stubs(data), self.subTest(mode=mode), self.assertRaises((ValueError, OSError)):
                    subject.load_trial_inputs()

    def test_native_map_registry_cannot_omit_a_present_case_map(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            path = next(p for p in data.native['verified_output_bindings'] if '/maps/' in p)
            del data.native['verified_output_bindings'][path]
            native_path = data.accepted/'review/report.json'
            data.pins[str(native_path)] = rebind_detail(data, native_path, data.native)
            publish_review(data)
            with stubs(data), self.assertRaisesRegex(ValueError, 'native output closure'):
                subject.load_trial_inputs()

    def test_duplicate_video_and_wrong_clock_refuse_without_decoding(self):
        for mode in ('duplicate', 'clock'):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp))
                path = data.independent.parent/'all-exports/report.json'
                exports = subject.read(path)
                if mode == 'duplicate': exports['videos'][-1] = exports['videos'][0]
                else:
                    item = exports['videos'][0]; detail_path = Path(item['path'])
                    detail = subject.read(detail_path); detail['decoded']['exact_rational_timestamps'][1] = '100'
                    item['sha256'] = rebind_detail(data, detail_path, detail)
                data.review['exports']['sha256'] = rebind_detail(data, path, exports)
                publish_review(data)
                with stubs(data), self.subTest(mode=mode), self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_stale_reel_sources_and_incorrect_segment_hash_refuse(self):
        for mode in ('source', 'segment'):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp))
                if mode == 'source':
                    path = data.accepted/'reels/inputs-frozen.json'; value = subject.read(path)
                    value['sources']['grain'][0]['path'] = str(data.previous/'stale-preview.mp4')
                    rebind_detail(data, path, value)
                else:
                    path = data.accepted/'reels/report.json'; value = subject.read(path)
                    value['outputs']['grain']['segments'][0]['input_pixel_sha256'] = '0'*64
                    data.review['reels']['outputs'] = value['outputs']
                    data.review['reels']['sha256'] = rebind_detail(data, path, value)
                publish_review(data)
                with stubs(data), self.subTest(mode=mode), self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_independent_per_frame_eligibility_or_original_receipt_mismatch_refuses(self):
        for name, value in (('source_fingerprint', 'f'*64), ('eligibility_mismatch_pixels', 1),
                ('original_rgb_sha256', '0'*64), ('lossless_pixel_mismatches', 1)):
            with TemporaryDirectory() as temp:
                data = fixture(Path(temp)); key = sorted(data.refs)[0]
                path = data.independent.parent/(key+'.json'); detail = subject.read(path)
                detail['frames'][0][name] = value
                data.review['cases'][key]['sha256'] = rebind_detail(data, path, detail); publish_review(data)
                with stubs(data), self.subTest(name=name), self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_bad_native_quality_refuses(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            data.native['cases_with_regressions'] = [sorted(data.refs)[0]]
            path = data.accepted/'review/report.json'
            data.pins[str(path)] = rebind_detail(data, path, data.native)
            publish_review(data)
            with stubs(data), self.assertRaisesRegex(ValueError, 'accepted V26 reference'):
                subject.load_trial_inputs()

    def test_incomplete_rebound_reviewer_registry_refuses(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            path = data.root/'diagnostics/reviewer-policy-v1/verifier-frozen.json'
            verifier = subject.read(path)
            snapshot = path.parent/'producers/old.py'
            del verifier['snapshots'][str(snapshot)]
            del verifier['bindings'][str(snapshot)]
            snapshot.unlink()
            digest = rebind_detail(data, path, verifier)
            frozen_path = data.independent.parent/'inputs-frozen.json'
            frozen = subject.read(frozen_path)
            frozen['bindings'][str(path)] = digest
            rebind_detail(data, frozen_path, frozen)
            publish_review(data)
            with stubs(data), self.assertRaisesRegex(ValueError, 'corresponding snapshot omitted'):
                subject.load_trial_inputs()

    def test_rebound_original_preflight_cannot_change_original_membership(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); key = sorted(data.refs)[0]
            path = data.accepted/'source-preflight'/(key+'.json')
            source = subject.read(path)
            del source['source_roster']['48']
            item = data.marker['cases'][key]
            item.update(report=source, sha256=rebind_detail(data, path, source))
            rebind_detail(data, data.accepted/'all-sources-replayed.json', data.marker)
            publish_review(data)
            with stubs(data), self.assertRaisesRegex(ValueError, 'source preflight differs'):
                subject.load_trial_inputs()

    def test_file_mutation_before_final_closure_is_rejected(self):
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp))
            real = subject.verify_media_receipts
            def changed(*args, **kwargs):
                real(*args, **kwargs)
                key = sorted(data.refs)[0]
                (data.accepted/'review'/key/'maps/00001.npz').write_bytes(b'changed after metadata checks')
            with stubs(data), patch.object(subject, 'verify_media_receipts', side_effect=changed):
                with self.assertRaises(ValueError): subject.load_trial_inputs()

    def test_inherited_archive_validation_is_not_replaced_by_new_layer(self):
        from probes.audit_regression import validate_error_map
        with TemporaryDirectory() as temp:
            data = fixture(Path(temp)); path = Path(temp)/'inherited-map.npz'
            np.savez(path, error=np.zeros((2, 3), np.float32), known=np.ones((2, 3), bool))
            real_load = np.load
            def inherited():
                with np.load(path, allow_pickle=False) as archive:
                    validate_error_map(archive['error'], archive['known'])
                return data.inputs
            with stubs(data), patch('numpy.load', wraps=real_load) as archive_load:
                subject.previous.load_trial_inputs.side_effect = inherited
                result = subject.load_trial_inputs()
            archive_load.assert_called_once_with(path, allow_pickle=False)
            self.assertEqual(len(result['references']['v26']), 12)


if __name__ == '__main__':
    unittest.main()
