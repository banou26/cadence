"""Manually authored tiny default-contract input packs, not native evidence.

The source metadata declares the default pinned call path solely to exercise
its binder. Baseline execution always injects a tiny discoverer and records that
injection. No real fixtures, actual region study, or heavy motion fit is used.
"""
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.motion_discovery import GeometricHypothesis, MotionDiscovery
from probes import collect_rgb_motion_baseline as baseline


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding='ascii')
    return baseline.sha(path)


def synthetic_region_pack(root):
    root.mkdir()
    producers = baseline.freeze_producers(root, baseline.region.PRODUCERS)
    specs = baseline.region.specs((32, 32))
    design = dict(schema='image_only_region_motion_pack_v1', source_frames=49, source_fps=24,
        analysis_width=16, screen_shape=[32, 32], baselines=list(baseline.region.DEFAULT_BASELINES),
        pair_roster=[list(pair) for pair in baseline.region.pair_roster()], cases=specs,
        injected_callbacks=False, dependencies=baseline._dependencies(), oracle_scoring_performed=False,
        native_rendering_performed=False, independently_validated=False)
    bindings = {str(root/'design.json'): write_json(root/'design.json', design)}
    entries = {}
    pixels = np.full((16, 16, 3), 40, np.float32)
    image_buffer = io.BytesIO()
    np.save(image_buffer, pixels, allow_pickle=False)
    image_bytes = image_buffer.getvalue()
    array_buffer = io.BytesIO()
    np.savez_compressed(array_buffer)
    array_bytes = array_buffer.getvalue()
    for spec in specs:
        key, outputs = spec['key'], {}
        directory = root/key

        def packet(stem, metadata):
            result = {}
            for role, suffix in (('metadata', '.json'), ('arrays', '.npz')):
                path = directory/(stem+suffix)
                path.parent.mkdir(parents=True, exist_ok=True)
                if role == 'metadata':
                    value = write_json(path, metadata)
                else:
                    path.write_bytes(array_bytes)
                    value = baseline.sha(path)
                outputs[str(path)] = value
                result[role] = dict(path=stem+suffix, sha256=value)
            return result

        sources, pairs = [], []
        for source_id in range(49):
            name = f'sources/source-{source_id:03d}-analysis.npy'
            path = directory/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image_bytes)
            outputs[str(path)] = baseline.sha(path)
            pixel_hash = baseline.region.pixel_sha(pixels)
            sources.append(dict(source_id=source_id, time_numerator=source_id, time_denominator=24,
                original_pixel_sha256=baseline.region.pixel_sha(np.full((32, 32, 3), 40, np.float32)),
                original_dtype='float32', analysis_pixel_sha256=pixel_hash, analysis_dtype='float32',
                resize=baseline._resize_contract([32, 32], 16), feature_count=0, region_count=1,
                analysis_file=dict(path=name, sha256=outputs[str(path)], pixel_sha256=pixel_hash,
                    dtype='float32', shape=[16, 16, 3]),
                files=packet(f'sources/source-{source_id:03d}', {})))
        for first, second in baseline.region.pair_roster():
            metadata = dict(independently_validated=False, layer_instances_inferred=False,
                drawing_ids_inferred=False, correspondence=dict(source_pixel_sha256=sources[first]['analysis_pixel_sha256'],
                    target_pixel_sha256=sources[second]['analysis_pixel_sha256']),
                spatial_geometry_diagnostics=dict(baseline.DIAGNOSTIC_SETTINGS))
            pairs.append(dict(source_id=first, target_id=second, baseline=second-first,
                correspondence_count=0, motion_count=0, geometric_status='insufficient_correspondences',
                files=packet(f'pairs/pair-{first:03d}-{second:03d}', metadata)))
        counts = dict(sources=49, pairs=181, features=0, regions=49, correspondences=0, motions=0, empty_pairs=181)
        case = dict(status='complete_source_only_region_proposals', key=key, spec=spec, source_frames=49,
            source_fps=24, sources=sources, pairs=pairs, counts=counts, output_bindings=outputs,
            original_pixels_reverified_after_proposals=True, oracle_scoring_performed=False,
            native_rendering_performed=False, independently_validated=False)
        case_path = directory/'report.json'
        value = write_json(case_path, case)
        bindings.update(outputs)
        bindings[str(case_path)] = value
        entries[key] = dict(path=key+'/report.json', sha256=value, counts=counts)
    report = dict(status='complete_all12_source_only_region_motion_pack', cases=entries, producers=producers,
        design=design, output_bindings=bindings, counts=dict(cases=12, sources=588, pairs=2172),
        all12_source_and_proposal_reports_frozen=True,
        original_reverification_scope='all49 originals per case after its proposals',
        oracle_scoring_performed=False, native_rendering_performed=False, independently_validated=False)
    path = root/'report.json'
    return path, write_json(path, report)


class RGBBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        cls.source_path, cls.source_pin = synthetic_region_pack(Path(cls.shared.name)/'regions')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)/'baseline'
        self.root = self.source_path.parent
        self.report = baseline._document(self.source_path)
        self.pin = self.source_pin
        self.key = sorted(self.report['cases'])[0]
        self.case_path = self.root/self.key/'report.json'
        self.case = baseline._document(self.case_path)
        self.restores = {}
        self.addCleanup(self.restore)

    def restore(self):
        for path, content in self.restores.items():
            Path(path).write_bytes(content)

    def write(self, path, value):
        path = Path(path)
        if str(path) not in self.restores:
            self.restores[str(path)] = path.read_bytes()
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        return baseline.sha(path)

    def seal(self):
        self.pin = self.write(self.source_path, self.report)

    def seal_case(self):
        value = self.write(self.case_path, self.case)
        self.report['cases'][self.key]['sha256'] = value
        self.report['output_bindings'][str(self.case_path)] = value
        self.seal()

    def rebind_file(self, relative, value):
        path = self.case_path.parent/relative
        digest = self.write(path, value)
        self.case['output_bindings'][str(path)] = digest
        self.report['output_bindings'][str(path)] = digest
        return digest

    def load(self):
        return baseline.load_region_inputs(self.source_path, expected_sha256=self.pin)

    def run_baseline(self, discoverer):
        # Source producer verification remains complete. Only the NEW output
        # producer snapshot is shortened in tiny runner orchestration controls.
        with patch.object(baseline, 'PRODUCERS', ('probes/collect_rgb_motion_baseline.py',)):
            return baseline.run(self.source_path, self.output, expected_sha256=self.pin, discoverer=discoverer)

    def assert_partial(self):
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(baseline._document(self.output/'partial.json')['status'], 'incomplete')

    def test_metadata_authentication_never_decodes_analysis_or_native_arrays(self):
        with patch.object(baseline.np, 'load', side_effect=AssertionError('metadata load decoded arrays')):
            inputs = self.load()
        self.assertEqual(len(inputs['cases']), 12)
        self.assertEqual(inputs['source_report_sha256'], self.pin)
        self.assertEqual(sum(len(item['report']['sources']) for item in inputs['cases'].values()), 588)
        self.assertEqual(sum(len(item['report']['pairs']) for item in inputs['cases'].values()), 2172)

    def test_complete_tiny_collection_exact_rosters_inputs_settings_and_empty_results(self):
        calls = []

        def discover(first, second, **settings):
            self.assertEqual(cv2.getNumThreads(), 1)
            self.assertEqual(settings, dict(baseline.MOTION_SETTINGS, **baseline.RGB_SETTINGS))
            self.assertEqual(first.dtype, np.float32)
            self.assertEqual(first.shape, (16, 16, 3))
            self.assertFalse(first.flags.writeable)
            np.testing.assert_array_equal(first, np.full((16, 16, 3), 40, np.float32))
            np.testing.assert_array_equal(first, second)
            count = 2 if len(calls) % 2 == 0 else 0
            calls.append(True)
            points = np.array([[4., 4.], [8., 8.]], np.float64)[:count]
            return MotionDiscovery(points, points.copy(), np.zeros(count),
                unassigned_indices=np.arange(count, dtype=np.int64),
                status='insufficient_correspondences', diagnostics=dict(baseline.DIAGNOSTIC_SETTINGS))

        threads = cv2.getNumThreads()
        result = self.run_baseline(discover)
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(len(calls), 2172)
        self.assertEqual(result['counts'], dict(cases=12, sources=588, pairs=2172))
        self.assertTrue(result['design']['injected_callbacks'])
        self.assertTrue(result['proposal_only'])
        self.assertFalse(result['independently_validated'])
        self.assertFalse(result['original_images_regenerated'])
        for key, item in result['cases'].items():
            case = baseline._document(self.output/item['path'])
            self.assertEqual(len(case['sources']), 49)
            self.assertEqual(len(case['pairs']), 181)
            self.assertGreater(case['counts']['empty_pairs'], 0)
            self.assertEqual([(r['source_id'], r['target_id']) for r in case['pairs']], list(baseline.region.pair_roster()))
            original = baseline._document(self.root/key/'report.json')
            for old, new in zip(original['sources'], case['sources'], strict=True):
                self.assertEqual(old['analysis_pixel_sha256'], new['analysis_pixel_sha256'])
                self.assertEqual(old['resize'], new['resize'])
            payload = baseline.region._load(self.output/key, case['pairs'][0]['files'])
            np.testing.assert_array_equal(payload['unassigned_correspondence_indices'],
                                          np.arange(case['pairs'][0]['correspondence_count']))
            self.assertEqual(payload['discovery']['status'], 'insufficient_correspondences')
        for path, value in result['output_bindings'].items():
            self.assertEqual(baseline.sha(path), value)

    def test_raw_spatial_pass_is_preserved_without_layer_validation(self):
        p = np.array([[4., 4.]], np.float64)
        hypothesis = GeometricHypothesis('identity', np.eye(3), True, np.array([0]), np.array([0]),
            np.empty(0, np.int64), {}, {}, 0., 0., {})
        discovered = MotionDiscovery(p, p.copy(), np.zeros(1), hypotheses=[hypothesis],
            unassigned_indices=np.empty(0, np.int64), status='supported_motions')
        result = baseline._pair_result(discovered, '0'*64, '1'*64)
        self.assertTrue(result['discovery']['hypotheses'][0]['validated'])
        self.assertTrue(result['motions'][0]['spatial_geometry_check_passed'])
        self.assertIsNone(result['motions'][0]['layer_identity'])
        self.assertFalse(result['independently_validated'])
        self.assertFalse(result['layer_instances_inferred'])

    def test_injected_or_custom_source_design_is_rejected(self):
        self.report['design']['injected_callbacks'] = True
        self.report['output_bindings'][str(self.root/'design.json')] = self.write(self.root/'design.json', self.report['design'])
        self.seal()
        with self.assertRaisesRegex(ValueError, 'non-injected'):
            self.load()

    def test_every_pair_recorded_fitter_setting_is_required(self):
        row = self.case['pairs'][-1]
        path = row['files']['metadata']['path']
        metadata = baseline._document(self.case_path.parent/path)
        metadata['spatial_geometry_diagnostics']['ransac_threshold'] = 3.
        row['files']['metadata']['sha256'] = self.rebind_file(path, metadata)
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'default fitter diagnostics'):
            self.load()

    def test_each_runtime_numerical_dependency_mismatch_refuses(self):
        original = deepcopy(self.report['design']['dependencies'])
        for name in original:
            with self.subTest(dependency=name):
                self.report['design']['dependencies'] = dict(original, **{name: 'different-version'})
                self.report['output_bindings'][str(self.root/'design.json')] = self.write(
                    self.root/'design.json', self.report['design'])
                self.seal()
                with self.assertRaisesRegex(ValueError, 'numerical dependencies'):
                    self.load()

    def test_complete_case_source_and_pair_rosters_required(self):
        self.case['pairs'].pop()
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'complete matching source case'):
            self.load()
        self.restore(); self.restores.clear()
        self.report = baseline._document(self.source_path)
        self.case = baseline._document(self.case_path)
        self.case['sources'][48]['source_id'] = 47
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'original/analysis identity'):
            self.load()

    def test_wrong_resize_is_rejected(self):
        self.case['sources'][0]['resize']['original_to_analysis'][0][2] = 0.
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'resize contract'):
            self.load()

    def test_wrong_pair_endpoint_hash_is_rejected(self):
        row = self.case['pairs'][0]
        path = row['files']['metadata']['path']
        metadata = baseline._document(self.case_path.parent/path)
        metadata['correspondence']['source_pixel_sha256'] = '0'*64
        row['files']['metadata']['sha256'] = self.rebind_file(path, metadata)
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'pair endpoint'):
            self.load()

    def test_missing_root_binding_refuses(self):
        source = self.case['sources'][0]['analysis_file']['path']
        self.report['output_bindings'].pop(str(self.case_path.parent/source))
        self.seal()
        with self.assertRaisesRegex(ValueError, 'file association'):
            self.load()

    def test_changed_reviewed_producer_snapshot_refuses(self):
        self.write(self.root/'producers/cadence/camera.py', b'changed temporary producer snapshot')
        with self.assertRaises(ValueError):
            self.load()

    def test_wrong_pixel_bytes_with_consistent_container_hash_refuse_before_fit(self):
        item = self.case['sources'][0]['analysis_file']
        buffer = io.BytesIO()
        np.save(buffer, np.zeros((16, 16, 3), np.float32), allow_pickle=False)
        item['sha256'] = self.rebind_file(item['path'], buffer.getvalue())
        self.seal_case()
        with self.assertRaisesRegex(ValueError, 'archived analysis pixels'):
            self.run_baseline(lambda *args, **kwargs: self.fail('fitter opened wrong image'))
        self.assert_partial()

    def test_late_upstream_archive_mutation_prevents_completion(self):
        changed = False

        def discover(first, second, **settings):
            nonlocal changed
            if not changed:
                item = self.case['sources'][0]['analysis_file']
                self.write(self.case_path.parent/item['path'], b'late archive mutation')
                changed = True
            return MotionDiscovery(np.empty((0, 2)), np.empty((0, 2)), np.empty(0))

        with self.assertRaises(ValueError):
            self.run_baseline(discover)
        self.assert_partial()

    def test_fitter_failure_keeps_partial_and_existing_directory_is_untouched(self):
        with self.assertRaisesRegex(RuntimeError, 'fixed failure'):
            self.run_baseline(lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('fixed failure')))
        self.assert_partial()
        existing = self.output/'keep.txt'
        existing.write_text('keep')
        with self.assertRaises(FileExistsError):
            self.run_baseline(lambda *args, **kwargs: None)
        self.assertEqual(existing.read_text(), 'keep')

    def test_wrong_root_pin_and_nondefault_exact_producer_contract_refuse(self):
        with self.assertRaises(ValueError):
            baseline.load_region_inputs(self.source_path, expected_sha256='0'*64)
        self.report['producers']['cadence/motion_discovery.py'] = '0'*64
        self.seal()
        with self.assertRaisesRegex(ValueError, 'reviewed default region producer'):
            self.load()


if __name__ == '__main__':
    unittest.main()
