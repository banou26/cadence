"""Tiny manually authored complete packs; these are not native study evidence.

The source archives declare the pinned default contract solely to test its
binder. Evaluation injects explicit tiny fixture/truth hooks and performs no
image-feature extraction, fit, actual fixture load or native rendering.
"""
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.motion_discovery import GeometricHypothesis, MotionDiscovery
from eval.test_rgb_motion_baseline import synthetic_region_pack, write_json
from probes import score_region_motion_pack as score


def discovery(count):
    points = np.array([[4., 4.], [8., 4.]], np.float64)[:count]
    target = points.copy()
    if count:
        target[1, 0] += 2
    hypotheses = []
    for offset, checked, support in ((0., True, [0]), (3., True, []), (4., False, [])):
        if not count:
            break
        matrix = np.eye(3)
        matrix[0, 2] = offset
        indices = np.array(support, np.int64)
        hypotheses.append(GeometricHypothesis('translation', matrix, checked, indices, indices,
            np.empty(0, np.int64), {}, {}, 0., 0., {}))
    return MotionDiscovery(points, target, np.zeros(count), hypotheses=hypotheses,
        unassigned_indices=np.array([1] if count else [], np.int64), status='tiny_frozen_proposals',
        diagnostics=dict(score.rgb.DIAGNOSTIC_SETTINGS))


def payload_bytes(count, pixel_hash):
    payload = score.rgb._pair_result(discovery(count), pixel_hash, pixel_hash)
    payload['spatial_geometry_diagnostics'] = dict(score.rgb.DIAGNOSTIC_SETTINGS)
    arrays = {}
    metadata = score.region._snapshot(payload, arrays)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return json.dumps(metadata, sort_keys=True).encode(), buffer.getvalue()


def complete_inputs(root):
    region_path, _ = synthetic_region_pack(root/'region')
    report = score._document(region_path)
    pixel_hash = score.region.pixel_sha(np.full((16, 16, 3), 40, np.float32))
    templates = {count: payload_bytes(count, pixel_hash) for count in (0, 2)}
    for key, entry in report['cases'].items():
        path = region_path.parent/entry['path']
        case = score._document(path)
        for index, row in enumerate(case['pairs']):
            count = 2 if index % 2 == 0 else 0
            for role, item in row['files'].items():
                content = templates[count][0 if role == 'metadata' else 1]
                file = path.parent/item['path']
                file.write_bytes(content)
                item['sha256'] = score.sha(file)
                case['output_bindings'][str(file)] = item['sha256']
                report['output_bindings'][str(file)] = item['sha256']
            row.update(correspondence_count=count, motion_count=3 if count else 0,
                geometric_status='tiny_frozen_proposals')
        case['counts'].update(correspondences=182, motions=273, empty_pairs=90)
        entry.update(sha256=write_json(path, case), counts=deepcopy(case['counts']))
        report['output_bindings'][str(path)] = entry['sha256']
    region_pin = write_json(region_path, report)
    source = score.rgb.load_region_inputs(region_path, expected_sha256=region_pin)
    output = root/'rgb'
    output.mkdir()
    producers = score.freeze_producers(output, score.rgb.PRODUCERS)
    settings = dict(score.rgb.MOTION_SETTINGS, **score.rgb.RGB_SETTINGS)
    design = dict(policy=deepcopy(score.rgb.POLICY), source_report=str(region_path),
        source_report_sha256=region_pin, input_bindings=source['input_bindings'],
        cases=sorted(source['cases']), source_design=source['design'], settings=settings,
        source_producer_pins=score.rgb.UPSTREAM_PINS, injected_callbacks=False,
        dependencies=score.rgb._dependencies())
    bindings = {str(output/'design.json'): write_json(output/'design.json', design)}
    entries = {}
    for key, item in source['cases'].items():
        sources, pairs, outputs = [], [], {}
        directory = output/key
        for row in item['report']['sources']:
            sources.append({name: deepcopy(row[name]) for name in ('source_id', 'time_numerator',
                'time_denominator', 'original_pixel_sha256', 'analysis_pixel_sha256', 'resize')})
            sources[-1]['analysis_file'] = dict(row['analysis_file'],
                path=str(Path(item['directory'])/row['analysis_file']['path']))
        for index, row in enumerate(item['report']['pairs']):
            row = deepcopy(row)
            count = row['correspondence_count']
            for role, member in row['files'].items():
                file = directory/member['path']
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(templates[count][0 if role == 'metadata' else 1])
                member['sha256'] = score.sha(file)
                outputs[str(file)] = member['sha256']
            pairs.append(row)
        counts = dict(sources=49, pairs=181, correspondences=182, motions=273, empty_pairs=90)
        case = dict(status='complete_source_only_rgb_motion_baseline', key=key, sources=sources,
            pairs=pairs, source_region_case_report=dict(path=item['path'], sha256=item['sha256']),
            source_frames=49, source_fps=24, settings=settings, output_bindings=outputs, counts=counts,
            proposal_only=True, independently_validated=False, layer_instances_inferred=False,
            drawing_ids_inferred=False, original_images_regenerated=False, truth_accessed=False)
        path = directory/'report.json'
        entries[key] = dict(path=key+'/report.json', sha256=write_json(path, case), counts=counts)
        bindings.update(outputs)
        bindings[str(path)] = entries[key]['sha256']
    report = dict(status='complete_all12_source_only_rgb_motion_baseline', design=design, cases=entries,
        counts=dict(cases=12, sources=588, pairs=2172), producers=producers,
        input_bindings=source['input_bindings'], output_bindings=bindings,
        all_region_inputs_unchanged=True, proposal_only=True, independently_validated=False,
        layer_instances_inferred=False, drawing_ids_inferred=False, original_images_regenerated=False,
        truth_accessed=False, comparison_to_region_proposals_pending=True)
    path = output/'report.json'
    return region_path, region_pin, path, write_json(path, report)


class TinyCase:
    source_ids = tuple(range(49))
    source_fps = 24
    screen_shape = (32, 32)

    def __init__(self, spec):
        self.key = spec['key']
        self.reads = []
        self.pixel_value = 40

    def source_observation(self, source_id):
        self.reads.append(source_id)
        return SimpleNamespace(image=np.full((32, 32, 3), self.pixel_value, np.float32))


def tiny_truth(case, source_id, target_id):
    owners = np.zeros((32, 32), np.int16)
    owners[16:, :] = 1
    owners[:, 30:] = 2
    from eval.region_motion_metrics import mask_support_hull
    hulls = {slot: mask_support_hull(owners == slot) for slot in range(3)}
    models = {slot: np.eye(3) for slot in range(3)}
    models[1][0, 2] = 4
    counts = {slot: dict(intrinsic_positive_pixels=int(np.count_nonzero(owners == slot)),
        contributing_positive_pixels=int(np.count_nonzero(owners == slot)),
        uniquely_owned_visible_pixels=int(np.count_nonzero(owners == slot))) for slot in range(3)}
    changed = source_id % 2 != target_id % 2
    return dict(source_owners=owners, target_owners=owners, transforms=models,
        source_contributing_hulls=hulls, target_contributing_hulls=hulls,
        artwork_changed={0: False, 1: changed, 2: False}, source_counts=counts, target_counts=counts,
        metadata=dict(source_id=source_id, target_id=target_id,
            target_exposure_changed_within_interval=True, testing_truth=True))


class EvaluationPackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.shared.cleanup)
        cls.region_path, cls.region_pin, cls.rgb_path, cls.rgb_pin = complete_inputs(Path(cls.shared.name))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)/'evaluation'
        self.report = score._document(self.rgb_path)
        self.pin = self.rgb_pin
        self.key = sorted(self.report['cases'])[0]
        self.case_path = self.rgb_path.parent/self.key/'report.json'
        self.case = score._document(self.case_path)
        self.restores = {}
        self.addCleanup(self.restore)

    def restore(self):
        for path, content in self.restores.items():
            Path(path).write_bytes(content)

    def write(self, path, value):
        path = Path(path)
        self.restores.setdefault(str(path), path.read_bytes())
        if isinstance(value, bytes):
            path.write_bytes(value)
        else:
            write_json(path, value)
        return score.sha(path)

    def seal(self):
        self.pin = self.write(self.rgb_path, self.report)

    def seal_case(self):
        value = self.write(self.case_path, self.case)
        self.report['cases'][self.key]['sha256'] = value
        self.report['output_bindings'][str(self.case_path)] = value
        self.seal()

    def seal_design(self):
        path = self.rgb_path.parent/'design.json'
        self.report['output_bindings'][str(path)] = self.write(path, self.report['design'])
        self.seal()

    def load(self):
        return score.load_inputs(self.region_path, self.rgb_path,
            region_sha256=self.region_pin, rgb_sha256=self.pin)

    def run_evaluation(self, *, factory=TinyCase, truth=tiny_truth):
        with patch.object(score, 'PRODUCERS', ('probes/score_region_motion_pack.py',)):
            return score.run(self.region_path, self.rgb_path, self.output,
                region_sha256=self.region_pin, rgb_sha256=self.pin,
                case_factory=factory, truth_factory=truth)

    def assert_partial(self):
        self.assertFalse((self.output/'report.json').exists())
        self.assertEqual(score._document(self.output/'partial.json')['status'], 'incomplete')

    def refuse_before_truth(self):
        with self.assertRaises((ValueError, KeyError)):
            self.run_evaluation(factory=lambda spec: self.fail('truth fixture was constructed before authentication'))
        self.assert_partial()

    def test_complete_metadata_authentication_never_decodes_arrays_or_truth(self):
        with patch.object(score.region.np, 'load', side_effect=AssertionError('metadata decoded arrays')):
            inputs = self.load()
        self.assertEqual(set(inputs['region']['cases']), set(inputs['rgb']))
        self.assertEqual(len(inputs['rgb']), 12)

    def test_complete_all12_actual_leaf_scoring_retains_failures_and_full_population(self):
        cases, truth_calls = [], []

        def factory(spec):
            self.assertEqual(cv2.getNumThreads(), 1)
            case = TinyCase(spec)
            cases.append(case)
            return case

        def truth(case, first, second):
            self.assertEqual(case.reads, list(range(49)))
            truth_calls.append((case.key, first, second))
            return tiny_truth(case, first, second)

        threads = cv2.getNumThreads()
        result = self.run_evaluation(factory=factory, truth=truth)
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(result['counts'], dict(cases=12, sources=588, pairs_per_method=2172, method_pairs=4344))
        self.assertEqual(len(truth_calls), 2172)
        self.assertTrue(result['testing_hooks_used'])
        self.assertTrue(result['all_inputs_authenticated_before_truth'])
        self.assertFalse(result['persistent_identity_evaluated'])
        self.assertFalse(result['layer_identity_certified'])
        for case in cases:
            self.assertEqual(case.reads, list(range(49))*2)
        for method in score.METHODS:
            row = result['summary'][method]
            self.assertEqual(row['pairs'], 2172)
            self.assertEqual(row['correspondences'], 2184)
            self.assertEqual(row['proposals'], 3276)
            self.assertEqual(row['empty_pairs'], 1080)
            self.assertEqual(row['unassigned_correspondences'], 1092)
            self.assertEqual(row['proposals_without_compatible_slot'], 2184)
            self.assertEqual(row['checked_proposals_without_compatible_slot'], 1092)
            self.assertEqual(row['unchecked_proposals'], 1092)
            self.assertEqual(row['slots']['1']['missing_compatible_motion_pairs'], 2172)
            self.assertEqual(row['slots']['0']['missing_compatible_motion_pairs'], 1080)
            self.assertEqual(row['slots']['0']['source_center_labelled_geometry']['above_threshold'], 1092)
            self.assertEqual(row['slots']['0']['source_center_labelled_geometry']['maximum'], 4.)
            self.assertEqual(sum(row['categories'].values()), row['correspondences'])
        case = score._document(self.output/self.key/'report.json')
        payload = score.region._load(self.output/self.key, case['pairs'][0]['methods']['region']['files'])
        self.assertEqual(payload['centers']['per_slot_displacement_errors'].shape, (2, 3))
        self.assertEqual(len(payload['motion_geometry']['proposals']), 3)
        np.testing.assert_array_equal(payload['unassigned_correspondence_indices'], [1])
        self.assertTrue(payload['truth_metadata']['testing_truth'])
        self.assertIn('source_counts', payload)
        self.assertIn('target_counts', payload)
        score.verify_files(result['output_bindings'])

    def test_rgb_injection_refuses_before_truth(self):
        self.report['design']['injected_callbacks'] = True
        self.seal_design()
        self.refuse_before_truth()

    def test_rgb_dependency_mismatch_refuses_before_truth(self):
        self.report['design']['dependencies']['opencv'] = 'different'
        self.seal_design()
        self.refuse_before_truth()

    def test_source_pack_injection_refuses_before_truth(self):
        report = score._document(self.region_path)
        report['design']['injected_callbacks'] = True
        path = self.region_path.parent/'design.json'
        report['output_bindings'][str(path)] = self.write(path, report['design'])
        self.region_pin = self.write(self.region_path, report)
        self.refuse_before_truth()

    def test_missing_case_refuses_before_truth(self):
        self.report['cases'].pop(sorted(self.report['cases'])[-1])
        self.seal()
        self.refuse_before_truth()

    def test_missing_last_pair_refuses_before_truth(self):
        self.case['pairs'].pop()
        self.seal_case()
        self.refuse_before_truth()

    def test_different_original_identity_refuses_before_truth(self):
        self.case['sources'][-1]['original_pixel_sha256'] = '0'*64
        self.seal_case()
        self.refuse_before_truth()

    def test_missing_pair_container_binding_refuses_before_truth(self):
        item = self.case['pairs'][-1]['files']['arrays']
        self.report['output_bindings'].pop(str(self.case_path.parent/item['path']))
        self.seal()
        self.refuse_before_truth()

    def test_changed_baseline_producer_snapshot_refuses_before_truth(self):
        self.write(self.rgb_path.parent/'producers/probes/collect_rgb_motion_baseline.py', b'changed snapshot')
        self.refuse_before_truth()

    def test_wrong_root_pin_refuses_before_truth(self):
        self.pin = '0'*64
        self.refuse_before_truth()

    def test_mismatched_reproduced_original_refuses_before_pair_truth(self):
        def factory(spec):
            case = TinyCase(spec)
            case.pixel_value = 41
            return case
        with self.assertRaisesRegex(ValueError, 'fresh original image differs'):
            self.run_evaluation(factory=factory,
                truth=lambda *args: self.fail('pair truth preceded all49 original replay'))
        self.assert_partial()

    def test_changed_truth_fixture_original_after_scoring_refuses_completion(self):
        def truth(case, first, second):
            case.pixel_value = 41
            return tiny_truth(case, first, second)
        with self.assertRaisesRegex(ValueError, 'fresh original image differs'):
            self.run_evaluation(truth=truth)
        self.assert_partial()

    def test_late_input_mutation_refuses_completion(self):
        def truth(case, first, second):
            if first == 0 and second == 1:
                item = self.case['sources'][48]['analysis_file']
                self.write(item['path'], b'late source archive mutation')
            return tiny_truth(case, first, second)
        with self.assertRaises(ValueError):
            self.run_evaluation(truth=truth)
        self.assert_partial()

    def test_late_previous_output_mutation_refuses_case_publication(self):
        def truth(case, first, second):
            if first == 47 and second == 48:
                path = self.output/case.key/'region/pair-000-001.npz'
                path.write_bytes(b'late earlier diagnostic corruption')
            return tiny_truth(case, first, second)
        with self.assertRaises(ValueError):
            self.run_evaluation(truth=truth)
        self.assert_partial()
        self.assertFalse((self.output/self.key/'report.json').exists())

    def test_truth_failure_retains_partial_and_existing_directory(self):
        def fail(*args):
            raise RuntimeError('fixed tiny truth failure')
        with self.assertRaisesRegex(RuntimeError, 'fixed tiny truth failure'):
            self.run_evaluation(truth=fail)
        self.assert_partial()
        before = (self.output/'partial.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_evaluation()
        self.assertEqual((self.output/'partial.json').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
