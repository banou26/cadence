"""Tiny image-only pack controls; no native fixtures, fitting, or video jobs."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import MappingProxyType
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.region_motion_features import RegionFeatures
from probes import collect_region_motion_pack as pack


class ImageOnlyObservation:
    def __init__(self, image):
        self.image = image

    def __getattr__(self, name):
        raise AssertionError('privileged observation field accessed: ' + name)


class TinyCase:
    source_ids = tuple(range(49))

    def __init__(self):
        self.images = [np.full((32, 32, 3), source_id, np.float32) for source_id in self.source_ids]

    def source_observation(self, source_id):
        return ImageOnlyObservation(self.images[source_id])

    def __getattr__(self, name):
        raise AssertionError('privileged case field accessed: ' + name)


def tiny_extract(image):
    if type(image) is not np.ndarray or image.dtype != np.float32 or image.shape != (16, 16, 3):
        raise AssertionError('extractor did not receive only the declared resized float32 BGR image')
    if cv2.getNumThreads() != 1:
        raise AssertionError('OpenCV numerical thread count was not bounded')
    return RegionFeatures(points=np.array([[4, 4], [9, 9]], np.float32),
        descriptors=np.full((2, 128), image[0, 0, 0], np.float32),
        region_ids=np.array([0, 0], np.int64), colors=np.full((2, 3), image[0, 0, 0], np.float32),
        region_records=(dict(region_id=0, area=256, bbox=[0, 0, 16, 16],
                             status='shape_features', feature_count=2),),
        image_shape=image.shape[:2], source_pixel_sha256=pack.pixel_sha(image), source_dtype='float32')


def tiny_propose(first, second):
    empty = int(first.descriptors[0, 0]) % 2 == 1
    indices = np.empty(0, np.int64) if empty else np.arange(2, dtype=np.int64)
    points = first.points[indices]
    correspondence = MappingProxyType(dict(source_points=points, target_points=second.points[indices],
        source_feature_indices=indices, target_feature_indices=indices,
        source_region_ids=first.region_ids[indices], target_region_ids=second.region_ids[indices],
        descriptor_distances=np.zeros(len(indices), np.float64),
        source_pixel_sha256=first.source_pixel_sha256, target_pixel_sha256=second.source_pixel_sha256,
        source_decisions=(MappingProxyType(dict(status='unexplained' if empty else 'proposal_only')),),
        independently_validated=False))
    return dict(correspondence=correspondence, motions=[],
        geometric_status='insufficient_correspondences', independently_validated=False,
        layer_instances_inferred=False, drawing_ids_inferred=False,
        unassigned_correspondence_indices=indices, diagnostic_scalar=np.int64(len(indices)))


class RegionMotionPackTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'pack'
        self.factories = []

        def factory(spec):
            self.factories.append(spec)
            return TinyCase()

        self.factory = factory
        # Real freeze/rehash helper, but a tiny explicit producer closure. The
        # full production roster is checked separately, not copied each test.
        self.producers = patch.object(pack, 'PRODUCERS', ('probes/collect_region_motion_pack.py',))
        self.producers.start()
        self.addCleanup(self.producers.stop)

    def run_pack(self, **kwargs):
        options = dict(analysis_width=16, screen_shape=(32, 32),
            source_factory=self.factory, extractor=tiny_extract, proposer=tiny_propose)
        options.update(kwargs)
        return pack.run(self.output, **options)

    def assert_incomplete(self):
        self.assertFalse((self.output / 'report.json').exists())
        partial = json.loads((self.output / 'partial.json').read_text())
        self.assertEqual(partial['status'], 'incomplete')
        return partial

    def test_complete_twelve_cases_exact_clocks_arrays_images_and_empty_pairs(self):
        threads = cv2.getNumThreads()
        report = self.run_pack()
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertEqual(report['status'], 'complete_all12_source_only_region_motion_pack')
        self.assertEqual(report['counts'], dict(cases=12, sources=588, pairs=2172))
        self.assertTrue(report['design']['injected_callbacks'])
        self.assertEqual(report['design']['screen_shape'], [32, 32])
        self.assertEqual(len(self.factories), 12)
        pack.validate_pack(report['cases'])
        expected_pairs = pack.pair_roster()
        for key, item in report['cases'].items():
            directory = self.output / key
            case = json.loads((self.output / item['path']).read_text())
            self.assertEqual(case['spec']['fixture_kwargs']['screen_shape'], [32, 32])
            self.assertEqual(case['counts']['sources'], 49)
            self.assertEqual(case['counts']['pairs'], 181)
            self.assertGreater(case['counts']['empty_pairs'], 0)
            self.assertEqual(tuple((row['source_id'], row['target_id']) for row in case['pairs']),
                             expected_pairs)
            self.assertEqual([row['source_id'] for row in case['sources']], list(range(49)))
            for source in case['sources']:
                source_id = source['source_id']
                expected = np.full((16, 16, 3), source_id, np.float32)
                image = np.load(directory / source['analysis_file']['path'], allow_pickle=False)
                np.testing.assert_array_equal(image, expected)
                self.assertEqual(source['analysis_file']['sha256'],
                                 pack.sha(directory / source['analysis_file']['path']))
                self.assertEqual(source['analysis_file']['pixel_sha256'], pack.pixel_sha(expected))
                self.assertEqual(source['analysis_pixel_sha256'], pack.pixel_sha(expected))
                self.assertEqual(source['original_pixel_sha256'],
                                 pack.pixel_sha(np.full((32, 32, 3), source_id, np.float32)))
                self.assertEqual((source['time_numerator'], source['time_denominator']), (source_id, 24))
                self.assertEqual(source['resize']['original_to_analysis'],
                                 [[.5, 0, -.25], [0, .5, -.25], [0, 0, 1]])
                saved = pack._load(directory, source['files'])
                self.assertEqual(saved['source_pixel_sha256'], source['analysis_pixel_sha256'])
                self.assertEqual(saved['descriptors'].dtype, np.float32)
                self.assertEqual(saved['region_records'][0]['region_id'], 0)
            for pair in (case['pairs'][0], case['pairs'][4]):
                saved = pack._load(directory, pair['files'])
                expected_count = 0 if pair['source_id'] % 2 else 2
                self.assertEqual(len(saved['correspondence']['source_points']), expected_count)
                self.assertEqual(saved['diagnostic_scalar'], expected_count)
                self.assertIs(saved['independently_validated'], False)
            self.assertFalse(case['oracle_scoring_performed'])
        for path, expected in report['output_bindings'].items():
            self.assertEqual(pack.sha(path), expected)

    def test_roster_order_and_invalid_baselines(self):
        roster = pack.pair_roster()
        self.assertEqual(len(roster), 181)
        self.assertEqual(roster, tuple(sorted(roster)))
        self.assertEqual(roster[:4], ((0, 1), (0, 2), (0, 4), (0, 8)))
        self.assertEqual(roster[-1], (47, 48))
        for invalid in ((), (1, 1), (2, 1), (0,), (49,), (True,), (1.0,)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                pack.pair_roster(invalid)

    def test_generator_baselines_keep_complete_design_metadata(self):
        def fake_case(spec, directory, **kwargs):
            directory.mkdir()
            self.assertEqual(len(kwargs['roster']), 181)
            report = dict(output_bindings={}, counts=dict(sources=49, pairs=181))
            pack.atomic_json(directory / 'report.json', report)
            return report

        with patch.object(pack, '_case', fake_case):
            report = self.run_pack(baselines=(value for value in (1, 2, 4, 8)))
        self.assertEqual(report['design']['baselines'], [1, 2, 4, 8])
        self.assertEqual(len(report['design']['pair_roster']), 181)

    def test_original_mutation_during_extractor_is_rejected(self):
        case = TinyCase()

        def extract(image):
            result = tiny_extract(image)
            case.images[0][0, 0, 0] = 200
            return result

        with self.assertRaisesRegex(ValueError, 'pixels changed during extraction'):
            self.run_pack(source_factory=lambda spec: case, extractor=extract)
        self.assert_incomplete()

    def test_analysis_mutation_is_rejected_and_original_detached(self):
        case = TinyCase()

        def extract(image):
            result = tiny_extract(image)
            image[0, 0, 0] = 200
            return result

        with self.assertRaisesRegex(ValueError, 'pixels changed during extraction'):
            self.run_pack(source_factory=lambda spec: case, extractor=extract)
        self.assertEqual(case.images[0][0, 0, 0], 0)
        self.assert_incomplete()

    def test_wrong_feature_pixel_binding_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'bind the exact analysis'):
            self.run_pack(extractor=lambda image: replace(tiny_extract(image), source_pixel_sha256='0'*64))
        self.assert_incomplete()

    def test_wrong_feature_dtype_or_shape_binding_is_rejected(self):
        for field, value in (('source_dtype', 'uint8'), ('image_shape', (17, 16))):
            with self.subTest(field=field):
                self.output = Path(self.temporary.name) / field
                with self.assertRaisesRegex(ValueError, 'bind the exact analysis'):
                    self.run_pack(extractor=lambda image: replace(tiny_extract(image), **{field: value}))
                self.assert_incomplete()

    def test_original_roster_shape_and_dtype_refuse(self):
        for mode in ('short', 'shape', 'dtype'):
            with self.subTest(mode=mode):
                self.output = Path(self.temporary.name) / mode
                case = TinyCase()
                if mode == 'short':
                    case.source_ids = tuple(range(48))
                elif mode == 'shape':
                    case.images[0] = np.zeros((16, 32, 3), np.float32)
                else:
                    case.images[0] = case.images[0].astype(np.uint8)
                with self.assertRaises(ValueError):
                    self.run_pack(source_factory=lambda spec: case)
                self.assert_incomplete()

    def test_failed_case_keeps_partial_and_never_publishes_complete_root(self):
        def factory(spec):
            if spec['condition'] == 'grain':
                raise RuntimeError('fixture failure')
            return TinyCase()

        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            self.run_pack(source_factory=factory)
        partial = self.assert_incomplete()
        self.assertEqual(len(partial['completed']), 1)
        self.assertTrue((self.output / next(iter(partial['completed'])) / 'report.json').exists())

    def test_wrong_proposal_endpoint_and_false_certification_refuse(self):
        for mode in ('endpoint', 'certification'):
            self.output = Path(self.temporary.name) / mode

            def proposer(first, second):
                result = tiny_propose(first, second)
                if mode == 'endpoint':
                    result['correspondence'] = dict(result['correspondence'], source_pixel_sha256='0'*64)
                else:
                    result['independently_validated'] = True
                return result

            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.run_pack(proposer=proposer)
            self.assert_incomplete()

    def test_late_source_mutation_before_case_freeze_refuses(self):
        case = TinyCase()

        def proposer(first, second):
            result = tiny_propose(first, second)
            case.images[0][0, 0, 0] = 200
            return result

        with self.assertRaisesRegex(ValueError, 'original pixels changed before source case freeze'):
            self.run_pack(source_factory=lambda spec: case, proposer=proposer)
        self.assert_incomplete()

    def test_analysis_archive_mutation_before_case_freeze_refuses(self):
        def proposer(first, second):
            result = tiny_propose(first, second)
            path = next(self.output.glob('*/sources/source-000-analysis.npy'))
            path.write_bytes(b'changed')
            return result

        with self.assertRaisesRegex(ValueError, 'case artifact changed'):
            self.run_pack(proposer=proposer)
        self.assert_incomplete()

    def test_existing_directory_refuses_without_modification(self):
        self.output.mkdir()
        marker = self.output / 'keep.txt'
        marker.write_text('existing')
        with self.assertRaises(FileExistsError):
            self.run_pack()
        self.assertEqual(marker.read_text(), 'existing')
        self.assertEqual(list(self.output.iterdir()), [marker])

    def test_failed_producer_verification_never_publishes_complete_root(self):
        # Only the final closure is under test; case artifacts are tiny stubs.
        def fake_case(spec, directory, **kwargs):
            directory.mkdir()
            report = dict(output_bindings={}, counts=dict(sources=49, pairs=181))
            pack.atomic_json(directory / 'report.json', report)
            return report

        with patch.object(pack, '_case', fake_case), patch.object(pack, 'verify_producers',
                side_effect=ValueError('producer changed')):
            with self.assertRaisesRegex(ValueError, 'producer changed'):
                self.run_pack()
        self.assert_incomplete()

    def test_final_global_rehash_rejects_earlier_case_report_mutation(self):
        def fake_case(spec, directory, **kwargs):
            directory.mkdir()
            earlier = list(self.output.glob('*/report.json'))
            if earlier:
                earlier[0].write_text('{}')
            report = dict(output_bindings={}, counts=dict(sources=49, pairs=181))
            pack.atomic_json(directory / 'report.json', report)
            return report

        with patch.object(pack, '_case', fake_case):
            with self.assertRaisesRegex(ValueError, 'artifact changed before global freeze'):
                self.run_pack()
        self.assert_incomplete()


if __name__ == '__main__':
    unittest.main()
