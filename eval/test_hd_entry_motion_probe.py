"""Extraction isolation and freeze-before-truth checks without an HD benchmark."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from probes.probe_hd_entry_motion import (_expected_matrix, extract_image_motion,
    freeze_case_sources, main, pixel_hash, write_json)


class HDEntryMotionProbeTests(unittest.TestCase):
    def test_extractor_consumes_only_bgr_and_keeps_original_pixel_hashes(self):
        images = [np.full((64, 96, 3), value, np.float32) for value in (10, 20, 30)]
        for image in images:
            image.setflags(write=False)
        part = SimpleNamespace(start=0, stop=3, summary=lambda: dict(start=0, stop=3))
        analysis = SimpleNamespace(candidate_scenes=[part],
            frames=[SimpleNamespace(analysis_bgr=np.full((32, 48, 3), value, np.float32))
                    for value in (10, 20, 30)], summary=lambda: {'fixture_stub': True})
        result = SimpleNamespace(to_dict=lambda **kwargs: {'frozen': True})
        with (patch('probes.probe_hd_entry_motion.analyze_sequence', return_value=analysis) as analyzed,
              patch('probes.probe_hd_entry_motion.register_sequence', return_value=result) as registered):
            report = extract_image_motion(iter(images), analysis_width=48)
        self.assertEqual([r['pixel_sha256'] for r in report['source_pixels']], [pixel_hash(i) for i in images])
        self.assertEqual(report['native_shape'], [64, 96])
        self.assertEqual(report['analysis_shape'], [32, 48])
        self.assertFalse(report['evaluation_truth_accessed'])
        self.assertEqual(set(registered.call_args.kwargs), {'frame_indices', 'baselines', 'config'})
        self.assertTrue(all(isinstance(image, np.ndarray) for image in registered.call_args.args[0]))
        self.assertTrue(all(image.shape == (32, 48, 3) for image in analyzed.call_args.args[0]))
        self.assertEqual(analyzed.call_args.kwargs['config'].spatial_sigma, 1.)

    def test_fixed_bandwidth_changes_analysis_only_and_rejects_invalid_sigma(self):
        images = [np.full((32, 48, 3), value, np.float32) for value in (10, 20)]
        before = [pixel_hash(image) for image in images]
        analysis = SimpleNamespace(candidate_scenes=[], frames=[], summary=lambda: {})
        with patch('probes.probe_hd_entry_motion.analyze_sequence', return_value=analysis) as analyzed:
            report = extract_image_motion(images, analysis_width=48, analysis_spatial_sigma=3.845343504378597)
        self.assertEqual(analyzed.call_args.kwargs['config'].spatial_sigma, 3.845343504378597)
        self.assertEqual(report['registration_config']['analysis_sigma'], .8)
        self.assertEqual([pixel_hash(image) for image in images], before)
        for sigma in (0., -1., float('nan'), float('inf'), True):
            with self.assertRaises(ValueError):
                extract_image_motion(images, analysis_spatial_sigma=sigma)

    def test_context_observation_objects_and_hidden_hint_keywords_are_rejected(self):
        observation = SimpleNamespace(image=np.zeros((64, 96, 3)), alpha=np.ones((64, 96)),
                                      local_to_screen=np.eye(3), drawing_id='a')
        with self.assertRaises(ValueError):
            extract_image_motion([observation, observation])
        with self.assertRaises(TypeError):
            extract_image_motion([observation.image] * 2, transforms=[np.eye(3)] * 2)

    def test_generation_archive_contains_images_not_supplied_layer_context(self):
        class ImageOnly:
            def __init__(self, image):
                self.image = image

            def __getattr__(self, name):
                raise AssertionError(f'generator must not read context field {name}')

        case = SimpleNamespace(source_ids=(0, 1),
            source_observation=lambda source_id: ImageOnly(np.full((32, 48, 3), source_id, np.float32)))
        with tempfile.TemporaryDirectory() as directory:
            manifest = freeze_case_sources(case, Path(directory) / 'case')
            self.assertEqual(len(manifest), 2)
            self.assertTrue(all(set(row) == {'source_index', 'path', 'file_sha256', 'pixel_sha256', 'shape', 'dtype'}
                                for row in manifest))
            for row in manifest:
                image = np.load(row['path'], allow_pickle=False)
                self.assertEqual(pixel_hash(image), row['pixel_sha256'])

    def test_motion_truth_signs_are_used_only_by_evaluation_helper(self):
        def placement(index):
            matrix = np.eye(3)
            matrix[:2, 2] = (-520 + 22 * index, 200)
            return matrix

        case = SimpleNamespace(screen_shape=(1080, 1920), source_local_to_screen=placement)
        np.testing.assert_array_equal(_expected_matrix(case, 'target', 5, 7)[:2, 2], [44, 0])
        np.testing.assert_array_equal(_expected_matrix(case, 'background', 5, 7)[:2, 2], [-14, 0])
        np.testing.assert_array_equal(_expected_matrix(case, 'occluder', 5, 7), np.eye(3))

    def test_both_cases_are_frozen_before_any_evaluation_call(self):
        events = []

        def generated(case, out):
            events.append(('generate', out.name))
            out.mkdir()
            write_json(out / 'source-manifest.json', [])
            return []

        def extracted(manifest, out, **kwargs):
            events.append(('extract', out.name))
            write_json(out / 'frozen-extraction.json', {})
            return {'registrations': []}

        def evaluated(case, out):
            events.append(('evaluate', out.name))
            self.assertTrue((out.parent / 'all-extraction-frozen.json').is_file())
            frozen = json.loads((out.parent / 'all-extraction-frozen.json').read_text())
            self.assertEqual(set(frozen), {'clean', 'grain'})
            return {}

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'new'
            with (patch('sys.argv', ['probe', '--out', str(out)]),
                  patch('eval.hd_entry_fixture.make_hd_entry_case', return_value=object()),
                  patch('probes.probe_hd_entry_motion.freeze_case_sources', side_effect=generated),
                  patch('probes.probe_hd_entry_motion.freeze_motion_evidence', side_effect=extracted),
                  patch('probes.probe_hd_entry_motion.evaluate_frozen_case', side_effect=evaluated)):
                main()
            report = json.loads((out / 'report.json').read_text())
            self.assertTrue(report['all_hypotheses_frozen_before_any_truth_scoring'])
        self.assertEqual(events, [('generate', 'clean'), ('extract', 'clean'), ('generate', 'grain'),
                                  ('extract', 'grain'), ('evaluate', 'clean'), ('evaluate', 'grain')])


if __name__ == '__main__':
    unittest.main()
