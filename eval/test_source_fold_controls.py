"""Small deterministic checks for the fixed diagnostic recipe and exclusions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes import probe_source_fold_controls as controls
from probes.source_fold_view import FoldSourceView


class SourceFoldControlsTests(unittest.TestCase):
    def test_exact_groups_exclude_all_constant_art_but_only_unique_step_endpoints(self):
        for step in (0, 1, 7):
            groups, excluded = controls.context_groups(step)
            self.assertEqual(excluded, (0, 1, 2, 3) if step == 0 else (1, 2))
            self.assertEqual(groups['query']['source_ids'], [0, 1, 2, 3] if step == 0 else [2])
            self.assertEqual(groups['held']['source_ids'], [0, 1, 2, 3] if step == 0 else [1])
            self.assertEqual(groups['query']['canonical_xy'], [10, 8])
            self.assertEqual(groups['held']['canonical_xy'], [12, 8])

    def test_group_discovery_never_renders_composite_pixels(self):
        with patch.object(controls, '_original', side_effect=AssertionError('pixels read')):
            for step in (0, 1, 7):
                controls.context_groups(step)

    def test_training_reader_excludes_whole_original_before_generator(self):
        training = controls.ToyTrainingSources(1, False, (1, 2))
        with patch.object(controls, '_original', side_effect=AssertionError('pixels read')) as render:
            for sid in (1, 2, 8, -1):
                with self.assertRaises(AssertionError):
                    training.source_observation(sid)
            render.assert_not_called()
        self.assertEqual(training.reads, [])

    def test_constant_control_keeps_missing_artwork_explicit(self):
        _, excluded = controls.context_groups(0)
        training = controls.ToyTrainingSources(0, False, excluded)
        fold = FoldSourceView(training, excluded)
        self.assertEqual(fold.source_ids, (4, 5, 6, 7))
        self.assertEqual(fold.drawing_ids, ('turned',))
        self.assertEqual(fold.missing_drawing_ids, ('front',))

    def test_art_geometry_and_recipe_are_unchanged_across_conditions(self):
        for sid in (1, 2):
            first = controls._original(sid, 0, False)
            for step, grain in controls.CONDITIONS:
                other = controls._original(sid, step, grain)
                self.assertEqual(other.source_id, first.source_id)
                self.assertEqual(other.drawing_id, first.drawing_id)
                self.assertEqual(other.time, first.time)
                np.testing.assert_array_equal(other.local_to_screen, first.local_to_screen)
                np.testing.assert_array_equal(other.unoccluded, first.unoccluded)
                repeated = controls._original(sid, step, grain)
                np.testing.assert_array_equal(other.image, repeated.image)

    def test_fixed_noise_contains_shared_screen_and_independent_components(self):
        noise = []
        for sid in (1, 2):
            noisy = controls._original(sid, 1, True)
            clean = controls._original(sid, 1, False)
            noise.append((noisy.image-clean.image).reshape(-1))
        self.assertGreater(float(np.corrcoef(noise)[0, 1]), .8)
        self.assertFalse(np.array_equal(noise[0], noise[1]))

    def test_run_persists_every_fixed_condition_including_unavailable(self):
        calls = []

        def result(step, grain):
            calls.append((step, grain))
            return dict(key=f'step{step}-{grain}', prefix={'status': 'unavailable'},
                score={'status': 'unavailable', 'available_stages': 0}, elapsed_seconds=0)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'diagnostic'
            with patch.object(controls, 'run_condition', side_effect=result):
                report = controls.run(output)
            self.assertEqual(calls, list(controls.CONDITIONS))
            self.assertEqual(len(report['conditions']), 6)
            self.assertTrue(all((output/item['path']).is_file() for item in report['conditions']))
            self.assertFalse(report['automatic_winner'])
            self.assertEqual(json.loads((output/'report.json').read_text()), report)
            with self.assertRaises(FileExistsError):
                controls.run(output)


if __name__ == '__main__':
    unittest.main()
