from copy import deepcopy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from review_source_phase import phase_registry, run, summarize
from plate_alpha import checkerboard, read_plate, sample_plate
from source_phase_render import over_phase, phase_sample
from support_diagnostic import digest


class SourcePhaseReviewTests(unittest.TestCase):
    def fixture(self):
        scene = dict(layers=[dict(layer=1, placements=[dict(frame=0, state=0, x=7, y=9),
                                                     dict(frame=1, state=0, x=6, y=9)])])
        rows = [dict(layer=1, state=0, frame=i, home=0, x=7-i, y=9, accepted=i == 1,
                     selected_sampling_phase=[.25*i, 0.], selected_translation=[-.25*i, 0.]) for i in range(2)]
        self.sources = [dict(layer=1, state=0, home=0, run=[0, 1])]
        return scene, dict(status='complete_source_phase_fit_control', placements=rows)

    def test_frozen_placement_roster_and_explicit_sign(self):
        scene, report = self.fixture()
        self.assertEqual(phase_registry(scene, report, self.sources), {(1, 0, 0): (0., 0.), (1, 0, 1): (.25, 0.)})

    def test_missing_duplicate_and_wrong_frame_placements_refuse(self):
        scene, report = self.fixture()
        for changed in (report['placements'][:1], report['placements'] + report['placements'][:1]):
            with self.assertRaises(ValueError):
                phase_registry(scene, dict(report, placements=changed), self.sources)
        report['placements'][1]['frame'] = 2
        with self.assertRaises(ValueError):
            phase_registry(scene, report, self.sources)

    def test_wrong_sign_unbounded_nonfinite_and_modified_integer_pose_refuse(self):
        scene, report = self.fixture()
        for changes in ({'selected_translation': [.25, 0]},
                        {'selected_translation': [-.8, 0], 'selected_sampling_phase': [.8, 0]},
                        {'selected_translation': [float('nan'), 0], 'selected_sampling_phase': [float('nan'), 0]},
                        {'x': 20}):
            changed = deepcopy(report)
            changed['placements'][1].update(changes)
            with self.assertRaises(ValueError):
                phase_registry(scene, changed, self.sources)

    def test_refusal_and_original_home_keep_exact_zero(self):
        scene, report = self.fixture()
        report['placements'][1]['accepted'] = False
        with self.assertRaises(ValueError):
            phase_registry(scene, report, self.sources)
        report['placements'][1]['accepted'] = True
        report['placements'][0].update(accepted=True, selected_sampling_phase=[.1, 0], selected_translation=[-.1, 0])
        with self.assertRaises(ValueError):
            phase_registry(scene, report, self.sources)

    def test_changed_source_home_or_run_refuses(self):
        scene, report = self.fixture()
        for sources in ([dict(layer=1, state=0, home=1, run=[0, 1])],
                        [dict(layer=1, state=0, home=0, run=[0])], self.sources*2):
            with self.assertRaises(ValueError):
                phase_registry(scene, report, sources)

    def test_empty_metric_population_does_not_claim_zero_error(self):
        totals = summarize([])
        self.assertIsNone(totals['before_mean_max_channel_error'])
        self.assertIsNone(totals['after_mean_max_channel_error'])
        self.assertIsNone(totals['newly_observed_mean_error'])

    def test_zero_phase_full_review_preserves_sources_and_exact_composite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, aligned, output = root/'shot', root/'aligned', root/'diagnostics'
            for directory in (shot, aligned, output):
                directory.mkdir()
            original = np.full((20, 24, 3), 100*257, np.uint16)
            cv2.imwrite(str(shot/'f00000.png'), original)
            plate = np.dstack((original//2, np.full((20, 24), 65535, np.uint16)))
            cv2.imwrite(str(aligned/'plate.png'), plate)
            state = np.dstack((original[5:9, 4:12], np.zeros((4, 8), np.uint16)))
            state[1, 1, 3] = 65535
            cv2.imwrite(str(aligned/'state.png'), state)
            scene = dict(shot='shot', frames=1, size=[24, 20], plate=dict(file='plate.png', at=[[0, 0]]),
                layers=[dict(layer=1, states=1, files=['state.png'], placements=[dict(frame=0, state=0, x=4, y=5)])])
            (aligned/'layers.json').write_text(json.dumps(scene))
            source = dict(status='complete_unpromoted_source_silhouette_hypothesis',
                          state_rows=[dict(layer=1, state=0, home=0, run=[0])])
            (aligned/'source-report.json').write_text(json.dumps(source))
            inputs = {str(path): digest(path) for directory in (shot, aligned) for path in directory.iterdir()}
            report = dict(status='complete_source_phase_fit_control', input_bindings=inputs, output_bindings={},
                placements=[dict(layer=1, state=0, frame=0, home=0, x=4, y=5, accepted=False,
                                 selected_translation=[0., 0.], selected_sampling_phase=[0., 0.])])
            (output/'source-phase-fit.json').write_text(json.dumps(report))
            (output/'unrelated.txt').write_text('keep')

            def encode(path, frames, shape, count):
                saved = list(frames)
                self.assertEqual(len(saved), count)
                self.assertEqual(saved[0].shape, shape)
                path.write_bytes(b'test presentation placeholder')
                return dict(path=str(path), frames=count)

            with patch('review_source_phase.encode', side_effect=encode), redirect_stdout(io.StringIO()):
                result = run(shot, aligned, output)
            self.assertEqual(result['totals']['changed_composite_pixels'], 0)
            self.assertEqual(result['totals']['new_bad_over10'], 0)
            self.assertEqual(result['totals']['newly_unknown_pixels'], 0)
            self.assertFalse(result['scope']['current_candidate_changed'])
            self.assertFalse(result['scope']['physical_placement_changed'])
            self.assertTrue(all(digest(path) == value for path, value in inputs.items()))
            self.assertEqual((output/'unrelated.txt').read_text(), 'keep')
            self.assertTrue(all(path.is_file() for path in output.iterdir()))

    def test_nonzero_phases_keep_manifest_layer_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shot, aligned, output = root/'shot', root/'aligned', root/'diagnostics'
            for directory in (shot, aligned, output):
                directory.mkdir()
            original = np.full((20, 24, 3), 100*257, np.uint16)
            for index in range(2):
                cv2.imwrite(str(shot/f'f{index:05d}.png'), original)
            plate = np.dstack((original//2, np.full((20, 24), 65535, np.uint16)))
            cv2.imwrite(str(aligned/'plate.png'), plate)
            states, rows, source_rows, layers = {}, [], [], []
            phases = {2: (.25, 0.), 1: (-.375, 0.)}
            for layer in (2, 1):
                state = np.zeros((4, 8, 4), np.uint16)
                state[..., :3] = (50 + 70*layer)*257
                state[1:3, 2:6, 3] = 65535
                states[layer] = state
                cv2.imwrite(str(aligned/f'state-{layer}.png'), state)
                layers.append(dict(layer=layer, states=1, files=[f'state-{layer}.png'],
                    placements=[dict(frame=i, state=0, x=4, y=5) for i in range(2)]))
                source_rows.append(dict(layer=layer, state=0, home=0, run=[0, 1]))
                for frame in range(2):
                    phase = phases[layer] if frame else (0., 0.)
                    rows.append(dict(layer=layer, state=0, frame=frame, home=0, x=4, y=5,
                        accepted=bool(frame), selected_sampling_phase=phase,
                        selected_translation=[-v for v in phase]))
            scene = dict(shot='shot', frames=2, size=[24, 20],
                         plate=dict(file='plate.png', at=[[0, 0], [0, 0]]), layers=layers)
            (aligned/'layers.json').write_text(json.dumps(scene))
            (aligned/'source-report.json').write_text(json.dumps(dict(
                status='complete_unpromoted_source_silhouette_hypothesis', state_rows=source_rows)))
            inputs = {str(path): digest(path) for directory in (shot, aligned) for path in directory.iterdir()}
            (output/'source-phase-fit.json').write_text(json.dumps(dict(
                status='complete_source_phase_fit_control', input_bindings=inputs, output_bindings={},
                placements=list(reversed(rows)))))

            def encode(path, frames, shape, count):
                saved = list(frames)
                color, opacity = sample_plate(*read_plate(aligned/'plate.png'), 0, 0, 20, 24)
                for layer in (2, 1):
                    over_phase(color, opacity, phase_sample(states[layer], *phases[layer]), 4, 5)
                expected = np.clip(np.rint(checkerboard(color, opacity)), 0, 255).astype(np.uint8)
                np.testing.assert_array_equal(saved[1][32:, 24:], expected)
                path.write_bytes(b'test presentation placeholder')
                return dict(path=str(path), frames=count)

            with patch('review_source_phase.encode', side_effect=encode), redirect_stdout(io.StringIO()):
                result = run(shot, aligned, output)
            self.assertTrue(result['scope']['physical_placement_changed'])
            self.assertTrue(all(digest(path) == value for path, value in inputs.items()))


if __name__ == '__main__':
    unittest.main()
