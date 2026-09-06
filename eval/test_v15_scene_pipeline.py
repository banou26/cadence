"""Fresh small source-only scenes exercise unchanged policy orchestration."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from probes import v15_scene_pipeline as pipeline
from probes.probe_hd_drawing import _observation_hash


class SourceFacade:
    source_ids = tuple(range(8))
    drawing_ids = ('front', 'turned')
    local_shape = (16, 24)
    screen_shape = (192, 256)

    def __init__(self, *, grain=False):
        self._grain = grain
        self.changed = False

    @property
    def truth(self):
        raise AssertionError('fitter accessed truth')

    @property
    def noise_sigma(self):
        raise AssertionError('fitter accessed fixture noise scale')

    def source_observation(self, source_id):
        h, w = self.screen_shape
        yy, xx = np.indices((h, w))
        b = np.stack([60+7*source_id+.03*xx, 100+5*source_id+.02*yy,
                      90+6*source_id+.015*(xx+yy)], axis=-1).astype(np.float32)
        image = b.copy()
        dx, dy = 28+2*source_id, 76
        identity = self.drawing_ids[source_id//4]
        local = image[dy:dy+16, dx:dx+24]
        alpha = np.zeros((16, 24, 1), np.float32)
        alpha[3:13, 4:20] = .6
        color = np.array([30., 180., 80.]) if identity == 'front' else np.array([180., 40., 100.])
        local[:] = alpha*color+(1-alpha)*local
        if self._grain:
            rng = np.random.default_rng(5200+source_id)
            image += (rng.normal(size=(h, w, 1))*.8+rng.normal(size=(h, w, 3))*.2).astype(np.float32)
        if self.changed:
            image[0, 0, 0] += 1
        matrix = np.eye(3)
        matrix[:2, 2] = dx, dy
        return CompositeObservation(source_id, identity, source_id/24, image, b, matrix, np.ones((h, w), bool))


class ScenePipelineTests(unittest.TestCase):
    def test_clean_fresh_scene_keeps_original_arrays_and_has_no_truth_dependency(self):
        case = SourceFacade()
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary)/'clean'
            result = pipeline.fit_scene(case, out, scene_id='new-clean')
            self.assertEqual(set(result.source_hashes), set(case.source_ids))
            self.assertEqual(result.calibration.pooled_sigma, 0.)
            for identity in case.drawing_ids:
                self.assertIn('state', result.diagnostics_complexity[identity])
                for field in pipeline.FIELDS:
                    old, new = getattr(result.original_baselines[identity], field), getattr(result.current_color[identity], field)
                    self.assertEqual(old.dtype, new.dtype)
                    self.assertEqual(old.tobytes(), new.tobytes())
            frozen = json.loads((out/'fit-frozen.json').read_text())
            self.assertEqual(frozen['previous_scene_imports'], [])
            self.assertIn('not run', frozen['null_stage'])
            self.assertEqual(frozen['config']['color_tile_side'], 58)
            self.assertEqual(frozen['config']['endpoint_complexity']['complexity_factor'], 2.)
            self.assertEqual(frozen['config'], json.loads(json.dumps(pipeline.SETTINGS, allow_nan=False)))
            self.assertFalse(frozen['fixture_or_noise_truth_access'])
            self.assertFalse(frozen['grain_restored_here'])
            for entry in result.files.values():
                self.assertEqual(pipeline._file_hash(out/entry['path']), entry['sha256'])

    def test_fresh_hwc_noise_keeps_support_and_stage_contracts(self):
        case = SourceFacade(grain=True)
        with tempfile.TemporaryDirectory() as temporary:
            result = pipeline.fit_scene(case, Path(temporary)/'noise', scene_id='new-colored-noise')
            self.assertGreater(result.calibration.pooled_sigma, 0.)
            self.assertEqual(result.temporal.predictions.shape, (8, 192, 256, 3))
            for identity in case.drawing_ids:
                current = result.current_color[identity]
                for name in ('supported', 'observation_count', 'information_ratio'):
                    self.assertEqual(getattr(current, name).tobytes(), getattr(result.original_baselines[identity], name).tobytes())
                original = result.baseline_complexity[identity].drawing
                diagnostic = result.diagnostics_color[identity]
                protected = diagnostic['color_segment_endpoint_preserved']
                np.testing.assert_array_equal(current.alpha[protected], original.alpha[protected])
                np.testing.assert_array_equal(current.premultiplied[protected], original.premultiplied[protected])
                self.assertIsNotNone(result.baseline_complexity[identity].stats['precision'])
            self.assertEqual(list(result.original('turned'))[0].source_id, 4)

    def test_source_hash_format_and_replay_rejection(self):
        case = SourceFacade()
        observation = case.source_observation(0)
        self.assertEqual(pipeline.observation_hash(observation), _observation_hash(observation))
        original = pipeline.SceneStream(case)
        original.freeze()
        before = dict(original.expected)
        case.changed = True
        with self.assertRaisesRegex(ValueError, 'changed after input freeze'):
            list(original())
        self.assertEqual(dict(original.expected), before)

    def test_changed_source_or_producer_prevents_completion_marker(self):
        for mutation in ('source', 'producer'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                case = SourceFacade()
                out = Path(temporary)/mutation
                changed = False
                actual_hash = pipeline._file_hash
                def progress(row):
                    nonlocal changed
                    if row['stage'] == 'source_inputs_frozen':
                        if mutation == 'source':
                            case.changed = True
                        else:
                            changed = True
                def altered_hash(path):
                    if changed and Path(path) == pipeline.ROOT/'cadence/noise_calibration.py':
                        return '0'*64
                    return actual_hash(path)
                with patch.object(pipeline, '_file_hash', side_effect=altered_hash):
                    with self.assertRaises(ValueError):
                        pipeline.fit_scene(case, out, scene_id=mutation, progress=progress)
                self.assertFalse((out/'fit-frozen.json').exists())

    def test_fixed_source_geometry_and_complete_identity_schema_required(self):
        case = SourceFacade()
        case.source_ids = (0, 0, 1)
        with self.assertRaises(ValueError):
            pipeline.SceneStream(case)
        case = SourceFacade()
        case.drawing_ids = ('front', '../escape')
        with self.assertRaises(ValueError):
            pipeline.SceneStream(case)
        case = SourceFacade()
        case.screen_shape = (0, 192)
        with self.assertRaises(ValueError):
            pipeline.SceneStream(case)
        case = SourceFacade()
        original = case.source_observation
        def fractional(source_id):
            value = original(source_id)
            matrix = value.local_to_screen.copy()
            matrix[0, 2] += .5
            return CompositeObservation(value.source_id, value.drawing_id, value.time, value.image,
                value.background, matrix, value.unoccluded)
        case.source_observation = fractional
        with self.assertRaisesRegex(ValueError, 'whole-pixel'):
            pipeline.SceneStream(case).freeze()


if __name__ == '__main__':
    unittest.main()
