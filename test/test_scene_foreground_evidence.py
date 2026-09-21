import copy
import unittest

import numpy as np

from scene_foreground_evidence import MODEL_SHA256, REUSE_RULE, infer_frame, validate_reuse, world_evidence


class SceneForegroundTests(unittest.TestCase):
    def report(self):
        return dict(status='private_semantic_veto_background_candidate', rule=REUSE_RULE,
            checkpoint_sha256=MODEL_SHA256, baseline_bindings={'plate.png': 'plate-sha'},
            input_bindings={'source.png': 'source-sha', 'guard.py': 'guard-sha'}, targets=[0, 6])

    def test_cache_requires_exact_source_producer_checkpoint_and_rule(self):
        report = self.report()
        validate_reuse(report, report['input_bindings'], report['baseline_bindings'])
        for key, value in [('checkpoint_sha256', 'different'), ('rule', 'different'), ('targets', [0, 0]),
                           ('input_bindings', {'source.png': 'changed'}), ('baseline_bindings', {})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = copy.deepcopy(report)
                changed[key] = value
                validate_reuse(changed, report['input_bindings'], report['baseline_bindings'])

    def test_failed_components_do_not_supply_clear_background(self):
        here = np.zeros((40, 40), bool)
        here[10:30, 10:30] = True
        fields, rows, _ = infer_frame(np.zeros((40, 40, 3), np.uint8), here, lambda crop: np.zeros(crop.shape[:2], np.float32))
        self.assertFalse(fields['successful_source_components'].any())
        self.assertFalse(rows[0]['successful'])
        world = world_evidence(fields['source_veto'], fields['successful_source_components'], [0, 0], here.shape)
        self.assertFalse(world['semantic_clear'].any())

    def test_unprocessed_third_component_fails_closed(self):
        here = np.zeros((90, 90), bool)
        here[5:30, 5:30] = True
        here[45:65, 5:25] = True
        here[60:70, 60:70] = True
        fields, _, unprocessed = infer_frame(np.zeros((90, 90, 3), np.uint8), here,
            lambda crop: np.ones(crop.shape[:2], np.float32))
        self.assertEqual(unprocessed, 1)
        self.assertFalse(fields['successful_source_components'][60:70, 60:70].any())

    def test_context_prediction_does_not_certify_component(self):
        here = np.zeros((40, 40), bool)
        here[10:30, 10:30] = True
        def predict(crop):
            result = np.zeros(crop.shape[:2], np.float32)
            result[0, 0] = 1
            return result
        fields, rows, _ = infer_frame(np.zeros((40, 40, 3), np.uint8), here, predict)
        self.assertFalse(rows[0]['successful'])
        self.assertFalse(fields['successful_source_components'].any())

    def test_partial_source_support_cannot_become_clear(self):
        whole = np.ones((10, 10), bool)
        fields = world_evidence(np.zeros_like(whole), whole, [.5, 0], (10, 12))
        self.assertFalse(fields['semantic_clear'][:, 0].any())
        self.assertFalse(fields['whole_source_support'][:, 10:].any())
        self.assertTrue(fields['semantic_clear'][:, 1:10].all())


if __name__ == '__main__':
    unittest.main()
