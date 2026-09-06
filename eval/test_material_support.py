import unittest

import numpy as np

from cadence.inverse_drawing import CompositeObservation
from cadence.material_support import infer_material_support


class MaterialSupportTests(unittest.TestCase):
    def observations(self, faint=False):
        rng = np.random.default_rng(718)
        for index in range(8):
            background = np.full((80, 90, 3), 150., np.float32)
            image = background.copy()
            image[20:60,30:60] = 50
            image[25:55,35:55] = 150  # Enclosed transparent hole.
            image[10,65:76] = 20  # Disconnected native one-pixel appendage.
            if faint:
                image[65:70,10:15] += .01
            image += rng.normal(size=(80,90,1)).astype(np.float32)
            yield CompositeObservation(index, 'a', index/24, image, background,
                                       np.eye(3), np.ones((80,90), bool))

    def test_thin_disconnected_material_and_holes(self):
        result = infer_material_support(self.observations(), (80,90))
        self.assertTrue(result.material_evidence[10,65:76].all())
        self.assertTrue(result.unknown[30:50,40:50].all())
        self.assertTrue(result.inferred_transparent[0].all())
        self.assertFalse(result.report['guarantee'])

    def test_low_contrast_counterexample_remains_explicit_failure(self):
        result = infer_material_support(self.observations(faint=True), (80,90))
        # The proposal cannot prove absence: deliberately almost-invisible art
        # is misclassified. This negative control must not become a guarantee.
        self.assertTrue(result.inferred_transparent[65:70,10:15].all())
        self.assertIn('Weak disconnected foreground can be mistaken for background.', result.report['limitations'])

    def test_unseen_is_not_transparent_and_duplicate_ids_rejected(self):
        observations = list(self.observations())
        masked = []
        for obs in observations:
            visible = obs.unoccluded.copy()
            visible[0:5,0:5] = False
            masked.append(CompositeObservation(obs.source_id, obs.drawing_id, obs.time,
                obs.image, obs.background, obs.local_to_screen, visible))
        result = infer_material_support(masked, (80,90))
        self.assertTrue(result.unknown[:5,:5].all())
        with self.assertRaises(ValueError):
            infer_material_support([observations[0], observations[0]], (80,90))


if __name__ == '__main__':
    unittest.main()
