import unittest

import numpy as np

from cadence.cohort_model_matte import finish_model_matte, model_trimap, opaque_contour_trimap
from probes.probe_full_model_matte import coarse_constraints, temporal_core_compatible


class CohortModelMatteTest(unittest.TestCase):
    def inputs(self):
        alpha = np.full((5, 6), np.nan, np.float32)
        known = np.zeros(alpha.shape, bool)
        known[2, 2:5] = True
        alpha[2, 2:5] = [1, .3, 0]
        core = np.zeros_like(known)
        core[2, 2] = True
        domain = np.ones_like(known)
        domain[0] = False
        return alpha, known, core, domain

    def test_soft_observation_remains_unknown_to_model(self):
        trimap = model_trimap(*self.inputs())
        self.assertEqual(trimap[2, 3], 128)
        self.assertEqual(trimap[2, 2], 255)
        self.assertEqual(trimap[2, 4], 0)
        self.assertTrue(np.all(trimap[0] == 0))

    def test_keeps_all_strict_evidence_without_promotion(self):
        alpha, known, core, domain = self.inputs()
        prediction = np.full(alpha.shape, .7, np.float32)
        result = finish_model_matte(prediction, alpha, known, core, domain)
        np.testing.assert_array_equal(result['alpha'][known], alpha[known])
        np.testing.assert_array_equal(result['known'], known)
        np.testing.assert_array_equal(result['assumed'], ~known)
        self.assertEqual(result['alpha'][1, 0], np.float32(.7))
        self.assertEqual(result['alpha'][0, 0], 0)
        self.assertEqual(prediction[0, 0], np.float32(.7))

    def test_rejects_false_core(self):
        alpha, known, core, domain = self.inputs()
        core[1, 1] = True
        with self.assertRaises(ValueError):
            model_trimap(alpha, known, core, domain)

    def test_rejects_domain_erasing_evidence(self):
        alpha, known, core, domain = self.inputs()
        domain[2, 3] = False
        with self.assertRaises(ValueError):
            model_trimap(alpha, known, core, domain)

    def test_rejects_invalid_model_raster(self):
        args = self.inputs()
        for bad in (np.full((5, 6), np.nan), np.full((5, 6), 1.01), np.ones((4, 6))):
            with self.assertRaises(ValueError):
                finish_model_matte(bad, *args)

    def test_result_does_not_alias_inputs(self):
        args = self.inputs()
        result = finish_model_matte(np.zeros((5, 6)), *args)
        result['known'][:] = False
        self.assertTrue(args[1].any())

    def test_inferred_trimap_clamps_without_promoting_evidence(self):
        args = self.inputs()
        trimap = model_trimap(*args)
        trimap[1, 1] = 255
        trimap[1, 2] = 0
        result = finish_model_matte(np.full((5, 6), .5), *args, inferred_trimap=trimap)
        self.assertEqual(result['alpha'][1, 1], 1)
        self.assertEqual(result['alpha'][1, 2], 0)
        self.assertTrue(result['assumed'][1, 1])
        self.assertFalse(result['known'][1, 1])

    def test_inferred_trimap_cannot_override_observed_endpoint(self):
        args = self.inputs()
        trimap = model_trimap(*args)
        trimap[2, 2] = 0
        with self.assertRaises(ValueError):
            finish_model_matte(np.full((5, 6), .5), *args, inferred_trimap=trimap)

    def test_color_contour_recovers_missing_thin_opaque_stroke(self):
        shape = (50, 60)
        truth = np.zeros(shape, bool)
        truth[15:40, 15:40] = True
        truth[11:20, 25] = True
        image = np.zeros((*shape, 3), np.uint8)
        image[:] = [90, 40, 20]
        image[truth] = [190, 190, 190]
        coarse = np.zeros(shape, bool)
        coarse[15:40, 15:40] = True
        core = np.zeros(shape, bool)
        core[20:35, 20:35] = True
        domain = np.zeros(shape, bool)
        domain[5:45, 5:50] = True
        known = core | ~domain
        alpha = np.full(shape, np.nan, np.float32)
        alpha[core], alpha[~domain] = 1, 0
        trimap, silhouette = opaque_contour_trimap(image, coarse, alpha, known, core, domain)
        self.assertTrue(silhouette[12, 25])
        self.assertEqual(trimap[12, 25], 128)
        self.assertEqual(trimap[7, 7], 0)
        self.assertEqual(trimap[25, 25], 255)

    def test_coarse_constraints_are_endpoint_priors(self):
        coarse = np.zeros((100, 100), bool)
        coarse[40:60, 40:60] = True
        alpha, known, core, domain = coarse_constraints(coarse)
        self.assertEqual(alpha[50, 50], 1)
        self.assertEqual(alpha[0, 0], 0)
        self.assertTrue(np.isnan(alpha[40, 40]))
        self.assertTrue(np.all(core <= known))
        self.assertTrue(np.all(coarse <= domain))

    def test_coarse_constraints_reject_non_boolean_or_empty(self):
        for coarse in (np.ones((10, 10), np.uint8), np.zeros((10, 10), bool)):
            with self.assertRaises(ValueError):
                coarse_constraints(coarse)

    def test_temporal_change_vetoes_core_but_does_not_label_background(self):
        image = np.zeros((100, 100, 3), np.float32)
        neighbors = [image.copy(), image.copy()]
        neighbors[0][50, 50] = 20
        neighbors[1][50, 50] = 20
        neighbors[0][49, 50] = 20
        compatible = temporal_core_compatible(image, neighbors)
        self.assertFalse(compatible[50, 50])
        self.assertTrue(compatible[49, 50])
        coarse = np.zeros((100, 100), bool)
        coarse[40:60, 40:60] = True
        alpha, known, core, domain = coarse_constraints(coarse, core_compatible=compatible)
        self.assertTrue(np.isnan(alpha[50, 50]))
        self.assertFalse(known[50, 50])
        self.assertTrue(domain[50, 50])

    def test_temporal_grain_tolerance_uses_code_values(self):
        image = np.full((3, 3, 3), 80, np.float32)
        self.assertTrue(temporal_core_compatible(image, [image + 6]).all())
        self.assertFalse(temporal_core_compatible(image, [image + 7]).any())


if __name__ == '__main__':
    unittest.main()
