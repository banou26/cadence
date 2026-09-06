"""WORLD competes with light on exactly the same observed native pixels."""
import copy
import unittest

import cv2
import numpy as np

from cadence.layers import warp_image
from probes.light_motion_evidence import apply_world_veto, world_component_evidence
from probes.probe_additive_plate import component_light_support


class LightMotionEvidenceTests(unittest.TestCase):
    def fixture(self, *, light=False):
        h, w = 80, 112
        y, x = np.mgrid[:h, :w].astype(np.float32)
        base = 70 + 18 * np.sin(x / 3.7) + 12 * np.cos((x + y) / 6)
        background = np.stack([base, base * .8, base * .6], axis=2)
        camera = np.repeat(np.eye(3)[None], 2, axis=0)
        camera[1, 0, 2] = -7
        backgrounds = np.stack([background, warp_image(background, camera[1])])
        known = np.ones((2, h, w), bool)
        mask = np.zeros((h, w), bool)
        mask[14:65, 18:87] = True
        if light:
            emission = np.exp(-((x - 53) ** 2 / 17 ** 2 + (y - 40) ** 2 / 18 ** 2))[..., None]
            emission = emission * np.array([15, 90, 180], np.float32)
            images = emission + (1 - emission / 255) * backgrounds
        else:
            first = background + 18
            images = np.stack([first, warp_image(first, camera[1])])
        return images, camera, backgrounds, known, mask

    def evidence(self, fixture):
        images, camera, backgrounds, known, mask = fixture
        _, codes, light = component_light_support(images, backgrounds, known, mask)
        world = world_component_evidence(images, camera, mask,
                                           backgrounds_pair=backgrounds, validity_pair=known)
        return codes, [dict(source_pair=[0, 1], components=light)], [dict(source_pair=[0, 1], components=world)]

    def test_bright_pure_world_branch_is_not_light(self):
        fixture = self.fixture()
        codes, light, world = self.evidence(fixture)
        self.assertTrue((codes > 0).any())
        self.assertLess(world[0]['components'][0]['world_mae'], .01)
        result, decisions = apply_world_veto(fixture[-1], codes, light, world)
        self.assertFalse(result.any())
        self.assertTrue(decisions[0]['world_veto'])

    def test_held_light_beating_world_is_retained(self):
        fixture = self.fixture(light=True)
        codes, light, world = self.evidence(fixture)
        self.assertTrue((codes == 2).any())
        result, decisions = apply_world_veto(fixture[-1], codes, light, world)
        np.testing.assert_array_equal(result, codes)
        self.assertFalse(decisions[0]['world_veto'])
        fit = world[0]['components'][0]
        self.assertLess(fit['comparator_fit']['screen_blend_mae'], fit['world_mae'])

    def test_scaled_world_prediction_smooths_in_target_coordinates(self):
        images, camera, backgrounds, known, mask = self.fixture()
        camera[1, :2, :2] *= .87
        images[1] = warp_image(images[0], camera[1])
        backgrounds[1] = warp_image(backgrounds[0], camera[1])
        evidence = world_component_evidence(images, camera, mask,
                                             backgrounds_pair=backgrounds, validity_pair=known)[0]
        self.assertGreater(evidence['identified_pixels'], 128)
        self.assertLess(evidence['world_mae'], 1e-6)
        wrong_order = warp_image(cv2.GaussianBlur(images[0], (9, 9), 1), camera[1])
        actual = cv2.GaussianBlur(images[1], (9, 9), 1)
        self.assertGreater(float(np.abs(wrong_order - actual)[mask].mean()), .05)

    def test_unknown_world_footprint_abstains(self):
        fixture = list(self.fixture())
        codes, light, _ = self.evidence(fixture)
        fixture[1][1, 0, 2] = 200
        world = world_component_evidence(fixture[0], fixture[1], fixture[-1],
                                          backgrounds_pair=fixture[2], validity_pair=fixture[3])
        self.assertEqual(world[0]['identified_pixels'], 0)
        result, decisions = apply_world_veto(fixture[-1], codes, light,
                                             [dict(source_pair=[0, 1], components=world)])
        np.testing.assert_array_equal(result, codes)
        self.assertFalse(decisions[0]['world_veto'])

    def test_unknown_plate_values_do_not_change_any_comparator(self):
        fixture = list(self.fixture())
        fixture[3][:, 20:38, 35:51] = False
        first = world_component_evidence(fixture[0], fixture[1], fixture[-1],
                                          backgrounds_pair=fixture[2], validity_pair=fixture[3])
        fixture[2][:, 20:38, 35:51] = 254
        second = world_component_evidence(fixture[0], fixture[1], fixture[-1],
                                           backgrounds_pair=fixture[2], validity_pair=fixture[3])
        self.assertEqual(first, second)

    def test_comparisons_use_common_support_not_original_light_average(self):
        fixture = self.fixture()
        codes, light, world = self.evidence(fixture)
        light[0]['components'][0]['fit']['q1_mae'] = 0
        world[0]['components'][0]['world_mae'] = .5
        world[0]['components'][0]['comparator_fit']['q1_mae'] = 4
        result, _ = apply_world_veto(fixture[-1], codes, light, world)
        self.assertFalse(result.any())

    def test_mismatched_pair_or_component_rejected(self):
        fixture = self.fixture()
        codes, light, world = self.evidence(fixture)
        wrong = copy.deepcopy(world)
        wrong[0]['source_pair'] = [0, -1]
        with self.assertRaises(ValueError):
            apply_world_veto(fixture[-1], codes, light, wrong)
        wrong = copy.deepcopy(world)
        wrong[0]['components'][0]['pixels'] += 1
        with self.assertRaises(ValueError):
            apply_world_veto(fixture[-1], codes, light, wrong)

    def test_mismatched_common_support_rejected(self):
        fixture = self.fixture()
        codes, light, world = self.evidence(fixture)
        world[0]['components'][0]['comparator_fit']['identified_pixels'] -= 1
        with self.assertRaises(ValueError):
            apply_world_veto(fixture[-1], codes, light, world)

    def test_world_veto_only_removes_existing_codes(self):
        fixture = self.fixture(light=True)
        codes, light, world = self.evidence(fixture)
        codes[:] = 0
        result, decisions = apply_world_veto(fixture[-1], codes, light, world)
        self.assertFalse(result.any())
        self.assertEqual(decisions[0]['reason'], 'light already abstained')


if __name__ == '__main__':
    unittest.main()
