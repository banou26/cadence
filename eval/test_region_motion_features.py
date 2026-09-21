"""Small image-only region/shape controls; no native data or rendering jobs."""
from dataclasses import FrozenInstanceError, replace
import hashlib
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence import region_motion_features as features


def shape_image(offset=(0, 0), *, grain=False):
    image = np.full((320, 320, 3), (28, 47, 64), np.uint8)
    points = np.array([[96, 96], [156, 96], [156, 111], [186, 111], [186, 150],
                       [170, 150], [170, 184], [126, 184], [126, 165], [96, 165]], np.int32)
    points += np.array(offset, np.int32)
    cv2.fillPoly(image, [points], (183, 201, 139))
    if grain:
        rng = np.random.default_rng(8941)
        image = np.clip(image.astype(np.float32)+rng.normal(0, 1.2, image.shape), 0, 255).astype(np.float32)
    return image


class FakeSIFT:
    def __init__(self):
        self.masks = []

    def detectAndCompute(self, mask, support):
        self.masks.append(mask.copy())
        assert support is None
        x, y = mask.shape[1]/2, mask.shape[0]/2
        keypoints = [cv2.KeyPoint(x, y, 2, 180, .2), cv2.KeyPoint(x, y, 2, 0, .9),
                     cv2.KeyPoint(1, 1, 2, 0, 1.), cv2.KeyPoint(x+6, y, 2, 0, .1)]
        descriptors = np.stack([np.full(128, value, np.float32) for value in (2, 9, 10, 1)])
        return keypoints, descriptors


def labels_for(image, **kwargs):
    labels = np.zeros(image.shape[:2], np.int64)
    labels[32:96, 32:96] = 1
    return labels


class RegionFeatureTests(unittest.TestCase):
    def test_actual_irregular_shapes_have_translated_shape_features(self):
        first = features.extract_region_features(shape_image())
        offset = np.array([9, 6], np.float32)
        second = features.extract_region_features(shape_image(tuple(offset.astype(int))))
        self.assertGreaterEqual(len(first.points), 2)
        self.assertGreaterEqual(len(second.points), 2)
        distances = np.linalg.norm(first.descriptors[:, None].astype(np.float64)-second.descriptors[None], axis=2)
        closest = np.argmin(distances, axis=1)
        errors = np.linalg.norm(second.points[closest]-first.points-offset, axis=1)
        self.assertGreaterEqual(int(np.count_nonzero((errors < .15) & (distances[np.arange(len(closest)), closest] < 1))), 2)
        self.assertEqual(first.image_shape, (320, 320))
        self.assertEqual(sum(row['area'] for row in first.region_records), 320*320)

    def test_grainy_input_retains_original_hash_and_valid_proposals(self):
        image = shape_image(grain=True)
        original = image.copy()
        result = features.extract_region_features(image)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(result.source_pixel_sha256, hashlib.sha256(image.tobytes()).hexdigest())
        self.assertEqual(result.source_dtype, 'float32')
        self.assertGreater(len(result.points), 0)
        self.assertTrue(np.isfinite(result.descriptors).all())
        self.assertTrue(np.isfinite(result.colors).all())
        self.assertLessEqual(len(result.points), result.config.max_regions*result.config.max_features_per_region)

    def test_uniform_image_does_not_supply_artificial_viewport_features(self):
        image = np.full((96, 128, 3), 120, np.uint8)
        result = features.extract_region_features(image)
        self.assertEqual(len(result.region_records), 1)
        self.assertEqual(result.region_records[0]['area'], 96*128)
        self.assertEqual(result.region_records[0]['bbox'], (0, 0, 128, 96))
        self.assertTrue(result.region_records[0]['touches_viewport'])
        self.assertEqual(result.points.shape, (0, 2))
        self.assertEqual(result.descriptors.shape, (0, 128))
        self.assertEqual(result.region_ids.shape, (0,))
        self.assertEqual(result.colors.shape, (0, 3))

    def test_only_binary_shape_enters_sift_not_texture_or_color(self):
        detector = FakeSIFT()
        first = np.full((128, 128, 3), (20, 30, 40), np.uint8)
        second = np.random.default_rng(52).integers(0, 256, first.shape, dtype=np.uint8)
        with patch.object(features, 'felzenszwalb', side_effect=labels_for) as segment, \
                patch.object(features.cv2, 'SIFT_create', return_value=detector):
            a = features.extract_region_features(first)
            first_masks = [value.copy() for value in detector.masks]
            detector.masks.clear()
            b = features.extract_region_features(second)
        for left, right in zip(first_masks, detector.masks, strict=True):
            self.assertEqual(left.dtype, np.uint8)
            self.assertTrue(set(np.unique(left)).issubset({0, 255}))
            np.testing.assert_array_equal(left, right)
            self.assertFalse(left[:32].any())
            self.assertFalse(left[-32:].any())
            self.assertFalse(left[:, :32].any())
            self.assertFalse(left[:, -32:].any())
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.descriptors, b.descriptors)
        self.assertFalse(np.array_equal(a.colors, b.colors))
        for call in segment.call_args_list:
            normalized = call.args[0]
            self.assertEqual(normalized.dtype, np.float32)
            self.assertGreaterEqual(normalized.min(), 0)
            self.assertLessEqual(normalized.max(), 1)
            self.assertEqual(call.kwargs, dict(scale=120., sigma=.8, min_size=24, channel_axis=-1))

    def test_strongest_orientation_deduplicated_but_cross_region_xy_remains(self):
        detector = FakeSIFT()
        image = np.full((128, 128, 3), 50, np.uint8)
        with patch.object(features, 'felzenszwalb', side_effect=labels_for), \
                patch.object(features.cv2, 'SIFT_create', return_value=detector):
            result = features.extract_region_features(image)
        self.assertEqual(len(result.points), 4)
        for region in (0, 1):
            selected = result.region_ids == region
            np.testing.assert_array_equal(result.points[selected], [[64, 64], [70, 64]])
            np.testing.assert_array_equal(result.descriptors[selected, 0], [9, 1])
            row = result.region_records[region]
            self.assertEqual(row['detected_keypoints'], 4)
            self.assertEqual(row['viewport_excluded'], 1)
            self.assertEqual(row['duplicate_xy_excluded'], 1)
            self.assertEqual(row['feature_count'], 2)
            self.assertEqual(row['status'], 'shape_features')

    def test_region_and_feature_budgets_retain_all_exclusion_accounting(self):
        image = np.full((128, 128, 3), 50, np.uint8)
        config = features.RegionFeatureConfig(max_regions=1, max_features_per_region=1)
        detector = FakeSIFT()
        with patch.object(features, 'felzenszwalb', side_effect=labels_for), \
                patch.object(features.cv2, 'SIFT_create', return_value=detector):
            result = features.extract_region_features(image, config=config)
        self.assertEqual(len(result.region_records), 2)
        self.assertEqual(len(detector.masks), 1)
        self.assertEqual(len(result.points), 1)
        self.assertEqual(result.region_records[1]['status'], 'region_budget_excluded')
        self.assertEqual(result.region_records[1]['feature_count'], 0)
        row = result.region_records[0]
        self.assertEqual(row['feature_budget_excluded'], 1)
        self.assertEqual(row['detected_keypoints'], sum(row[name] for name in
            ('viewport_excluded', 'mask_crop_excluded', 'duplicate_xy_excluded', 'feature_budget_excluded', 'feature_count')))

    def test_padded_mask_crop_is_checked_separately_from_source_viewport(self):
        image = np.full((512, 512, 3), 50, np.uint8)

        def labels(image, **kwargs):
            result = np.zeros(image.shape[:2], np.int64)
            result[224:288, 224:288] = 1
            return result

        class Detector:
            def detectAndCompute(self, mask, support):
                x, y = mask.shape[1]/2, mask.shape[0]/2
                return [cv2.KeyPoint(x, y, 16, 0, 1.)], np.ones((1, 128), np.float32)

        with patch.object(features, 'felzenszwalb', side_effect=labels), \
                patch.object(features.cv2, 'SIFT_create', return_value=Detector()):
            result = features.extract_region_features(image)
        background, inner = result.region_records
        self.assertEqual(background['feature_count'], 1)
        self.assertEqual(inner['feature_count'], 0)
        self.assertEqual(inner['viewport_excluded'], 0)
        self.assertEqual(inner['mask_crop_excluded'], 1)
        self.assertEqual(inner['status'], 'shape_features_excluded')

    def test_color_is_original_region_mean_and_results_are_detached_immutable(self):
        image = np.arange(128*128*3, dtype=np.uint32).reshape(128, 128, 3).astype(np.uint8)
        original = image.copy()
        with patch.object(features, 'felzenszwalb', side_effect=labels_for), \
                patch.object(features.cv2, 'SIFT_create', return_value=FakeSIFT()):
            result = features.extract_region_features(image)
        np.testing.assert_array_equal(image, original)
        labels = labels_for(image)
        for row in result.region_records:
            color = image[labels == row['region_id']].mean(axis=0).astype(np.float32)
            np.testing.assert_array_equal(row['color'], color)
            np.testing.assert_array_equal(result.colors[result.region_ids == row['region_id']],
                                          np.tile(color, (row['feature_count'], 1)))
        image[:] = 0
        for name in ('points', 'descriptors', 'region_ids', 'colors'):
            with self.assertRaises(ValueError):
                getattr(result, name).setflags(write=True)
        with self.assertRaises(TypeError):
            result.region_records[0]['area'] = 0
        with self.assertRaises(TypeError):
            result.region_records[0]['bbox'][0] = 0
        with self.assertRaises(FrozenInstanceError):
            result.source_dtype = 'uint16'

    def test_noncontiguous_input_is_unmodified_and_hashes_logical_pixels(self):
        image = shape_image()[::2, ::2]
        original = image.copy()
        self.assertFalse(image.flags.c_contiguous)
        result = features.extract_region_features(image)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(result.source_pixel_sha256, hashlib.sha256(original.tobytes()).hexdigest())

    def test_invalid_images_and_configuration_are_rejected(self):
        valid = np.zeros((32, 32, 3), np.float32)
        bad = [None, valid.tolist(), valid.astype(np.float64), valid.astype(np.uint16),
               valid.astype(object), valid[:, :, 0], valid[:, :, :2], valid[:8],
               np.full_like(valid, np.nan), np.full_like(valid, np.inf),
               np.full_like(valid, -1), np.full_like(valid, 256)]
        for image in bad:
            with self.subTest(kind=type(image).__name__), self.assertRaises(ValueError):
                features.extract_region_features(image)
        for field, value in (('scale', 0), ('scale', np.inf), ('sigma', -1), ('sigma', True),
                             ('min_size', 0), ('max_regions', True), ('max_features_per_region', 0),
                             ('mask_padding', 0), ('mask_padding', 1.5)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                features.RegionFeatureConfig(**{field: value})
        with self.assertRaises(ValueError):
            features.extract_region_features(valid, config={})

    def test_synthetic_feature_constructor_validates_ids_and_copies_records(self):
        points = np.array([[24, 24], [30, 24]], np.float32)
        records = [dict(region_id=3, bbox=[1, 2, 3, 4])]
        result = features.RegionFeatures(points, np.zeros((2, 128), np.float32),
            np.array([3, 3], np.int64), np.full((2, 3), 40, np.float32), records,
            (64, 64), '0'*64, 'float32')
        points[:] = 0
        records[0]['bbox'][0] = 99
        np.testing.assert_array_equal(result.points, [[24, 24], [30, 24]])
        self.assertEqual(result.region_records[0]['bbox'], (1, 2, 3, 4))
        for field, value in (('region_ids', np.array([3, 4], np.int64)),
                             ('points', np.array([[64, 24], [30, 24]], np.float32)),
                             ('descriptors', np.zeros((2, 127), np.float32)),
                             ('colors', np.full((2, 3), 256, np.float32)),
                             ('source_pixel_sha256', 'x'*64)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(result, **{field: value})

    def test_source_mutation_during_extraction_is_rejected(self):
        image = np.zeros((128, 128, 3), np.uint8)

        def changing(analysis, **kwargs):
            image[0, 0, 0] = 1
            return labels_for(analysis)

        with patch.object(features, 'felzenszwalb', side_effect=changing), \
                patch.object(features.cv2, 'SIFT_create', return_value=FakeSIFT()), \
                self.assertRaisesRegex(ValueError, 'input pixels changed'):
            features.extract_region_features(image)


if __name__ == '__main__':
    unittest.main()
