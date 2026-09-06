"""Controls for real held-out evaluation scope and separation of source data.

Run with ``./py -m unittest eval.test_real_layered``. Explicit translations and
odd-frame canaries verify that repeating a neighbor remains an error, stable
regions need both observations, and reference data cannot enter reconstruction.
"""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from cadence.camera import CameraPath
from eval.real_layered import connected_error_blobs, error_statistics, run_evaluation, stable_regions


class StableRegionTests(unittest.TestCase):
    """Known geometry provides positive and negative controls for scoped scores."""

    def test_repeated_source_fails_confirmed_moving_background(self):
        left = np.random.default_rng(918).uniform(20, 230, (64, 96, 3)).astype(np.float32)
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[:, 0, 2] = (0, 2, 4)
        truth = cv2.warpAffine(left, matrices[1, :2], (96, 64))
        right = cv2.warpAffine(left, matrices[2, :2], (96, 64))
        regions = stable_regions(truth, left, right, matrices[1], matrices[0], matrices[2])
        mask = regions["stable_world_only"]
        self.assertGreater(int(mask.sum()), 4000)
        self.assertGreater(float(np.abs(left - truth).mean(axis=2)[mask].mean()), 30)
        perfect = cv2.warpAffine(left, matrices[1, :2], (96, 64))
        self.assertEqual(float(np.abs(perfect - truth)[mask].max()), 0)

    def test_one_matching_neighbor_never_establishes_stability(self):
        truth = np.full((48, 80, 3), 80, np.float32)
        different = np.full_like(truth, 120)
        identity = np.eye(3)
        for left, right in ((truth, different), (different, truth)):
            with self.subTest(matching_left=left is truth):
                regions = stable_regions(truth, left, right, identity, identity, identity)
                self.assertFalse(regions["stable_world"].any())
                self.assertFalse(regions["stable_screen"].any())
                self.assertTrue(regions["unresolved_or_redraw"].all())

    def test_screen_hold_survives_independent_background_camera(self):
        drawing = np.random.default_rng(76).uniform(20, 230, (48, 80, 3)).astype(np.float32)
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[:, 0, 2] = (0, 3, 6)
        regions = stable_regions(drawing, drawing, drawing, matrices[1], matrices[0], matrices[2])
        self.assertTrue(regions["stable_screen"].all())
        self.assertGreater(float(regions["stable_screen_only"].mean()), 0.99)

    def test_disjoint_scopes_cover_every_pixel_without_dropping_redraws(self):
        image = np.full((48, 80, 3), 80, np.float32)
        left, right = image.copy(), image.copy()
        left[10:20, 10:30] = 110
        right[25:35, 40:60] = 120
        identity = np.eye(3)
        regions = stable_regions(image, left, right, identity, identity, identity)
        names = ("stable_world_only", "stable_screen_only", "stable_both", "unresolved_or_redraw")
        coverage = sum(regions[name].astype(np.uint8) for name in names)
        np.testing.assert_array_equal(coverage, np.ones(image.shape[:2], np.uint8))
        self.assertTrue(regions["raw_full_frame"].all())
        self.assertEqual(int(regions["unresolved_or_redraw"].sum()), 400)

    def test_color_agreement_cannot_certify_layer_identity_at_missing_redraw(self):
        sky = np.full((48, 80, 3), 100, np.float32)
        left, right = sky.copy(), sky.copy()
        left[8:40, 30:32] = 20
        right[8:40, 20:22] = 20
        truth = right.copy()
        matrices = np.repeat(np.eye(3)[None], 3, axis=0)
        matrices[:, 0, 2] = (0, -4, -8)
        regions = stable_regions(truth, left, right, matrices[1], matrices[0], matrices[2])
        old_drawing = np.zeros(sky.shape[:2], bool)
        old_drawing[8:40, 30:32] = True
        self.assertTrue(regions["stable_world"][old_drawing].all())
        self.assertFalse(regions["stable_screen"][old_drawing].any())
        legitimately_held = left.copy()
        error = np.abs(legitimately_held - truth).mean(axis=2)
        self.assertEqual(float(error[old_drawing].mean()), 80)


class ErrorTailTests(unittest.TestCase):
    """Known errors calibrate strict thresholds and connected artifact counts."""

    def test_thresholds_are_strict_and_maximum_is_not_an_average(self):
        error = np.array([[0, 3, 3.01, 10], [10.01, 25, 25.01, 80]], np.float32)
        stats = error_statistics(error, np.ones(error.shape, bool))
        self.assertEqual(stats["pixels"], 8)
        self.assertEqual(stats["maximum_pixel_mae"], 80)
        for threshold, count in ((3, 6), (10, 4), (25, 2)):
            self.assertEqual(stats["over_%d_pixels" % threshold], count)
            self.assertEqual(stats["over_%d_fraction" % threshold], count / 8)

    def test_empty_scope_is_undefined_and_nonfinite_error_rejects(self):
        error = np.zeros((8, 10), np.float32)
        stats = error_statistics(error, np.zeros(error.shape, bool))
        self.assertEqual(stats["pixels"], 0)
        self.assertIsNone(stats["mae"])
        self.assertIsNone(stats["maximum_pixel_mae"])
        self.assertIsNone(stats["over_3_fraction"])
        error[0, 0] = np.nan
        with self.assertRaises(ValueError):
            error_statistics(error, np.zeros(error.shape, bool))
        with self.assertRaises(ValueError):
            connected_error_blobs(error, np.zeros(error.shape, bool))

    def test_every_connected_patch_counts_inside_confirmed_scope(self):
        error = np.zeros((8, 10), np.float32)
        error[1:3, 1:4] = 12
        error[5, 5] = error[6, 6] = 4
        error[7, 0] = 26
        error[:, 8:] = 100
        confirmed = np.ones(error.shape, bool)
        confirmed[:, 8:] = False
        stats = connected_error_blobs(error, confirmed)
        self.assertEqual(stats["over_3"]["components"], 3)
        self.assertEqual(stats["over_3"]["pixels"], 9)
        self.assertEqual(stats["over_3"]["largest_blob_pixels"], 6)
        self.assertEqual(stats["over_3"]["largest_blob_bounds"], [1, 1, 3, 2])
        self.assertEqual(stats["over_10"]["components"], 2)
        self.assertEqual(stats["over_10"]["pixels"], 7)


class HeldOutProtocolTests(unittest.TestCase):
    """Odd canaries and deliberately unhelpful output test the complete protocol."""

    def test_odd_images_stay_out_of_inference_and_neighbor_matches_stay_wrong(self):
        frames = np.stack([np.full((32, 48, 3), i * 16, np.float32) for i in range(5)])
        reports = []
        for predicted_mask in (False, True):
            calls = []

            def estimate(images, **kwargs):
                calls.append(("estimate", images.copy()))
                positions = np.zeros((len(images), 2))
                if len(images) == len(frames):
                    positions[:, 0] = np.arange(len(images)) * 3
                return CameraPath.from_positions(positions)

            class RecordingRenderer:
                def __init__(self, images, camera, **kwargs):
                    calls.append(("renderer", images.copy()))
                    self.frames = images
                    self.camera = camera
                    self.input_camera = camera
                    self.masks = np.full(images.shape[:3], predicted_mask, bool)
                    self.segmentation, self.diagnostics = [], []

                def render(self, timestamp, return_info=False):
                    if self.camera is not self.input_camera or len(self.camera.matrices) != 3:
                        raise AssertionError("measurement reference replaced the input camera")
                    index = int(np.floor(timestamp))
                    image = self.frames[index].copy()
                    return (image, {"frame": index}) if return_info else image

            class SilentEncoder:
                def __init__(self):
                    self.stdin = io.BytesIO()

                def wait(self):
                    return 0

            with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
                with patch("eval.real_layered.load_frames", return_value=(frames, (1, 1))), \
                     patch("eval.real_layered.estimate_camera", side_effect=estimate), \
                     patch("eval.real_layered.LayeredRenderer", RecordingRenderer), \
                     patch("eval.real_layered.encoder", return_value=SilentEncoder()):
                    report = run_evaluation("canary-shot", Path(directory), width=48)
            self.assertEqual([name for name, _ in calls], ["estimate", "renderer", "estimate"])
            np.testing.assert_array_equal(calls[0][1], frames[::2])
            np.testing.assert_array_equal(calls[1][1], frames[::2])
            np.testing.assert_array_equal(calls[2][1], frames)
            self.assertEqual(report["source_reconstruction"]["max_error"], 0)
            self.assertEqual(report["source_reconstruction"]["timestamps_checked"], 3)
            for arm in ("source_hold", "camera_only", "layered"):
                self.assertEqual(report["arms"][arm]["raw_full_frame"]["mae"], 16)
                self.assertEqual(report["arms"][arm]["unresolved_or_redraw"]["mae"], 16)
                self.assertEqual(report["arms"][arm]["raw_full_frame"]["coverage"], 1)
                self.assertEqual(report["arms"][arm]["stable_world"]["coverage"], 0)
                self.assertEqual(report["arms"][arm]["stable_screen"]["coverage"], 0)
                tails = report["arms"][arm]["raw_full_frame"]
                self.assertEqual(tails["over_3_fraction"], 1)
                self.assertEqual(tails["over_10_fraction"], 1)
                self.assertEqual(tails["over_25_fraction"], 0)
                self.assertEqual(tails["maximum_pixel_mae"], 16)
                self.assertEqual({row["source_index"] for row in tails["worst_frames"]}, {1, 3})
                self.assertEqual(report["source_confirmed_error_blobs"][arm]
                                 ["source_confirmed"]["over_3"]["total_pixels"], 0)
            reports.append(report)
        self.assertEqual(reports[0]["arms"], reports[1]["arms"])


if __name__ == "__main__":
    unittest.main()
