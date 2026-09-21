import unittest
from unittest.mock import patch

import numpy as np

import extract


class LocalBackgroundTests(unittest.TestCase):
    def pictures(self):
        frame = np.full((20, 100, 3), 100 * 257, np.uint16)
        window = frame.astype(np.float32)
        here = np.zeros((20, 100), bool)
        here[:, 40:60] = True
        return frame, window, here

    def test_distant_disagreement_cannot_veto_locally_anchored_background(self):
        frame, window, here = self.pictures()
        window[:, 55:] = 20 * 257
        with patch.object(extract, 'tolerance_of', return_value=np.full(here.shape, 3.)):
            _, _, old_raw = extract.split_frame(frame, window, here, np.ones_like(here))
            clear = extract.local_background_clear(frame, window, here)
        self.assertTrue(old_raw[:, 40:55].all())
        self.assertTrue(clear[:, 40:55].all())
        self.assertFalse(clear[:, 55:].any())
        self.assertFalse(clear[~here].any())

    def test_matching_enclosed_island_has_no_background_anchor(self):
        frame, window, here = self.pictures()
        window[:] = 20 * 257
        window[:, 43:57] = frame[:, 43:57]
        with patch.object(extract, 'tolerance_of', return_value=np.full(here.shape, 3.)):
            clear = extract.local_background_clear(frame, window, here)
        self.assertFalse(clear.any())

    def test_disconnected_same_color_island_does_not_borrow_anchor(self):
        frame, window, here = self.pictures()
        window[:, 41:43] = 20 * 257
        window[:, 56:] = 20 * 257
        with patch.object(extract, 'tolerance_of', return_value=np.full(here.shape, 3.)):
            clear = extract.local_background_clear(frame, window, here)
        self.assertTrue(clear[:, 40].all())
        self.assertFalse(clear[:, 41:].any())

    def test_insufficient_outside_support_and_grain(self):
        frame, window, here = self.pictures()
        here[:] = True
        here[:, :10] = False  # 200 outside pixels cannot satisfy the existing 300-pixel rule.
        self.assertFalse(extract.local_background_clear(frame, window, here).any())
        here[:, :40] = False
        rng = np.random.default_rng(11)
        noise = rng.integers(-80, 81, frame.shape, dtype=np.int32)
        grain = (frame.astype(np.int32) + noise).astype(np.uint16)
        np.testing.assert_array_equal(extract.local_background_clear(frame, window, here),
                                      extract.local_background_clear(grain, window, here))

    def test_unsupported_ink_is_not_recovered(self):
        frame, window, here = self.pictures()
        lines = np.zeros_like(here)
        lines[:, 49:51] = True
        frame[:, 49:51] = 0
        regions = (~lines).astype(np.int32)
        with patch.object(extract, 'flat_regions', return_value=(2, regions, lines)), \
                patch.object(extract, 'tolerance_of', return_value=np.full(here.shape, 3.)):
            clear = extract.local_background_clear(frame, window, here)
        self.assertFalse(clear[:, 49:51].any())


if __name__ == '__main__':
    unittest.main()
