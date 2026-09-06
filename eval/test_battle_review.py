import unittest
from fractions import Fraction

import numpy as np

from probes.export_battle_review import HEADER_HEIGHT, exact_replacements, header, panels


def ledger(times):
    return [dict(output=index, source_time=str(time), donor=int(Fraction(time)))
            for index, time in enumerate(times)]


class BattleReviewTests(unittest.TestCase):
    def test_exact_alignment_on_global_grid(self):
        times = [Fraction(index * 400, 1001) for index in range(30)]
        self.assertEqual(exact_replacements(ledger(times), ledger(times[3:26])),
                         dict(zip(range(3, 26), range(23))))

    def test_rejects_local_grid_even_with_same_frame_rate(self):
        times = [Fraction(index * 400, 1001) for index in range(30)]
        shifted = [1 + Fraction(index * 400, 1001) for index in range(23)]
        with self.assertRaisesRegex(ValueError, 'unique exact'):
            exact_replacements(ledger(times), ledger(shifted))

    def test_rejects_duplicate_source_match(self):
        with self.assertRaisesRegex(ValueError, 'unique exact'):
            exact_replacements(ledger([0, 1, 1]), ledger([1]))

    def test_rejects_duplicate_current_time(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            exact_replacements(ledger([0, 1, 2]), ledger([1, 1]))

    def test_rejects_donor_disagreement(self):
        current = ledger([1])
        current[0]['donor'] = 0
        with self.assertRaisesRegex(ValueError, 'source exposure'):
            exact_replacements(ledger([0, 1, 2]), current)

    def test_rejects_reordered_current_frames(self):
        with self.assertRaisesRegex(ValueError, 'increasing'):
            exact_replacements(ledger([0, 1, 2]), ledger([2, 1]))

    def test_labels_stay_outside_identical_native_pixels(self):
        rng = np.random.default_rng(5)
        original = rng.integers(0, 256, (60, 120, 3), dtype=np.uint8)
        result = rng.integers(0, 256, (60, 120, 3), dtype=np.uint8)
        old, portable, candidate = panels(original, result, current=False, index=5,
                                         fps=Fraction(60), source_time='2000/1001')
        new, _, _ = panels(original, result, current=True, index=5,
                           fps=Fraction(60), source_time='2000/1001')
        np.testing.assert_array_equal(old[HEADER_HEIGHT:, :120], original)
        np.testing.assert_array_equal(old[HEADER_HEIGHT:, 120:], result)
        np.testing.assert_array_equal(candidate[HEADER_HEIGHT:], result)
        np.testing.assert_array_equal(new[HEADER_HEIGHT:], old[HEADER_HEIGHT:])
        self.assertFalse(np.array_equal(new[:HEADER_HEIGHT], old[:HEADER_HEIGHT]))
        self.assertEqual(old.shape, (124, 240, 3))
        self.assertEqual(portable.shape, old.shape)

    def test_native_dimensions_and_portable_dimensions(self):
        pixels = np.zeros((1080, 1920, 3), np.uint8)
        native, portable, candidate = panels(pixels, pixels, current=True, index=0,
                                            fps=Fraction(60), source_time='0')
        self.assertEqual(native.shape, (1144, 3840, 3))
        self.assertEqual(portable.shape, (604, 1920, 3))
        self.assertEqual(candidate.shape, (1144, 1920, 3))
        self.assertTrue(native[:64].any())
        self.assertFalse(native[64:].any())


if __name__ == '__main__':
    unittest.main()
