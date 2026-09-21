import unittest

from audit_source_clear_outline import POINTS, POINT_SOURCE_SHA256


class ClearOutlineAuditTests(unittest.TestCase):
    def test_additional_point_controls_have_pinned_source_hashes(self):
        self.assertEqual({row['frame'] for row in POINTS}, set(POINT_SOURCE_SHA256))
        self.assertTrue(all(len(checksum) == 64 for checksum in POINT_SOURCE_SHA256.values()))


if __name__ == '__main__':
    unittest.main()
